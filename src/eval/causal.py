"""Milestone 3 — RQ2: Causal Loss Recovered (Matched-k SAE vs PCA-k) & Single-Feature Causal Ablation.

Directly tests "Do Tabular Foundation Models Need Sparse Autoencoders?" causally:
  1. RQ2A (Matched-Budget Reconstruction Patching):
     Replace query residual stream h with:
       - BatchTopK SAE reconstruction (L0 ~ k)
       - PCA-k reconstruction (exact same k active dimensions!)
       - Mean ablation baseline (0% floor)
     Measure Downstream AUC, NLL, Loss Recovered, and 15-bin Expected Calibration Error (ECE).
  2. RQ2B (Residual-Preserving Single-Feature Causal Ablation):
     For top-M most active units in SAE vs PCA vs Raw Neurons at readout layers,
     intervene via h' = h - z_j * d_j (preserving reconstruction residual x - x_hat_orig!)
     and measure |Delta NLL|, |Delta AUC|, Max/Median ratio, and Gini ablation sparsity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import log_loss, roc_auc_score

from src.data.synthetic_scm import SyntheticTable
from src.hooks.base import BaseTFMAdapter
from src.sae.models import BaseSAE
from src.sae.trainer import ActivationStandardizer


def compute_ece(y_true: np.ndarray, probs_pos: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) for binary classification."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs_pos >= lo) & (probs_pos <= hi if i == n_bins - 1 else probs_pos < hi)
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs_pos[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 5)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p1 = np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, p1)) if len(np.unique(y_true)) == 2 else float("nan")
    nll = float(log_loss(y_true, p1, labels=[0, 1]))
    ece = compute_ece(y_true, p1, n_bins=15)
    return {"auc": auc, "nll": nll, "ece": ece}


def gini_coefficient(values: np.ndarray) -> float:
    """Measure concentration/sparsity of causal impacts (0 = uniform, 1 = single feature dominates)."""
    v = np.abs(np.asarray(values, dtype=np.float64))
    if v.size == 0 or v.sum() < 1e-12:
        return 0.0
    v = np.sort(v)
    n = v.size
    idx = np.arange(1, n + 1)
    return round(float((2.0 * np.sum(idx * v)) / (n * np.sum(v)) - (n + 1.0) / n), 4)


@dataclass
class CausalPatchSummary:
    model: str
    layer: str
    k: int
    clean_auc: float
    clean_nll: float
    clean_ece: float
    mean_ablate_auc: float
    mean_ablate_nll: float
    sae_auc: float
    sae_nll: float
    sae_ece: float
    sae_loss_recovered: float
    pca_k_auc: float
    pca_k_nll: float
    pca_k_ece: float
    pca_k_loss_recovered: float
    n_tables: int = 0
    sae_lr_ci95: list[float] | None = None
    pca_k_lr_ci95: list[float] | None = None
    lr_diff_sae_minus_pca: float = float("nan")
    lr_diff_ci95: list[float] | None = None
    wilcoxon_nll_p: float = float("nan")
    wilcoxon_auc_p: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_matched_k_patching(
    adapter: BaseTFMAdapter,
    tables: list[SyntheticTable],
    layer: str,
    sae: BaseSAE,
    std: ActivationStandardizer,
    pca_components: torch.Tensor,  # [k, d_model] orthonormal rows fitted on train std acts
    k: int,
    device: str = "cuda",
    cached_clean: list[dict[str, float]] | None = None,
    cached_mean: list[dict[str, float]] | None = None,
) -> tuple[CausalPatchSummary, list[dict[str, float]], list[dict[str, float]]]:
    """Compare downstream Loss Recovered of SAE (L0~k) vs PCA-k (exact same k dims) vs Mean Ablation."""
    sae = sae.to(device).eval()
    V_k = pca_components[:k].to(device)  # [k, d]

    def fn_mean(q: torch.Tensor) -> torch.Tensor:
        return std.mean.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

    def fn_sae(q: torch.Tensor) -> torch.Tensor:
        q_std = std.transform(q.float())
        x_hat_std, _ = sae(q_std)
        return std.inverse(x_hat_std).to(q.dtype)

    def fn_pca_k(q: torch.Tensor) -> torch.Tensor:
        q_std = std.transform(q.float())
        proj = (q_std @ V_k.T) @ V_k
        return std.inverse(proj).to(q.dtype)

    valid_tables = [t for t in tables if len(np.unique(t.y_test_id)) == 2]
    need_clean = cached_clean is None
    need_mean = cached_mean is None
    clean_list = cached_clean if cached_clean is not None else []
    mean_list = cached_mean if cached_mean is not None else []
    sae_list: list[dict[str, float]] = []
    pca_list: list[dict[str, float]] = []

    # Fit once per table via `evaluate_interventions_on_table` (eliminates redundant refits; Audit B2.3)
    named: dict[str, tuple[dict[str, Any] | None, str]] = {}
    if need_clean:
        named["clean"] = (None, "query")
    if need_mean:
        named["mean"] = ({layer: fn_mean}, "query")
    named["sae"] = ({layer: fn_sae}, "query")
    named["pca_k"] = ({layer: fn_pca_k}, "query")

    for tbl in valid_tables:
        out_t = adapter.evaluate_interventions_on_table(tbl.X_train, tbl.y_train, {"id": tbl.X_test_id}, named)
        if need_clean:
            clean_list.append(evaluate_predictions(tbl.y_test_id, out_t["clean"]["id"]))
        if need_mean:
            mean_list.append(evaluate_predictions(tbl.y_test_id, out_t["mean"]["id"]))
        sae_list.append(evaluate_predictions(tbl.y_test_id, out_t["sae"]["id"]))
        pca_list.append(evaluate_predictions(tbl.y_test_id, out_t["pca_k"]["id"]))

    metrics = {"clean": clean_list, "mean": mean_list, "sae": sae_list, "pca_k": pca_list}

    def avg(mode: str, key: str) -> float:
        vals = [m[key] for m in metrics[mode] if not np.isnan(m[key])]
        return round(float(np.mean(vals)), 4) if vals else float("nan")

    clean_nll = avg("clean", "nll")
    mean_nll = avg("mean", "nll")
    sae_nll = avg("sae", "nll")
    pca_nll = avg("pca_k", "nll")
    denom = mean_nll - clean_nll
    if denom < 0.01:
        # Layer is self-repaired by subsequent blocks; Loss Recovered ratio is ill-conditioned
        sae_lr = float("nan")
        pca_lr = float("nan")
        sae_lr_ci = None
        pca_lr_ci = None
        diff_lr = float("nan")
        diff_ci = None
    else:
        sae_lr = round(1.0 - (sae_nll - clean_nll) / denom, 4)
        pca_lr = round(1.0 - (pca_nll - clean_nll) / denom, 4)
        diff_lr = round(sae_lr - pca_lr, 4)
        # Table-level bootstrap 95% CI on pooled Loss Recovered ratio
        c_arr = np.asarray([m["nll"] for m in clean_list], dtype=np.float64)
        m_arr = np.asarray([m["nll"] for m in mean_list], dtype=np.float64)
        s_arr = np.asarray([m["nll"] for m in sae_list], dtype=np.float64)
        p_arr = np.asarray([m["nll"] for m in pca_list], dtype=np.float64)
        rng = np.random.default_rng(42)
        n_t = len(c_arr)
        b_s, b_p, b_d = [], [], []
        for _ in range(2000):
            idx = rng.integers(0, n_t, size=n_t)
            dn = m_arr[idx].mean() - c_arr[idx].mean()
            if dn >= 0.01:
                ls = 1.0 - (s_arr[idx].mean() - c_arr[idx].mean()) / dn
                lp = 1.0 - (p_arr[idx].mean() - c_arr[idx].mean()) / dn
                b_s.append(float(ls))
                b_p.append(float(lp))
                b_d.append(float(ls - lp))
        sae_lr_ci = [round(float(np.percentile(b_s, 2.5)), 4), round(float(np.percentile(b_s, 97.5)), 4)] if b_s else None
        pca_lr_ci = [round(float(np.percentile(b_p, 2.5)), 4), round(float(np.percentile(b_p, 97.5)), 4)] if b_p else None
        diff_ci = [round(float(np.percentile(b_d, 2.5)), 4), round(float(np.percentile(b_d, 97.5)), 4)] if b_d else None

    s_nlls = np.asarray([m["nll"] for m in sae_list], dtype=np.float64)
    p_nlls = np.asarray([m["nll"] for m in pca_list], dtype=np.float64)
    s_aucs = np.asarray([m["auc"] for m in sae_list], dtype=np.float64)
    p_aucs = np.asarray([m["auc"] for m in pca_list], dtype=np.float64)
    try:
        w_nll_p = round(float(wilcoxon(s_nlls, p_nlls).pvalue), 5) if np.any(np.abs(s_nlls - p_nlls) > 1e-12) else 1.0
    except Exception:
        w_nll_p = float("nan")
    try:
        w_auc_p = round(float(wilcoxon(s_aucs, p_aucs).pvalue), 5) if np.any(np.abs(s_aucs - p_aucs) > 1e-12) else 1.0
    except Exception:
        w_auc_p = float("nan")

    return (
        CausalPatchSummary(
            model=adapter.name,
            layer=layer,
            k=k,
            clean_auc=avg("clean", "auc"),
            clean_nll=clean_nll,
            clean_ece=avg("clean", "ece"),
            mean_ablate_auc=avg("mean", "auc"),
            mean_ablate_nll=mean_nll,
            sae_auc=avg("sae", "auc"),
            sae_nll=sae_nll,
            sae_ece=avg("sae", "ece"),
            sae_loss_recovered=sae_lr,
            pca_k_auc=avg("pca_k", "auc"),
            pca_k_nll=pca_nll,
            pca_k_ece=avg("pca_k", "ece"),
            pca_k_loss_recovered=pca_lr,
            n_tables=len(valid_tables),
            sae_lr_ci95=sae_lr_ci,
            pca_k_lr_ci95=pca_lr_ci,
            lr_diff_sae_minus_pca=diff_lr,
            lr_diff_ci95=diff_ci,
            wilcoxon_nll_p=w_nll_p,
            wilcoxon_auc_p=w_auc_p,
        ),
        clean_list,
        mean_list,
    )


def run_single_unit_ablation(
    adapter: BaseTFMAdapter,
    tables: list[SyntheticTable],
    layer: str,
    sae: BaseSAE,
    std: ActivationStandardizer,
    pca_components: torch.Tensor,  # [d_model, d_model]
    x_eval_std: torch.Tensor,
    n_units: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    """Residual-preserving single-feature causal ablation for top-M active SAE latents vs PCs vs Raw Neurons."""
    sae = sae.to(device).eval()
    V = pca_components.to(device)

    # Build ALL unit interventions across all 5 methods up front and fit ONCE per table (Audit B2.3 speedup!)
    valid_tables = [t for t in tables if len(np.unique(t.y_test_id)) == 2]
    rng = np.random.default_rng(42)
    with torch.no_grad():
        z_all = sae.encode(x_eval_std[:4096].to(device))
        sae_energy = z_all.pow(2).mean(dim=0)
        alive_sae = torch.where(sae_energy > 1e-10)[0].cpu().numpy()
        n_top = min(n_units // 2, len(alive_sae))
        top_sae = torch.topk(sae_energy, n_top).indices.cpu().tolist()
        rem_sae = [int(i) for i in alive_sae if int(i) not in set(top_sae)]
        n_rand = min(n_units - len(top_sae), len(rem_sae))
        rand_sae = rng.choice(rem_sae, size=n_rand, replace=False).tolist() if n_rand > 0 else []
        top_sae_units = top_sae + rand_sae

        raw_energy = x_eval_std[:4096].pow(2).mean(dim=0)
        top_raw_units = torch.topk(raw_energy, min(n_units, x_eval_std.shape[1])).indices.cpu().tolist()

    top_pca_units = list(range(min(n_units, V.shape[0])))

    torch.manual_seed(123)
    n_rand_u = max(len(top_sae_units), min(n_units, V.shape[0]))
    rand_dirs = torch.nn.functional.normalize(torch.randn(n_rand_u, V.shape[1], device=device), dim=-1)

    method_specs = (
        ("sae", top_sae_units),
        ("random_sparse_matched", list(range(len(top_sae_units)))),
        ("pca", top_pca_units),
        ("raw_neurons", top_raw_units),
        ("random_dir", list(range(min(n_units, V.shape[0])))),
    )

    named_all: dict[str, tuple[dict[str, Any] | None, str]] = {"clean": (None, "query")}
    energy_acc_by_key: dict[str, list[float]] = {}

    for method, unit_ids in method_specs:
        for idx_pos, u in enumerate(unit_ids):
            rkey = f"{method}|{idx_pos}"
            acc_l: list[float] = []
            energy_acc_by_key[rkey] = acc_l

            if method == "sae":
                d_u = sae.W_dec[u].detach()

                def fn(q: torch.Tensor, uid: int = u, dir_vec: torch.Tensor = d_u, ea: list[float] = acc_l) -> torch.Tensor:
                    q_std = std.transform(q.float())
                    z = sae.encode(q_std)
                    pert = z[:, uid : uid + 1] * dir_vec.unsqueeze(0)
                    ea.append(float(pert.pow(2).sum(dim=-1).mean().item()))
                    return std.inverse(q_std - pert).to(q.dtype)

            elif method == "random_sparse_matched":
                sae_uid = top_sae_units[idx_pos]
                r_vec = rand_dirs[idx_pos].detach()

                def fn(q: torch.Tensor, uid: int = sae_uid, dir_vec: torch.Tensor = r_vec, ea: list[float] = acc_l) -> torch.Tensor:
                    q_std = std.transform(q.float())
                    z = sae.encode(q_std)
                    pert = z[:, uid : uid + 1] * dir_vec.unsqueeze(0)
                    ea.append(float(pert.pow(2).sum(dim=-1).mean().item()))
                    return std.inverse(q_std - pert).to(q.dtype)

            elif method == "pca":
                v_u = V[u].detach()

                def fn(q: torch.Tensor, vec: torch.Tensor = v_u, ea: list[float] = acc_l) -> torch.Tensor:
                    q_std = std.transform(q.float())
                    pert = (q_std @ vec).unsqueeze(-1) * vec.unsqueeze(0)
                    ea.append(float(pert.pow(2).sum(dim=-1).mean().item()))
                    return std.inverse(q_std - pert).to(q.dtype)

            elif method == "random_dir":
                v_u = rand_dirs[u].detach()

                def fn(q: torch.Tensor, vec: torch.Tensor = v_u, ea: list[float] = acc_l) -> torch.Tensor:
                    q_std = std.transform(q.float())
                    pert = (q_std @ vec).unsqueeze(-1) * vec.unsqueeze(0)
                    ea.append(float(pert.pow(2).sum(dim=-1).mean().item()))
                    return std.inverse(q_std - pert).to(q.dtype)

            else:  # raw_neurons

                def fn(q: torch.Tensor, uid: int = u, ea: list[float] = acc_l) -> torch.Tensor:
                    q_std = std.transform(q.float()).clone()
                    ea.append(float(q_std[:, uid].pow(2).mean().item()))
                    q_std[:, uid] = 0.0
                    return std.inverse(q_std).to(q.dtype)

            named_all[rkey] = ({layer: fn}, "query")

    per_key_metrics: dict[str, list[dict[str, float]]] = {rk: [] for rk in named_all}
    for tbl in valid_tables:
        out_t = adapter.evaluate_interventions_on_table(tbl.X_train, tbl.y_train, {"id": tbl.X_test_id}, named_all)
        for rk, sp in out_t.items():
            per_key_metrics[rk].append(evaluate_predictions(tbl.y_test_id, sp["id"]))

    base_nll = float(np.mean([m["nll"] for m in per_key_metrics["clean"]]))
    base_auc = float(np.mean([m["auc"] for m in per_key_metrics["clean"]]))

    results: dict[str, Any] = {
        "n_tables": len(valid_tables),
        "clean_nll": round(base_nll, 4),
        "clean_auc": round(base_auc, 4),
        "methods": {},
    }

    for method, unit_ids in method_specs:
        delta_nlls = []
        delta_aucs = []
        removed_energies = []
        for idx_pos in range(len(unit_ids)):
            rkey = f"{method}|{idx_pos}"
            ms = per_key_metrics[rkey]
            ea = energy_acc_by_key[rkey]
            delta_nlls.append(round(float(np.mean([m["nll"] for m in ms])) - base_nll, 5))
            delta_aucs.append(round(base_auc - float(np.mean([m["auc"] for m in ms])), 5))
            removed_energies.append(round(float(np.mean(ea)) if ea else 0.0, 6))

        arr = np.abs(np.asarray(delta_nlls))
        med = float(np.median(arr))
        mx = float(np.max(arr))
        results["methods"][method] = {
            "n_units": len(unit_ids),
            "mean_removed_l2_sq": round(float(np.mean(removed_energies)), 6),
            "max_removed_l2_sq": round(float(np.max(removed_energies)), 6),
            "mean_abs_delta_nll": round(float(arr.mean()), 5),
            "median_abs_delta_nll": round(med, 5),
            "max_abs_delta_nll": round(mx, 5),
            "max_to_median_ratio": round(mx / max(med, 1e-6), 2),
            "gini_sparsity": gini_coefficient(arr),
            "mean_auc_drop": round(float(np.mean(delta_aucs)), 5),
            "max_auc_drop": round(float(np.max(delta_aucs)), 5),
            "pc0_or_unit0_delta_nll": round(float(delta_nlls[0]), 5) if delta_nlls else 0.0,
            "top5_delta_nll": sorted(delta_nlls, key=abs, reverse=True)[:5],
        }

    return results
