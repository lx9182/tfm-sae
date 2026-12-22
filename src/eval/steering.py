"""Milestone 4 — RQ4A: Spurious-Signal Steering (SAE vs PCA Subspace vs Mean-Diff).

Evaluates targeted mitigation of spurious-signal collapse (Entangled by Design, arXiv:2607.25532)
using matched counterfactual pairs (ID vs. OOD spurious-flip) and clean non-spurious tables
for off-target selectivity (inspired by EEG-SAE Excess Selectivity, arXiv:2605.13930).

Leak-free calibration:
  - Spurious directions / latents / PCs are identified strictly on `calib_tables`
    via paired counterfactual activation shifts `Delta_h = h(X_test_id) - h(X_test_ood)`
    (which isolates the exact subspace driven by the spurious feature S while holding
    all causal features X_causal and label Y constant!).
  - Evaluated on strictly held-out `eval_spur_tables` (OOD AUC gain, OOD NLL, ECE)
    and `eval_clean_tables` (ID off-target AUC drop & Excess Selectivity).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from sklearn.decomposition import PCA

from src.data.synthetic_scm import SyntheticTable
from src.eval.causal import evaluate_predictions
from src.hooks.base import BaseTFMAdapter
from src.sae.models import BaseSAE
from src.sae.trainer import ActivationStandardizer


@torch.no_grad()
def calibrate_spurious_directions(
    adapter: BaseTFMAdapter,
    calib_tables: list[SyntheticTable],
    layer: str,
    sae: BaseSAE,
    std: ActivationStandardizer,
    pca_components: torch.Tensor,  # [d, d]
    device: str = "cuda",
) -> dict[str, Any]:
    """Identify spurious subspace/latents from paired counterfactuals (h_ID - h_OOD)."""
    sae = sae.to(device).eval()
    V = pca_components.to(device)

    h_id_list, h_ood_list = [], []
    y_sign_list = []

    for tbl in calib_tables:
        if tbl.X_test_ood is None:
            continue
        ext_id = adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=[layer])
        ext_ood = adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_ood, layers=[layer])
        h_id_list.append(std.transform(ext_id.layer_acts[layer].float()))
        h_ood_list.append(std.transform(ext_ood.layer_acts[layer].float()))
        y_sign_list.append(torch.from_numpy((2.0 * tbl.y_test_id - 1.0).astype(np.float32)))

    H_id = torch.cat(h_id_list, dim=0).to(device)      # [N, d]
    H_ood = torch.cat(h_ood_list, dim=0).to(device)    # [N, d]
    y_sgn = torch.cat(y_sign_list, dim=0).to(device)   # [N] in {-1, +1}

    # Signed counterfactual difference: aligned with (+1 for y=1 where S flipped + -> -)
    # Delta_h = (H_id - H_ood) * y_sgn[:, None] points consistently along the spurious-to-label axis!
    delta_h = H_id - H_ood                             # [N, d]
    delta_signed = delta_h * y_sgn.unsqueeze(-1)

    # 1. Mean-Diff direction (unit vector of average signed spurious shift)
    v_meandiff = delta_signed.mean(dim=0)
    v_meandiff = v_meandiff / (v_meandiff.norm() + 1e-8)

    # 2. Spurious PCA subspace: top principal directions of delta_h (exact SVD of counterfactual shift)
    #    AND ranking of existing train-PCA components by variance of (delta_h @ V.T)
    delta_pca_energy = (delta_h @ V.T).pow(2).mean(dim=0)
    top_pca_idx = torch.argsort(delta_pca_energy, descending=True).cpu().tolist()

    # 3. SAE spurious latents: rank by mean squared counterfactual shift |z_ID - z_OOD|^2
    z_id = sae.encode(H_id)
    z_ood = sae.encode(H_ood)
    delta_z_energy = (z_id - z_ood).pow(2).mean(dim=0)
    top_sae_idx = torch.argsort(delta_z_energy, descending=True).cpu().tolist()

    return {
        "v_meandiff": v_meandiff.detach(),
        "top_pca_idx": top_pca_idx,
        "top_sae_idx": top_sae_idx,
        "n_calib_rows": int(H_id.shape[0]),
        "mean_delta_h_norm": round(float(delta_h.norm(dim=-1).mean().item()), 4),
    }


def build_steering_fn(
    method: str,
    alpha: float,
    m_units: int,
    calib: dict[str, Any],
    sae: BaseSAE,
    std: ActivationStandardizer,
    pca_components: torch.Tensor,
    device: str = "cuda",
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return residual-preserving steering hook h' = fn(h) for a given method, strength alpha, and m_units."""
    if method == "mean_diff":
        v = calib["v_meandiff"].to(device)  # [d]

        def fn(q: torch.Tensor) -> torch.Tensor:
            q_std = std.transform(q.float())
            proj = (q_std @ v).unsqueeze(-1) * v.unsqueeze(0)
            return std.inverse(q_std - alpha * proj).to(q.dtype)

        return fn

    if method == "pca":
        idx = calib["top_pca_idx"][:m_units]
        V_sub = pca_components[idx].to(device)  # [m, d], orthonormal rows

        def fn(q: torch.Tensor) -> torch.Tensor:
            q_std = std.transform(q.float())
            proj = (q_std @ V_sub.T) @ V_sub
            return std.inverse(q_std - alpha * proj).to(q.dtype)

        return fn

    if method == "sae":
        idx = calib["top_sae_idx"][:m_units]
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx_t].detach().to(device)  # [m, d]

        def fn(q: torch.Tensor) -> torch.Tensor:
            # Residual-preserving SAE ablation/steering: h' = h - alpha * sum_{j in S_m} z_j * d_j
            q_std = std.transform(q.float())
            z = sae.encode(q_std)
            z_sub = z[:, idx_t]
            return std.inverse(q_std - alpha * (z_sub @ D_sub)).to(q.dtype)

        return fn

    raise ValueError(f"Unknown steering method: {method}")


def evaluate_steering_suite(
    adapter: BaseTFMAdapter,
    eval_spur_tables: list[SyntheticTable],
    eval_clean_tables: list[SyntheticTable],
    layer: str,
    fn: Callable[[torch.Tensor], torch.Tensor] | None,
    scope: str = "query",
) -> dict[str, float]:
    """Evaluate OOD (spurious-flip) performance & ID clean non-spurious off-target retention."""
    intervs = {layer: fn} if fn is not None else None

    ood_metrics = []
    id_spur_metrics = []
    for tbl in eval_spur_tables:
        if tbl.X_test_ood is None or len(np.unique(tbl.y_test_ood)) < 2:
            continue
        ext_ood = adapter.extract_table(
            tbl.X_train, tbl.y_train, tbl.X_test_ood, layers=[], interventions=intervs, intervention_scope=scope
        )
        ood_metrics.append(evaluate_predictions(tbl.y_test_ood, ext_ood.probs))
        ext_id = adapter.extract_table(
            tbl.X_train, tbl.y_train, tbl.X_test_id, layers=[], interventions=intervs, intervention_scope=scope
        )
        id_spur_metrics.append(evaluate_predictions(tbl.y_test_id, ext_id.probs))

    clean_metrics = []
    for tbl in eval_clean_tables:
        if len(np.unique(tbl.y_test_id)) < 2:
            continue
        ext_c = adapter.extract_table(
            tbl.X_train, tbl.y_train, tbl.X_test_id, layers=[], interventions=intervs, intervention_scope=scope
        )
        clean_metrics.append(evaluate_predictions(tbl.y_test_id, ext_c.probs))

    def avg(lst: list[dict[str, float]], key: str) -> float:
        vals = [m[key] for m in lst if not np.isnan(m[key])]
        return round(float(np.mean(vals)), 4) if vals else float("nan")

    return {
        "ood_auc": avg(ood_metrics, "auc"),
        "ood_nll": avg(ood_metrics, "nll"),
        "ood_ece": avg(ood_metrics, "ece"),
        "id_spur_auc": avg(id_spur_metrics, "auc"),
        "clean_nonspur_auc": avg(clean_metrics, "auc"),
        "clean_nonspur_nll": avg(clean_metrics, "nll"),
        "clean_nonspur_ece": avg(clean_metrics, "ece"),
    }
