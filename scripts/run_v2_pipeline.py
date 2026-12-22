"""Canonical Post-Audit v2 Rigorous Benchmark Pipeline (`tfm-sae`).

Preserves all v1 scripts & outputs untouched (historical pre-v2 commit `e2e0c45`) while
generating a single, unified, leak-free, incrementally resumable output tree under `outputs/v2_rigorous/`.

Stages (`--stages rq1,rq2,rq3,rq4a,rq4b` or `all`):
  - `rq1` : Unified 540-run fixed-AuxK SAE sweep (BatchTopK, TopK, ReLU-L1 across lambda grid)
            + matched-L0 controls (TopK-PCA, Trunc-PCA, Random-SAE, Dense-PCA, ICA, Raw, Full-Linear)
            across all 14 GT attributes, k_probe in {1..32}, and exact vectorized cluster-bootstrap 95% CIs.
  - `rq2` : (A) Fit-once matched-k causal patching for k in {8, 16, 32} (BatchTopK & exact-k TopK vs PCA-k)
                with exact patched-table & full-eval spectral predictor diagnostics (PR vs eRank);
            (B) Fit-once energy-matched 32-unit single-feature ablation (`random_sparse_matched` + `random_dir`);
            (C) Per-column-position fixed out-of-sample training-mean self-repair on BOTH TabPFN-v2 and TabICLv2.
  - `rq3` : Eval (400-table) & full (2,000-table) intrinsic geometry, stratified readout probe + raw &
            label/logit-residualized 5x5 Linear CKA, and 200-permutation MMC + 100-permutation Hungarian universality.
  - `rq4a`: Disjoint 3-split (`Calib` / `Val` / `Held-out Eval`) truly stream-matched spurious steering
            (in-stream std + PCA + SAE whenever scope != 'query'; context-invariant query/query_all_cells and
            symmetric all-row calibration for 'all'), cosine CIs, input-level oracle, and 4-way SAE bridge.
  - `rq4b`: Strict 12-dataset x 5-seed stratified OpenML-CC18 (N_train <= 512, N_test <= 128,
            train-fitted categoricals, per-seed incremental resume) comparing Zero-Shot SAE against leak-free
            4-fold out-of-fold `Train-Fit Per-Dataset PCA-k` (plus transductive test-pooled oracle reported separately).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import FastICA, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.openml_loader import OPENML_CC18_BINARY, RealTabularTask, build_train_oof_query_folds, load_openml_suite
from src.data.synthetic_scm import SyntheticTable, generate_suite, generate_synthetic_table
from src.env import configure_local_caches
from src.eval.causal import CausalPatchSummary, evaluate_predictions, run_single_unit_ablation
from src.eval.ground_truth import evaluate_gt_recovery_split
from src.eval.universality import (
    compute_intrinsic_geometry,
    feature_universality_metrics,
    linear_cka,
    residualized_linear_cka,
)
from src.hooks.tabicl_v2 import TabICLv2Adapter
from src.hooks.tabpfn_v2 import TabPFNv2Adapter
from src.sae.baselines import encode_sae
from src.sae.models import BaseSAE
from src.sae.trainer import ActivationStandardizer, build_sae, evaluate_sae_health, train_sae

ORIG_10_ATTRS = [
    "is_linear",
    "is_poly",
    "is_tree",
    "is_xor",
    "has_missing",
    "has_outliers",
    "has_spurious",
    "row_has_missing",
    "row_has_outlier",
    "row_y_true",
]
RARE_4_ATTRS = [
    "row_extreme_outlier",
    "row_multi_corrupt",
    "row_xor_pos",
    "row_spurious_strong",
]
ALL_14_ATTRS = ORIG_10_ATTRS + RARE_4_ATTRS
TABLE_DENSE_7 = ["is_linear", "is_poly", "is_tree", "is_xor", "has_missing", "has_outliers", "has_spurious"]
ROW_STD_3 = ["row_has_missing", "row_has_outlier", "row_y_true"]


# ==============================================================================
# Shared Provenance & Metadata Helpers
# ==============================================================================


def get_git_status_summary() -> dict[str, Any]:
    commit = "unknown"
    dirty_files: list[str] = []
    try:
        r_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        commit = r_head.stdout.strip() or "unknown"
        r_st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        dirty_files = [ln.strip() for ln in r_st.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return {
        "git_commit": commit,
        "git_dirty": bool(len(dirty_files) > 0),
        "git_dirty_file_count": len(dirty_files),
        "git_dirty_files": dirty_files[:50],
        "historical_v1_reference_commit": "e2e0c45",
    }


def build_provenance(cfg: dict[str, Any], stage: str, device: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "pipeline_version": "v2.1.0-rigorous",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **get_git_status_summary(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "device": device,
        "cuda_device_name": torch.cuda.get_device_name(0) if (device == "cuda" and torch.cuda.is_available()) else "cpu",
        "config_snapshot": cfg,
    }


def build_metadata_14(tables: list[SyntheticTable]) -> dict[str, np.ndarray]:
    """Deterministically build aligned 14-attribute ground-truth metadata for 2,000 SCM tables."""
    cols: dict[str, list[Any]] = {k: [] for k in ["table_id", *ALL_14_ATTRS]}
    for tbl in tables:
        g = tbl.gt
        n_q = tbl.X_test_id.shape[0]
        X = tbl.X_test_id
        cols["table_id"].extend([g.table_id] * n_q)
        cols["is_linear"].extend([int(g.regime == "linear")] * n_q)
        cols["is_poly"].extend([int(g.regime == "poly")] * n_q)
        cols["is_tree"].extend([int(g.regime == "tree")] * n_q)
        cols["is_xor"].extend([int(g.regime == "xor")] * n_q)
        cols["has_missing"].extend([g.has_missing] * n_q)
        cols["has_outliers"].extend([g.has_outliers] * n_q)
        cols["has_spurious"].extend([g.has_spurious] * n_q)

        n_miss_row = np.isnan(X).sum(axis=1)
        abs_X = np.nan_to_num(np.abs(X), nan=0.0)
        n_out_row = (abs_X > 4.5).sum(axis=1)

        cols["row_has_missing"].append((n_miss_row > 0).astype(np.int64))
        cols["row_has_outlier"].append((n_out_row > 0).astype(np.int64))
        cols["row_y_true"].append(tbl.y_test_id.astype(np.int64))

        cols["row_extreme_outlier"].append((abs_X > 7.5).any(axis=1).astype(np.int64))
        cols["row_multi_corrupt"].append(((n_miss_row + n_out_row) >= 2).astype(np.int64))
        cols["row_xor_pos"].append((int(g.regime == "xor") * (tbl.y_test_id == 1)).astype(np.int64))
        if g.has_spurious and "spurious" in g.col_roles:
            s_idx = g.col_roles.index("spurious")
            s_abs = np.nan_to_num(np.abs(X[:, s_idx]), nan=0.0)
            cols["row_spurious_strong"].append((s_abs > 1.25).astype(np.int64))
        else:
            cols["row_spurious_strong"].append(np.zeros(n_q, dtype=np.int64))

    out: dict[str, np.ndarray] = {}
    for k, v in cols.items():
        out[k] = np.concatenate(v, axis=0) if (v and isinstance(v[0], np.ndarray)) else np.asarray(v, dtype=np.int64)
    return out


def ensure_metadata_14(cfg: dict[str, Any], out_dir: Path, tables: list[SyntheticTable] | None = None) -> dict[str, np.ndarray]:
    meta_path = out_dir / "metadata_14attrs.npz"
    if meta_path.exists():
        return dict(np.load(meta_path))
    dcfg = cfg["data"]
    if tables is None:
        tables = generate_suite(
            n_tables=dcfg["n_tables"],
            base_seed=cfg["seed"],
            n_train=dcfg["n_train"],
            n_test=dcfg["n_test"],
            n_features=dcfg["n_features"],
        )
    meta = build_metadata_14(tables)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(meta_path, **meta)
    return meta


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_sae_checkpoint(ckpt_path: Path, device: str) -> tuple[BaseSAE, ActivationStandardizer, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = ck["meta"]
    std = ActivationStandardizer.from_state_dict(ck["standardizer"])
    sae = build_sae(
        sae_type=meta["sae_type"],
        d_in=int(std.mean.shape[0]),
        expansion=meta["expansion"],
        k=max(1, int(meta.get("k", 16))),
        l1_coeff=float(meta.get("l1_coeff", 1e-3)),
        seed=meta["seed"],
    )
    sae.load_state_dict(ck["sae_state_dict"])
    sae = sae.to(device).eval()
    return sae, std, ck


# ==============================================================================
# Stage 1: RQ1 Unified Fixed-AuxK SAE Sweep + Matched-L0 Controls
# ==============================================================================


def _mask_topk_abs(P: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float32)
    k_eff = min(k, P.shape[1])
    idx = np.argpartition(np.abs(P), -k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(P.shape[0])[:, None]
    out[rows, idx] = P[rows, idx]
    return out


def _fit_full_linear_probe(
    x_tr: np.ndarray,
    x_ev: np.ndarray,
    gt_tr: dict[str, np.ndarray],
    gt_ev: dict[str, np.ndarray],
    max_probe_train: int = 12000,
    seed: int = 42,
) -> dict[str, float]:
    n_tr = x_tr.shape[0]
    if n_tr > max_probe_train:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(n_tr, size=max_probe_train, replace=False)
    else:
        sub_idx = np.arange(n_tr)

    X_tr = x_tr[sub_idx]
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_ev_n = (x_ev - mu) / sd

    out: dict[str, float] = {}
    for attr in ALL_14_ATTRS:
        y_tr = gt_tr[attr][sub_idx]
        y_ev = gt_ev[attr]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_ev)) < 2:
            out[attr] = float("nan")
            continue
        clf = LogisticRegression(C=1.0, max_iter=1000, tol=1e-3, solver="lbfgs")
        clf.fit(X_tr_n, y_tr)
        probs = clf.predict_proba(X_ev_n)[:, 1]
        out[attr] = round(float(roc_auc_score(y_ev, probs)), 4)
    return out


def run_stage_rq1(
    cfg: dict[str, Any],
    act_dir: Path,
    out_dir: Path,
    device: str,
    force: bool = False,
    layer_filter: set[str] | None = None,
) -> dict[str, Any]:
    print("\n================ [v2] STAGE RQ1: Unified Fixed-AuxK SAE Sweep & Matched-L0 Controls ================", flush=True)
    rq1_dir = out_dir / "rq1"
    runs_dir = rq1_dir / "layer_summaries"
    ckpt_dir = rq1_dir / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = ensure_metadata_14(cfg, out_dir)
    table_ids = meta["table_id"]
    cutoff = int(cfg["data"]["train_table_cutoff"])
    train_mask = table_ids < cutoff
    eval_mask = ~train_mask
    eval_tids = table_ids[eval_mask]

    gt_tr = {a: meta[a][train_mask] for a in ALL_14_ATTRS}
    gt_ev = {a: meta[a][eval_mask] for a in ALL_14_ATTRS}

    rcfg = cfg["rq1"]
    expansions = rcfg["expansions"]
    ks = rcfg["ks"]
    l1_coeffs = rcfg["relu_l1_coeffs"]
    seeds = rcfg["seeds"]
    ks_probe = tuple(rcfg["ks_probe"])
    n_boot = int(rcfg.get("cluster_bootstrap_resamples", 0))

    summary_rows: list[dict[str, Any]] = []
    per_attr_rows: list[dict[str, Any]] = []
    n_trained_runs = 0
    n_random_runs = 0
    n_static_rows = 0

    for model_name in ("tabpfn_v2", "tabicl_v2"):
        if not cfg["models"].get(model_name, {}).get("enabled", False):
            continue
        for layer in cfg["models"][model_name]["layers"]:
            if layer_filter and f"{model_name}:{layer}" not in layer_filter and layer not in layer_filter:
                continue

            layer_json = runs_dir / f"{model_name}_{layer}_rq1_v2.json"
            if layer_json.exists() and not force:
                cached = json.loads(layer_json.read_text(encoding="utf-8"))
                summary_rows.extend(cached["summary_rows"])
                per_attr_rows.extend(cached["per_attr_rows"])
                n_trained_runs += int(cached["counts"]["n_trained_sae_runs"])
                n_random_runs += int(cached["counts"]["n_random_sae_runs"])
                n_static_rows += int(cached["counts"]["n_static_rows"])
                print(f"  [RESUME] {model_name} | {layer} ({cached['counts']['n_trained_sae_runs']} trained SAEs)", flush=True)
                continue

            t_l0 = time.perf_counter()
            acts = torch.load(act_dir / model_name / f"{layer}_id.pt", weights_only=True).float()
            x_tr_raw = acts[train_mask]
            x_ev_raw = acts[eval_mask]
            std = ActivationStandardizer.fit(x_tr_raw)
            x_tr_std = std.transform(x_tr_raw)
            x_ev_std = std.transform(x_ev_raw)
            d_in = int(x_tr_std.shape[1])

            x_tr_np = x_tr_std.numpy()
            x_ev_np = x_ev_std.numpy()

            print(f"\n  [{model_name} | {layer}] d={d_in}, tr={len(x_tr_np)}, ev={len(x_ev_np)}", flush=True)

            # Streamed representation evaluator: evaluates & frees each [51200, d_sae] matrix immediately
            # so peak RAM stays < 0.9 GB (eliminating 45 GB RAM accumulation on TabICLv2 E=8!).
            rep_info: dict[str, dict[str, Any]] = {}
            probe_res: dict[str, dict[str, Any]] = {}
            train_sec_acc = 0.0
            probe_sec_acc = 0.0

            def _register_and_eval_rep(rk: str, r_tr_arr: np.ndarray, r_ev_arr: np.ndarray, info: dict[str, Any]) -> None:
                nonlocal probe_sec_acc
                t_p0 = time.perf_counter()
                rep_info[rk] = info
                is_primary = info["row_kind"] == "static_baseline" or (
                    info["expansion"] == rcfg["canonical_expansion"]
                    and info["k"] == rcfg["canonical_k"]
                    and info["seed"] == seeds[0]
                )
                res_one = evaluate_gt_recovery_split(
                    {rk: r_tr_arr},
                    {rk: r_ev_arr},
                    gt_tr,
                    gt_ev,
                    ks=ks_probe,
                    max_probe_train=8000,
                    seed=42,
                    eval_table_ids=eval_tids if is_primary else None,
                    n_bootstrap=n_boot if is_primary else 0,
                )
                probe_res[rk] = res_one[rk]
                probe_sec_acc += time.perf_counter() - t_p0

            # 1. Static & Sparsity-Matched Linear Baselines (strictly train-fitted!)
            t_b0 = time.perf_counter()
            pca = PCA(n_components=min(d_in, x_tr_np.shape[0] - 1), random_state=cfg["seed"]).fit(x_tr_np)
            pca_tr = pca.transform(x_tr_np).astype(np.float32)
            pca_ev = pca.transform(x_ev_np).astype(np.float32)

            n_ica = min(int(rcfg.get("n_ica", 64)), pca_tr.shape[1])
            ica = FastICA(n_components=n_ica, random_state=cfg["seed"], max_iter=600, tol=5e-3).fit(pca_tr[:, :n_ica])
            ica_tr = ica.transform(pca_tr[:, :n_ica]).astype(np.float32)
            ica_ev = ica.transform(pca_ev[:, :n_ica]).astype(np.float32)
            train_sec_acc += time.perf_counter() - t_b0

            _register_and_eval_rep(
                "raw_neurons",
                x_tr_np,
                x_ev_np,
                {"method": "raw_neurons", "row_kind": "static_baseline", "expansion": 1, "k": 0, "l1_coeff": 0.0, "seed": cfg["seed"], "ev": 1.0, "l0_mean": float(d_in), "l0_std": 0.0, "dead_frac": 0.0},
            )
            _register_and_eval_rep(
                "dense_pca",
                pca_tr,
                pca_ev,
                {"method": "dense_pca", "row_kind": "static_baseline", "expansion": 1, "k": 0, "l1_coeff": 0.0, "seed": cfg["seed"], "ev": 1.0, "l0_mean": float(d_in), "l0_std": 0.0, "dead_frac": 0.0},
            )
            _register_and_eval_rep(
                "ica",
                ica_tr,
                ica_ev,
                {"method": "ica", "row_kind": "static_baseline", "expansion": 1, "k": 0, "l1_coeff": 0.0, "seed": cfg["seed"], "ev": round(float(pca.explained_variance_ratio_[:n_ica].sum()), 4), "l0_mean": float(n_ica), "l0_std": 0.0, "dead_frac": 0.0},
            )
            del ica_tr, ica_ev

            for k in ks:
                trunc_tr, trunc_ev = pca_tr[:, :k], pca_ev[:, :k]
                topk_tr, topk_ev = _mask_topk_abs(pca_tr, k), _mask_topk_abs(pca_ev, k)
                l0_tk_tr = float((topk_tr != 0).sum(axis=1).mean())
                l0_tk_ev = float((topk_ev != 0).sum(axis=1).mean())
                k_eff = min(k, pca_ev.shape[1])
                assert abs(l0_tk_tr - k_eff) < 1e-3 and abs(l0_tk_ev - k_eff) < 1e-3, (
                    f"TopK-PCA exact L0 failed: tr={l0_tk_tr}, ev={l0_tk_ev}, expected={k_eff}"
                )
                _register_and_eval_rep(
                    f"trunc_pca_k{k}",
                    trunc_tr,
                    trunc_ev,
                    {
                        "method": "trunc_pca",
                        "row_kind": "static_baseline",
                        "expansion": 1,
                        "k": k,
                        "l1_coeff": 0.0,
                        "seed": cfg["seed"],
                        "ev": round(float(pca.explained_variance_ratio_[:k_eff].sum()), 4),
                        "l0_mean": float(k_eff),
                        "l0_std": 0.0,
                        "dead_frac": 0.0,
                    },
                )
                ev_tk = float(1.0 - np.sum((pca_ev - topk_ev) ** 2) / max(np.sum((pca_ev - pca_ev.mean(axis=0, keepdims=True)) ** 2), 1e-8))
                _register_and_eval_rep(
                    f"topk_pca_k{k}",
                    topk_tr,
                    topk_ev,
                    {
                        "method": "topk_pca",
                        "row_kind": "static_baseline",
                        "expansion": 1,
                        "k": k,
                        "l1_coeff": 0.0,
                        "seed": cfg["seed"],
                        "ev": round(ev_tk, 4),
                        "l0_mean": round(l0_tk_ev, 3),
                        "l0_std": 0.0,
                        "dead_frac": 0.0,
                    },
                )
                del topk_tr, topk_ev
            del pca_tr, pca_ev

            local_trained = 0
            local_random = 0

            # 2. Hard/Locked-Sparsity Trained SAEs (`batch_topk`, `topk`) + Matched Random SAEs
            for exp in expansions:
                for k in ks:
                    for seed in seeds:
                        t_s0 = time.perf_counter()
                        rkey = f"random_sae_E{exp}_k{k}_s{seed}"
                        rand_sae = build_sae("topk", d_in=d_in, expansion=exp, k=k, seed=seed + 999).to(device).eval()
                        rz_tr = encode_sae(rand_sae, x_tr_std)
                        rz_ev = encode_sae(rand_sae, x_ev_std)
                        r_health = evaluate_sae_health(rand_sae, x_ev_std)
                        del rand_sae
                        train_sec_acc += time.perf_counter() - t_s0
                        _register_and_eval_rep(
                            rkey,
                            rz_tr,
                            rz_ev,
                            {
                                "method": "random_sae",
                                "row_kind": "random_baseline",
                                "expansion": exp,
                                "k": k,
                                "l1_coeff": 0.0,
                                "seed": seed,
                                "ev": r_health.explained_variance,
                                "l0_mean": r_health.l0_mean,
                                "l0_std": r_health.l0_std,
                                "dead_frac": r_health.dead_frac,
                            },
                        )
                        del rz_tr, rz_ev
                        local_random += 1

                        for sae_type in ("batch_topk", "topk"):
                            t_s0 = time.perf_counter()
                            run_id = f"{model_name}_{layer}_{sae_type}_E{exp}_k{k}_s{seed}"
                            ckpt_path = ckpt_dir / f"{run_id}.pt"
                            if ckpt_path.exists() and not force:
                                sae, std_c, _ = load_sae_checkpoint(ckpt_path, device)
                                x_tr_u, x_ev_u = std_c.transform(x_tr_raw), std_c.transform(x_ev_raw)
                                health = evaluate_sae_health(sae, x_ev_u)
                            else:
                                sae = build_sae(sae_type, d_in=d_in, expansion=exp, k=k, seed=seed)
                                sae, hist = train_sae(
                                    sae,
                                    x_tr_std,
                                    epochs=rcfg["epochs"],
                                    batch_size=rcfg["batch_size"],
                                    lr=rcfg["lr"],
                                    device=device,
                                    verbose=False,
                                    dead_epochs=float(rcfg.get("dead_epochs", 2.0)),
                                )
                                health = evaluate_sae_health(sae, x_ev_std)
                                torch.save(
                                    {
                                        "sae_state_dict": sae.state_dict(),
                                        "standardizer": std.state_dict(),
                                        "health": health.to_dict(),
                                        "final_epoch": hist[-1] if hist else {},
                                        "meta": {
                                            "model": model_name,
                                            "layer": layer,
                                            "sae_type": sae_type,
                                            "expansion": exp,
                                            "k": k,
                                            "l1_coeff": 0.0,
                                            "seed": seed,
                                            "epochs": rcfg["epochs"],
                                        },
                                    },
                                    ckpt_path,
                                )
                                x_tr_u, x_ev_u = x_tr_std, x_ev_std
                            sz_tr = encode_sae(sae, x_tr_u)
                            sz_ev = encode_sae(sae, x_ev_u)
                            del sae
                            train_sec_acc += time.perf_counter() - t_s0
                            _register_and_eval_rep(
                                run_id,
                                sz_tr,
                                sz_ev,
                                {
                                    "method": sae_type,
                                    "row_kind": "trained_sae",
                                    "expansion": exp,
                                    "k": k,
                                    "l1_coeff": 0.0,
                                    "seed": seed,
                                    "ev": health.explained_variance,
                                    "l0_mean": health.l0_mean,
                                    "l0_std": health.l0_std,
                                    "dead_frac": health.dead_frac,
                                },
                            )
                            del sz_tr, sz_ev
                            local_trained += 1

            # 3. Soft-Sparsity Trained `relu_l1` Across Honest L1 Coefficient Grid (no fake k=8 label!)
            for exp in expansions:
                for l1_c in l1_coeffs:
                    l1_tag = f"{l1_c:.4g}".replace(".", "p")
                    for seed in seeds:
                        t_s0 = time.perf_counter()
                        run_id = f"{model_name}_{layer}_relu_l1_E{exp}_l1_{l1_tag}_s{seed}"
                        ckpt_path = ckpt_dir / f"{run_id}.pt"
                        if ckpt_path.exists() and not force:
                            sae, std_c, _ = load_sae_checkpoint(ckpt_path, device)
                            x_tr_u, x_ev_u = std_c.transform(x_tr_raw), std_c.transform(x_ev_raw)
                            health = evaluate_sae_health(sae, x_ev_u)
                        else:
                            sae = build_sae("relu_l1", d_in=d_in, expansion=exp, k=16, l1_coeff=float(l1_c), seed=seed)
                            sae, hist = train_sae(
                                sae,
                                x_tr_std,
                                epochs=rcfg["epochs"],
                                batch_size=rcfg["batch_size"],
                                lr=rcfg["lr"],
                                device=device,
                                verbose=False,
                            )
                            health = evaluate_sae_health(sae, x_ev_std)
                            torch.save(
                                {
                                    "sae_state_dict": sae.state_dict(),
                                    "standardizer": std.state_dict(),
                                    "health": health.to_dict(),
                                    "final_epoch": hist[-1] if hist else {},
                                    "meta": {
                                        "model": model_name,
                                        "layer": layer,
                                        "sae_type": "relu_l1",
                                        "expansion": exp,
                                        "k": 0,
                                        "l1_coeff": float(l1_c),
                                        "seed": seed,
                                        "epochs": rcfg["epochs"],
                                    },
                                },
                                ckpt_path,
                            )
                            x_tr_u, x_ev_u = x_tr_std, x_ev_std
                        sz_tr = encode_sae(sae, x_tr_u)
                        sz_ev = encode_sae(sae, x_ev_u)
                        del sae
                        train_sec_acc += time.perf_counter() - t_s0
                        _register_and_eval_rep(
                            run_id,
                            sz_tr,
                            sz_ev,
                            {
                                "method": "relu_l1",
                                "row_kind": "trained_sae",
                                "expansion": exp,
                                "k": 0,
                                "l1_coeff": float(l1_c),
                                "seed": seed,
                                "ev": health.explained_variance,
                                "l0_mean": health.l0_mean,
                                "l0_std": health.l0_std,
                                "dead_frac": health.dead_frac,
                            },
                        )
                        del sz_tr, sz_ev
                        local_trained += 1

            t_fl0 = time.perf_counter()
            full_lin = _fit_full_linear_probe(x_tr_np, x_ev_np, gt_tr, gt_ev, max_probe_train=12000, seed=42)
            probe_sec_acc += time.perf_counter() - t_fl0

            local_summary: list[dict[str, Any]] = []
            local_attrs: list[dict[str, Any]] = []

            for rk, info in rep_info.items():
                pr = probe_res[rk]
                row_s: dict[str, Any] = {
                    "model": model_name,
                    "layer": layer,
                    "rep_key": rk,
                    **info,
                }
                for kp in ks_probe:
                    kkey = f"k{kp}"
                    row_s[f"{kkey}_orig10"] = round(float(np.nanmean([pr[kkey][a]["auroc"] for a in ORIG_10_ATTRS])), 4)
                    row_s[f"{kkey}_dense7"] = round(float(np.nanmean([pr[kkey][a]["auroc"] for a in TABLE_DENSE_7])), 4)
                    row_s[f"{kkey}_row3"] = round(float(np.nanmean([pr[kkey][a]["auroc"] for a in ROW_STD_3])), 4)
                    row_s[f"{kkey}_rare4"] = round(float(np.nanmean([pr[kkey][a]["auroc"] for a in RARE_4_ATTRS])), 4)
                    row_s[f"{kkey}_all14"] = round(float(np.nanmean([pr[kkey][a]["auroc"] for a in ALL_14_ATTRS])), 4)
                    ci_all = pr[kkey].get("mean_auroc_ci95")
                    row_s[f"{kkey}_all14_ci_lo"] = ci_all[0] if ci_all else float("nan")
                    row_s[f"{kkey}_all14_ci_hi"] = ci_all[1] if ci_all else float("nan")
                local_summary.append(row_s)

                if info["row_kind"] == "static_baseline" or info["expansion"] == rcfg["canonical_expansion"]:
                    for attr in ALL_14_ATTRS:
                        local_attrs.append(
                            {
                                "model": model_name,
                                "layer": layer,
                                "method": info["method"],
                                "expansion": info["expansion"],
                                "k": info["k"],
                                "l1_coeff": info["l1_coeff"],
                                "seed": info["seed"],
                                "attribute": attr,
                                "attr_group": "table_dense"
                                if attr in TABLE_DENSE_7
                                else ("row_std" if attr in ROW_STD_3 else "row_rare"),
                                **{f"probe_k{kp}": pr[f"k{kp}"][attr]["auroc"] for kp in ks_probe},
                                "full_linear_ceiling": full_lin[attr],
                            }
                        )

            fl_row: dict[str, Any] = {
                "model": model_name,
                "layer": layer,
                "rep_key": "full_linear_probe",
                "method": "full_linear_probe",
                "row_kind": "static_baseline",
                "expansion": 1,
                "k": 0,
                "l1_coeff": 0.0,
                "seed": cfg["seed"],
                "ev": 1.0,
                "l0_mean": float(d_in),
                "l0_std": 0.0,
                "dead_frac": 0.0,
            }
            for kp in ks_probe:
                kkey = f"k{kp}"
                fl_row[f"{kkey}_orig10"] = round(float(np.nanmean([full_lin[a] for a in ORIG_10_ATTRS])), 4)
                fl_row[f"{kkey}_dense7"] = round(float(np.nanmean([full_lin[a] for a in TABLE_DENSE_7])), 4)
                fl_row[f"{kkey}_row3"] = round(float(np.nanmean([full_lin[a] for a in ROW_STD_3])), 4)
                fl_row[f"{kkey}_rare4"] = round(float(np.nanmean([full_lin[a] for a in RARE_4_ATTRS])), 4)
                fl_row[f"{kkey}_all14"] = round(float(np.nanmean([full_lin[a] for a in ALL_14_ATTRS])), 4)
                fl_row[f"{kkey}_all14_ci_lo"] = float("nan")
                fl_row[f"{kkey}_all14_ci_hi"] = float("nan")
            local_summary.append(fl_row)

            local_static = sum(1 for r in local_summary if r["row_kind"] == "static_baseline")
            counts = {
                "n_trained_sae_runs": local_trained,
                "n_random_sae_runs": local_random,
                "n_static_rows": local_static,
                "n_total_summary_rows": len(local_summary),
                "train_sec": round(train_sec_acc, 2),
                "probe_and_bootstrap_sec": round(probe_sec_acc, 2),
            }
            layer_json.write_text(
                json.dumps({"counts": counts, "summary_rows": local_summary, "per_attr_rows": local_attrs}, indent=2),
                encoding="utf-8",
            )

            summary_rows.extend(local_summary)
            per_attr_rows.extend(local_attrs)
            n_trained_runs += local_trained
            n_random_runs += local_random
            n_static_rows += local_static

            btk_can = [
                r
                for r in local_summary
                if r["method"] == "batch_topk"
                and r["expansion"] == rcfg["canonical_expansion"]
                and r["k"] == rcfg["canonical_k"]
            ]
            tk_can = [
                r
                for r in local_summary
                if r["method"] == "topk"
                and r["expansion"] == rcfg["canonical_expansion"]
                and r["k"] == rcfg["canonical_k"]
            ]
            tk_pca = next(r for r in local_summary if r["method"] == "topk_pca" and r["k"] == rcfg["canonical_k"])
            dp = next(r for r in local_summary if r["method"] == "dense_pca")
            kp_lo, kp_hi = ks_probe[0], ks_probe[-1]
            print(
                f"    Done in {time.perf_counter() - t_l0:.1f}s (SAE={counts['train_sec']:.1f}s, Probe+Boot={counts['probe_and_bootstrap_sec']:.1f}s) | "
                f"E={rcfg['canonical_expansion']},k={rcfg['canonical_k']} BTK(L0={np.mean([r['l0_mean'] for r in btk_can]):.1f}, dead={np.mean([r['dead_frac'] for r in btk_can]):.3f}) "
                f"all14(k{kp_lo}/k{kp_hi})=({np.mean([r[f'k{kp_lo}_all14'] for r in btk_can]):.4f}/{np.mean([r[f'k{kp_hi}_all14'] for r in btk_can]):.4f}) | "
                f"TopK dead={np.mean([r['dead_frac'] for r in tk_can]):.3f} | "
                f"TopK-PCA=({tk_pca[f'k{kp_lo}_all14']:.4f}/{tk_pca[f'k{kp_hi}_all14']:.4f}) | "
                f"DensePCA=({dp[f'k{kp_lo}_all14']:.4f}/{dp[f'k{kp_hi}_all14']:.4f})",
                flush=True,
            )
            del acts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    unique_configs = {
        (r["model"], r["layer"], r["method"], r["expansion"], r["k"], r["l1_coeff"])
        for r in summary_rows
        if r["row_kind"] == "trained_sae"
    }
    seed_stability: dict[str, float] = {}
    for kp_diag in sorted({ks_probe[0], *( [5] if 5 in ks_probe else [] ), ks_probe[-1]}):
        col = f"k{kp_diag}_all14"
        s_dd1, s_dd0 = [], []
        for cfg_key in unique_configs:
            grp = [
                r[col]
                for r in summary_rows
                if r["row_kind"] == "trained_sae"
                and (r["model"], r["layer"], r["method"], r["expansion"], r["k"], r["l1_coeff"]) == cfg_key
            ]
            if len(grp) > 1:
                s_dd1.append(float(np.std(grp, ddof=1)))
                s_dd0.append(float(np.std(grp, ddof=0)))
        seed_stability[f"mean_{col}_sample_sd_ddof1"] = round(float(np.mean(s_dd1)), 5) if s_dd1 else 0.0
        seed_stability[f"mean_{col}_pop_sd_ddof0"] = round(float(np.mean(s_dd0)), 5) if s_dd0 else 0.0

    write_csv(summary_rows, rq1_dir / "rq1_v2_summary_table.csv")
    write_csv(per_attr_rows, rq1_dir / "rq1_v2_per_attribute.csv")

    report = {
        "provenance": build_provenance(cfg, "rq1", device),
        "counts": {
            "n_trained_sae_runs": n_trained_runs,
            "n_unique_trained_sae_configs": len(unique_configs),
            "n_random_sae_runs": n_random_runs,
            "n_static_baseline_rows": n_static_rows,
            "n_total_csv_rows": len(summary_rows),
            "n_train_tables": cutoff,
            "n_eval_tables": int(cfg["data"]["n_tables"]) - cutoff,
        },
        "seed_stability": seed_stability,
    }
    (rq1_dir / "rq1_v2_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  [RQ1 SAVED] {n_trained_runs} trained SAEs ({len(unique_configs)} unique configs), {len(summary_rows)} CSV rows -> {rq1_dir}", flush=True)
    return report


# ==============================================================================
# Stage 2: RQ2 Fit-Once Patching, Per-Column Fixed-Mean Self-Repair & Controlled Ablation
# ==============================================================================


def _bootstrap_mean_ci(vals: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
    arr = np.asarray([v for v in vals if not np.isnan(v)], dtype=np.float64)
    if len(arr) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def build_pfn_self_repair_hooks(
    layer: str,
    mu_tgt_1d: torch.Tensor,
    mu_feat_pos_2d: torch.Tensor,
) -> dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]], str]]:
    """Build per-column-position preserving TabPFN-v2 self-repair hooks (Audit B3 fix).

    - `mu_tgt_1d`: `[d_model]` fixed training mean of query target token (`-1`).
    - `mu_feat_pos_2d`: `[C_groups, d_model]` fixed training mean per feature column position!
    """
    assert mu_tgt_1d.ndim == 1, f"Expected 1D target mean, got {mu_tgt_1d.shape}"
    assert mu_feat_pos_2d.ndim == 2, f"Expected 2D per-position feature mean [C_groups, d], got {mu_feat_pos_2d.shape}"

    def fn_tgt_mean(q: torch.Tensor, vt: torch.Tensor = mu_tgt_1d) -> torch.Tensor:
        return vt.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

    def fn_zero(q: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(q)

    def fn_1feat_pos0(q: torch.Tensor, v0: torch.Tensor = mu_feat_pos_2d[0]) -> torch.Tensor:
        return v0.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

    def fn_all_feats_per_pos(sl: torch.Tensor, vf: torch.Tensor = mu_feat_pos_2d) -> torch.Tensor:
        # sl shape: [N_q, C_groups, d]; preserve per-column positional identity!
        return vf.to(sl.device, dtype=sl.dtype).unsqueeze(0).expand_as(sl).clone()

    fn_all_feats_per_pos.preserve_cell_dim = True  # type: ignore[attr-defined]

    def fn_all_cells_per_pos(
        sl: torch.Tensor,
        vf: torch.Tensor = mu_feat_pos_2d,
        vt: torch.Tensor = mu_tgt_1d,
    ) -> torch.Tensor:
        # sl shape: [N_q, C_groups + 1, d]
        out = sl.clone()
        out[:, :-1, :] = vf.to(sl.device, dtype=sl.dtype).unsqueeze(0).expand_as(out[:, :-1, :])
        out[:, -1, :] = vt.to(sl.device, dtype=sl.dtype).unsqueeze(0).expand_as(out[:, -1, :])
        return out

    fn_all_cells_per_pos.preserve_cell_dim = True  # type: ignore[attr-defined]

    return {
        f"{layer}|query_fixed_mean": ({layer: fn_tgt_mean}, "query"),
        f"{layer}|query_zero": ({layer: fn_zero}, "query"),
        f"{layer}|query_1feat_fixed_mean": ({layer: fn_1feat_pos0}, "query_1feat"),
        f"{layer}|query_features_fixed_mean": ({layer: fn_all_feats_per_pos}, "query_features"),
        f"{layer}|query_all_cells_fixed_mean": ({layer: fn_all_cells_per_pos}, "query_all_cells"),
    }


def _summarize_patch_pair(
    model_name: str,
    layer: str,
    k: int,
    clean_list: list[dict[str, float]],
    mean_list: list[dict[str, float]],
    sae_list: list[dict[str, float]],
    pca_list: list[dict[str, float]],
) -> CausalPatchSummary:
    def _avg(lst: list[dict[str, float]], key: str) -> float:
        vals = [m[key] for m in lst if not np.isnan(m[key])]
        return round(float(np.mean(vals)), 4) if vals else float("nan")

    clean_nll = _avg(clean_list, "nll")
    mean_nll = _avg(mean_list, "nll")
    sae_nll = _avg(sae_list, "nll")
    pca_nll = _avg(pca_list, "nll")
    denom = mean_nll - clean_nll

    if denom < 0.01:
        sae_lr, pca_lr, diff_lr = float("nan"), float("nan"), float("nan")
        sae_lr_ci, pca_lr_ci, diff_ci = None, None, None
    else:
        sae_lr = round(1.0 - (sae_nll - clean_nll) / denom, 4)
        pca_lr = round(1.0 - (pca_nll - clean_nll) / denom, 4)
        diff_lr = round(sae_lr - pca_lr, 4)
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
    w_nll_p = round(float(wilcoxon(s_nlls, p_nlls).pvalue), 5) if (len(s_nlls) >= 3 and np.any(np.abs(s_nlls - p_nlls) > 1e-12)) else 1.0
    w_auc_p = round(float(wilcoxon(s_aucs, p_aucs).pvalue), 5) if (len(s_aucs) >= 3 and np.any(np.abs(s_aucs - p_aucs) > 1e-12)) else 1.0

    return CausalPatchSummary(
        model=model_name,
        layer=layer,
        k=k,
        clean_auc=_avg(clean_list, "auc"),
        clean_nll=clean_nll,
        clean_ece=_avg(clean_list, "ece"),
        mean_ablate_auc=_avg(mean_list, "auc"),
        mean_ablate_nll=mean_nll,
        sae_auc=_avg(sae_list, "auc"),
        sae_nll=sae_nll,
        sae_ece=_avg(sae_list, "ece"),
        sae_loss_recovered=sae_lr,
        pca_k_auc=_avg(pca_list, "auc"),
        pca_k_nll=pca_nll,
        pca_k_ece=_avg(pca_list, "ece"),
        pca_k_loss_recovered=pca_lr,
        n_tables=len(clean_list),
        sae_lr_ci95=sae_lr_ci,
        pca_k_lr_ci95=pca_lr_ci,
        lr_diff_sae_minus_pca=diff_lr,
        lr_diff_ci95=diff_ci,
        wilcoxon_nll_p=w_nll_p,
        wilcoxon_auc_p=w_auc_p,
    )


def run_stage_rq2(
    cfg: dict[str, Any],
    act_dir: Path,
    out_dir: Path,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    print("\n================ [v2] STAGE RQ2: Fit-Once Patching, Per-Column Self-Repair & Controlled Ablation ================", flush=True)
    rq2_dir = out_dir / "rq2"
    partials_dir = rq2_dir / "partials"
    partials_dir.mkdir(parents=True, exist_ok=True)
    out_json = rq2_dir / "rq2_v2_results.json"
    if out_json.exists() and not force:
        print(f"  [RESUME] Loaded existing RQ2 v2 results from {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    rq1_ckpt_dir = out_dir / "rq1" / "checkpoints"
    dcfg = cfg["data"]
    qcfg = cfg["rq2"]
    cutoff = int(dcfg["train_table_cutoff"])
    regimes = ["linear", "poly", "tree", "xor"]

    n_tr_mean = int(qcfg["self_repair"]["n_train_mean_tables"])
    n_sr_eval = int(qcfg["self_repair"]["n_eval_tables"])
    n_patch = int(qcfg["n_patch_tables"])
    n_abl = int(qcfg["ablation"]["n_tables"])
    max_eval_needed = max(n_sr_eval, n_patch, n_abl)

    train_mean_tables = [
        generate_synthetic_table(i, cfg["seed"] + i, dcfg["n_train"], dcfg["n_test"], dcfg["n_features"], regime=regimes[i % 4])
        for i in range(n_tr_mean)
    ]
    eval_tables = [
        generate_synthetic_table(
            cutoff + i,
            cfg["seed"] + cutoff + i,
            dcfg["n_train"],
            dcfg["n_test"],
            dcfg["n_features"],
            regime=regimes[(cutoff + i) % 4],
        )
        for i in range(max_eval_needed)
    ]

    meta = ensure_metadata_14(cfg, out_dir)
    table_ids = meta["table_id"]
    train_mask = table_ids < cutoff
    eval_mask = ~train_mask
    patch_mask = (table_ids >= cutoff) & (table_ids < cutoff + n_patch)

    adapters = {
        "tabpfn_v2": TabPFNv2Adapter(device=device, random_state=cfg["seed"]),
        "tabicl_v2": TabICLv2Adapter(device=device, random_state=cfg["seed"]),
    }

    pfn_layers = cfg["models"]["tabpfn_v2"]["layers"]
    icl_layers = cfg["models"]["tabicl_v2"]["layers"]

    # ---------------- 1. RQ2 Self-Repair (Per-Column Position Fixed Mean + Incremental Cache!) ----------------
    means_cache_pt = partials_dir / "self_repair_fixed_means.pt"
    if means_cache_pt.exists() and not force:
        mc_data = torch.load(means_cache_pt, map_location="cpu", weights_only=True)
        mu_pfn_tgt = mc_data["mu_pfn_tgt"]
        mu_pfn_feat_pos = mc_data["mu_pfn_feat_pos"]
        mu_icl_qry = mc_data["mu_icl_qry"]
        print(f"  [RESUME] Loaded fixed training means ({n_tr_mean} tables) from {means_cache_pt.name}", flush=True)
    else:
        print(f"  [RQ2-SelfRepair] Estimating per-position fixed token means on {n_tr_mean} training tables...", flush=True)
        pfn_tgt_buf: dict[str, list[torch.Tensor]] = {l: [] for l in pfn_layers}
        pfn_feat_pos_buf: dict[str, list[torch.Tensor]] = {l: [] for l in pfn_layers}
        icl_qry_buf: dict[str, list[torch.Tensor]] = {l: [] for l in icl_layers}

        for tbl in train_mean_tables:
            ext_t = adapters["tabpfn_v2"].extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=pfn_layers, capture_stream="query")
            ext_f = adapters["tabpfn_v2"].extract_table(
                tbl.X_train, tbl.y_train, tbl.X_test_id, layers=pfn_layers, capture_stream="query_features_structured"
            )
            ext_i = adapters["tabicl_v2"].extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=icl_layers, capture_stream="query")
            for l in pfn_layers:
                pfn_tgt_buf[l].append(ext_t.layer_acts[l])
                pfn_feat_pos_buf[l].append(ext_f.layer_acts[l])  # [n_test, C_groups, d]
            for l in icl_layers:
                icl_qry_buf[l].append(ext_i.layer_acts[l])

        mu_pfn_tgt = {l: torch.cat(pfn_tgt_buf[l], dim=0).mean(dim=0) for l in pfn_layers}
        mu_pfn_feat_pos = {l: torch.cat(pfn_feat_pos_buf[l], dim=0).mean(dim=0) for l in pfn_layers}  # [C_groups, d]!
        mu_icl_qry = {l: torch.cat(icl_qry_buf[l], dim=0).mean(dim=0) for l in icl_layers}
        torch.save({"mu_pfn_tgt": mu_pfn_tgt, "mu_pfn_feat_pos": mu_pfn_feat_pos, "mu_icl_qry": mu_icl_qry}, means_cache_pt)

    sr_tables = [t for t in eval_tables[:n_sr_eval] if len(np.unique(t.y_test_id)) == 2]
    n_boot_sr = int(qcfg["self_repair"]["bootstrap_resamples"])
    self_repair_rows: list[dict[str, Any]] = []

    pfn_sr_json = partials_dir / "self_repair_tabpfn_v2.json"
    if pfn_sr_json.exists() and not force:
        pfn_sr_rows = json.loads(pfn_sr_json.read_text(encoding="utf-8"))
        print(f"  [RESUME] Loaded TabPFN-v2 self-repair ({len(pfn_sr_rows)} rows)", flush=True)
    else:
        pfn_intervs: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]] = {"clean": (None, "query")}
        for l in pfn_layers:
            pfn_intervs.update(build_pfn_self_repair_hooks(l, mu_pfn_tgt[l], mu_pfn_feat_pos[l]))

        pfn_bucket: dict[str, list[dict[str, float]]] = {k: [] for k in pfn_intervs}
        for tbl in sr_tables:
            res_t = adapters["tabpfn_v2"].evaluate_interventions_on_table(tbl.X_train, tbl.y_train, {"id": tbl.X_test_id}, pfn_intervs)
            for rk, sp in res_t.items():
                pfn_bucket[rk].append(evaluate_predictions(tbl.y_test_id, sp["id"]))

        pfn_clean_aucs = [m["auc"] for m in pfn_bucket["clean"]]
        pfn_clean_nlls = [m["nll"] for m in pfn_bucket["clean"]]
        pfn_sr_rows = []
        for l in pfn_layers:
            for sc in ("query_fixed_mean", "query_zero", "query_1feat_fixed_mean", "query_features_fixed_mean", "query_all_cells_fixed_mean"):
                rk = f"{l}|{sc}"
                aucs_k = [m["auc"] for m in pfn_bucket[rk]]
                nlls_k = [m["nll"] for m in pfn_bucket[rk]]
                eces_k = [m["ece"] for m in pfn_bucket[rk]]
                drops_k = [c - a for c, a in zip(pfn_clean_aucs, aucs_k)]
                rec = {
                    "model": "tabpfn_v2",
                    "layer": l,
                    "condition": sc,
                    "baseline_source": f"per_position_fixed_train_tables_0_{n_tr_mean - 1}",
                    "feature_mean_shape": list(mu_pfn_feat_pos[l].shape),
                    "is_structural_constant_floor": bool(sc == "query_all_cells_fixed_mean"),
                    "n_eval_tables": len(sr_tables),
                    "clean_auc": round(float(np.mean(pfn_clean_aucs)), 4),
                    "clean_nll": round(float(np.mean(pfn_clean_nlls)), 4),
                    "ablated_auc": round(float(np.mean(aucs_k)), 4),
                    "ablated_auc_ci95": _bootstrap_mean_ci(aucs_k, n_boot=n_boot_sr),
                    "auc_drop": round(float(np.mean(drops_k)), 4),
                    "auc_drop_ci95": _bootstrap_mean_ci(drops_k, n_boot=n_boot_sr),
                    "ablated_nll": round(float(np.mean(nlls_k)), 4),
                    "ablated_ece": round(float(np.mean(eces_k)), 4),
                }
                pfn_sr_rows.append(rec)
                print(
                    f"    [SelfRepair] tabpfn_v2 {l:3s} | {sc:26s} | AUC={rec['ablated_auc']:.4f} CI{rec['ablated_auc_ci95']} "
                    f"(drop={rec['auc_drop']:+.4f} CI{rec['auc_drop_ci95']})",
                    flush=True,
                )
        pfn_sr_json.write_text(json.dumps(pfn_sr_rows, indent=2), encoding="utf-8")
    self_repair_rows.extend(pfn_sr_rows)

    icl_sr_json = partials_dir / "self_repair_tabicl_v2.json"
    if icl_sr_json.exists() and not force:
        icl_sr_rows = json.loads(icl_sr_json.read_text(encoding="utf-8"))
        print(f"  [RESUME] Loaded TabICLv2 self-repair ({len(icl_sr_rows)} rows)", flush=True)
    else:
        icl_intervs: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]] = {"clean": (None, "query")}
        for l in icl_layers:
            mi = mu_icl_qry[l]

            def _make_icl_const(vec: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
                def _fn(q: torch.Tensor, v: torch.Tensor = vec) -> torch.Tensor:
                    return v.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

                return _fn

            def _make_icl_zero() -> Callable[[torch.Tensor], torch.Tensor]:
                def _fn(q: torch.Tensor) -> torch.Tensor:
                    return torch.zeros_like(q)

                return _fn

            icl_intervs[f"{l}|query_fixed_mean"] = ({l: _make_icl_const(mi)}, "query")
            icl_intervs[f"{l}|query_zero"] = ({l: _make_icl_zero()}, "query")

        icl_bucket: dict[str, list[dict[str, float]]] = {k: [] for k in icl_intervs}
        for tbl in sr_tables:
            res_t = adapters["tabicl_v2"].evaluate_interventions_on_table(tbl.X_train, tbl.y_train, {"id": tbl.X_test_id}, icl_intervs)
            for rk, sp in res_t.items():
                icl_bucket[rk].append(evaluate_predictions(tbl.y_test_id, sp["id"]))

        icl_clean_aucs = [m["auc"] for m in icl_bucket["clean"]]
        icl_clean_nlls = [m["nll"] for m in icl_bucket["clean"]]
        icl_sr_rows = []
        for l in icl_layers:
            for sc in ("query_fixed_mean", "query_zero"):
                rk = f"{l}|{sc}"
                aucs_k = [m["auc"] for m in icl_bucket[rk]]
                nlls_k = [m["nll"] for m in icl_bucket[rk]]
                eces_k = [m["ece"] for m in icl_bucket[rk]]
                drops_k = [c - a for c, a in zip(icl_clean_aucs, aucs_k)]
                rec = {
                    "model": "tabicl_v2",
                    "layer": l,
                    "condition": sc,
                    "baseline_source": f"per_position_fixed_train_tables_0_{n_tr_mean - 1}",
                    "feature_mean_shape": [1, int(mu_icl_qry[l].shape[0])],
                    "is_structural_constant_floor": True,
                    "n_eval_tables": len(sr_tables),
                    "clean_auc": round(float(np.mean(icl_clean_aucs)), 4),
                    "clean_nll": round(float(np.mean(icl_clean_nlls)), 4),
                    "ablated_auc": round(float(np.mean(aucs_k)), 4),
                    "ablated_auc_ci95": _bootstrap_mean_ci(aucs_k, n_boot=n_boot_sr),
                    "auc_drop": round(float(np.mean(drops_k)), 4),
                    "auc_drop_ci95": _bootstrap_mean_ci(drops_k, n_boot=n_boot_sr),
                    "ablated_nll": round(float(np.mean(nlls_k)), 4),
                    "ablated_ece": round(float(np.mean(eces_k)), 4),
                }
                icl_sr_rows.append(rec)
                print(
                    f"    [SelfRepair] tabicl_v2 {l:6s} | {sc:26s} | AUC={rec['ablated_auc']:.4f} CI{rec['ablated_auc_ci95']} "
                    f"(drop={rec['auc_drop']:+.4f})",
                    flush=True,
                )
        icl_sr_json.write_text(json.dumps(icl_sr_rows, indent=2), encoding="utf-8")
    self_repair_rows.extend(icl_sr_rows)
    write_csv(self_repair_rows, rq2_dir / "rq2_v2_self_repair.csv")

    # ---------------- 2. RQ2A Fit-Once Matched-k Causal Patching (Per-Layer Incremental Resume!) ----------------
    print(f"\n  [RQ2A] Fit-once Matched-k Causal Patching across k={qcfg['ks']} on {n_patch} held-out tables...", flush=True)
    patch_tables = [t for t in eval_tables[:n_patch] if len(np.unique(t.y_test_id)) == 2]
    exp = int(qcfg["expansion"])
    seed = int(qcfg["seed"])
    patching_rows: list[dict[str, Any]] = []

    for model_name in ("tabpfn_v2", "tabicl_v2"):
        adapter = adapters[model_name]
        for layer in cfg["models"][model_name]["layers"]:
            part_p = partials_dir / f"rq2a_{model_name}_{layer}.json"
            if part_p.exists() and not force:
                layer_p_rows = json.loads(part_p.read_text(encoding="utf-8"))
                patching_rows.extend(layer_p_rows)
                print(f"    [RESUME] RQ2A {model_name} | {layer} ({len(layer_p_rows)} rows)", flush=True)
                continue

            acts = torch.load(act_dir / model_name / f"{layer}_id.pt", weights_only=True).float()
            x_tr_raw = acts[train_mask]
            x_ev_raw = acts[eval_mask]
            x_patch_raw = acts[patch_mask]
            geom_ev400 = compute_intrinsic_geometry(x_ev_raw.numpy())
            geom_patch = compute_intrinsic_geometry(x_patch_raw.numpy())

            std_fit = ActivationStandardizer.fit(x_tr_raw)
            x_tr_np = std_fit.transform(x_tr_raw).numpy()
            max_k = max(qcfg["ks"])
            pca = PCA(n_components=min(max_k, x_tr_np.shape[1]), random_state=seed).fit(x_tr_np)
            pca_comp = torch.from_numpy(pca.components_.astype(np.float32)).to(device)

            def fn_mean_l(q: torch.Tensor, mu_v: torch.Tensor = std_fit.mean) -> torch.Tensor:
                return mu_v.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

            # Build ALL hooks for this layer (`clean`, `mean`, `pca_k`, `batch_topk`, `topk` across all k) -> FIT ONCE per table!
            named_l: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]] = {
                "clean": (None, "query"),
                "mean": ({layer: fn_mean_l}, "query"),
            }
            sae_health_map: dict[tuple[str, int], dict[str, Any]] = {}
            pca_ev_map: dict[int, float] = {}

            for k in qcfg["ks"]:
                k_eff = min(k, pca_comp.shape[0])
                pca_ev_map[k] = round(float(pca.explained_variance_ratio_[:k_eff].sum()), 4)
                Vk = pca_comp[:k_eff]

                def fn_pca_l(q: torch.Tensor, v_sub: torch.Tensor = Vk, st: ActivationStandardizer = std_fit) -> torch.Tensor:
                    qs = st.transform(q.float())
                    return st.inverse((qs @ v_sub.T) @ v_sub).to(q.dtype)

                named_l[f"pca|{k}"] = ({layer: fn_pca_l}, "query")

                for sae_type in ("batch_topk", "topk"):
                    ckpt_path = rq1_ckpt_dir / f"{model_name}_{layer}_{sae_type}_E{exp}_k{k}_s{seed}.pt"
                    if not ckpt_path.exists():
                        continue
                    sae_m, std_m, ck = load_sae_checkpoint(ckpt_path, device)
                    h_dict = ck.get("health") or evaluate_sae_health(sae_m, std_m.transform(x_ev_raw)).to_dict()
                    sae_health_map[(sae_type, k)] = h_dict

                    def fn_sae_l(q: torch.Tensor, sm: BaseSAE = sae_m, st: ActivationStandardizer = std_m) -> torch.Tensor:
                        qs = st.transform(q.float())
                        return st.inverse(sm(qs)[0]).to(q.dtype)

                    named_l[f"{sae_type}|{k}"] = ({layer: fn_sae_l}, "query")

            bucket_l: dict[str, list[dict[str, float]]] = {rk: [] for rk in named_l}
            for tbl in patch_tables:
                out_t = adapter.evaluate_interventions_on_table(tbl.X_train, tbl.y_train, {"id": tbl.X_test_id}, named_l)
                for rk, sp in out_t.items():
                    bucket_l[rk].append(evaluate_predictions(tbl.y_test_id, sp["id"]))

            layer_p_rows = []
            for k in qcfg["ks"]:
                for sae_type in ("batch_topk", "topk"):
                    if f"{sae_type}|{k}" not in bucket_l:
                        continue
                    summary = _summarize_patch_pair(
                        model_name=model_name,
                        layer=layer,
                        k=k,
                        clean_list=bucket_l["clean"],
                        mean_list=bucket_l["mean"],
                        sae_list=bucket_l[f"{sae_type}|{k}"],
                        pca_list=bucket_l[f"pca|{k}"],
                    )
                    health = sae_health_map[(sae_type, k)]
                    row = {
                        "sae_type": sae_type,
                        "expansion": exp,
                        "seed": seed,
                        **summary.to_dict(),
                        "sae_eval_ev": health["explained_variance"],
                        "sae_eval_l0_mean": health["l0_mean"],
                        "sae_eval_l0_std": health.get("l0_std", 0.0),
                        "sae_eval_dead_frac": health["dead_frac"],
                        "pca_train_ev_k": pca_ev_map[k],
                        "patch_erank": geom_patch["erank"],
                        "patch_pr": geom_patch["participation_ratio"],
                        "patch_d95": geom_patch["dims_95pct"],
                        "eval400_erank": geom_ev400["erank"],
                        "eval400_pr": geom_ev400["participation_ratio"],
                        "eval400_d95": geom_ev400["dims_95pct"],
                        "erank_gt_k": bool(geom_patch["erank"] > k),
                        "pr_gt_k": bool(geom_patch["participation_ratio"] > k),
                    }
                    layer_p_rows.append(row)
                    print(
                        f"    {model_name:9s} {layer:7s} {sae_type:10s} k={k:2d} (L0={health['l0_mean']:.2f}, dead={health['dead_frac']:.3f}) | "
                        f"SAE LR={summary.sae_loss_recovered:.4f} vs PCA-k LR={summary.pca_k_loss_recovered:.4f} "
                        f"(diff={summary.lr_diff_sae_minus_pca:+.4f}, p_nll={summary.wilcoxon_nll_p}) | "
                        f"patch_eRank={geom_patch['erank']:.1f}, patch_PR={geom_patch['participation_ratio']:.1f}",
                        flush=True,
                    )

            part_p.write_text(json.dumps(layer_p_rows, indent=2), encoding="utf-8")
            patching_rows.extend(layer_p_rows)

    geom_vs_adv: dict[str, Any] = {}
    valid_btk = [r for r in patching_rows if r["sae_type"] == "batch_topk" and not np.isnan(r["lr_diff_sae_minus_pca"])]
    if len(valid_btk) >= 4:
        diffs = np.array([r["lr_diff_sae_minus_pca"] for r in valid_btk])
        er_ratio = np.array([r["patch_erank"] / r["k"] for r in valid_btk])
        pr_ratio = np.array([r["patch_pr"] / r["k"] for r in valid_btk])
        unexp_pca = np.array([1.0 - r["pca_train_ev_k"] for r in valid_btk])
        geom_vs_adv = {
            "n_valid_layer_k_cases": len(valid_btk),
            "erank_gt_k_accuracy_for_sae_win": round(
                float(np.mean([(r["patch_erank"] > r["k"]) == (r["lr_diff_sae_minus_pca"] > 0) for r in valid_btk])), 4
            ),
            "pr_gt_k_accuracy_for_sae_win": round(
                float(np.mean([(r["patch_pr"] > r["k"]) == (r["lr_diff_sae_minus_pca"] > 0) for r in valid_btk])), 4
            ),
            "spearman_erank_over_k_vs_lr_diff": round(float(spearmanr(er_ratio, diffs).statistic), 4),
            "spearman_pr_over_k_vs_lr_diff": round(float(spearmanr(pr_ratio, diffs).statistic), 4),
            "spearman_pca_residual_var_vs_lr_diff": round(float(spearmanr(unexp_pca, diffs).statistic), 4),
        }
    write_csv(patching_rows, rq2_dir / "rq2a_v2_patching.csv")

    # ---------------- 3. RQ2B Fit-Once Energy-Controlled Single-Unit Ablation (Per-Target Incremental Resume!) ----------------
    acfg = qcfg["ablation"]
    abl_tables = eval_tables[: int(acfg["n_tables"])]
    abl_k = int(acfg["k"])
    n_units = int(acfg["n_units"])
    print(f"\n  [RQ2B] Fit-once Single-Unit Causal Ablation (n_units={n_units}, n_tables={len(abl_tables)})...", flush=True)
    ablation_out: dict[str, Any] = {}

    for model_name, layers_ab in acfg["layers"].items():
        for layer in layers_ab:
            ab_key = f"{model_name}_{layer}"
            ab_part = partials_dir / f"rq2b_{ab_key}.json"
            if ab_part.exists() and not force:
                ablation_out[ab_key] = json.loads(ab_part.read_text(encoding="utf-8"))
                print(f"    [RESUME] RQ2B {ab_key}", flush=True)
                continue

            ckpt_path = rq1_ckpt_dir / f"{model_name}_{layer}_batch_topk_E{exp}_k{abl_k}_s{seed}.pt"
            if not ckpt_path.exists():
                print(f"    [WARN] Missing checkpoint {ckpt_path} for RQ2B, skipping", flush=True)
                continue
            acts = torch.load(act_dir / model_name / f"{layer}_id.pt", weights_only=True).float()
            sae, std, _ = load_sae_checkpoint(ckpt_path, device)
            x_tr_std = std.transform(acts[train_mask])
            x_ev_std = std.transform(acts[eval_mask])

            pca_full = PCA(n_components=min(x_tr_std.shape[1], x_tr_std.shape[0] - 1), random_state=seed).fit(x_tr_std.numpy())
            pca_comp = torch.from_numpy(pca_full.components_.astype(np.float32))

            abl = run_single_unit_ablation(
                adapter=adapters[model_name],
                tables=abl_tables,
                layer=layer,
                sae=sae,
                std=std,
                pca_components=pca_comp,
                x_eval_std=x_ev_std,
                n_units=n_units,
                device=device,
            )
            ab_part.write_text(json.dumps(abl, indent=2), encoding="utf-8")
            ablation_out[ab_key] = abl
            for mname, mstats in abl["methods"].items():
                print(
                    f"    [{ab_key}] {mname:22s} | E[||dh||^2]={mstats['mean_removed_l2_sq']:.5f} | "
                    f"mean|dNLL|={mstats['mean_abs_delta_nll']:.5f} | max|dNLL|={mstats['max_abs_delta_nll']:.5f} | "
                    f"Gini={mstats['gini_sparsity']:.4f}",
                    flush=True,
                )

    results = {
        "provenance": build_provenance(cfg, "rq2", device),
        "split_protocol": {
            "train_mean_table_ids": [0, n_tr_mean - 1],
            "patch_eval_table_ids": [cutoff, cutoff + n_patch - 1],
            "self_repair_eval_table_ids": [cutoff, cutoff + n_sr_eval - 1],
            "ablation_eval_table_ids": [cutoff, cutoff + n_abl - 1],
        },
        "rq2a_patching": patching_rows,
        "rq2a_geometry_vs_advantage": geom_vs_adv,
        "rq2_self_repair": self_repair_rows,
        "rq2b_ablation": ablation_out,
    }
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  [RQ2 SAVED] -> {out_json}", flush=True)
    return results


# ==============================================================================
# Stage 3: RQ3 Geometry (Eval & Full), Stratified Readout Probe Residualized CKA & Multi-Perm Universality
# ==============================================================================


def run_stage_rq3(
    cfg: dict[str, Any],
    act_dir: Path,
    out_dir: Path,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    print("\n================ [v2] STAGE RQ3: Geometry (Eval+Full), Residualized CKA & 200-Perm Universality ================", flush=True)
    rq3_dir = out_dir / "rq3"
    rq3_dir.mkdir(parents=True, exist_ok=True)
    out_json = rq3_dir / "rq3_v2_results.json"
    if out_json.exists() and not force:
        print(f"  [RESUME] Loaded existing RQ3 v2 results from {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    meta = ensure_metadata_14(cfg, out_dir)
    cutoff = int(cfg["data"]["train_table_cutoff"])
    train_mask = meta["table_id"] < cutoff
    eval_mask = ~train_mask
    y_tr = meta["row_y_true"][train_mask]
    y_ev = meta["row_y_true"][eval_mask].astype(np.float64)

    pfn_layers = cfg["models"]["tabpfn_v2"]["layers"]
    icl_layers = cfg["models"]["tabicl_v2"]["layers"]

    geom_eval: dict[str, dict[str, Any]] = {"tabpfn_v2": {}, "tabicl_v2": {}}
    geom_full: dict[str, dict[str, Any]] = {"tabpfn_v2": {}, "tabicl_v2": {}}
    pfn_tr_acts, pfn_ev_acts = {}, {}
    icl_tr_acts, icl_ev_acts = {}, {}

    for mname, layers, tr_d, ev_d in (
        ("tabpfn_v2", pfn_layers, pfn_tr_acts, pfn_ev_acts),
        ("tabicl_v2", icl_layers, icl_tr_acts, icl_ev_acts),
    ):
        for l in layers:
            full_a = torch.load(act_dir / mname / f"{l}_id.pt", weights_only=True).float().numpy()
            tr_d[l] = full_a[train_mask]
            ev_d[l] = full_a[eval_mask]
            geom_eval[mname][l] = {
                "n_rows": int(eval_mask.sum()),
                "n_tables": int(len(np.unique(meta["table_id"][eval_mask]))),
                **compute_intrinsic_geometry(ev_d[l]),
            }
            geom_full[mname][l] = {
                "n_rows": int(len(full_a)),
                "n_tables": int(len(np.unique(meta["table_id"]))),
                **compute_intrinsic_geometry(full_a),
            }

    # Seeded stratified sample across ALL 1,600 training tables for readout logit probes (Audit B6 fix!)
    ucfg = cfg["rq3"]
    n_probe = min(int(ucfg.get("probe_train_samples", 16000)), len(y_tr))
    if n_probe < len(y_tr):
        probe_idx, _ = train_test_split(
            np.arange(len(y_tr)), train_size=n_probe, stratify=y_tr, random_state=int(cfg["seed"])
        )
    else:
        probe_idx = np.arange(len(y_tr))

    xp_last = pfn_tr_acts[pfn_layers[-1]][probe_idx]
    xi_last = icl_tr_acts[icl_layers[-1]][probe_idx]
    yp_sub = y_tr[probe_idx]
    mu_p, sd_p = xp_last.mean(axis=0, keepdims=True), xp_last.std(axis=0, keepdims=True) + 1e-6
    mu_i, sd_i = xi_last.mean(axis=0, keepdims=True), xi_last.std(axis=0, keepdims=True) + 1e-6
    clf_pfn = LogisticRegression(C=1.0, max_iter=1000).fit((xp_last - mu_p) / sd_p, yp_sub)
    clf_icl = LogisticRegression(C=1.0, max_iter=1000).fit((xi_last - mu_i) / sd_i, yp_sub)
    logit_pfn_ev = clf_pfn.decision_function((pfn_ev_acts[pfn_layers[-1]] - mu_p) / sd_p)
    logit_icl_ev = clf_icl.decision_function((icl_ev_acts[icl_layers[-1]] - mu_i) / sd_i)
    cov_label_only = y_ev[:, None]
    cov_label_and_logits = np.column_stack([y_ev, logit_pfn_ev, logit_icl_ev])

    cka_raw = np.zeros((len(pfn_layers), len(icl_layers)), dtype=np.float64)
    cka_res_label = np.zeros_like(cka_raw)
    cka_res_logits = np.zeros_like(cka_raw)
    for i, lp in enumerate(pfn_layers):
        for j, li in enumerate(icl_layers):
            cka_raw[i, j] = linear_cka(pfn_ev_acts[lp], icl_ev_acts[li])
            cka_res_label[i, j] = residualized_linear_cka(pfn_ev_acts[lp], icl_ev_acts[li], cov_label_only)
            cka_res_logits[i, j] = residualized_linear_cka(pfn_ev_acts[lp], icl_ev_acts[li], cov_label_and_logits)

    print(
        f"  [CKA Readout {pfn_layers[-1]}<->{icl_layers[-1]}] Raw={cka_raw[-1,-1]:.4f} | "
        f"Label-Residualized={cka_res_label[-1,-1]:.4f} | Label+Logit-Residualized={cka_res_logits[-1,-1]:.4f}",
        flush=True,
    )

    exp = int(ucfg["expansion"])
    k_u = int(ucfg["k"])
    seed = int(ucfg["seed"])
    rq1_ckpt_dir = out_dir / "rq1" / "checkpoints"

    pair_results = []
    for pair in ucfg["pairs"]:
        lp_u, li_u = pair["tabpfn_v2"], pair["tabicl_v2"]
        pfn_btk = rq1_ckpt_dir / f"tabpfn_v2_{lp_u}_batch_topk_E{exp}_k{k_u}_s{seed}.pt"
        icl_btk = rq1_ckpt_dir / f"tabicl_v2_{li_u}_batch_topk_E{exp}_k{k_u}_s{seed}.pt"
        pfn_tk = rq1_ckpt_dir / f"tabpfn_v2_{lp_u}_topk_E{exp}_k{k_u}_s{seed}.pt"
        icl_tk = rq1_ckpt_dir / f"tabicl_v2_{li_u}_topk_E{exp}_k{k_u}_s{seed}.pt"

        xp_tr_raw = torch.from_numpy(pfn_tr_acts[lp_u]).float()
        xp_ev_raw = torch.from_numpy(pfn_ev_acts[lp_u]).float()
        xi_tr_raw = torch.from_numpy(icl_tr_acts[li_u]).float()
        xi_ev_raw = torch.from_numpy(icl_ev_acts[li_u]).float()

        std_p = ActivationStandardizer.fit(xp_tr_raw)
        std_i = ActivationStandardizer.fit(xi_tr_raw)
        xp_tr, xp_ev = std_p.transform(xp_tr_raw), std_p.transform(xp_ev_raw)
        xi_tr, xi_ev = std_i.transform(xi_tr_raw), std_i.transform(xi_ev_raw)

        pca_p_full = PCA(n_components=xp_tr.shape[1], random_state=seed).fit(xp_tr.numpy()).transform(xp_ev.numpy())
        pca_i_192 = PCA(n_components=192, random_state=seed).fit(xi_tr.numpy()).transform(xi_ev.numpy())
        pca_i_full = PCA(n_components=xi_tr.shape[1], random_state=seed).fit(xi_tr.numpy()).transform(xi_ev.numpy())

        rand_p = build_sae("topk", d_in=xp_ev.shape[1], expansion=exp, k=k_u, seed=seed + 999).to(device).eval()
        rand_i = build_sae("topk", d_in=xi_ev.shape[1], expansion=exp, k=k_u, seed=seed + 999).to(device).eval()

        univ_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "pca_matched192": (pca_p_full, pca_i_192),
            "pca_fulldim": (pca_p_full, pca_i_full),
            "raw_neurons": (xp_ev.numpy(), xi_ev.numpy()),
            "random_sae": (encode_sae(rand_p, xp_ev), encode_sae(rand_i, xi_ev)),
        }
        if pfn_btk.exists() and icl_btk.exists():
            sp, stp, _ = load_sae_checkpoint(pfn_btk, device)
            si, sti, _ = load_sae_checkpoint(icl_btk, device)
            univ_inputs["batch_topk_sae"] = (encode_sae(sp, stp.transform(xp_ev_raw)), encode_sae(si, sti.transform(xi_ev_raw)))
        if pfn_tk.exists() and icl_tk.exists():
            sp, stp, _ = load_sae_checkpoint(pfn_tk, device)
            si, sti, _ = load_sae_checkpoint(icl_tk, device)
            univ_inputs["topk_sae"] = (encode_sae(sp, stp.transform(xp_ev_raw)), encode_sae(si, sti.transform(xi_ev_raw)))

        metrics_out = {}
        print(f"  [Universality {lp_u} <-> {li_u}, E={exp}, k={k_u}]", flush=True)
        for mname, (A, B) in univ_inputs.items():
            u = feature_universality_metrics(
                A,
                B,
                hungarian_cap=int(ucfg["hungarian_cap"]),
                seed=seed,
                n_permutations=int(ucfg["n_permutations"]),
                n_hungarian_perms=int(ucfg["n_hungarian_perms"]),
            )
            metrics_out[mname] = u
            print(
                f"    {mname:16s} | MMC={u['mmc_sym']:.4f} (null={u['null_mmc_sym']:.4f}+/-{u['null_mmc_std']:.4f}, ex={u['excess_mmc']:+.4f}) | "
                f"Hung={u['hungarian_corr']:.4f} (null={u['null_hungarian_corr']:.4f}, ex={u['excess_hungarian']:+.4f})",
                flush=True,
            )
        pair_results.append({"pair": [lp_u, li_u], "expansion": exp, "k": k_u, "metrics": metrics_out})

    payload = {
        "provenance": build_provenance(cfg, "rq3", device),
        "probe_sampling": {"strategy": "seeded_stratified_across_all_train_tables", "n_samples": int(len(probe_idx))},
        "intrinsic_geometry_eval_400_tables": geom_eval,
        "intrinsic_geometry_full_2000_tables": geom_full,
        "cka": {
            "pfn_layers": pfn_layers,
            "icl_layers": icl_layers,
            "raw_linear_cka": cka_raw.tolist(),
            "label_residualized_linear_cka": cka_res_label.tolist(),
            "label_and_logit_residualized_linear_cka": cka_res_logits.tolist(),
        },
        "latent_universality": pair_results,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [RQ3 SAVED] -> {out_json}", flush=True)
    return payload


# ==============================================================================
# Stage 4A: RQ4A Truly Stream-Matched 3-Split Spurious Steering & 4-Way Orthogonal Bridge
# ==============================================================================


def _svd_orthonormal_rows(M: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    if M.numel() == 0:
        return M
    _, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    keep = S > tol
    return Vh[keep] if torch.any(keep) else Vh[:0]


def build_counterfactual_table_inputs(
    tbl: SyntheticTable,
    scope: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build strictly paired (X_train, X_test) counterfactual inputs matching `scope` (Audit B1.2/B1.3 fix).

    - For query-only scopes (`query`, `query_all_cells`, `query_features`, `query_1feat`):
      `X_train` is BIT-FOR-BIT IDENTICAL across `id`, `ood`, and `neu` (zero context-shift confound!).
    - For `all` scope (context + query rows intervened symmetrically, e.g. TabICLv2 ROW):
      Both `X_train` and `X_test` undergo the exact symmetric counterfactual manipulation on `spur_idx`
      (`+rho*y + sqrt(1-rho^2)*eps` -> `-rho*y + sqrt(1-rho^2)*eps` for `ood`, and `0.0` for `neu`),
      so all `n_train + n_test` extracted rows match the intervention stream 100%!
    """
    if tbl.X_test_ood is None:
        raise ValueError("Table has no counterfactual OOD split (has_spurious=0)")
    spur_idx = tbl.gt.col_roles.index("spurious")
    X_te_neu = tbl.X_test_id.copy()
    X_te_neu[:, spur_idx] = 0.0

    if scope in ("query", "query_all_cells", "query_features", "query_1feat"):
        return {
            "id": (tbl.X_train, tbl.X_test_id),
            "ood": (tbl.X_train, tbl.X_test_ood),
            "neu": (tbl.X_train, X_te_neu),
        }

    if scope == "all":
        rho = float(tbl.gt.spurious_rho)
        y_tr_sgn = (2.0 * tbl.y_train - 1.0).astype(np.float32)
        X_tr_ood = tbl.X_train.copy()
        # Exact analytical counterfactual flip: (+rho*y + sqrt(1-rho^2)*eps) - 2*rho*y == -rho*y + sqrt(1-rho^2)*eps
        X_tr_ood[:, spur_idx] = X_tr_ood[:, spur_idx] - (2.0 * rho * y_tr_sgn)
        X_tr_neu = tbl.X_train.copy()
        X_tr_neu[:, spur_idx] = 0.0
        return {
            "id": (tbl.X_train, tbl.X_test_id),
            "ood": (X_tr_ood, tbl.X_test_ood),
            "neu": (X_tr_neu, X_te_neu),
        }

    raise ValueError(f"Unsupported RQ4A calibration scope: {scope}")


def prepare_stream_matched_representation(
    adapter: TabPFNv2Adapter | TabICLv2Adapter,
    model_name: str,
    layer: str,
    scope: str,
    cfg: dict[str, Any],
    act_dir: Path,
    out_dir: Path,
    device: str,
    force: bool = False,
) -> tuple[BaseSAE, ActivationStandardizer, torch.Tensor, dict[str, Any]]:
    """Return `(sae, std, pca_comp, basis_info)` fitted strictly in the `scope` activation stream (Audit B1.1/B1.4)."""
    scfg = cfg["rq4a"]
    dcfg = cfg["data"]
    exp = int(scfg["expansion"])
    k = int(scfg["k"])
    seed = int(scfg["seed"])
    cutoff = int(dcfg["train_table_cutoff"])

    if scope == "query":
        rq1_ckpt = out_dir / "rq1" / "checkpoints" / f"{model_name}_{layer}_batch_topk_E{exp}_k{k}_s{seed}.pt"
        sae, std, ck = load_sae_checkpoint(rq1_ckpt, device)
        meta_14 = ensure_metadata_14(cfg, out_dir)
        train_mask = meta_14["table_id"] < cutoff
        acts_id = torch.load(act_dir / model_name / f"{layer}_id.pt", weights_only=True).float()
        x_tr_std = std.transform(acts_id[train_mask]).numpy()
        pca = PCA(n_components=min(x_tr_std.shape[1], x_tr_std.shape[0] - 1), random_state=seed).fit(x_tr_std)
        pca_comp = torch.from_numpy(pca.components_.astype(np.float32))
        return sae, std, pca_comp, {
            "basis_source": "rq1_query_stream_cache",
            "basis_stream": "query",
            "sae_health": ck.get("health", {}),
        }

    # Non-query stream (`query_all_cells` or `all`): fit dedicated in-stream std, PCA, and BatchTopK SAE on training tables 0..(N-1)!
    stream_dir = out_dir / "rq4a" / "stream_checkpoints"
    stream_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = stream_dir / f"{model_name}_{layer}_{scope}_batch_topk_E{exp}_k{k}_s{seed}.pt"
    n_tr_tbl = int(scfg.get("n_stream_train_tables", 160))
    sae_ep = int(scfg.get("stream_sae_epochs", 35))
    regimes = ["linear", "poly", "tree", "xor"]

    if ckpt_p.exists() and not force:
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        std = ActivationStandardizer.from_state_dict(ck["standardizer"])
        sae = build_sae("batch_topk", int(std.mean.shape[0]), exp, k, seed=seed).to(device)
        sae.load_state_dict(ck["sae_state_dict"])
        sae.eval()
        pca_comp = ck["pca_components"].float()
        return sae, std, pca_comp, {
            "basis_source": f"in_stream_trained_tables_0_{n_tr_tbl - 1}",
            "basis_stream": scope,
            "sae_health": ck["health"],
        }

    print(f"    [StreamBasis] Extracting & training dedicated '{scope}' basis/SAE for {model_name} {layer} on {n_tr_tbl} train tables...", flush=True)
    buf: list[torch.Tensor] = []
    for i in range(n_tr_tbl):
        tbl = generate_synthetic_table(i, cfg["seed"] + i, dcfg["n_train"], dcfg["n_test"], dcfg["n_features"], regime=regimes[i % 4])
        ext = adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=[layer], capture_stream=scope)
        buf.append(ext.layer_acts[layer].float())

    x_stream_raw = torch.cat(buf, dim=0)
    n_split = int(0.85 * len(x_stream_raw))
    x_tr_raw, x_ev_raw = x_stream_raw[:n_split], x_stream_raw[n_split:]
    std = ActivationStandardizer.fit(x_tr_raw)
    x_tr_std = std.transform(x_tr_raw)
    x_ev_std = std.transform(x_ev_raw)

    pca = PCA(n_components=min(x_tr_std.shape[1], x_tr_std.shape[0] - 1), random_state=seed).fit(x_tr_std.numpy())
    pca_comp = torch.from_numpy(pca.components_.astype(np.float32))

    sae = build_sae("batch_topk", d_in=int(x_tr_std.shape[1]), expansion=exp, k=k, seed=seed)
    sae, _ = train_sae(sae, x_tr_std, epochs=sae_ep, batch_size=1024, lr=3e-4, device=device, verbose=False, dead_epochs=2.0)
    health = evaluate_sae_health(sae, x_ev_std)

    torch.save(
        {
            "sae_state_dict": sae.state_dict(),
            "standardizer": std.state_dict(),
            "pca_components": pca_comp,
            "health": health.to_dict(),
            "meta": {"model": model_name, "layer": layer, "scope": scope, "sae_type": "batch_topk", "expansion": exp, "k": k, "seed": seed},
        },
        ckpt_p,
    )
    return sae, std, pca_comp, {
        "basis_source": f"in_stream_trained_tables_0_{n_tr_tbl - 1}",
        "basis_stream": scope,
        "sae_health": health.to_dict(),
    }


@torch.no_grad()
def calibrate_stream_matched(
    adapter: TabPFNv2Adapter | TabICLv2Adapter,
    calib_tables: list[SyntheticTable],
    layer: str,
    scope: str,
    sae: BaseSAE,
    std: ActivationStandardizer,
    pca_comp: torch.Tensor,
    device: str,
    n_cos_boot: int = 2000,
) -> dict[str, Any]:
    """Strictly stream-matched counterfactual calibration (`capture_stream == scope`, matched std/PCA/SAE; Audit B1)."""
    sae = sae.to(device).eval()
    V = pca_comp.to(device)

    per_tbl_delta: list[torch.Tensor] = []
    per_tbl_neu: list[torch.Tensor] = []
    per_tbl_neu_centered: list[torch.Tensor] = []
    per_tbl_ysgn: list[torch.Tensor] = []
    h_id_l, h_ood_l, h_neu_l = [], [], []

    for tbl in calib_tables:
        if tbl.X_test_ood is None:
            continue
        cf_in = build_counterfactual_table_inputs(tbl, scope)
        X_tr_id, X_te_id = cf_in["id"]
        X_tr_ood, X_te_ood = cf_in["ood"]
        X_tr_neu, X_te_neu = cf_in["neu"]

        ext_id = adapter.extract_table(X_tr_id, tbl.y_train, X_te_id, layers=[layer], capture_stream=scope)
        ext_ood = adapter.extract_table(X_tr_ood, tbl.y_train, X_te_ood, layers=[layer], capture_stream=scope)
        ext_neu = adapter.extract_table(X_tr_neu, tbl.y_train, X_te_neu, layers=[layer], capture_stream=scope)

        h_id = std.transform(ext_id.layer_acts[layer].float())
        h_ood = std.transform(ext_ood.layer_acts[layer].float())
        h_neu = std.transform(ext_neu.layer_acts[layer].float())

        if scope == "query":
            y_vec = tbl.y_test_id
        elif scope == "all":
            y_vec = np.concatenate([tbl.y_train, tbl.y_test_id], axis=0)
        elif scope == "query_all_cells":
            n_cells = int(h_id.shape[0] // len(tbl.y_test_id))
            assert n_cells * len(tbl.y_test_id) == h_id.shape[0], "Cell count mismatch in query_all_cells!"
            y_vec = np.repeat(tbl.y_test_id, n_cells)
        else:
            raise ValueError(f"Unsupported RQ4A scope '{scope}'")

        assert len(y_vec) == h_id.shape[0], f"Label/activation length mismatch: {len(y_vec)} vs {h_id.shape[0]}"
        ys = torch.from_numpy((2.0 * y_vec - 1.0).astype(np.float32))

        h_id_l.append(h_id)
        h_ood_l.append(h_ood)
        h_neu_l.append(h_neu)
        per_tbl_delta.append(h_id - h_ood)
        per_tbl_neu.append(h_neu)
        per_tbl_neu_centered.append(h_neu - h_neu.mean(dim=0, keepdim=True))
        per_tbl_ysgn.append(ys)

    H_id = torch.cat(h_id_l, dim=0).to(device)
    H_ood = torch.cat(h_ood_l, dim=0).to(device)
    H_neu = torch.cat(h_neu_l, dim=0).to(device)
    H_neu_tbl_c = torch.cat(per_tbl_neu_centered, dim=0).to(device)
    y_sgn = torch.cat(per_tbl_ysgn, dim=0).to(device)
    delta_h = H_id - H_ood

    v_flip = (delta_h * y_sgn.unsqueeze(-1)).mean(dim=0)
    v_flip = v_flip / (v_flip.norm() + 1e-8)

    H_neu_glob_c = H_neu - H_neu.mean(dim=0, keepdim=True)
    v_causal_global = (H_neu_glob_c * y_sgn.unsqueeze(-1)).mean(dim=0)
    v_causal_global = v_causal_global / (v_causal_global.norm() + 1e-8)

    v_causal_pertable = (H_neu_tbl_c * y_sgn.unsqueeze(-1)).mean(dim=0)
    v_causal_pertable = v_causal_pertable / (v_causal_pertable.norm() + 1e-8)

    cos_global = float(torch.abs((v_flip * v_causal_global).sum()).item())
    cos_pertable = float(torch.abs((v_flip * v_causal_pertable).sum()).item())

    n_t = len(per_tbl_delta)
    rng = np.random.default_rng(42)
    boot_cos: list[float] = []
    d_cpu = [x.cpu() for x in per_tbl_delta]
    n_cpu = [x.cpu() for x in per_tbl_neu]
    y_cpu = [x.cpu() for x in per_tbl_ysgn]
    for _ in range(n_cos_boot):
        b_idx = rng.integers(0, n_t, size=n_t)
        db = torch.cat([d_cpu[i] for i in b_idx], dim=0)
        nb = torch.cat([n_cpu[i] for i in b_idx], dim=0)
        yb = torch.cat([y_cpu[i] for i in b_idx], dim=0)
        vf_b = (db * yb.unsqueeze(-1)).mean(dim=0)
        vf_b = vf_b / (vf_b.norm() + 1e-8)
        nb_c = nb - nb.mean(dim=0, keepdim=True)
        vc_b = (nb_c * yb.unsqueeze(-1)).mean(dim=0)
        vc_b = vc_b / (vc_b.norm() + 1e-8)
        boot_cos.append(float(torch.abs((vf_b * vc_b).sum()).item()))
    cos_ci95 = [round(float(np.percentile(boot_cos, 2.5)), 4), round(float(np.percentile(boot_cos, 97.5)), 4)]

    v_orth = v_flip - (v_flip @ v_causal_global) * v_causal_global
    v_orth = v_orth / (v_orth.norm() + 1e-8)

    top_pca_idx = torch.argsort((delta_h @ V.T).pow(2).mean(dim=0), descending=True).cpu().tolist()
    delta_orth = delta_h - (delta_h @ v_causal_global).unsqueeze(-1) * v_causal_global.unsqueeze(0)
    _, _, orth_pca_basis = torch.linalg.svd(delta_orth, full_matrices=False)

    z_id = sae.encode(H_id)
    z_ood = sae.encode(H_ood)
    z_neu = sae.encode(H_neu)
    delta_z_energy = (z_id - z_ood).pow(2).mean(dim=0)
    spec_score = delta_z_energy - 0.5 * z_neu.pow(2).mean(dim=0)

    return {
        "v_flip": v_flip.detach(),
        "v_causal": v_causal_global.detach(),
        "v_causal_pertable": v_causal_pertable.detach(),
        "v_orth": v_orth.detach(),
        "cos_flip_causal": round(cos_global, 4),
        "cos_flip_causal_ci95": cos_ci95,
        "cos_flip_causal_pertable": round(cos_pertable, 4),
        "pca_ranked": V[top_pca_idx].detach(),
        "orth_pca_basis": orth_pca_basis.detach(),
        "top_sae_idx": torch.argsort(delta_z_energy, descending=True).cpu().tolist(),
        "top_spec_idx": torch.argsort(spec_score, descending=True).cpu().tolist(),
        "n_calib_rows": int(H_id.shape[0]),
        "n_calib_tables": n_t,
    }


def build_steering_hook_v2(
    method: str,
    alpha: float,
    m_units: int,
    calib: dict[str, Any],
    sae: BaseSAE,
    std: ActivationStandardizer,
    device: str,
    seed: int = 42,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, float]]:
    """Build steering intervention hook and return exact subspace metadata (`spec_norm_sq`, `eff_rank`)."""
    if method == "mean_diff":
        v = calib["v_flip"].to(device)

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * (qs @ v).unsqueeze(-1) * v).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": 1}

    if method == "orth_mean_diff":
        v = calib["v_orth"].to(device)

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * (qs @ v).unsqueeze(-1) * v).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": 1}

    if method in ("pca", "orth_pca"):
        src = calib["pca_ranked"] if method == "pca" else calib["orth_pca_basis"]
        V_sub = src[: min(m_units, src.shape[0])].to(device)

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * ((qs @ V_sub.T) @ V_sub)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": int(V_sub.shape[0])}

    if method == "sae_clamp":
        idx = torch.tensor(calib["top_sae_idx"][:m_units], dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx].detach().to(device)
        spec_sq = float(torch.linalg.matrix_norm(D_sub, ord=2).pow(2).item())
        eff_r = int(_svd_orthonormal_rows(D_sub).shape[0])

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            z = sae.encode(qs)
            return std.inverse(qs - alpha * (z[..., idx] @ D_sub)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": round(spec_sq, 4), "effective_rank": eff_r}

    if method == "sae_clamp_orth":
        idx = torch.tensor(calib["top_sae_idx"][:m_units], dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx].detach().float().to(device)
        G = D_sub @ D_sub.T
        eff_r = int(_svd_orthonormal_rows(D_sub).shape[0])

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            z_sub = sae.encode(qs)[..., idx].float()
            mask = (z_sub > 0.0).float()
            M_batch = mask.unsqueeze(2) * G.unsqueeze(0) * mask.unsqueeze(1) + torch.diag_embed(1.0 - mask + 1e-2 * mask)
            c = torch.linalg.solve(M_batch, z_sub.unsqueeze(-1)).squeeze(-1)
            return std.inverse(qs - alpha * (c @ D_sub)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": eff_r}

    if method == "sae_qr_proj":
        idx = torch.tensor(calib["top_sae_idx"][:m_units], dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx].detach().to(device)
        V_qr = _svd_orthonormal_rows(D_sub)

        def fn(q: torch.Tensor) -> torch.Tensor:
            if V_qr.shape[0] == 0:
                return q
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * ((qs @ V_qr.T) @ V_qr)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": int(V_qr.shape[0])}

    if method == "sae_orth_specific":
        idx = torch.tensor(calib["top_spec_idx"][:m_units], dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx].detach().to(device)
        vc = calib["v_causal"].to(device)
        D_orth = D_sub - (D_sub @ vc).unsqueeze(-1) * vc.unsqueeze(0)
        V_qr = _svd_orthonormal_rows(D_orth)

        def fn(q: torch.Tensor) -> torch.Tensor:
            if V_qr.shape[0] == 0:
                return q
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * ((qs @ V_qr.T) @ V_qr)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": int(V_qr.shape[0])}

    if method == "random_subspace_proj":
        idx = torch.tensor(calib["top_sae_idx"][:m_units], dtype=torch.long, device=device)
        D_sub = sae.W_dec[idx].detach().to(device)
        r_eff = max(1, int(_svd_orthonormal_rows(D_sub).shape[0]))
        g = torch.Generator(device="cpu")
        g.manual_seed(seed + 7000 + m_units)
        R = torch.randn((r_eff, D_sub.shape[1]), generator=g, dtype=torch.float32).to(device)
        V_rand = _svd_orthonormal_rows(R)

        def fn(q: torch.Tensor) -> torch.Tensor:
            qs = std.transform(q.float())
            return std.inverse(qs - alpha * ((qs @ V_rand.T) @ V_rand)).to(q.dtype)

        return fn, {"dec_spectral_norm_sq": 1.0, "effective_rank": int(V_rand.shape[0])}

    raise ValueError(f"Unknown steering method: {method}")


def _bootstrap_worst_group_ci(
    id_aucs: list[float], ood_aucs: list[float], n_resamples: int = 5000, seed: int = 42
) -> list[float]:
    a_id = np.asarray(id_aucs, dtype=np.float64)
    a_ood = np.asarray(ood_aucs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a_id), size=(n_resamples, len(a_id)))
    wg = np.minimum(a_id[idx].mean(axis=1), a_ood[idx].mean(axis=1))
    return [round(float(np.percentile(wg, 2.5)), 4), round(float(np.percentile(wg, 97.5)), 4)]


def _evaluate_steering_grid_on_suite(
    adapter: TabPFNv2Adapter | TabICLv2Adapter,
    spur_tables: list[SyntheticTable],
    clean_tables: list[SyntheticTable],
    named_intervs: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]],
) -> tuple[dict[str, dict[str, list[dict[str, float]]]], dict[str, list[dict[str, float]]], dict[str, float]]:
    spur_pt: dict[str, dict[str, list[dict[str, float]]]] = {rk: {"id": [], "ood": []} for rk in named_intervs}
    flip_rates: dict[str, list[float]] = {rk: [] for rk in named_intervs}

    for tbl in spur_tables:
        if tbl.X_test_ood is None or len(np.unique(tbl.y_test_ood)) < 2 or len(np.unique(tbl.y_test_id)) < 2:
            continue
        out_t = adapter.evaluate_interventions_on_table(
            tbl.X_train, tbl.y_train, {"id": tbl.X_test_id, "ood": tbl.X_test_ood}, named_intervs
        )
        base_pred = (out_t["unsteered|0|0.0"]["id"][:, 1] >= 0.5).astype(np.int64)
        for rk, splits in out_t.items():
            spur_pt[rk]["id"].append(evaluate_predictions(tbl.y_test_id, splits["id"]))
            spur_pt[rk]["ood"].append(evaluate_predictions(tbl.y_test_ood, splits["ood"]))
            cur_pred = (splits["id"][:, 1] >= 0.5).astype(np.int64)
            flip_rates[rk].append(float(np.mean(cur_pred != base_pred)))

    clean_pt: dict[str, list[dict[str, float]]] = {rk: [] for rk in named_intervs}
    for tbl in clean_tables:
        if len(np.unique(tbl.y_test_id)) < 2:
            continue
        out_t = adapter.evaluate_interventions_on_table(
            tbl.X_train, tbl.y_train, {"clean": tbl.X_test_id}, named_intervs
        )
        for rk, splits in out_t.items():
            clean_pt[rk].append(evaluate_predictions(tbl.y_test_id, splits["clean"]))

    mean_flip = {rk: round(float(np.mean(v)), 4) if v else 0.0 for rk, v in flip_rates.items()}
    return spur_pt, clean_pt, mean_flip


def run_stage_rq4a(
    cfg: dict[str, Any],
    act_dir: Path,
    out_dir: Path,
    device: str,
    force: bool = False,
) -> dict[str, Any]:
    print("\n================ [v2] STAGE RQ4A: Truly Stream-Matched 3-Split Spurious Steering & 4-Way Bridge ================", flush=True)
    rq4a_dir = out_dir / "rq4a"
    partials_dir = rq4a_dir / "partials"
    partials_dir.mkdir(parents=True, exist_ok=True)
    out_json = rq4a_dir / "rq4a_v2_results.json"
    if out_json.exists() and not force:
        print(f"  [RESUME] Loaded existing RQ4A v2 results from {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    dcfg = cfg["data"]
    scfg = cfg["rq4a"]
    regimes = ["linear", "poly", "tree", "xor"]

    def _gen_suite(base_id: int, n_t: int, force_spur: bool) -> list[SyntheticTable]:
        return [
            generate_synthetic_table(
                base_id + i,
                base_id + i,
                dcfg["n_train"],
                dcfg["n_test"],
                dcfg["n_features"],
                regime=regimes[i % 4],
                force_spurious=force_spur,
                force_missing=False,
                force_outliers=False,
                spurious_rho=scfg["spurious_rho"] if force_spur else None,
            )
            for i in range(n_t)
        ]

    calib_tables = _gen_suite(int(scfg["calib_base_id"]), int(scfg["n_calib_tables"]), True)
    val_spur_tables = _gen_suite(int(scfg["val_spur_base_id"]), int(scfg["n_val_spur_tables"]), True)
    val_clean_tables = _gen_suite(int(scfg["val_clean_base_id"]), int(scfg["n_val_clean_tables"]), False)
    eval_spur_tables = _gen_suite(int(scfg["eval_spur_base_id"]), int(scfg["n_eval_spur_tables"]), True)
    eval_clean_tables = _gen_suite(int(scfg["eval_clean_base_id"]), int(scfg["n_eval_clean_tables"]), False)

    id_sets = [
        {t.gt.table_id for t in calib_tables},
        {t.gt.table_id for t in val_spur_tables},
        {t.gt.table_id for t in val_clean_tables},
        {t.gt.table_id for t in eval_spur_tables},
        {t.gt.table_id for t in eval_clean_tables},
    ]
    assert sum(len(s) for s in id_sets) == len(set().union(*id_sets)), "RQ4A table splits are not strictly disjoint!"

    adapters = {
        "tabpfn_v2": TabPFNv2Adapter(device=device, random_state=cfg["seed"]),
        "tabicl_v2": TabICLv2Adapter(device=device, random_state=cfg["seed"]),
    }

    oracle_part = partials_dir / "input_oracle_ref.json"
    if oracle_part.exists() and not force:
        input_oracle_ref = json.loads(oracle_part.read_text(encoding="utf-8"))
        print("  [RESUME] Loaded Input-Oracle references", flush=True)
    else:
        input_oracle_ref = {}
        for mname, adapter in adapters.items():
            id_l, ood_l, cl_l = [], [], []
            for tbl in eval_spur_tables:
                if tbl.X_test_ood is None or len(np.unique(tbl.y_test_id)) < 2 or len(np.unique(tbl.y_test_ood)) < 2:
                    continue
                s_idx = tbl.gt.col_roles.index("spurious")
                X_tr_m, X_id_m, X_ood_m = tbl.X_train.copy(), tbl.X_test_id.copy(), tbl.X_test_ood.copy()
                X_tr_m[:, s_idx] = 0.0
                X_id_m[:, s_idx] = 0.0
                X_ood_m[:, s_idx] = 0.0
                id_l.append(evaluate_predictions(tbl.y_test_id, adapter.extract_table(X_tr_m, tbl.y_train, X_id_m, layers=[]).probs)["auc"])
                ood_l.append(evaluate_predictions(tbl.y_test_ood, adapter.extract_table(X_tr_m, tbl.y_train, X_ood_m, layers=[]).probs)["auc"])
            for tbl in eval_clean_tables:
                if len(np.unique(tbl.y_test_id)) < 2:
                    continue
                cl_l.append(evaluate_predictions(tbl.y_test_id, adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=[]).probs)["auc"])
            input_oracle_ref[mname] = {
                "id_spur_auc": round(float(np.mean(id_l)), 4),
                "ood_auc": round(float(np.mean(ood_l)), 4),
                "worst_group_auc": round(min(float(np.mean(id_l)), float(np.mean(ood_l))), 4),
                "worst_group_ci95": _bootstrap_worst_group_ci(id_l, ood_l, n_resamples=int(scfg["bootstrap_resamples"])),
                "clean_nonspur_auc": round(float(np.mean(cl_l)), 4),
            }
            print(f"  [Input-Oracle Reference | {mname}] WorstGrp={input_oracle_ref[mname]['worst_group_auc']:.4f} Clean={input_oracle_ref[mname]['clean_nonspur_auc']:.4f}", flush=True)
        oracle_part.write_text(json.dumps(input_oracle_ref, indent=2), encoding="utf-8")

    all_val_grid_rows: list[dict[str, Any]] = []
    all_test_eval_rows: list[dict[str, Any]] = []
    selected_test_rows: list[dict[str, Any]] = []
    per_table_selected_test: dict[str, Any] = {}
    entanglement_summary: dict[str, Any] = {}

    single_methods = ("mean_diff", "orth_mean_diff")
    multi_methods = ("pca", "orth_pca", "sae_clamp", "sae_clamp_orth", "sae_qr_proj", "sae_orth_specific", "random_subspace_proj")
    all_methods = ("unsteered", *single_methods, *multi_methods)
    diag_m_set = {int(x) for x in scfg.get("diagnostic_test_m_units", scfg["m_units"])}

    def _summarize_split(
        keys_eval: list[str],
        spur_pt: dict[str, dict[str, list[dict[str, float]]]],
        clean_pt: dict[str, list[dict[str, float]]],
        flips: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        base_ood = float(np.mean([x["auc"] for x in spur_pt["unsteered|0|0.0"]["ood"]]))
        base_clean = float(np.mean([x["auc"] for x in clean_pt["unsteered|0|0.0"]]))
        out_s: dict[str, dict[str, Any]] = {}
        for rk in keys_eval:
            id_l = [round(float(x["auc"]), 5) for x in spur_pt[rk]["id"]]
            ood_l = [round(float(x["auc"]), 5) for x in spur_pt[rk]["ood"]]
            cl_l = [round(float(x["auc"]), 5) for x in clean_pt[rk]]
            id_auc = round(float(np.mean(id_l)), 4)
            ood_auc = round(float(np.mean(ood_l)), 4)
            cl_auc = round(float(np.mean(cl_l)), 4)
            wg = round(min(id_auc, ood_auc), 4)
            tbl_inv_frac = round(float(np.mean([a < 0.50 for a in id_l])), 4)
            is_inv = int(id_auc < 0.50 or tbl_inv_frac > float(scfg["max_val_table_inv_frac"]))
            ood_gain = round(ood_auc - base_ood, 4)
            clean_drop = round(base_clean - cl_auc, 4)
            honsel = 0.0 if is_inv else round(ood_gain - max(0.0, clean_drop), 4)
            out_s[rk] = {
                "id_spur_auc": id_auc,
                "ood_auc": ood_auc,
                "worst_group_auc": wg,
                "clean_nonspur_auc": cl_auc,
                "clean_retention_ratio": round(cl_auc / max(base_clean, 1e-8), 4),
                "ood_gain": ood_gain,
                "clean_drop": clean_drop,
                "honest_selectivity": honsel,
                "ood_nll": round(float(np.mean([x["nll"] for x in spur_pt[rk]["ood"]])), 4),
                "ood_ece": round(float(np.mean([x["ece"] for x in spur_pt[rk]["ood"]])), 4),
                "clean_ece": round(float(np.mean([x["ece"] for x in clean_pt[rk]])), 4),
                "table_id_lt_05_frac": tbl_inv_frac,
                "id_pred_flip_frac": flips[rk],
                "is_logit_inverted": is_inv,
                "_id_list": id_l,
                "_ood_list": ood_l,
                "_clean_list": cl_l,
            }
        return out_s

    for tgt in scfg["targets"]:
        mname, layer, scope = tgt["model"], tgt["layer"], tgt["scope"]
        tkey = f"{mname}|{layer}|{scope}"
        t_part = partials_dir / f"target_{mname}_{layer}_{scope}.json"

        if t_part.exists() and not force:
            tp_data = json.loads(t_part.read_text(encoding="utf-8"))
            entanglement_summary[tkey] = tp_data["entanglement"]
            all_val_grid_rows.extend(tp_data["val_grid_rows"])
            all_test_eval_rows.extend(tp_data["test_eval_rows"])
            selected_test_rows.extend(tp_data["selected_test_rows"])
            per_table_selected_test[tkey] = tp_data["per_table_selected_test"]
            print(f"  [RESUME] RQ4A target {tkey}", flush=True)
            continue

        t0_tgt = time.perf_counter()
        adapter = adapters[mname]
        sae, std, pca_comp, basis_info = prepare_stream_matched_representation(
            adapter, mname, layer, scope, cfg, act_dir, out_dir, device, force=force
        )

        calib = calibrate_stream_matched(adapter, calib_tables, layer, scope, sae, std, pca_comp, device)
        ent_rec = {
            "cos_flip_causal_global": calib["cos_flip_causal"],
            "cos_flip_causal_ci95": calib["cos_flip_causal_ci95"],
            "cos_flip_causal_pertable": calib["cos_flip_causal_pertable"],
            "n_calib_rows": calib["n_calib_rows"],
            "n_calib_tables": calib["n_calib_tables"],
            **basis_info,
        }
        print(
            f"\n  [{tkey}] (basis={basis_info['basis_stream']}) |cos(v_flip, v_causal)| = {calib['cos_flip_causal']:.4f} "
            f"CI{calib['cos_flip_causal_ci95']} (per-table={calib['cos_flip_causal_pertable']:.4f})",
            flush=True,
        )

        named_val: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]] = {
            "unsteered|0|0.0": (None, scope)
        }
        hook_meta: dict[str, dict[str, float]] = {"unsteered|0|0.0": {"dec_spectral_norm_sq": 0.0, "effective_rank": 0}}

        for meth in single_methods:
            for alpha in scfg["alphas_single"]:
                fn, hm = build_steering_hook_v2(meth, float(alpha), 1, calib, sae, std, device, seed=cfg["seed"])
                rk = f"{meth}|1|{alpha}"
                named_val[rk] = ({layer: fn}, scope)
                hook_meta[rk] = hm

        for meth in multi_methods:
            for m_u in scfg["m_units"]:
                for alpha in scfg["alphas_multi"]:
                    fn, hm = build_steering_hook_v2(meth, float(alpha), int(m_u), calib, sae, std, device, seed=cfg["seed"])
                    rk = f"{meth}|{m_u}|{alpha}"
                    named_val[rk] = ({layer: fn}, scope)
                    hook_meta[rk] = hm

        # 1. Evaluate FULL candidate grid on VALIDATION split
        val_spur_pt, val_clean_pt, val_flips = _evaluate_steering_grid_on_suite(
            adapter, val_spur_tables, val_clean_tables, named_val
        )
        val_keys = list(named_val.keys())
        val_sum = _summarize_split(val_keys, val_spur_pt, val_clean_pt, val_flips)

        # 2. Select optimal (m*, alpha*) per (method, selection_rule) STRICTLY on VALIDATION
        selected_rks_by_meth_rule: dict[tuple[str, str], tuple[str, int]] = {}
        needed_test_rks: set[str] = {"unsteered|0|0.0"}

        for meth in all_methods:
            cand_rks = [rk for rk in val_keys if rk.split("|")[0] == meth]
            valid_cands = [rk for rk in cand_rks if val_sum[rk]["is_logit_inverted"] == 0]
            pool = valid_cands if valid_cands else cand_rks
            for sel_rule in ("val_max_worst_group", "val_clean_preserving_le_3pp"):
                if sel_rule == "val_clean_preserving_le_3pp":
                    cp_pool = [rk for rk in pool if val_sum[rk]["clean_drop"] <= 0.03]
                    use_pool = cp_pool if cp_pool else pool
                    violated = int(len(cp_pool) == 0 and meth != "unsteered")
                else:
                    use_pool = pool
                    violated = 0
                best_rk = max(use_pool, key=lambda rk: (val_sum[rk]["worst_group_auc"], val_sum[rk]["clean_nonspur_auc"]))
                selected_rks_by_meth_rule[(meth, sel_rule)] = (best_rk, violated)
                needed_test_rks.add(best_rk)

        # Also evaluate pre-specified diagnostic alpha slice on Test for full Pareto/inversion curves (Audit B2.2)
        for rk in val_keys:
            meth, m_s, _ = rk.split("|")
            if meth in single_methods or int(m_s) in diag_m_set:
                needed_test_rks.add(rk)

        named_test = {rk: named_val[rk] for rk in val_keys if rk in needed_test_rks}
        ev_spur_pt, ev_clean_pt, ev_flips = _evaluate_steering_grid_on_suite(
            adapter, eval_spur_tables, eval_clean_tables, named_test
        )
        test_keys = list(named_test.keys())
        ev_sum = _summarize_split(test_keys, ev_spur_pt, ev_clean_pt, ev_flips)

        local_val_rows: list[dict[str, Any]] = []
        for rk in val_keys:
            meth, m_s, a_s = rk.split("|")
            vs = {k: v for k, v in val_sum[rk].items() if not k.startswith("_")}
            local_val_rows.append(
                {
                    "model": mname,
                    "layer": layer,
                    "scope": scope,
                    "basis_stream": basis_info["basis_stream"],
                    "cos_flip_causal": calib["cos_flip_causal"],
                    "method": meth,
                    "m_units": int(m_s),
                    "alpha": float(a_s),
                    **hook_meta[rk],
                    **{f"val_{k}": v for k, v in vs.items()},
                }
            )

        local_test_rows: list[dict[str, Any]] = []
        for rk in test_keys:
            meth, m_s, a_s = rk.split("|")
            vs = {k: v for k, v in val_sum[rk].items() if not k.startswith("_")}
            es = {k: v for k, v in ev_sum[rk].items() if not k.startswith("_")}
            local_test_rows.append(
                {
                    "model": mname,
                    "layer": layer,
                    "scope": scope,
                    "basis_stream": basis_info["basis_stream"],
                    "cos_flip_causal": calib["cos_flip_causal"],
                    "method": meth,
                    "m_units": int(m_s),
                    "alpha": float(a_s),
                    **hook_meta[rk],
                    **{f"val_{k}": v for k, v in vs.items()},
                    **{f"test_{k}": v for k, v in es.items()},
                }
            )

        local_sel_rows: list[dict[str, Any]] = []
        local_pt_sel: dict[str, Any] = {}
        for meth in all_methods:
            for sel_rule in ("val_max_worst_group", "val_clean_preserving_le_3pp"):
                best_rk, violated = selected_rks_by_meth_rule[(meth, sel_rule)]
                _, m_s, a_s = best_rk.split("|")
                ev_b = ev_sum[best_rk]
                wg_ci = _bootstrap_worst_group_ci(
                    ev_b["_id_list"], ev_b["_ood_list"], n_resamples=int(scfg["bootstrap_resamples"])
                )
                cl_ci = _bootstrap_mean_ci(ev_b["_clean_list"], n_boot=int(scfg["bootstrap_resamples"]))
                rec_sel = {
                    "model": mname,
                    "layer": layer,
                    "scope": scope,
                    "basis_stream": basis_info["basis_stream"],
                    "selection_rule": sel_rule,
                    "violated_clean_3pp_on_val": violated,
                    "cos_flip_causal": calib["cos_flip_causal"],
                    "cos_flip_causal_ci95_lo": calib["cos_flip_causal_ci95"][0],
                    "cos_flip_causal_ci95_hi": calib["cos_flip_causal_ci95"][1],
                    "method": meth,
                    "selected_m_units": int(m_s),
                    "selected_alpha": float(a_s),
                    **hook_meta[best_rk],
                    "val_worst_group_auc": val_sum[best_rk]["worst_group_auc"],
                    "val_clean_auc": val_sum[best_rk]["clean_nonspur_auc"],
                    "test_id_spur_auc": ev_b["id_spur_auc"],
                    "test_ood_auc": ev_b["ood_auc"],
                    "test_worst_group_auc": ev_b["worst_group_auc"],
                    "test_worst_group_ci95_lo": wg_ci[0],
                    "test_worst_group_ci95_hi": wg_ci[1],
                    "test_clean_auc": ev_b["clean_nonspur_auc"],
                    "test_clean_ci95_lo": cl_ci[0],
                    "test_clean_ci95_hi": cl_ci[1],
                    "test_clean_retention_ratio": ev_b["clean_retention_ratio"],
                    "test_ood_gain": ev_b["ood_gain"],
                    "test_clean_drop": ev_b["clean_drop"],
                    "test_honest_selectivity": ev_b["honest_selectivity"],
                    "test_table_id_lt_05_frac": ev_b["table_id_lt_05_frac"],
                    "test_id_pred_flip_frac": ev_b["id_pred_flip_frac"],
                    "test_is_logit_inverted": ev_b["is_logit_inverted"],
                }
                local_sel_rows.append(rec_sel)
                local_pt_sel[f"{meth}|{sel_rule}"] = {
                    "selected_config": best_rk,
                    "per_table_test_id_aucs": ev_b["_id_list"],
                    "per_table_test_ood_aucs": ev_b["_ood_list"],
                    "per_table_test_clean_aucs": ev_b["_clean_list"],
                }
                if sel_rule == "val_max_worst_group":
                    print(
                        f"    [Val->Test] {meth:20s} m={int(m_s):2d} a={float(a_s):4.2f} (rank={hook_meta[best_rk]['effective_rank']:2d}, ||D||^2={hook_meta[best_rk]['dec_spectral_norm_sq']:5.2f}) | "
                        f"Test WorstGrp={ev_b['worst_group_auc']:.4f} CI{wg_ci} | Clean={ev_b['clean_nonspur_auc']:.4f} | HonSel={ev_b['honest_selectivity']:+.4f}",
                        flush=True,
                    )

        print(f"    Target {tkey} finished in {time.perf_counter() - t0_tgt:.1f}s (val={len(val_keys)} cfgs, test={len(test_keys)} cfgs)", flush=True)
        t_part.write_text(
            json.dumps(
                {
                    "entanglement": ent_rec,
                    "val_grid_rows": local_val_rows,
                    "test_eval_rows": local_test_rows,
                    "selected_test_rows": local_sel_rows,
                    "per_table_selected_test": local_pt_sel,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        entanglement_summary[tkey] = ent_rec
        all_val_grid_rows.extend(local_val_rows)
        all_test_eval_rows.extend(local_test_rows)
        selected_test_rows.extend(local_sel_rows)
        per_table_selected_test[tkey] = local_pt_sel

    inv_by_alpha: dict[str, dict[str, Any]] = {}
    for a_val in sorted({r["alpha"] for r in all_val_grid_rows if r["method"] != "unsteered"}):
        sub_v = [r for r in all_val_grid_rows if r["method"] != "unsteered" and r["alpha"] == a_val]
        sub_t = [r for r in all_test_eval_rows if r["method"] != "unsteered" and r["alpha"] == a_val]
        inv_by_alpha[str(a_val)] = {
            "n_val_configs": len(sub_v),
            "n_val_id_lt_05": sum(1 for r in sub_v if r["val_id_spur_auc"] < 0.50),
            "n_val_flagged_inverted": sum(1 for r in sub_v if r["val_is_logit_inverted"] == 1),
            "n_test_configs": len(sub_t),
            "n_test_id_lt_05": sum(1 for r in sub_t if r["test_id_spur_auc"] < 0.50),
            "n_test_flagged_inverted": sum(1 for r in sub_t if r["test_is_logit_inverted"] == 1),
        }

    write_csv(selected_test_rows, rq4a_dir / "rq4a_v2_val_selected_test.csv")
    write_csv(all_val_grid_rows, rq4a_dir / "rq4a_v2_full_val_grid.csv")
    write_csv(all_test_eval_rows, rq4a_dir / "rq4a_v2_test_evaluated_grid.csv")

    payload = {
        "provenance": build_provenance(cfg, "rq4a", device),
        "input_level_oracle_reference": input_oracle_ref,
        "entanglement": entanglement_summary,
        "inversion_by_alpha_summary": inv_by_alpha,
        "val_selected_test_rows": selected_test_rows,
        "per_table_selected_test_metrics": per_table_selected_test,
        "n_full_val_grid_rows": len(all_val_grid_rows),
        "n_test_evaluated_grid_rows": len(all_test_eval_rows),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [RQ4A SAVED] {len(selected_test_rows)} selected rows, {len(all_val_grid_rows)} val rows -> {out_json}", flush=True)
    return payload


# ==============================================================================
# Stage 4B: RQ4B Strict 12-Dataset x 5-Seed OpenML-CC18 with Per-Seed Resume
# ==============================================================================


@torch.no_grad()
def extract_openml_train_oof_query_acts(
    adapter: TabPFNv2Adapter | TabICLv2Adapter,
    task: RealTabularTask,
    layers: list[str],
    n_folds: int = 4,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Extract pure query-stream activations strictly from `(task.X_train, task.y_train)` via K-fold context/query splits."""
    folds = build_train_oof_query_folds(task.X_train, task.y_train, n_folds=n_folds, seed=seed)
    buf: dict[str, list[torch.Tensor]] = {l: [] for l in layers}
    for X_ctx, y_ctx, X_qry in folds:
        ext = adapter.extract_table(X_ctx, y_ctx, X_qry, layers=layers, capture_stream="query")
        for l in layers:
            buf[l].append(ext.layer_acts[l].float())
    return {l: torch.cat(buf[l], dim=0) for l in layers}


def run_stage_rq4b(
    cfg: dict[str, Any],
    out_dir: Path,
    device: str,
    force: bool = False,
    dataset_list: list[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    print("\n================ [v2] STAGE RQ4B: Strict Multi-Seed Leak-Free OpenML-CC18 Validation ================", flush=True)
    rq4b_dir = out_dir / "rq4b"
    partials_dir = rq4b_dir / "partials"
    partials_dir.mkdir(parents=True, exist_ok=True)
    out_json = rq4b_dir / "rq4b_v2_results.json"
    if out_json.exists() and not force:
        print(f"  [RESUME] Loaded existing RQ4B v2 results from {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    ocfg = cfg["rq4b"]
    split_seeds: list[int] = [int(s) for s in ocfg["split_seeds"]]
    max_train = int(ocfg["max_train"])
    max_test = int(ocfg["max_test"])
    n_folds = int(ocfg["train_oof_folds"])
    exp = int(ocfg["expansion"])
    sae_seed = int(ocfg["seed"])
    ks = [int(k) for k in ocfg["ks"]]
    rq1_ckpt_dir = out_dir / "rq1" / "checkpoints"
    expected_list = dataset_list or OPENML_CC18_BINARY
    expected_names = [nm for nm, _ in expected_list]

    suites_by_seed: dict[int, list[RealTabularTask]] = {}
    for s in split_seeds:
        tasks_s = load_openml_suite(
            max_train=max_train,
            max_test=max_test,
            seed=s,
            dataset_list=expected_list,
            verbose=(s == split_seeds[0]),
            strict=True,
        )
        assert [t.name for t in tasks_s] == expected_names, f"Dataset order/count mismatch on seed {s}!"
        suites_by_seed[s] = tasks_s

    adapters = {
        "tabpfn_v2": TabPFNv2Adapter(device=device, random_state=cfg["seed"]),
        "tabicl_v2": TabICLv2Adapter(device=device, random_state=cfg["seed"]),
    }

    per_split_geom_rows: list[dict[str, Any]] = []
    per_split_patch_rows: list[dict[str, Any]] = []

    for model_name in ("tabpfn_v2", "tabicl_v2"):
        adapter = adapters[model_name]
        all_layers = cfg["models"][model_name]["layers"]
        patch_layers = ocfg["patch_layers"][model_name]
        print(f"\n  [OpenML v2 | {model_name}] Running {len(split_seeds)} seeds across {len(expected_names)} datasets...", flush=True)

        saes_loaded: dict[tuple[str, int], tuple[BaseSAE, ActivationStandardizer]] = {}
        for l in patch_layers:
            for k in ks:
                ckpt_p = rq1_ckpt_dir / f"{model_name}_{l}_batch_topk_E{exp}_k{k}_s{sae_seed}.pt"
                sae, std_syn, _ = load_sae_checkpoint(ckpt_p, device)
                saes_loaded[(l, k)] = (sae, std_syn)

        for s in split_seeds:
            seed_part = partials_dir / f"{model_name}_seed{s}.json"
            if seed_part.exists() and not force:
                sp_data = json.loads(seed_part.read_text(encoding="utf-8"))
                per_split_geom_rows.extend(sp_data["geom_rows"])
                per_split_patch_rows.extend(sp_data["patch_rows"])
                print(f"    [RESUME] {model_name} seed={s} ({len(sp_data['patch_rows'])} patch rows)", flush=True)
                continue

            t0_s = time.perf_counter()
            tasks = suites_by_seed[s]
            local_geom: list[dict[str, Any]] = []
            local_patch: list[dict[str, Any]] = []

            test_acts_by_layer: dict[str, list[torch.Tensor]] = {l: [] for l in all_layers}
            train_oof_by_task: list[dict[str, torch.Tensor]] = []
            clean_by_task: list[dict[str, float]] = []

            for t in tasks:
                assert len(t.y_train) <= max_train and len(t.y_test) <= max_test
                ext_te = adapter.extract_table(t.X_train, t.y_train, t.X_test, layers=all_layers)
                mc = evaluate_predictions(t.y_test, ext_te.probs)
                clean_by_task.append(mc)
                for l in all_layers:
                    act_te = ext_te.layer_acts[l].float()
                    test_acts_by_layer[l].append(act_te)
                    geom_t = compute_intrinsic_geometry(act_te.numpy())
                    local_geom.append(
                        {
                            "model": model_name,
                            "split_seed": s,
                            "dataset": t.name,
                            "data_id": t.data_id,
                            "n_features": t.n_features,
                            "n_train": len(t.y_train),
                            "n_test": len(t.y_test),
                            "layer": l,
                            "clean_auc": round(mc["auc"], 4),
                            "clean_nll": round(mc["nll"], 4),
                            **geom_t,
                        }
                    )
                train_oof_by_task.append(
                    extract_openml_train_oof_query_acts(adapter, t, layers=patch_layers, n_folds=n_folds, seed=s)
                )

            max_k = max(ks)
            for l in patch_layers:
                pooled_te_mat = torch.cat(test_acts_by_layer[l], dim=0).float()
                std_trans = ActivationStandardizer.fit(pooled_te_mat)
                x_trans_np = std_trans.transform(pooled_te_mat).numpy()
                pca_trans = PCA(n_components=min(max_k, x_trans_np.shape[1]), random_state=sae_seed).fit(x_trans_np)
                V_trans_full = torch.from_numpy(pca_trans.components_.astype(np.float32)).to(device)

                for idx_t, t in enumerate(tasks):
                    h_tr_oof = train_oof_by_task[idx_t][l]
                    std_tr_ds = ActivationStandardizer.fit(h_tr_oof)
                    x_tr_ds_np = std_tr_ds.transform(h_tr_oof).numpy()
                    n_comp_ds = min(max_k, x_tr_ds_np.shape[0] - 1, x_tr_ds_np.shape[1])
                    pca_tr_ds = PCA(n_components=n_comp_ds, random_state=sae_seed).fit(x_tr_ds_np)
                    V_tr_ds_full = torch.from_numpy(pca_tr_ds.components_.astype(np.float32)).to(device)

                    def fn_mean_tr(q: torch.Tensor, mu: torch.Tensor = std_tr_ds.mean) -> torch.Tensor:
                        return mu.to(q.device, dtype=q.dtype).unsqueeze(0).expand_as(q)

                    named_patch: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]] = {
                        "mean_train": ({l: fn_mean_tr}, "query"),
                    }

                    for k in ks:
                        sae, std_syn = saes_loaded[(l, k)]
                        k_ds = min(k, V_tr_ds_full.shape[0])
                        V_ds_k = V_tr_ds_full[:k_ds]
                        V_tr_syn_np = std_syn.transform(h_tr_oof).numpy()
                        pca_tr_syn = PCA(
                            n_components=min(k, V_tr_syn_np.shape[0] - 1, V_tr_syn_np.shape[1]), random_state=sae_seed
                        ).fit(V_tr_syn_np)
                        V_ds_syn_k = torch.from_numpy(pca_tr_syn.components_.astype(np.float32)).to(device)
                        V_trans_k = V_trans_full[: min(k, V_trans_full.shape[0])]

                        def fn_sae_zs(q: torch.Tensor, s_m=sae, st=std_syn) -> torch.Tensor:
                            return st.inverse(s_m(st.transform(q.float()))[0]).to(q.dtype)

                        def fn_sae_adapt(q: torch.Tensor, s_m=sae, st=std_tr_ds) -> torch.Tensor:
                            return st.inverse(s_m(st.transform(q.float()))[0]).to(q.dtype)

                        def fn_pca_train(q: torch.Tensor, vk=V_ds_k, st=std_tr_ds) -> torch.Tensor:
                            qs = st.transform(q.float())
                            return st.inverse((qs @ vk.T) @ vk).to(q.dtype)

                        def fn_pca_train_synstd(q: torch.Tensor, vk=V_ds_syn_k, st=std_syn) -> torch.Tensor:
                            qs = st.transform(q.float())
                            return st.inverse((qs @ vk.T) @ vk).to(q.dtype)

                        def fn_pca_trans_oracle(q: torch.Tensor, vk=V_trans_k, st=std_trans) -> torch.Tensor:
                            qs = st.transform(q.float())
                            return st.inverse((qs @ vk.T) @ vk).to(q.dtype)

                        named_patch[f"sae_zero_shot|k{k}"] = ({l: fn_sae_zs}, "query")
                        named_patch[f"sae_train_std|k{k}"] = ({l: fn_sae_adapt}, "query")
                        named_patch[f"train_fit_pca|k{k}"] = ({l: fn_pca_train}, "query")
                        named_patch[f"train_fit_pca_syn_std|k{k}"] = ({l: fn_pca_train_synstd}, "query")
                        named_patch[f"transductive_test_pooled_pca|k{k}"] = ({l: fn_pca_trans_oracle}, "query")

                    out_p = adapter.evaluate_interventions_on_table(t.X_train, t.y_train, {"te": t.X_test}, named_patch)
                    mc = clean_by_task[idx_t]
                    mm = evaluate_predictions(t.y_test, out_p["mean_train"]["te"])
                    denom = mm["nll"] - mc["nll"]

                    for k in ks:
                        m_sae = evaluate_predictions(t.y_test, out_p[f"sae_zero_shot|k{k}"]["te"])
                        m_sae_ad = evaluate_predictions(t.y_test, out_p[f"sae_train_std|k{k}"]["te"])
                        m_pca_tr = evaluate_predictions(t.y_test, out_p[f"train_fit_pca|k{k}"]["te"])
                        m_pca_syn = evaluate_predictions(t.y_test, out_p[f"train_fit_pca_syn_std|k{k}"]["te"])
                        m_pca_or = evaluate_predictions(t.y_test, out_p[f"transductive_test_pooled_pca|k{k}"]["te"])

                        def _lr(m_cur: dict[str, float]) -> float:
                            return round(1.0 - (m_cur["nll"] - mc["nll"]) / denom, 4) if denom >= 0.01 else float("nan")

                        local_patch.append(
                            {
                                "model": model_name,
                                "split_seed": s,
                                "layer": l,
                                "k": k,
                                "dataset": t.name,
                                "data_id": t.data_id,
                                "n_features": t.n_features,
                                "n_train": len(t.y_train),
                                "n_test": len(t.y_test),
                                "clean_auc": round(mc["auc"], 4),
                                "clean_nll": round(mc["nll"], 4),
                                "train_mean_ablate_auc": round(mm["auc"], 4),
                                "train_mean_ablate_nll": round(mm["nll"], 4),
                                "denom_nll_gap": round(denom, 4),
                                "sae_zero_shot_auc": round(m_sae["auc"], 4),
                                "sae_zero_shot_nll": round(m_sae["nll"], 4),
                                "sae_zero_shot_lr": _lr(m_sae),
                                "sae_train_std_auc": round(m_sae_ad["auc"], 4),
                                "sae_train_std_nll": round(m_sae_ad["nll"], 4),
                                "sae_train_std_lr": _lr(m_sae_ad),
                                "train_fit_pca_auc": round(m_pca_tr["auc"], 4),
                                "train_fit_pca_nll": round(m_pca_tr["nll"], 4),
                                "train_fit_pca_lr": _lr(m_pca_tr),
                                "train_fit_pca_syn_std_auc": round(m_pca_syn["auc"], 4),
                                "train_fit_pca_syn_std_nll": round(m_pca_syn["nll"], 4),
                                "train_fit_pca_syn_std_lr": _lr(m_pca_syn),
                                "transductive_test_pooled_pca_auc": round(m_pca_or["auc"], 4),
                                "transductive_test_pooled_pca_nll": round(m_pca_or["nll"], 4),
                                "transductive_test_pooled_pca_lr": _lr(m_pca_or),
                            }
                        )

            seed_part.write_text(json.dumps({"geom_rows": local_geom, "patch_rows": local_patch}, indent=2), encoding="utf-8")
            per_split_geom_rows.extend(local_geom)
            per_split_patch_rows.extend(local_patch)
            print(f"    Finished {model_name} seed={s} in {time.perf_counter() - t0_s:.1f}s", flush=True)

    per_dataset_agg_rows: list[dict[str, Any]] = []
    layer_summary_rows: list[dict[str, Any]] = []

    for model_name in ("tabpfn_v2", "tabicl_v2"):
        for l in ocfg["patch_layers"][model_name]:
            for k in ks:
                ds_means_for_layer: list[dict[str, Any]] = []
                for ds_name in expected_names:
                    sub = [
                        r
                        for r in per_split_patch_rows
                        if r["model"] == model_name and r["layer"] == l and r["k"] == k and r["dataset"] == ds_name
                    ]
                    assert len(sub) == len(split_seeds), (
                        f"Missing seed rows for {model_name} {l} k={k} {ds_name}: got {len(sub)}/{len(split_seeds)}"
                    )
                    c_nll = float(np.mean([r["clean_nll"] for r in sub]))
                    m_nll = float(np.mean([r["train_mean_ablate_nll"] for r in sub]))
                    dn = m_nll - c_nll
                    s_nll = float(np.mean([r["sae_zero_shot_nll"] for r in sub]))
                    p_nll = float(np.mean([r["train_fit_pca_nll"] for r in sub]))
                    ps_nll = float(np.mean([r["train_fit_pca_syn_std_nll"] for r in sub]))
                    or_nll = float(np.mean([r["transductive_test_pooled_pca_nll"] for r in sub]))
                    tr_sizes = [r["n_train"] for r in sub]
                    te_sizes = [r["n_test"] for r in sub]

                    agg_ds = {
                        "model": model_name,
                        "layer": l,
                        "k": k,
                        "dataset": ds_name,
                        "n_splits": len(sub),
                        "n_features": sub[0]["n_features"],
                        "n_train_min": int(min(tr_sizes)),
                        "n_train_max": int(max(tr_sizes)),
                        "n_test_min": int(min(te_sizes)),
                        "n_test_max": int(max(te_sizes)),
                        "clean_auc_mean": round(float(np.mean([r["clean_auc"] for r in sub])), 4),
                        "clean_auc_sd": round(float(np.std([r["clean_auc"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0, 4),
                        "clean_nll_mean": round(c_nll, 4),
                        "train_mean_nll_mean": round(m_nll, 4),
                        "sae_zero_shot_auc_mean": round(float(np.mean([r["sae_zero_shot_auc"] for r in sub])), 4),
                        "sae_zero_shot_auc_sd": round(float(np.std([r["sae_zero_shot_auc"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0, 4),
                        "sae_zero_shot_nll_mean": round(s_nll, 4),
                        "sae_zero_shot_lr": round(1.0 - (s_nll - c_nll) / dn, 4) if dn >= 0.01 else float("nan"),
                        "train_fit_pca_auc_mean": round(float(np.mean([r["train_fit_pca_auc"] for r in sub])), 4),
                        "train_fit_pca_auc_sd": round(float(np.std([r["train_fit_pca_auc"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0, 4),
                        "train_fit_pca_nll_mean": round(p_nll, 4),
                        "train_fit_pca_lr": round(1.0 - (p_nll - c_nll) / dn, 4) if dn >= 0.01 else float("nan"),
                        "train_fit_pca_syn_std_auc_mean": round(float(np.mean([r["train_fit_pca_syn_std_auc"] for r in sub])), 4),
                        "train_fit_pca_syn_std_lr": round(1.0 - (ps_nll - c_nll) / dn, 4) if dn >= 0.01 else float("nan"),
                        "transductive_oracle_pca_auc_mean": round(float(np.mean([r["transductive_test_pooled_pca_auc"] for r in sub])), 4),
                        "transductive_oracle_pca_lr": round(1.0 - (or_nll - c_nll) / dn, 4) if dn >= 0.01 else float("nan"),
                        "sae_denoising_lr_gt_1": int(dn >= 0.01 and s_nll < c_nll),
                    }
                    per_dataset_agg_rows.append(agg_ds)
                    ds_means_for_layer.append(agg_ds)

                s_aucs = np.array([r["sae_zero_shot_auc_mean"] for r in ds_means_for_layer])
                p_aucs = np.array([r["train_fit_pca_auc_mean"] for r in ds_means_for_layer])
                s_nlls = np.array([r["sae_zero_shot_nll_mean"] for r in ds_means_for_layer])
                p_nlls = np.array([r["train_fit_pca_nll_mean"] for r in ds_means_for_layer])
                valid_lr = [r for r in ds_means_for_layer if not np.isnan(r["sae_zero_shot_lr"]) and not np.isnan(r["train_fit_pca_lr"])]
                s_lrs = np.array([r["sae_zero_shot_lr"] for r in valid_lr])
                p_lrs = np.array([r["train_fit_pca_lr"] for r in valid_lr])

                c_pool = float(np.mean([r["clean_nll_mean"] for r in ds_means_for_layer]))
                m_pool = float(np.mean([r["train_mean_nll_mean"] for r in ds_means_for_layer]))
                dn_pool = m_pool - c_pool

                def _safe_w(a: np.ndarray, b: np.ndarray) -> float:
                    if len(a) < 3 or not np.any(np.abs(a - b) > 1e-12):
                        return 1.0
                    return round(float(wilcoxon(a, b).pvalue), 5)

                summary_l = {
                    "model": model_name,
                    "layer": l,
                    "k": k,
                    "n_datasets": len(ds_means_for_layer),
                    "n_splits_per_dataset": len(split_seeds),
                    "n_valid_lr_datasets": len(valid_lr),
                    "clean_auc_mean": round(float(np.mean([r["clean_auc_mean"] for r in ds_means_for_layer])), 4),
                    "sae_zero_shot_auc_mean": round(float(s_aucs.mean()), 4),
                    "train_fit_pca_auc_mean": round(float(p_aucs.mean()), 4),
                    "transductive_oracle_pca_auc_mean": round(float(np.mean([r["transductive_oracle_pca_auc_mean"] for r in ds_means_for_layer])), 4),
                    "sae_per_dataset_lr_mean": round(float(s_lrs.mean()), 4) if len(s_lrs) else float("nan"),
                    "sae_per_dataset_lr_median": round(float(np.median(s_lrs)), 4) if len(s_lrs) else float("nan"),
                    "train_fit_pca_per_dataset_lr_mean": round(float(p_lrs.mean()), 4) if len(p_lrs) else float("nan"),
                    "train_fit_pca_per_dataset_lr_median": round(float(np.median(p_lrs)), 4) if len(p_lrs) else float("nan"),
                    "sae_pooled_nll_lr": round(1.0 - (float(s_nlls.mean()) - c_pool) / dn_pool, 4) if dn_pool >= 0.01 else float("nan"),
                    "train_fit_pca_pooled_nll_lr": round(1.0 - (float(p_nlls.mean()) - c_pool) / dn_pool, 4) if dn_pool >= 0.01 else float("nan"),
                    "wilcoxon_sae_vs_train_pca_auc_p": _safe_w(s_aucs, p_aucs),
                    "wilcoxon_sae_vs_train_pca_nll_p": _safe_w(s_nlls, p_nlls),
                    "wilcoxon_sae_vs_train_pca_lr_p": _safe_w(s_lrs, p_lrs) if len(s_lrs) >= 3 else float("nan"),
                    "n_datasets_sae_lr_gt_1": int(sum(r["sae_denoising_lr_gt_1"] for r in ds_means_for_layer)),
                }
                layer_summary_rows.append(summary_l)
                print(
                    f"  [OpenML Summary] {model_name:9s} {l:7s} k={k:2d} | "
                    f"SAE AUC={summary_l['sae_zero_shot_auc_mean']:.4f} (medLR={summary_l['sae_per_dataset_lr_median']:.4f}) vs "
                    f"TrainFit-PCA AUC={summary_l['train_fit_pca_auc_mean']:.4f} (medLR={summary_l['train_fit_pca_per_dataset_lr_median']:.4f}) | "
                    f"p_auc={summary_l['wilcoxon_sae_vs_train_pca_auc_p']}, p_nll={summary_l['wilcoxon_sae_vs_train_pca_nll_p']}",
                    flush=True,
                )

    write_csv(per_split_geom_rows, rq4b_dir / "rq4b_v2_per_split_geometry.csv")
    write_csv(per_split_patch_rows, rq4b_dir / "rq4b_v2_per_split_patching.csv")
    write_csv(per_dataset_agg_rows, rq4b_dir / "rq4b_v2_per_dataset_5seed_mean.csv")
    write_csv(layer_summary_rows, rq4b_dir / "rq4b_v2_layer_summary.csv")

    all_seeds_sizes = {
        str(s): [
            {"name": t.name, "data_id": t.data_id, "n_raw_rows": t.n_raw_rows, "n_features": t.n_features, "n_train": len(t.y_train), "n_test": len(t.y_test)}
            for t in suites_by_seed[s]
        ]
        for s in split_seeds
    }

    payload = {
        "provenance": build_provenance(cfg, "rq4b", device),
        "protocol": {
            "max_train": max_train,
            "max_test": max_test,
            "n_expected_datasets": len(expected_names),
            "split_seeds": split_seeds,
            "train_oof_folds": n_folds,
            "categorical_encoding": "fit_strictly_on_full_task_X_train_per_seed_unseen_test_to_nan (X_test never touched)",
            "primary_fair_baseline": "train_fit_pca (4-fold out-of-fold query activations strictly within X_train)",
            "transductive_reference": "transductive_test_pooled_pca (pooled X_test across 12 datasets, upper-bound reference only)",
        },
        "datasets_seed0_sizes": all_seeds_sizes[str(split_seeds[0])],
        "datasets_all_seeds_sizes": all_seeds_sizes,
        "layer_summaries": layer_summary_rows,
        "per_dataset_5seed_means": per_dataset_agg_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [RQ4B SAVED] -> {out_json}", flush=True)
    return payload


# ==============================================================================
# CLI Entrypoint
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical Post-Audit v2 Rigorous Benchmark Pipeline")
    parser.add_argument("--config", type=str, default="configs/v2_rigorous.yaml")
    parser.add_argument("--stages", type=str, default="all", help="Comma-separated stages: rq1,rq2,rq3,rq4a,rq4b or all")
    parser.add_argument("--act_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--layer_filter", type=str, default=None, help="Optional comma-separated layer filter for RQ1 testing")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    act_dir = Path(args.act_dir or cfg["paths"]["activation_dir"])
    out_dir = Path(args.out_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Guard against accidentally resuming a full canonical run on top of a smoke-test `out_dir` (or vice versa)
    cfg_for_hash = {k: v for k, v in cfg.items() if k != "paths"}
    cfg_hash = hashlib.sha256(json.dumps(cfg_for_hash, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    lock_path = out_dir / "config_lock.json"
    if lock_path.exists() and not args.force:
        prev_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if prev_lock.get("config_sha256_16") != cfg_hash:
            raise RuntimeError(
                f"Config hash mismatch in {out_dir}: existing lock={prev_lock.get('config_sha256_16')} "
                f"(from {prev_lock.get('config_path')}) vs current={cfg_hash} ({args.config}). "
                "Use a fresh --out_dir or pass --force to overwrite."
            )
    lock_path.write_text(
        json.dumps({"config_sha256_16": cfg_hash, "config_path": str(args.config)}, indent=2),
        encoding="utf-8",
    )

    device = cfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    raw_stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    stages = ["rq1", "rq2", "rq3", "rq4a", "rq4b"] if "all" in raw_stages else raw_stages
    l_filt = {x.strip() for x in args.layer_filter.split(",") if x.strip()} if args.layer_filter else None

    t0 = time.perf_counter()
    if "rq1" in stages:
        run_stage_rq1(cfg, act_dir, out_dir, device, force=args.force, layer_filter=l_filt)
    if "rq2" in stages:
        run_stage_rq2(cfg, act_dir, out_dir, device, force=args.force)
    if "rq3" in stages:
        run_stage_rq3(cfg, act_dir, out_dir, device, force=args.force)
    if "rq4a" in stages:
        run_stage_rq4a(cfg, act_dir, out_dir, device, force=args.force)
    if "rq4b" in stages:
        run_stage_rq4b(cfg, out_dir, device, force=args.force)

    print(f"\n[v2 PIPELINE COMPLETE in {time.perf_counter() - t0:.1f}s] Stages={stages} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
