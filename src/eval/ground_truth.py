"""Ground-truth structural recovery metrics (RQ1) following SAEBench (2503.09532) & Sanity Checks (2602.14111).

Fast, vectorized, leak-free implementation:
  - Computes the full [n_attrs, n_units] Pearson correlation matrix in ONE vectorized BLAS matmul
    (eliminating 60x redundant 840 MB array copies per SAE run).
  - Evaluates k-sparse probing AUROC for k in {1, 2, 5} (top-k selected strictly on train split,
    L2 LogisticRegression fitted on up to `max_probe_train` rows, scored on full held-out eval split).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _correlation_matrix(rep_train: np.ndarray, Y_train: np.ndarray) -> np.ndarray:
    """Compute abs Pearson correlation [n_attrs, n_units] in a single BLAS matmul."""
    # Center without copying huge arrays multiple times
    n = rep_train.shape[0]
    r_mean = rep_train.mean(axis=0, dtype=np.float64)
    # Var = E[x^2] - E[x]^2 (avoids allocating a second [N, M] centered copy!)
    r_sq_mean = np.einsum("ij,ij->j", rep_train, rep_train, dtype=np.float64) / n
    r_std = np.sqrt(np.maximum(r_sq_mean - r_mean * r_mean, 0.0)) + 1e-8

    Y_f = Y_train.astype(np.float64)
    y_mean = Y_f.mean(axis=1, keepdims=True)
    Y_c = Y_f - y_mean
    y_std = np.sqrt(np.maximum((Y_c * Y_c).mean(axis=1, keepdims=True), 0.0)) + 1e-8

    # (Y_c @ rep_train) / n == cov(Y, rep) because Y_c is zero-mean!
    cov = (Y_c @ rep_train.astype(np.float64, copy=False)) / n
    corrs = np.abs(cov / (y_std * r_std[None, :]))
    return np.nan_to_num(corrs, nan=0.0)


def vectorized_weighted_auroc(
    y_eval: np.ndarray,
    scores_eval: np.ndarray,
    row_table_inv: np.ndarray,
    table_weights: np.ndarray,  # [B, T] float64 multiplicity matrix
) -> np.ndarray:
    """Exact tie-aware Mann-Whitney U AUROC across `B` cluster-bootstrap replicates in one C `reduceat` pass.

    Matches `sklearn.metrics.roc_auc_score` on resampled table blocks to < 1e-12 while running ~250x faster.
    """
    y_f = np.asarray(y_eval, dtype=np.float64)
    s_f = np.asarray(scores_eval, dtype=np.float64)
    order = np.argsort(s_f, kind="mergesort")
    s_sorted = s_f[order]
    y_sorted = y_f[order]
    t_sorted = row_table_inv[order]

    # Collapse tied score values into unique strictly increasing bins so mid-rank tie handling is 100% exact
    group_starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    w_rows = table_weights[:, t_sorted]  # [B, N]
    pos_rows = w_rows * y_sorted[None, :]
    neg_rows = w_rows * (1.0 - y_sorted[None, :])

    p_bins = np.add.reduceat(pos_rows, group_starts, axis=1)  # [B, U]
    q_bins = np.add.reduceat(neg_rows, group_starts, axis=1)  # [B, U]
    q_less = np.cumsum(q_bins, axis=1) - q_bins

    num = np.sum(p_bins * (q_less + 0.5 * q_bins), axis=1)
    den = np.sum(p_bins, axis=1) * np.sum(q_bins, axis=1)
    out = np.full(table_weights.shape[0], np.nan, dtype=np.float64)
    valid = den > 0.0
    out[valid] = num[valid] / den[valid]
    return out


def _sample_table_weight_matrix(n_tables: int, n_bootstrap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n_tables, size=(n_bootstrap, n_tables))
    w = np.zeros((n_bootstrap, n_tables), dtype=np.float64)
    rows = np.arange(n_bootstrap)[:, None]
    np.add.at(w, (rows, sampled), 1.0)
    return w


def table_cluster_bootstrap_auroc_ci(
    y_eval: np.ndarray,
    scores_eval: np.ndarray,
    eval_table_ids: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Cluster-bootstrap 95% CI resampling held-out `table_id` blocks (exact vectorized Mann-Whitney)."""
    uniq_t, inv = np.unique(eval_table_ids, return_inverse=True)
    n_tables = len(uniq_t)
    if n_tables < 4 or len(np.unique(y_eval)) < 2:
        return (float("nan"), float("nan"))

    w_mat = _sample_table_weight_matrix(n_tables, n_bootstrap, seed)
    boot_aucs = vectorized_weighted_auroc(y_eval, scores_eval, inv, w_mat)
    boot_aucs = boot_aucs[~np.isnan(boot_aucs)]
    if len(boot_aucs) == 0:
        return (float("nan"), float("nan"))
    return (
        round(float(np.percentile(boot_aucs, 2.5)), 4),
        round(float(np.percentile(boot_aucs, 97.5)), 4),
    )


def evaluate_gt_recovery_split(
    reps_train: dict[str, np.ndarray],
    reps_eval: dict[str, np.ndarray],
    gt_train: dict[str, np.ndarray],
    gt_eval: dict[str, np.ndarray],
    ks: tuple[int, ...] = (1, 2, 5),
    max_probe_train: int = 8000,
    seed: int = 42,
    eval_table_ids: np.ndarray | None = None,
    n_bootstrap: int = 0,
) -> dict[str, dict[str, Any]]:
    """Leak-free, vectorized k-sparse probing evaluation across all representations and GT attributes."""
    attr_names = list(gt_eval.keys())
    Y_tr_mat = np.stack([gt_train[a] for a in attr_names], axis=0)  # [A, N_tr]
    n_tr = Y_tr_mat.shape[1]

    # Deterministic subsample for LogisticRegression fitting when N_tr is large
    if n_tr > max_probe_train:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(n_tr, size=max_probe_train, replace=False)
    else:
        sub_idx = None

    # Precompute shared table-cluster bootstrap weight matrix ONCE across all reps/attrs (Audit B2 speedup!)
    if eval_table_ids is not None and n_bootstrap > 0:
        uniq_t, row_table_inv = np.unique(eval_table_ids, return_inverse=True)
        n_tables = len(uniq_t)
        shared_w_mat = _sample_table_weight_matrix(n_tables, n_bootstrap, seed + 1000) if n_tables >= 4 else None
    else:
        row_table_inv = None
        shared_w_mat = None

    max_k = max(ks)
    summary: dict[str, dict[str, Any]] = {}

    for rep_name in reps_eval:
        r_tr = reps_train[rep_name]
        r_ev = reps_eval[rep_name]
        corrs = _correlation_matrix(r_tr, Y_tr_mat)  # [A, M]
        k_cap = min(max_k, r_tr.shape[1])

        rep_out: dict[str, Any] = {f"k{k}": {} for k in ks}
        aucs_by_k: dict[int, list[float]] = {k: [] for k in ks}
        boot_curves_by_k: dict[int, list[np.ndarray]] = {k: [] for k in ks}

        for ai, attr_name in enumerate(attr_names):
            y_tr = gt_train[attr_name]
            y_ev = gt_eval[attr_name]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_ev)) < 2:
                for k in ks:
                    rep_out[f"k{k}"][attr_name] = {"auroc": float("nan"), "units": []}
                continue

            row_corr = corrs[ai]
            top_cand = np.argpartition(row_corr, -k_cap)[-k_cap:]
            top_sorted = top_cand[np.argsort(row_corr[top_cand])[::-1]]

            for k in ks:
                idx = top_sorted[: min(k, len(top_sorted))]
                if k == 1:
                    col_ev = r_ev[:, idx[0]]
                    if np.std(col_ev) < 1e-10:
                        auc_ev = 0.5
                        ev_scores = np.zeros_like(col_ev, dtype=np.float64)
                    else:
                        col_tr = r_tr[sub_idx, idx[0]] if sub_idx is not None else r_tr[:, idx[0]]
                        y_tr_s = y_tr[sub_idx] if sub_idx is not None else y_tr
                        sign = 1.0 if float(roc_auc_score(y_tr_s, col_tr)) >= 0.5 else -1.0
                        ev_scores = (sign * col_ev).astype(np.float64)
                        auc_ev = float(roc_auc_score(y_ev, ev_scores))
                else:
                    X_tr = r_tr[sub_idx][:, idx] if sub_idx is not None else r_tr[:, idx]
                    y_tr_s = y_tr[sub_idx] if sub_idx is not None else y_tr
                    X_ev = r_ev[:, idx]
                    mu = X_tr.mean(axis=0, keepdims=True)
                    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
                    clf = LogisticRegression(C=1.0, max_iter=200, tol=1e-3, solver="lbfgs")
                    clf.fit((X_tr - mu) / sd, y_tr_s)
                    probs = clf.predict_proba((X_ev - mu) / sd)[:, 1]
                    ev_scores = probs.astype(np.float64)
                    auc_ev = float(roc_auc_score(y_ev, ev_scores))

                auc_r = round(auc_ev, 4)
                entry: dict[str, Any] = {"auroc": auc_r, "units": [int(i) for i in idx]}
                if shared_w_mat is not None and row_table_inv is not None:
                    b_curve = vectorized_weighted_auroc(y_ev, ev_scores, row_table_inv, shared_w_mat)
                    b_valid = b_curve[~np.isnan(b_curve)]
                    if len(b_valid) > 0:
                        entry["ci95"] = [
                            round(float(np.percentile(b_valid, 2.5)), 4),
                            round(float(np.percentile(b_valid, 97.5)), 4),
                        ]
                    boot_curves_by_k[k].append(b_curve)
                rep_out[f"k{k}"][attr_name] = entry
                aucs_by_k[k].append(auc_r)

        for k in ks:
            rep_out[f"k{k}"]["mean_auroc"] = round(float(np.mean(aucs_by_k[k])), 4) if aucs_by_k[k] else float("nan")
            if boot_curves_by_k[k]:
                mat_b = np.vstack(boot_curves_by_k[k])  # [A_valid, B]
                macro_boots = np.nanmean(mat_b, axis=0)
                macro_boots = macro_boots[~np.isnan(macro_boots)]
                if len(macro_boots) > 0:
                    rep_out[f"k{k}"]["mean_auroc_ci95"] = [
                        round(float(np.percentile(macro_boots, 2.5)), 4),
                        round(float(np.percentile(macro_boots, 97.5)), 4),
                    ]
        summary[rep_name] = rep_out

    return summary


# DEPRECATED (MVP smoke-test only — evaluates in-sample single-unit AUROC without train/eval split;
# NEVER used in paper or benchmark scripts; use `evaluate_gt_recovery_split` instead).
def best_single_unit_auroc(rep: np.ndarray, y_bin: np.ndarray) -> tuple[float, int]:
    if len(np.unique(y_bin)) < 2:
        return float("nan"), -1
    corrs = _correlation_matrix(rep, y_bin[None, :])[0]
    top_k = min(32, rep.shape[1])
    idx = np.argpartition(corrs, -top_k)[-top_k:]
    best_auc = 0.5
    best_idx = int(idx[0])
    for i in idx:
        col = rep[:, i]
        if np.std(col) < 1e-10:
            continue
        auc = float(roc_auc_score(y_bin, col))
        auc = max(auc, 1.0 - auc)
        if auc > best_auc:
            best_auc = auc
            best_idx = int(i)
    return round(best_auc, 4), best_idx


def evaluate_gt_recovery(
    representations: dict[str, np.ndarray],
    gt_labels: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for rep_name, rep in representations.items():
        per_attr: dict[str, Any] = {}
        aucs = []
        for attr_name, y_bin in gt_labels.items():
            auc, idx = best_single_unit_auroc(rep, y_bin)
            per_attr[attr_name] = {"auroc": auc, "best_unit": idx}
            if not np.isnan(auc):
                aucs.append(auc)
        per_attr["mean_auroc"] = round(float(np.mean(aucs)), 4) if aucs else float("nan")
        summary[rep_name] = per_attr
    return summary
