"""Milestone 3 — RQ3: Intrinsic Geometry (Effective Rank) & Cross-Architecture Universality.

Incorporates P0 audit fixes:
  1. Intrinsic Geometry per layer: Effective Rank (eRank, Roy & Vetterli), Participation Ratio (PR),
     and dims required for 90% / 95% / 99% variance — quantitatively testing the low-rank hypothesis.
  2. Linear CKA across all 5x5 layer pairs (TabPFN-v2 x TabICLv2).
  3. Full-active-dictionary MMC (no 256-unit variance truncation!) + Hungarian matching on top-correlated
     pairs + null row-permutation baseline (`null_mmc_sym`).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_intrinsic_geometry(X: np.ndarray) -> dict[str, float]:
    """Compute singular-value spectrum diagnostics for activation matrix X [N, d]."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True, dtype=np.float64)
    # Covariance eigenvalues == s^2 / N (much faster than full SVD when N >> d)
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    total = float(eigvals.sum()) + 1e-12
    p = eigvals / total
    p_pos = p[p > 1e-12]

    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    pr = float((eigvals.sum() ** 2) / (np.sum(eigvals**2) + 1e-12))
    cum = np.cumsum(p)
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    d99 = int(np.searchsorted(cum, 0.99) + 1)
    return {
        "d_model": int(X.shape[1]),
        "erank": round(erank, 2),
        "erank_ratio": round(erank / X.shape[1], 4),
        "participation_ratio": round(pr, 2),
        "dims_90pct": d90,
        "dims_95pct": d95,
        "dims_99pct": d99,
    }


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Fast Linear CKA between X [N, d1] and Y [N, d2]."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True, dtype=np.float64)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True, dtype=np.float64)
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = np.sum(XtY * XtY)
    den = np.sqrt(np.sum(XtX * XtX) * np.sum(YtY * YtY)) + 1e-12
    return round(float(num / den), 4)


def residualize_against_covariates(X: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Project out `[1, covariates]` via OLS from representation `X [N, d]`."""
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov[:, None]
    Z = np.concatenate([np.ones((len(X), 1), dtype=np.float64), cov], axis=1)
    Xf = X.astype(np.float64)
    beta, *_ = np.linalg.lstsq(Z, Xf, rcond=None)
    return Xf - Z @ beta


def residualized_linear_cka(X: np.ndarray, Y: np.ndarray, covariates: np.ndarray) -> float:
    """Linear CKA after removing shared 1D/low-D label or prediction-logit variance."""
    Xr = residualize_against_covariates(X, covariates)
    Yr = residualize_against_covariates(Y, covariates)
    return linear_cka(Xr, Yr)


def cross_correlation_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute abs Pearson correlation [M1, M2] between two representations on aligned rows."""
    n = A.shape[0]
    Ac = A.astype(np.float64) - A.mean(axis=0, keepdims=True, dtype=np.float64)
    Bc = B.astype(np.float64) - B.mean(axis=0, keepdims=True, dtype=np.float64)
    a_std = np.sqrt(np.maximum((Ac * Ac).mean(axis=0), 0.0)) + 1e-8
    b_std = np.sqrt(np.maximum((Bc * Bc).mean(axis=0), 0.0)) + 1e-8

    cov = (Ac.T @ Bc) / max(n, 1)
    corr = np.abs(cov / (a_std[:, None] * b_std[None, :]))
    return np.nan_to_num(corr, nan=0.0)


def _top_hungarian(C: np.ndarray, max_a: np.ndarray, max_b: np.ndarray, cap: int) -> float:
    sub_a = np.argsort(max_a)[::-1][: min(cap, len(max_a))]
    sub_b = np.argsort(max_b)[::-1][: min(cap, len(max_b))]
    C_sub = C[np.ix_(sub_a, sub_b)]
    row_ind, col_ind = linear_sum_assignment(-C_sub)
    return float(C_sub[row_ind, col_ind].mean())


def feature_universality_metrics(
    A: np.ndarray,
    B: np.ndarray,
    hungarian_cap: int = 256,
    seed: int = 42,
    n_permutations: int = 200,
    n_hungarian_perms: int = 100,
) -> dict[str, Any]:
    """Full-active-dictionary MMC + Hungarian matching + multi-permutation null baselines."""
    a_idx = np.where(A.var(axis=0) > 1e-8)[0]
    b_idx = np.where(B.var(axis=0) > 1e-8)[0]
    if len(a_idx) == 0 or len(b_idx) == 0:
        return {
            "n_active_a": 0,
            "n_active_b": 0,
            "mmc_sym": 0.0,
            "null_mmc_sym": 0.0,
            "null_mmc_std": 0.0,
            "null_mmc_ci95": [0.0, 0.0],
            "excess_mmc": 0.0,
            "hungarian_corr": 0.0,
            "null_hungarian_corr": 0.0,
            "null_hungarian_std": 0.0,
            "excess_hungarian": 0.0,
            "frac_gt_05": 0.0,
            "frac_gt_07": 0.0,
        }

    A_act = A[:, a_idx]
    B_act = B[:, b_idx]

    # Pre-normalize centered columns once so each permutation is a single BLAS matmul!
    n = A_act.shape[0]
    An = A_act.astype(np.float64) - A_act.mean(axis=0, keepdims=True, dtype=np.float64)
    An /= np.sqrt(np.maximum((An * An).mean(axis=0, keepdims=True), 0.0)) + 1e-8
    Bn = B_act.astype(np.float64) - B_act.mean(axis=0, keepdims=True, dtype=np.float64)
    Bn /= np.sqrt(np.maximum((Bn * Bn).mean(axis=0, keepdims=True), 0.0)) + 1e-8

    C = np.nan_to_num(np.abs((An.T @ Bn) / max(n, 1)), nan=0.0)
    max_a = C.max(axis=1)
    max_b = C.max(axis=0)
    mmc_sym = 0.5 * (float(max_a.mean()) + float(max_b.mean()))
    hungarian = _top_hungarian(C, max_a, max_b, hungarian_cap)

    # Repeated row-permutation null controls (both MMC and top-subset Hungarian selection!)
    rng = np.random.default_rng(seed)
    n_p = max(1, int(n_permutations))
    n_hp = min(n_p, max(1, int(n_hungarian_perms)))
    null_mmcs: list[float] = []
    null_hungs: list[float] = []
    for pidx in range(n_p):
        perm = rng.permutation(n)
        C_null = np.nan_to_num(np.abs((An.T @ Bn[perm]) / max(n, 1)), nan=0.0)
        ma_n = C_null.max(axis=1)
        mb_n = C_null.max(axis=0)
        null_mmcs.append(0.5 * (float(ma_n.mean()) + float(mb_n.mean())))
        if pidx < n_hp:
            null_hungs.append(_top_hungarian(C_null, ma_n, mb_n, hungarian_cap))

    null_mmc_mean = float(np.mean(null_mmcs))
    null_mmc_std = float(np.std(null_mmcs, ddof=1)) if len(null_mmcs) > 1 else 0.0
    null_hung_mean = float(np.mean(null_hungs))
    null_hung_std = float(np.std(null_hungs, ddof=1)) if len(null_hungs) > 1 else 0.0

    return {
        "n_active_a": int(len(a_idx)),
        "n_active_b": int(len(b_idx)),
        "n_permutations": n_p,
        "mmc_a_to_b": round(float(max_a.mean()), 4),
        "mmc_b_to_a": round(float(max_b.mean()), 4),
        "mmc_sym": round(mmc_sym, 4),
        "null_mmc_sym": round(null_mmc_mean, 4),
        "null_mmc_std": round(null_mmc_std, 4),
        "null_mmc_ci95": [
            round(float(np.percentile(null_mmcs, 2.5)), 4),
            round(float(np.percentile(null_mmcs, 97.5)), 4),
        ],
        "excess_mmc": round(mmc_sym - null_mmc_mean, 4),
        "hungarian_corr": round(hungarian, 4),
        "null_hungarian_corr": round(null_hung_mean, 4),
        "null_hungarian_std": round(null_hung_std, 4),
        "excess_hungarian": round(hungarian - null_hung_mean, 4),
        "frac_gt_05": round(float(0.5 * ((max_a > 0.5).mean() + (max_b > 0.5).mean())), 4),
        "frac_gt_07": round(float(0.5 * ((max_a > 0.7).mean() + (max_b > 0.7).mean())), 4),
    }
