"""Controlled Synthetic Tabular SCM Suite with Ground-Truth Structural Labels.

Generates small tabular classification tasks with exact, known generative ground truth
across 5 structural axes (from literature synthesis Section E):
  1. Function regime: linear / polynomial / tree-step / xor-interaction
  2. Column role: causal informative vs. redundant correlated vs. pure noise
  3. Missingness: MCAR missing rate (0.0 vs. 0.15-0.30)
  4. Outliers: injected heavy-tailed corruptions
  5. Spurious correlation (Entangled by Design, arXiv:2607.25532):
     train context has spurious correlation rho_s with label Y,
     while OOD query flips/removes spurious correlation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class TableGroundTruth:
    table_id: int
    seed: int
    regime: str                  # "linear" | "poly" | "tree" | "xor"
    n_train: int
    n_test: int
    n_features: int
    n_causal: int
    n_redundant: int
    n_noise: int
    has_missing: int             # 0 or 1
    missing_rate: float
    has_outliers: int            # 0 or 1
    outlier_rate: float
    has_spurious: int            # 0 or 1
    spurious_rho: float          # in-context correlation of spurious col with Y
    noise_std: float
    class_imbalance: float       # fraction of class 1 in train
    # Column-level masks (length n_features)
    col_roles: list[str]         # "causal" | "redundant" | "noise" | "spurious"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SyntheticTable:
    X_train: np.ndarray          # [n_train, n_features], float32
    y_train: np.ndarray          # [n_train], int64 (0/1)
    X_test_id: np.ndarray        # [n_test, n_features], float32
    y_test_id: np.ndarray        # [n_test], int64
    X_test_ood: np.ndarray | None  # [n_test, n_features] if has_spurious else None
    y_test_ood: np.ndarray | None  # [n_test] if has_spurious else None
    gt: TableGroundTruth


def _compute_latent_score(X_causal: np.ndarray, regime: str, rng: np.random.Generator) -> np.ndarray:
    """Compute noiseless target score f(X_causal) for a given functional regime."""
    n, k = X_causal.shape
    w = rng.normal(0.0, 1.0, size=k)
    w = w / (np.linalg.norm(w) + 1e-8)

    if regime == "linear":
        score = X_causal @ w
    elif regime == "poly":
        lin = X_causal @ w
        quad = (X_causal[:, 0] ** 2 - 1.0) + 0.7 * (X_causal[:, 0] * X_causal[:, min(1, k - 1)])
        score = 0.4 * lin + 0.9 * quad
    elif regime == "tree":
        t0 = rng.uniform(-0.5, 0.5)
        t1 = rng.uniform(-0.5, 0.5)
        c0 = X_causal[:, 0] > t0
        c1 = X_causal[:, min(1, k - 1)] > t1
        score = np.where(c0 & c1, 1.5, np.where(c0 | c1, 0.2, -1.5))
        if k >= 3:
            score = score + 0.8 * (X_causal[:, 2] > 0.0).astype(float) - 0.4
    elif regime == "xor":
        x0 = X_causal[:, 0]
        x1 = X_causal[:, min(1, k - 1)]
        score = np.sign(x0 * x1) * np.sqrt(np.abs(x0 * x1) + 0.1)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    score = (score - score.mean()) / (score.std() + 1e-8)
    return score


def generate_synthetic_table(
    table_id: int,
    seed: int,
    n_train: int = 128,
    n_test: int = 32,
    n_features: int = 10,
    regime: str | None = None,
    force_missing: bool | None = None,
    force_outliers: bool | None = None,
    force_spurious: bool | None = None,
    spurious_rho: float | None = None,
) -> SyntheticTable:
    """Generate one synthetic binary classification table with exact ground-truth labels."""
    rng = np.random.default_rng(seed)

    regimes = ["linear", "poly", "tree", "xor"]
    regime = regime or str(rng.choice(regimes))

    has_spurious = int(rng.random() < 0.4) if force_spurious is None else int(force_spurious)
    has_missing = int(rng.random() < 0.35) if force_missing is None else int(force_missing)
    has_outliers = int(rng.random() < 0.35) if force_outliers is None else int(force_outliers)

    n_causal = int(rng.integers(2, min(5, n_features - has_spurious)))
    n_redundant = int(rng.integers(0, max(1, min(3, n_features - n_causal - has_spurious))))
    n_noise = n_features - n_causal - n_redundant - has_spurious

    n_total = n_train + n_test
    X_causal = rng.normal(0.0, 1.0, size=(n_total, n_causal))

    noise_std = float(rng.choice([0.1, 0.3, 0.6]))
    score = _compute_latent_score(X_causal, regime, rng)
    noisy_score = score + rng.normal(0.0, noise_std, size=n_total)

    # Optional class imbalance shift
    threshold = float(rng.choice([0.0, 0.0, -0.5, 0.5]))
    y_all = (noisy_score > threshold).astype(np.int64)
    # Guard against degenerate single-class train split
    if len(np.unique(y_all[:n_train])) < 2:
        threshold = float(np.median(noisy_score[:n_train]))
        y_all = (noisy_score > threshold).astype(np.int64)

    cols = [X_causal]
    col_roles = ["causal"] * n_causal

    if n_redundant > 0:
        W_red = rng.normal(0.0, 1.0, size=(n_causal, n_redundant))
        W_red /= np.linalg.norm(W_red, axis=0, keepdims=True) + 1e-8
        X_red = X_causal @ W_red + rng.normal(0.0, 0.2, size=(n_total, n_redundant))
        cols.append(X_red)
        col_roles.extend(["redundant"] * n_redundant)

    if n_noise > 0:
        X_noise = rng.normal(0.0, 1.0, size=(n_total, n_noise))
        cols.append(X_noise)
        col_roles.extend(["noise"] * n_noise)

    rho = 0.0
    eps_s = None
    if has_spurious:
        rho = float(spurious_rho if spurious_rho is not None else rng.uniform(0.75, 0.95))
        y_signed = 2.0 * y_all - 1.0
        eps_s = rng.normal(0.0, 1.0, size=n_total)
        X_spur = rho * y_signed + np.sqrt(max(1e-6, 1.0 - rho**2)) * eps_s
        cols.append(X_spur[:, None])
        col_roles.append("spurious")

    X_all = np.concatenate(cols, axis=1).astype(np.float32)

    # Shuffle column order so column role is never tied to fixed index
    perm = rng.permutation(n_features)
    X_all = X_all[:, perm]
    col_roles = [col_roles[i] for i in perm]

    # Build strict matched counterfactual OOD test BEFORE corruptions, reusing exact eps_s[n_train:]
    X_ood = None
    y_ood = None
    if has_spurious and eps_s is not None:
        spur_idx = col_roles.index("spurious")
        X_ood = X_all[n_train:].copy()
        y_ood = y_all[n_train:].copy()
        y_signed_test = 2.0 * y_ood - 1.0
        X_ood[:, spur_idx] = (
            -rho * y_signed_test + np.sqrt(max(1e-6, 1.0 - rho**2)) * eps_s[n_train:]
        ).astype(np.float32)

    missing_rate = 0.0
    if has_missing:
        missing_rate = float(rng.uniform(0.10, 0.25))
        miss_mask = rng.random(X_all.shape) < missing_rate
        X_all = X_all.copy()
        X_all[miss_mask] = np.nan
        if X_ood is not None:
            X_ood[miss_mask[n_train:]] = np.nan

    outlier_rate = 0.0
    if has_outliers:
        outlier_rate = float(rng.uniform(0.03, 0.08))
        out_mask = rng.random(X_all.shape) < outlier_rate
        spikes = rng.choice([-1.0, 1.0], size=X_all.shape) * rng.uniform(6.0, 12.0, size=X_all.shape)
        X_all = X_all.copy()
        valid = ~np.isnan(X_all)
        X_all[out_mask & valid] += spikes[out_mask & valid].astype(np.float32)
        if X_ood is not None:
            valid_ood = ~np.isnan(X_ood)
            X_ood[out_mask[n_train:] & valid_ood] += spikes[n_train:][out_mask[n_train:] & valid_ood].astype(np.float32)

    gt = TableGroundTruth(
        table_id=table_id,
        seed=seed,
        regime=regime,
        n_train=n_train,
        n_test=n_test,
        n_features=n_features,
        n_causal=n_causal,
        n_redundant=n_redundant,
        n_noise=n_noise,
        has_missing=has_missing,
        missing_rate=round(missing_rate, 3),
        has_outliers=has_outliers,
        outlier_rate=round(outlier_rate, 3),
        has_spurious=has_spurious,
        spurious_rho=round(rho, 3),
        noise_std=noise_std,
        class_imbalance=round(float(y_all[:n_train].mean()), 3),
        col_roles=col_roles,
    )

    return SyntheticTable(
        X_train=X_all[:n_train],
        y_train=y_all[:n_train],
        X_test_id=X_all[n_train:],
        y_test_id=y_all[n_train:],
        X_test_ood=X_ood,
        y_test_ood=y_ood,
        gt=gt,
    )


def generate_suite(
    n_tables: int = 200,
    base_seed: int = 42,
    n_train: int = 128,
    n_test: int = 32,
    n_features: int = 10,
) -> list[SyntheticTable]:
    """Generate a balanced suite of synthetic SCM tables."""
    regimes = ["linear", "poly", "tree", "xor"]
    tables = []
    for i in range(n_tables):
        tables.append(
            generate_synthetic_table(
                table_id=i,
                seed=base_seed + i,
                n_train=n_train,
                n_test=n_test,
                n_features=n_features,
                regime=regimes[i % len(regimes)],
            )
        )
    return tables
