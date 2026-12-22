"""Real-world OpenML-CC18 binary tabular dataset loader (cached strictly inside project .cache/openml)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.env import configure_local_caches

# 12 diverse OpenML-CC18 binary classification datasets spanning 4 to 60+ features,
# numeric + categorical + real missingness (all compact & fast to download).
OPENML_CC18_BINARY = [
    ("credit-g", 31),
    ("diabetes", 37),
    ("spambase", 44),
    ("tic-tac-toe", 50),
    ("ionosphere", 59),
    ("sonar", 40),
    ("wdbc", 1510),
    ("kc1", 1067),
    ("pc1", 1068),
    ("pc3", 1050),
    ("blood-transfusion", 1464),
    ("qsar-biodeg", 1494),
]


@dataclass
class RealTabularTask:
    name: str
    data_id: int
    n_features: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    split_seed: int = 42
    n_raw_rows: int = 0


def preprocess_train_test_frames(
    df_train: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Fit categorical ordinal mappings strictly on `df_train`; map unseen `df_test` categories to NaN."""
    tr_cols: list[np.ndarray] = []
    te_cols: list[np.ndarray] = []
    for col in df_train.columns:
        s_tr = df_train[col]
        s_te = df_test[col]
        if pd.api.types.is_numeric_dtype(s_tr):
            v_tr = pd.to_numeric(s_tr, errors="coerce").to_numpy(dtype=np.float32, copy=True)
            v_te = pd.to_numeric(s_te, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        else:
            # Fit deterministic sorted category vocabulary strictly on non-null train values
            tr_obj = s_tr.astype("object")
            te_obj = s_te.astype("object")
            valid_tr = sorted({str(v) for v in tr_obj.dropna().tolist()})
            vocab = {cat: float(idx) for idx, cat in enumerate(valid_tr)}
            v_tr = np.array(
                [np.nan if pd.isna(v) else vocab.get(str(v), np.nan) for v in tr_obj.tolist()],
                dtype=np.float32,
            )
            v_te = np.array(
                [np.nan if pd.isna(v) else vocab.get(str(v), np.nan) for v in te_obj.tolist()],
                dtype=np.float32,
            )
        tr_cols.append(v_tr[:, None])
        te_cols.append(v_te[:, None])
    return (
        np.concatenate(tr_cols, axis=1).astype(np.float32),
        np.concatenate(te_cols, axis=1).astype(np.float32),
    )


def build_train_oof_query_folds(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_folds: int = 4,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build K stratified (X_ctx, y_ctx, X_pseudo_query) splits strictly within `(X_train, y_train)`.

    Allows extracting pure query-stream activations (without ground-truth label tokens fused)
    while maintaining 100% zero leakage from `X_test`.
    """
    min_class = int(np.bincount(y_train.astype(np.int64)).min())
    k_eff = max(2, min(n_folds, min_class))
    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ctx_idx, qry_idx in skf.split(X_train, y_train):
        folds.append((X_train[ctx_idx], y_train[ctx_idx], X_train[qry_idx]))
    return folds


def split_and_preprocess_openml_frame(
    df_raw: pd.DataFrame,
    y_codes: np.ndarray,
    max_train: int = 512,
    max_test: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Deterministically stratify-split, strictly cap `<= max_train` / `<= max_test`, and train-fit preprocess."""
    valid = y_codes >= 0
    df_valid = df_raw.loc[valid].reset_index(drop=True)
    y_raw = y_codes[valid].astype(np.int64)
    if len(np.unique(y_raw)) != 2:
        raise ValueError(f"Expected binary target, found classes: {np.unique(y_raw)}")

    n_raw = int(len(y_raw))
    # 1. Split off stratified test set FIRST, strictly <= max_test (reserving >= 16 rows for train)
    n_te = min(max_test, max(16, int(round(0.25 * n_raw))))
    n_te = min(n_te, max(2, n_raw - 16))
    idx_all = np.arange(n_raw)
    idx_pool, idx_te, y_pool, y_te = train_test_split(
        idx_all, y_raw, test_size=n_te, stratify=y_raw, random_state=seed
    )

    # 2. Cap training pool strictly <= max_train with stratification
    if len(idx_pool) > max_train:
        idx_tr, _, y_tr, _ = train_test_split(
            idx_pool, y_pool, train_size=max_train, stratify=y_pool, random_state=seed
        )
    else:
        idx_tr, y_tr = idx_pool, y_pool

    assert len(y_tr) <= max_train, f"Train cap violated: {len(y_tr)} > {max_train}"
    assert len(y_te) <= max_test, f"Test cap violated: {len(y_te)} > {max_test}"

    # 3. Fit preprocessing strictly on df_train
    X_tr, X_te = preprocess_train_test_frames(
        df_valid.iloc[idx_tr].reset_index(drop=True),
        df_valid.iloc[idx_te].reset_index(drop=True),
    )
    return X_tr, y_tr, X_te, y_te, n_raw


def load_openml_suite(
    max_train: int = 512,
    max_test: int = 128,
    seed: int = 42,
    dataset_list: list[tuple[str, int]] | None = None,
    verbose: bool = True,
    strict: bool = False,
) -> list[RealTabularTask]:
    cache_root = configure_local_caches()
    data_home = str(cache_root / "openml")
    Path(data_home).mkdir(parents=True, exist_ok=True)

    target_list = dataset_list or OPENML_CC18_BINARY
    tasks: list[RealTabularTask] = []
    for name, did in target_list:
        try:
            ds = fetch_openml(data_id=did, as_frame=True, data_home=data_home)
            y_codes = pd.Categorical(ds.target).codes.astype(np.int64)
            X_tr, y_tr, X_te, y_te, n_raw = split_and_preprocess_openml_frame(
                ds.data, y_codes, max_train=max_train, max_test=max_test, seed=seed
            )
            tasks.append(
                RealTabularTask(
                    name=name,
                    data_id=did,
                    n_features=int(X_tr.shape[1]),
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    split_seed=seed,
                    n_raw_rows=n_raw,
                )
            )
            if verbose:
                print(
                    f"  [OpenML] Loaded {name:18s} (id={did:4d}, seed={seed}) | "
                    f"d_feat={X_tr.shape[1]:3d} | tr={len(y_tr):3d} (<= {max_train}), te={len(y_te):3d} (<= {max_test})",
                    flush=True,
                )
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Failed loading mandatory OpenML dataset '{name}' (id={did}, seed={seed}): {exc}") from exc
            print(f"  [OpenML WARN] Skipped {name} (id={did}): {exc}", flush=True)

    if strict and len(tasks) != len(target_list):
        raise RuntimeError(f"Expected {len(target_list)} OpenML datasets, loaded only {len(tasks)}")
    return tasks
