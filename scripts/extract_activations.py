"""Milestone 2 — Step A: Extract & cache TabPFN-v2 and TabICLv2 activations to disk / Google Drive.

Saves compact float16 activation tensors per (model, layer) + rich table-level & row-level
ground-truth labels (`metadata.npz`), with automatic resume if a model is already cached.

Usage:
  python scripts/extract_activations.py --config configs/rq1_colab.yaml --out_dir /content/drive/.../activations/rq1_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.data.synthetic_scm import SyntheticTable, generate_suite
from src.env import configure_local_caches
from src.hooks.base import BaseTFMAdapter
from src.hooks.tabicl_v2 import TabICLv2Adapter
from src.hooks.tabpfn_v2 import TabPFNv2Adapter


def build_metadata(tables: list[SyntheticTable]) -> dict[str, np.ndarray]:
    """Build aligned table-level and row-level binary ground-truth labels for every query row."""
    table_ids = []
    is_linear, is_poly, is_tree, is_xor = [], [], [], []
    has_missing, has_outliers, has_spurious = [], [], []
    row_has_missing, row_has_outlier, row_y_true = [], [], []

    for tbl in tables:
        g = tbl.gt
        n_q = tbl.X_test_id.shape[0]
        table_ids.extend([g.table_id] * n_q)
        is_linear.extend([int(g.regime == "linear")] * n_q)
        is_poly.extend([int(g.regime == "poly")] * n_q)
        is_tree.extend([int(g.regime == "tree")] * n_q)
        is_xor.extend([int(g.regime == "xor")] * n_q)
        has_missing.extend([g.has_missing] * n_q)
        has_outliers.extend([g.has_outliers] * n_q)
        has_spurious.extend([g.has_spurious] * n_q)

        # Row-level labels (fine-grained!)
        row_miss = np.isnan(tbl.X_test_id).any(axis=1).astype(np.int64)
        row_out = (np.nan_to_num(np.abs(tbl.X_test_id), nan=0.0) > 4.5).any(axis=1).astype(np.int64)
        row_has_missing.append(row_miss)
        row_has_outlier.append(row_out)
        row_y_true.append(tbl.y_test_id.astype(np.int64))

    return {
        "table_id": np.asarray(table_ids, dtype=np.int64),
        "is_linear": np.asarray(is_linear, dtype=np.int64),
        "is_poly": np.asarray(is_poly, dtype=np.int64),
        "is_tree": np.asarray(is_tree, dtype=np.int64),
        "is_xor": np.asarray(is_xor, dtype=np.int64),
        "has_missing": np.asarray(has_missing, dtype=np.int64),
        "has_outliers": np.asarray(has_outliers, dtype=np.int64),
        "has_spurious": np.asarray(has_spurious, dtype=np.int64),
        "row_has_missing": np.concatenate(row_has_missing, axis=0),
        "row_has_outlier": np.concatenate(row_has_outlier, axis=0),
        "row_y_true": np.concatenate(row_y_true, axis=0),
    }


def extract_model(
    adapter: BaseTFMAdapter,
    tables: list[SyntheticTable],
    layers: list[str],
    out_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    model_dir = out_dir / adapter.name
    done_flag = model_dir / "summary.json"
    if done_flag.exists() and not force:
        print(f"[RESUME] Skipping {adapter.name}: already cached at {model_dir}")
        return json.loads(done_flag.read_text(encoding="utf-8"))

    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    id_buffers: dict[str, list[torch.Tensor]] = {ln: [] for ln in layers}
    ood_buffers: dict[str, list[torch.Tensor]] = {ln: [] for ln in layers}
    id_aucs, ood_aucs = [], []
    ood_table_ids = []

    for tbl in tqdm(tables, desc=f"Extract {adapter.name}", unit="tbl"):
        ext = adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_id, layers=layers)
        for ln in layers:
            id_buffers[ln].append(ext.layer_acts[ln].to(torch.float16))
        if len(np.unique(tbl.y_test_id)) == 2:
            id_aucs.append(float(roc_auc_score(tbl.y_test_id, ext.probs[:, 1])))

        if tbl.X_test_ood is not None and tbl.y_test_ood is not None:
            ext_ood = adapter.extract_table(tbl.X_train, tbl.y_train, tbl.X_test_ood, layers=layers)
            for ln in layers:
                ood_buffers[ln].append(ext_ood.layer_acts[ln].to(torch.float16))
            ood_table_ids.append(tbl.gt.table_id)
            if len(np.unique(tbl.y_test_ood)) == 2:
                ood_aucs.append(float(roc_auc_score(tbl.y_test_ood, ext_ood.probs[:, 1])))

    for ln in layers:
        torch.save(torch.cat(id_buffers[ln], dim=0), model_dir / f"{ln}_id.pt")
        if ood_buffers[ln]:
            torch.save(torch.cat(ood_buffers[ln], dim=0), model_dir / f"{ln}_ood.pt")

    summary = {
        "model": adapter.name,
        "d_model": adapter.d_model,
        "layers": layers,
        "n_tables": len(tables),
        "n_id_rows": sum(t.shape[0] for t in id_buffers[layers[0]]),
        "n_ood_tables": len(ood_table_ids),
        "extract_sec": round(time.perf_counter() - t0, 2),
        "id_auc_mean": round(float(np.mean(id_aucs)), 4) if id_aucs else float("nan"),
        "ood_spurious_auc_mean": round(float(np.mean(ood_aucs)), 4) if ood_aucs else float("nan"),
    }
    done_flag.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {adapter.name}: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Re-extract even if cache exists")
    args = parser.parse_args()

    configure_local_caches()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir or cfg["activation_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = cfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    dcfg = cfg["data"]
    tables = generate_suite(
        n_tables=dcfg["n_tables"],
        base_seed=cfg["seed"],
        n_train=dcfg["n_train"],
        n_test=dcfg["n_test"],
        n_features=dcfg["n_features"],
    )

    meta = build_metadata(tables)
    np.savez_compressed(out_dir / "metadata.npz", **meta)
    (out_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Saved metadata for {len(tables)} tables ({len(meta['table_id'])} rows) to {out_dir}")

    if cfg["models"].get("tabpfn_v2", {}).get("enabled", False):
        adapter = TabPFNv2Adapter(device=device, random_state=cfg["seed"])
        extract_model(adapter, tables, cfg["models"]["tabpfn_v2"]["layers"], out_dir, force=args.force)

    if cfg["models"].get("tabicl_v2", {}).get("enabled", False):
        adapter = TabICLv2Adapter(device=device, random_state=cfg["seed"])
        extract_model(adapter, tables, cfg["models"]["tabicl_v2"]["layers"], out_dir, force=args.force)


if __name__ == "__main__":
    main()
