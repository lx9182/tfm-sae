"""Keep all model/library caches strictly inside the project folder (d:\\research\\tfm-sae\\.cache)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / ".cache"


def configure_local_caches(cache_root: Path | None = None) -> Path:
    root = Path(cache_root) if cache_root is not None else CACHE_ROOT
    for sub in ("hf", "tabpfn", "skrub", "torch"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(root / "tabpfn"))
    os.environ.setdefault("SKRUB_DATA_DIRECTORY", str(root / "skrub"))
    os.environ.setdefault("TORCH_HOME", str(root / "torch"))
    return root
