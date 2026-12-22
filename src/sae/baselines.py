"""Mandatory SAE Sanity-Check Baselines (arXiv:2602.14111):
  1. Raw Neurons (equiv. Grandmother Cells, arXiv:2601.03657)
  2. PCA (orthogonal basis)
  3. ICA (statistically independent components)
  4. Random-Init SAE (untrained encoder/decoder sanity check)
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import FastICA, PCA

from src.sae.models import BaseSAE
from src.sae.trainer import build_sae


@torch.no_grad()
def encode_sae(sae: BaseSAE, x_std: torch.Tensor, batch_size: int = 2048) -> np.ndarray:
    sae.eval()
    device = next(sae.parameters()).device
    zs = []
    for start in range(0, x_std.shape[0], batch_size):
        xb = x_std[start : start + batch_size].to(device)
        zs.append(sae.encode(xb).cpu().numpy())
    return np.concatenate(zs, axis=0)


def compute_baseline_representations(
    x_train_std: torch.Tensor,
    x_eval_std: torch.Tensor,
    sae_type: str = "batch_topk",
    expansion: int = 8,
    k: int = 16,
    seed: int = 42,
    n_ica_components: int = 64,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Compute evaluation representations for all 4 mandatory baselines."""
    x_tr_np = x_train_std.cpu().numpy()
    x_ev_np = x_eval_std.cpu().numpy()
    d_in = x_tr_np.shape[1]

    reps: dict[str, np.ndarray] = {}

    # 1. Raw neurons
    reps["raw_neurons"] = x_ev_np

    # 2. PCA
    n_pca = min(d_in, x_tr_np.shape[0] - 1)
    pca = PCA(n_components=n_pca, random_state=seed)
    pca.fit(x_tr_np)
    reps["pca"] = pca.transform(x_ev_np).astype(np.float32)

    # 3. FastICA (capped to n_ica_components for speed & numerical stability)
    n_ica = min(n_ica_components, n_pca)
    ica = FastICA(n_components=n_ica, random_state=seed, max_iter=300, tol=1e-3)
    ica.fit(x_tr_np)
    reps["ica"] = ica.transform(x_ev_np).astype(np.float32)

    # 4. Random-Init SAE (untrained; use TopK so L0 is strictly matched to k even without training)
    rand_sae = build_sae(sae_type="topk", d_in=d_in, expansion=expansion, k=k, seed=seed + 999).to(device)
    reps["random_sae"] = encode_sae(rand_sae, x_eval_std)

    return reps
