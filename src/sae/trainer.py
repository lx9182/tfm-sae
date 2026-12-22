"""SAE training loop with input standardization, gradient projection, and health metrics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.sae.models import BaseSAE, BatchTopKSAE, ReLUSAE, TopKSAE


@dataclass
class ActivationStandardizer:
    """Zero-mean, E[||x||^2] = 1 standardization (per literature synthesis checklist)."""

    mean: torch.Tensor
    scale: float

    @classmethod
    def fit(cls, x: torch.Tensor) -> "ActivationStandardizer":
        mean = x.mean(dim=0)
        centered = x - mean
        rms = float(centered.pow(2).sum(dim=-1).mean().sqrt().item())
        return cls(mean=mean, scale=max(rms, 1e-8))

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.scale

    def inverse(self, x_std: torch.Tensor) -> torch.Tensor:
        return x_std * self.scale + self.mean.to(x_std.device)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.cpu(), "scale": self.scale}

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> "ActivationStandardizer":
        return cls(mean=d["mean"], scale=float(d["scale"]))


@dataclass
class SAEHealthReport:
    explained_variance: float
    nmse: float
    l0_mean: float
    dead_frac: float
    high_freq_frac: float
    theta: float | None = None
    l0_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sae(
    sae_type: str,
    d_in: int,
    expansion: int = 8,
    k: int = 16,
    l1_coeff: float = 1e-3,
    seed: int = 42,
) -> BaseSAE:
    torch.manual_seed(seed)
    d_sae = d_in * expansion
    if sae_type == "batch_topk":
        return BatchTopKSAE(d_in=d_in, d_sae=d_sae, k=k)
    if sae_type == "topk":
        return TopKSAE(d_in=d_in, d_sae=d_sae, k=k)
    if sae_type == "relu_l1":
        return ReLUSAE(d_in=d_in, d_sae=d_sae, l1_coeff=l1_coeff)
    raise ValueError(f"Unknown sae_type: {sae_type}")


@torch.no_grad()
def evaluate_sae_health(sae: BaseSAE, x_std: torch.Tensor, batch_size: int = 2048) -> SAEHealthReport:
    was_training = sae.training
    sae.eval()
    device = next(sae.parameters()).device

    recon_sq = 0.0
    total_sq = 0.0
    l0_sum = 0.0
    l0_sq_sum = 0.0
    active_counts = torch.zeros(sae.d_sae, device=device)
    n_total = x_std.shape[0]
    x_mean = x_std.mean(dim=0, keepdim=True).to(device)

    for start in range(0, n_total, batch_size):
        xb = x_std[start : start + batch_size].to(device)
        x_hat, z = sae(xb)
        recon_sq += (xb - x_hat).pow(2).sum().item()
        total_sq += (xb - x_mean).pow(2).sum().item()
        active = (z > 0).float()
        row_l0 = active.sum(dim=-1)
        l0_sum += row_l0.sum().item()
        l0_sq_sum += row_l0.pow(2).sum().item()
        active_counts += active.sum(dim=0)

    if was_training:
        sae.train()

    nmse = recon_sq / max(total_sq, 1e-8)
    ev = 1.0 - nmse
    freqs = active_counts / max(n_total, 1)
    dead_frac = float((freqs == 0).float().mean().item())
    high_freq_frac = float((freqs > 0.10).float().mean().item())
    theta = float(sae.theta.item()) if isinstance(sae, BatchTopKSAE) else None
    l0_mean = l0_sum / max(n_total, 1)
    l0_var = max(0.0, (l0_sq_sum / max(n_total, 1)) - l0_mean * l0_mean)

    return SAEHealthReport(
        explained_variance=round(ev, 4),
        nmse=round(nmse, 4),
        l0_mean=round(l0_mean, 3),
        dead_frac=round(dead_frac, 4),
        high_freq_frac=round(high_freq_frac, 4),
        theta=round(theta, 5) if theta is not None else None,
        l0_std=round(l0_var**0.5, 3),
    )


def train_sae(
    sae: BaseSAE,
    x_train_std: torch.Tensor,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 3e-4,
    device: str | torch.device = "cuda",
    verbose: bool = True,
    dead_epochs: float = 2.0,
) -> tuple[BaseSAE, list[dict[str, float]]]:
    sae = sae.to(device)
    sae.train()

    # Keep activations directly on GPU (51k x 512 float32 is only ~100 MB) to eliminate CPU DataLoader bottleneck
    x_gpu = x_train_std.to(device, non_blocking=True)
    n_samples = x_gpu.shape[0]
    n_batches_per_epoch = max(1, (n_samples + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * n_batches_per_epoch)
    dead_threshold = max(20, int(round(dead_epochs * n_batches_per_epoch)))

    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        loss_acc = torch.zeros((), device=device)
        recon_acc = torch.zeros((), device=device)
        aux_acc = torch.zeros((), device=device)
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            xb = x_gpu[perm[start : start + batch_size]]
            if isinstance(sae, (TopKSAE, BatchTopKSAE)):
                out = sae.loss(xb, dead_threshold=dead_threshold)
            else:
                out = sae.loss(xb)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            sae.project_decoder_grad()
            opt.step()
            sae.normalize_decoder()

            loss_acc += out["loss"].detach()
            recon_acc += out["recon"].detach()
            aux_acc += out["aux"].detach()
            n_batches += 1
        scheduler.step()

        rec = {
            "epoch": epoch,
            "loss": round(float(loss_acc.item()) / max(n_batches, 1), 5),
            "recon": round(float(recon_acc.item()) / max(n_batches, 1), 5),
            "aux": round(float(aux_acc.item()) / max(n_batches, 1), 5),
        }
        history.append(rec)
        if verbose and (epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0):
            print(f"  [SAE] Epoch {epoch:02d}/{epochs:02d} | loss={rec['loss']:.5f} | recon={rec['recon']:.5f}")

    # Exact post-training JumpReLU threshold calibration on training data (Bussmann et al. 2024; Audit C13):
    # eliminates EMA lag so expected train L0 equals `sae.k` without touching eval data.
    if isinstance(sae, BatchTopKSAE):
        with torch.no_grad():
            n_cal = min(n_samples, 16384)
            x_cal = x_gpu[:n_cal]
            pre_cal = torch.relu(sae.pre_acts(x_cal)).reshape(-1)
            target_active = min(n_cal * sae.k, pre_cal.numel())
            if target_active > 0:
                kth_val = pre_cal.topk(target_active).values[-1]
                if kth_val > 0:
                    sae.theta.copy_(kth_val)

    sae.eval()
    return sae, history
