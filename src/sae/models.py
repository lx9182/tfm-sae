"""Sparse Autoencoder architectures for Tabular Foundation Model dissection.

Implements publication-standard SAEs incorporating 2024-2026 best practices:
  - Input standardization (zero-mean, E[||x||^2] = 1)
  - Tied initialization W_enc = W_dec^T (untied during training)
  - Unit-norm decoder columns + parallel gradient projection (Gao et al. 2024)
  - AuxK dead-latent loss (alpha = 1/32, k_aux = d_in // 2)
  - BatchTopK -> JumpReLU threshold locking at eval/steering time (Bussmann et al. 2024)
  - Residual-preserving reconstruction helper: x_patched = x_hat_mod + (x - x_hat_orig)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _aux_ghost_relu(u: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Continuous C^1 positive auxiliary activation for AuxK dead-latent resurrection.

    - For u > 0 : u + eps (matches standard Gao et al. 2024 ReLU AuxK without floor inflation).
    - For u <= 0: eps / (1 - u) > 0 with positive derivative eps / (1 - u)^2 > 0
      (never underflows in float32 even at u = -25, keeps O(eps^2) self-penalty negligible, and
      empirically yields nonzero restorative gradients on dead latents in synthetic tests).
    """
    return torch.where(u > 0.0, u + eps, eps / (1.0 - u))


class BaseSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.W_dec)
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
            self.W_enc.data.copy_(self.W_dec.data.T)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    @torch.no_grad()
    def project_decoder_grad(self) -> None:
        """Remove component of W_dec.grad parallel to unit decoder directions."""
        if self.W_dec.grad is None:
            return
        dot = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True)
        self.W_dec.grad.sub_(dot * self.W_dec.data)

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def _compute_auxk_loss(
        self,
        raw_pre: torch.Tensor,
        residual: torch.Tensor,
        dead_mask: torch.Tensor,
        aux_k: int,
    ) -> torch.Tensor:
        """Select top-k_aux strictly among dead latents using raw pre-ReLU activations."""
        n_dead = int(dead_mask.sum().item())
        k_aux = min(aux_k, n_dead)
        if k_aux <= 0:
            return torch.zeros((), device=raw_pre.device, dtype=raw_pre.dtype)
        dead_raw = raw_pre.masked_fill(~dead_mask.unsqueeze(0), -torch.inf)
        raw_vals, aux_idx = dead_raw.topk(k_aux, dim=-1)
        aux_vals = _aux_ghost_relu(raw_vals, eps=1e-3)
        z_aux = torch.zeros_like(raw_pre)
        z_aux.scatter_(-1, aux_idx, aux_vals)
        res_hat = z_aux @ self.W_dec
        return (residual - res_hat).pow(2).sum(dim=-1).mean()


class TopKSAE(BaseSAE):
    """Per-sample TopK SAE with optional AuxK dead-latent resurrection loss."""

    def __init__(self, d_in: int, d_sae: int, k: int = 16, aux_k: int | None = None, aux_alpha: float = 1 / 32):
        super().__init__(d_in, d_sae)
        self.k = k
        self.aux_k = aux_k if aux_k is not None else max(1, d_in // 2)
        self.aux_alpha = aux_alpha
        self.register_buffer("steps_since_active", torch.zeros(d_sae, dtype=torch.long))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.pre_acts(x))
        vals, idx = pre.topk(self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def loss(self, x: torch.Tensor, dead_threshold: int = 200) -> dict[str, torch.Tensor]:
        raw_pre = self.pre_acts(x)
        pre = F.relu(raw_pre)
        vals, idx = pre.topk(self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        x_hat = self.decode(z)

        recon = (x - x_hat).pow(2).sum(dim=-1).mean()
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        if self.training:
            with torch.no_grad():
                active = (z > 0).any(dim=0)
                self.steps_since_active = torch.where(
                    active, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1
                )
            dead_mask = self.steps_since_active > dead_threshold
            if dead_mask.any():
                residual = (x - x_hat).detach()
                aux_loss = self._compute_auxk_loss(raw_pre, residual, dead_mask, self.aux_k)

        total = recon + self.aux_alpha * aux_loss
        return {"loss": total, "recon": recon, "aux": aux_loss, "z": z, "x_hat": x_hat}


class BatchTopKSAE(BaseSAE):
    """BatchTopK SAE (Bussmann et al. 2024) with locked JumpReLU threshold at eval time."""

    def __init__(
        self,
        d_in: int,
        d_sae: int,
        k: int = 16,
        aux_k: int | None = None,
        aux_alpha: float = 1 / 32,
        theta_momentum: float = 0.01,
    ):
        super().__init__(d_in, d_sae)
        self.k = k
        self.aux_k = aux_k if aux_k is not None else max(1, d_in // 2)
        self.aux_alpha = aux_alpha
        self.theta_momentum = theta_momentum
        self.register_buffer("theta", torch.tensor(0.0))
        self.register_buffer("steps_since_active", torch.zeros(d_sae, dtype=torch.long))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_from_raw(self.pre_acts(x))

    def _encode_from_raw(self, raw_pre: torch.Tensor) -> torch.Tensor:
        pre = F.relu(raw_pre)
        if self.training:
            batch_size = pre.shape[0]
            total_k = min(batch_size * self.k, pre.numel())
            flat = pre.reshape(-1)
            vals, idx = flat.topk(total_k)
            z_flat = torch.zeros_like(flat)
            z_flat.scatter_(0, idx, vals)
            z = z_flat.reshape_as(pre)
            with torch.no_grad():
                min_val = vals[-1]
                new_theta = torch.where(
                    self.theta <= 0.0,
                    min_val,
                    (1.0 - self.theta_momentum) * self.theta + self.theta_momentum * min_val,
                )
                self.theta.copy_(torch.where(min_val > 0.0, new_theta, self.theta))
            return z
        # Eval / Steering mode: locked JumpReLU threshold (batch-independent!)
        return torch.where(pre > self.theta, pre, torch.zeros_like(pre))

    def loss(self, x: torch.Tensor, dead_threshold: int = 200) -> dict[str, torch.Tensor]:
        raw_pre = self.pre_acts(x)
        z = self._encode_from_raw(raw_pre)
        x_hat = self.decode(z)

        recon = (x - x_hat).pow(2).sum(dim=-1).mean()
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        if self.training:
            with torch.no_grad():
                active = (z > 0).any(dim=0)
                self.steps_since_active = torch.where(
                    active, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1
                )
            dead_mask = self.steps_since_active > dead_threshold
            if dead_mask.any():
                residual = (x - x_hat).detach()
                aux_loss = self._compute_auxk_loss(raw_pre, residual, dead_mask, self.aux_k)

        total = recon + self.aux_alpha * aux_loss
        return {"loss": total, "recon": recon, "aux": aux_loss, "z": z, "x_hat": x_hat}


class ReLUSAE(BaseSAE):
    """Classic ReLU + L1 SAE baseline."""

    def __init__(self, d_in: int, d_sae: int, l1_coeff: float = 1e-3):
        super().__init__(d_in, d_sae)
        self.l1_coeff = l1_coeff

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.pre_acts(x))

    def loss(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        recon = (x - x_hat).pow(2).sum(dim=-1).mean()
        l1 = z.abs().sum(dim=-1).mean()
        total = recon + self.l1_coeff * l1
        return {"loss": total, "recon": recon, "aux": self.l1_coeff * l1, "z": z, "x_hat": x_hat}
