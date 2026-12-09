"""
Permutation-equivariant set-catalog CFM (stage-2 ablation).

Models an unordered catalog of (mchirp, q, z) events conditioned on Λ,
using attention over particles + OT-CFM training.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.cfm_emulator import EventEncoder, denormalize_obs, normalize_obs


class ParticleAttentionBlock(nn.Module):
    """Pre-norm multi-head self-attention + FFN over particles (no positional encoding)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class SetVectorField(nn.Module):
    """Permutation-equivariant velocity field over a set of particles."""

    def __init__(
        self,
        context_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(3 + 1 + context_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ParticleAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, 3), t: (B, N) or (B,), context: (B, D) or (B, N, D)
        returns: (B, N, 3)
        """
        if t.dim() == 1:
            t = t.unsqueeze(1).expand(-1, x.shape[1])
        if t.dim() == 2 and t.shape[1] == 1:
            t = t.expand(-1, x.shape[1])
        if context.dim() == 2:
            context = context.unsqueeze(1).expand(-1, x.shape[1], -1)
        inp = torch.cat([x, t.unsqueeze(-1), context], dim=-1)
        h = self.in_proj(inp)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


class CFMSetEmulator(nn.Module):
    """Generate an unordered catalog as a set conditioned on Λ."""

    def __init__(
        self,
        lambda_dim: int = 7,
        context_dim: int = 128,
        hidden_dim: int = 128,
        *,
        density_cond: bool = False,
        set_size: int = 32,
        num_layers: int = 2,
        heavy_tailed_prior: bool = False,
        heavy_tailed_df: float = 5.0,
    ):
        super().__init__()
        self.lambda_dim = lambda_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.density_cond = bool(density_cond)
        self.set_size = int(set_size)
        self.heavy_tailed_prior = bool(heavy_tailed_prior)
        self.heavy_tailed_df = float(heavy_tailed_df)

        enc_in = lambda_dim + (1 if self.density_cond else 0)
        self.encoder = EventEncoder(input_dim=enc_in, hidden_dim=context_dim, output_dim=context_dim)
        self.vector_field = SetVectorField(
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

    def encode_context(
        self,
        lambda_vec: torch.Tensor,
        log_rate: Optional[torch.Tensor] = None,
        **_kwargs,
    ) -> torch.Tensor:
        if self.density_cond:
            if log_rate is None:
                lr = torch.zeros(lambda_vec.shape[0], 1, device=lambda_vec.device, dtype=lambda_vec.dtype)
            else:
                lr = log_rate
                if lr.dim() == 1:
                    lr = lr.unsqueeze(-1)
            enc_in = torch.cat([lambda_vec, lr], dim=-1)
        else:
            enc_in = lambda_vec
        return self.encoder(enc_in)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        lambda_vec: torch.Tensor,
        log_rate: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        **_kwargs,
    ) -> torch.Tensor:
        if context is None:
            if lambda_vec.dim() == 1:
                lambda_vec = lambda_vec.unsqueeze(0)
            context = self.encode_context(lambda_vec, log_rate=log_rate)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return self.vector_field(x, t, context)

    def _sample_base_noise(
        self,
        batch_size: int,
        n_samples: int,
        device: torch.device,
        dtype: torch.dtype,
        seeds: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if seeds is not None:
            x0 = torch.empty(batch_size, n_samples, 3, device=device, dtype=dtype)
            for b in range(batch_size):
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seeds[b]))
                x0[b] = torch.randn(n_samples, 3, generator=gen, device=device, dtype=dtype)
            if self.heavy_tailed_prior:
                df = max(self.heavy_tailed_df, 2.01)
                chi2 = torch.distributions.Chi2(torch.tensor(df, device=device, dtype=dtype)).sample((batch_size,))
                scale = torch.sqrt(torch.tensor(df, device=device, dtype=dtype) / chi2.clamp_min(1e-6))
                x0 = x0 * scale.view(-1, 1, 1)
            return x0
        g = torch.randn(batch_size, n_samples, 3, device=device, dtype=dtype)
        if not self.heavy_tailed_prior:
            return g
        df = max(self.heavy_tailed_df, 2.01)
        chi2 = torch.distributions.Chi2(torch.tensor(df, device=device, dtype=dtype)).sample((batch_size,))
        scale = torch.sqrt(torch.tensor(df, device=device, dtype=dtype) / chi2.clamp_min(1e-6))
        return g * scale.view(-1, 1, 1)

    def sample(
        self,
        lambda_vec: torch.Tensor,
        n_samples: int,
        device: Optional[torch.device] = None,
        seeds: Optional[Sequence[int]] = None,
        *,
        log_rate: Optional[torch.Tensor] = None,
        n_euler_steps: Optional[int] = None,
        method: str = "euler",
        **_kwargs,
    ) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device
        lambda_vec = lambda_vec.to(device)
        if lambda_vec.dim() == 1:
            lambda_vec = lambda_vec.unsqueeze(0)
        batch_size = lambda_vec.shape[0]
        context = self.encode_context(lambda_vec, log_rate=log_rate.to(device) if log_rate is not None else None)
        x0 = self._sample_base_noise(batch_size, n_samples, device, lambda_vec.dtype, seeds=seeds)

        n_steps = int(n_euler_steps) if n_euler_steps is not None else 50
        x = x0
        for i in range(n_steps):
            t_val = (i + 0.5) / n_steps
            t = torch.full((batch_size, n_samples), t_val, device=device, dtype=lambda_vec.dtype)
            v = self.vector_field(x, t, context)
            x = x + v * (1.0 / n_steps)
        self._last_nfe = n_steps
        if batch_size == 1:
            return x.squeeze(0)
        return x


def generate_set_catalog(
    lambda_vec: np.ndarray,
    n_events: int,
    model: CFMSetEmulator,
    normalizer: Dict,
    *,
    log_rate: Optional[float] = None,
    n_euler_steps: Optional[int] = 50,
) -> pd.DataFrame:
    """Generate a catalog via the set CFM (denormalized physical units)."""
    model.eval()
    lam = torch.from_numpy(np.asarray(lambda_vec, dtype=np.float32))
    if lam.dim() == 1:
        lam = lam.unsqueeze(0)
    lr = None
    if log_rate is not None:
        lr = torch.tensor([float(log_rate)], dtype=torch.float32)
    with torch.inference_mode():
        x = model.sample(lam, n_events, log_rate=lr, n_euler_steps=n_euler_steps, method="euler")
    x_np = x.cpu().numpy()
    x_denorm = denormalize_obs(x_np, normalizer)
    x_denorm[:, 1] = np.clip(x_denorm[:, 1], 0.0, 1.0)
    x_denorm[:, 2] = np.maximum(x_denorm[:, 2], 1e-6)
    x_denorm[:, 0] = np.maximum(x_denorm[:, 0], 1e-2)
    return pd.DataFrame(x_denorm, columns=["mchirp", "q", "z"])


def set_mmd(x: np.ndarray, y: np.ndarray, sigma: float = 1.0) -> float:
    """RBF MMD^2 between two sets in R^3 (normalized space recommended)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def _sqdist(a, b):
        return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)

    kxx = np.exp(-_sqdist(x, x) / (2 * sigma**2))
    kyy = np.exp(-_sqdist(y, y) / (2 * sigma**2))
    kxy = np.exp(-_sqdist(x, y) / (2 * sigma**2))
    n = x.shape[0]
    m = y.shape[0]
    # unbiased-ish diagonal removal for xx/yy
    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)
    return float(kxx.sum() / max(n * (n - 1), 1) + kyy.sum() / max(m * (m - 1), 1) - 2.0 * kxy.mean())
