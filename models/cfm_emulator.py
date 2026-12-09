"""
CFM Emulator: Conditional Flow Matching for merger event generation.

Takes hyperparameter vector Λ and generates (mchirp, q, z) events.

Supports ablation flags: density conditioning, set-context encoder, MoE vector
field, heavy-tailed priors, and few-step Euler (reflow) sampling.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# q in (0, 1] is bounded, not just heavy-tailed -- a plain z-score leaves the
# near-q=1 tail exactly as compressed as it is in raw units. logit maps (0,1)
# onto all of R and stretches out both boundaries, the same role log10 plays
# for mchirp/z (mirrors the coordinate-transform fix in Pachebat 2026, "Tail
# Annealing for Heavy-Tailed Flow Matching", arXiv:2605.20068, and the
# bounded-domain mirror-map treatment in Guan et al. 2025, "Mirror Flow
# Matching...for Convex Domains", arXiv:2510.08929). Clip away from the exact
# boundary so logit stays finite.
Q_LOGIT_EPS = 1e-4


def _q_uses_logit(normalizer: Dict) -> bool:
    """
    Whether this normalizer's 'q' entry holds logit-space stats.

    Older normalizer files (and any checkpoint trained before the q-logit
    experiment) store raw-q mean/std with no 'transform' key -- applying
    logit/sigmoid to those would silently produce a plausible-looking but
    wrong value (sigmoid(x) for the typical raw-q mean ~0.5-0.7 still lands
    in (0,1), so this doesn't fail loudly). Default to the old raw behavior
    unless the normalizer explicitly says otherwise, so this is safe to call
    on any checkpoint regardless of era.
    """
    return normalizer.get("q", {}).get("transform") == "logit"


def m1_from_mchirp_q(mchirp: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Heavier mass from chirp mass and mass ratio: m1 = mchirp * q^(-3/5) * (1 + q)^(1/5)."""
    return mchirp * q ** -0.6 * (1.0 + q) ** 0.2


def edge_coordinate(mchirp: np.ndarray, q: np.ndarray, cap: float) -> np.ndarray:
    """
    Replaces log10(mchirp) when normalizer["edge_m1_cap"] is set (2026-11-02).

    The population's upper edges are limits on m1. In (mchirp, q) such a limit is a curved surface;
    here it is a plane. The logit also stretches the region just below the cap and makes it impossible to
    generate m1 above the cap.
    """
    q = np.clip(q, Q_LOGIT_EPS, 1.0 - Q_LOGIT_EPS)
    u = np.clip(m1_from_mchirp_q(mchirp, q) / cap, Q_LOGIT_EPS, 1.0 - Q_LOGIT_EPS)
    return np.log(u / (1.0 - u))


def mchirp_from_edge_coordinate(y: np.ndarray, q: np.ndarray, cap: float) -> np.ndarray:
    """Inverse of edge_coordinate, given q."""
    m1 = cap / (1.0 + np.exp(-y))
    return m1 * q ** 0.6 * (1.0 + q) ** -0.2


def normalize_obs(obs: np.ndarray, normalizer: Dict, columns: list = None) -> np.ndarray:
    """
    Normalize observables for CFM input. Same transform as 02_build_dataset stats.

    mchirp, z: log10(x) FIRST, then x_norm = (log10(x) - mean) / std
              (mean, std match 02’s `all_events` / obs_normalizer.json)
    q: logit(x) FIRST if normalizer["q"]["transform"] == "logit" (x clipped to
       (eps, 1-eps)), else raw x -- then x_norm = (transformed_x - mean) / std
    log_metallicity: already log10(Z) from the raw data -- just z-scored, no
       further transform (see models/cfm_emulator.py's metallicity_aux_target).

    obs: (N, 3) with columns [mchirp, q, z], or (N, 4) with an extra
         log_metallicity column when the normalizer has a "log_metallicity" key.
    """
    if columns is None:
        columns = ["mchirp", "q", "z"]
        if obs.shape[1] == 4:
            columns = columns + ["log_metallicity"]
    q_logit = _q_uses_logit(normalizer)
    out = np.zeros_like(obs, dtype=np.float32)
    for i, col in enumerate(columns):
        x = obs[:, i].astype(np.float64)
        if col == "mchirp" and "edge_m1_cap" in normalizer:
            x = edge_coordinate(x, obs[:, columns.index("q")].astype(np.float64), normalizer["edge_m1_cap"])
        elif col in ("mchirp", "z"):
            x = np.log10(np.maximum(x, 1e-10))
        elif col == "q" and q_logit:
            x = np.clip(x, Q_LOGIT_EPS, 1.0 - Q_LOGIT_EPS)
            x = np.log(x / (1.0 - x))
        m, s = normalizer[col]["mean"], normalizer[col]["std"]
        out[:, i] = ((x - m) / (s + 1e-8)).astype(np.float32)
    return out


def denormalize_obs(obs: np.ndarray, normalizer: Dict, columns: list = None) -> np.ndarray:
    """
    Denormalize observables back to physical units.
    Inverts normalize_obs: x_denorm = 10^(x_norm * std + mean) for mchirp, z;
    x_denorm = sigmoid(x_norm * std + mean) for q if normalizer["q"]["transform"]
    == "logit", else x_denorm = x_norm * std + mean for q. log_metallicity is
    already in log10(Z) units, so it's just un-z-scored (see normalize_obs).
    """
    if columns is None:
        columns = ["mchirp", "q", "z"]
        if obs.shape[1] == 4:
            columns = columns + ["log_metallicity"]
    q_logit = _q_uses_logit(normalizer)
    out = np.zeros_like(obs, dtype=np.float64)
    for i, col in enumerate(columns):
        x = obs[:, i].astype(np.float64)
        m, s = normalizer[col]["mean"], normalizer[col]["std"]
        x = x * (s + 1e-8) + m
        if col == "mchirp" and "edge_m1_cap" in normalizer:
            continue  # needs q, so it is converted below
        if col in ("mchirp", "z"):
            x = 10.0 ** x
        elif col == "q" and q_logit:
            x = 1.0 / (1.0 + np.exp(-x))
        out[:, i] = x
    if "edge_m1_cap" in normalizer:
        i = columns.index("mchirp")
        y = obs[:, i].astype(np.float64) * (normalizer["mchirp"]["std"] + 1e-8) + normalizer["mchirp"]["mean"]
        q = np.clip(out[:, columns.index("q")], Q_LOGIT_EPS, 1.0 - Q_LOGIT_EPS)
        out[:, i] = mchirp_from_edge_coordinate(y, q, normalizer["edge_m1_cap"])
    return out


def _mha_key_padding_mask(event_mask: torch.Tensor) -> torch.Tensor:
    """event_mask: (B, L) 1=real, 0=pad -> (B, L) bool True=ignore for PyTorch MHA."""
    return event_mask == 0


def _masked_mean_pool(h: torch.Tensor, event_mask: torch.Tensor) -> torch.Tensor:
    """h: (B, L, D); event_mask: (B, L) 1=valid -> (B, D)"""
    w = event_mask.unsqueeze(-1).to(h.dtype)
    s = (h * w).sum(dim=1)
    c = event_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return s / c


class EventEncoder(nn.Module):
    """Encodes the conditioning variable Λ (optionally + log_rate) into a context vector."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        output_dim: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, lambda_vec: torch.Tensor) -> torch.Tensor:
        return self.net(lambda_vec)


class SetContextEncoder(nn.Module):
    """Permutation-invariant bag encoder over events; fused with Λ embedding."""

    def __init__(
        self,
        event_dim: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(event_dim, hidden_dim)
        self.null_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        lambda_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """
        events: (B, K, 3), event_mask: (B, K) 1=valid, lambda_ctx: (B, D)
        returns fused context (B, D)
        """
        b = events.shape[0]
        has_any = event_mask.sum(dim=1) > 0
        x = self.in_proj(events)
        # Replace empty bags with a learned null token so inference-from-Λ works.
        if (~has_any).any():
            null = self.null_token.expand(b, 1, -1)
            x = torch.where(has_any.view(b, 1, 1), x, null.expand_as(x))
            mask = event_mask.clone()
            mask[~has_any, 0] = 1.0
            # zero out remaining slots for empty bags
            mask[~has_any, 1:] = 0.0
        else:
            mask = event_mask
        h = self.encoder(x, src_key_padding_mask=_mha_key_padding_mask(mask))
        set_ctx = _masked_mean_pool(h, mask)
        return self.fuse(torch.cat([lambda_ctx, set_ctx], dim=-1))


class VectorFieldNet(nn.Module):
    """The learned vector field for the flow: predicts dx/dt."""

    def __init__(self, context_dim: int = 128, hidden_dim: int = 256, dropout: float = 0.1, obs_dim: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.input_dim = obs_dim + 1 + context_dim  # x(obs_dim) + t(1) + context
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """x: (..., obs_dim), t: (..., 1) or (...,), context: (..., 128)."""
        if t.dim() == x.dim() - 1:
            t = t.unsqueeze(-1)
        inp = torch.cat([x, t, context], dim=-1)
        return self.net(inp)


class EdgeVectorFieldNet(nn.Module):
    """
    Velocity network built to resolve sharp population edges (2026-11-02).

    Differences from VectorFieldNet:
      - x enters through random Fourier features as well as directly: a plain MLP is slow to learn
        sharp functions of its input (spectral bias; Tancik et al. 2020)
      - t has a sinusoidal embedding instead of being one raw input
      - t and the context act on every block (FiLM; Perez et al. 2018), not only at the input
      - residual blocks, no dropout
    """

    def __init__(self, context_dim: int = 128, hidden_dim: int = 256, obs_dim: int = 3,
                 n_blocks: int = 3, n_fourier: int = 64, fourier_scale: float = 3.0, n_time_freqs: int = 8):
        super().__init__()
        self.obs_dim = obs_dim
        generator = torch.Generator().manual_seed(0)  # fixed, so a checkpoint fully defines the network
        self.register_buffer("fourier_matrix", fourier_scale * torch.randn(obs_dim, n_fourier, generator=generator))
        self.register_buffer("time_freqs", 2.0 ** torch.arange(n_time_freqs, dtype=torch.float32))
        self.input_layer = nn.Linear(obs_dim + 2 * n_fourier, hidden_dim)
        self.condition = nn.Sequential(nn.Linear(context_dim + 2 * n_time_freqs, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim, elementwise_affine=False) for _ in range(n_blocks)])
        self.films = nn.ModuleList([nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(n_blocks)])
        self.first = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_blocks)])
        self.second = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, obs_dim)
        for layer in self.second:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for film in self.films:
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if t.dim() == x.dim() - 1:
            t = t.unsqueeze(-1)
        phase = 2.0 * torch.pi * x @ self.fourier_matrix
        h = self.input_layer(torch.cat([x, torch.sin(phase), torch.cos(phase)], dim=-1))
        time_phase = torch.pi * t * self.time_freqs
        cond = self.condition(torch.cat([context, torch.sin(time_phase), torch.cos(time_phase)], dim=-1))
        for norm, film, first, second in zip(self.norms, self.films, self.first, self.second):
            scale, shift = film(cond).chunk(2, dim=-1)
            y = norm(h) * (1.0 + scale) + shift
            y = second(torch.nn.functional.gelu(first(y)))
            h = h + y
        return self.output_layer(self.output_norm(h))


class MoEVectorFieldNet(nn.Module):
    """Soft mixture-of-experts vector field, gated on (x, t, context).

    Found 2026-09-21: the original gate only saw `context` (Lambda), never the
    current point x or time t. Since every sample at a given Lambda then gets
    IDENTICAL expert-blend weights, that gate structurally cannot route
    different trajectories toward different experts -- it's a Lambda-dependent
    ensemble blend, not a mechanism that can separate multiple modes within
    one Lambda's output distribution (the actual problem: real merger catalogs
    show a genuine secondary mode in mass ratio that the model smooths into
    the main peak). Gating on (x, t, context) -- standard practice for
    mixture-density/MoE networks (Bishop 1994) -- lets each noise sample's own
    trajectory state influence which expert handles it.
    """

    def __init__(
        self,
        context_dim: int = 128,
        hidden_dim: int = 256,
        n_experts: int = 4,
        dropout: float = 0.1,
        obs_dim: int = 3,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Linear(obs_dim + 1 + context_dim, n_experts)
        self.experts = nn.ModuleList(
            [VectorFieldNet(context_dim=context_dim, hidden_dim=hidden_dim, dropout=dropout, obs_dim=obs_dim) for _ in range(n_experts)]
        )

    def _gate_weights(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if t.dim() == x.dim() - 1:
            t = t.unsqueeze(-1)
        gate_in = torch.cat([x, t, context], dim=-1)
        return F.softmax(self.gate(gate_in), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        weights = self._gate_weights(x, t, context)  # (..., K), same leading shape as x
        self.last_gate_weights = weights  # kept live (not detached) for an external load-balancing loss
        outs = [expert(x, t, context) for expert in self.experts]
        stacked = torch.stack(outs, dim=-1)  # (..., 3, K)
        return (stacked * weights.unsqueeze(-2)).sum(dim=-1)

    def load_balancing_loss(self) -> torch.Tensor:
        """Shazeer et al. 2017 importance-balancing loss: penalizes the batch-mean
        gate distribution for deviating from uniform (1/K each), independent of
        per-sample specialization. Found 2026-09-22: without this, the gate
        collapses to using one expert 83.5% of the time and another 0%."""
        weights = self.last_gate_weights
        mean_gate = weights.reshape(-1, self.n_experts).mean(dim=0)
        return self.n_experts * (mean_gate**2).sum()


class CFMEmulator(nn.Module):
    """Wraps EventEncoder + VectorFieldNet for conditional event generation."""

    def __init__(
        self,
        lambda_dim: int = 7,
        context_dim: int = 128,
        hidden_dim: int = 256,
        *,
        density_cond: bool = False,
        set_context: bool = False,
        set_context_k: int = 32,
        moe_vfield: bool = False,
        moe_experts: int = 4,
        heavy_tailed_prior: bool = False,
        heavy_tailed_df: float = 5.0,
        obs_dim: int = 3,
        edge_net: bool = False,
    ):
        super().__init__()
        self.lambda_dim = lambda_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.density_cond = bool(density_cond)
        self.set_context = bool(set_context)
        self.set_context_k = int(set_context_k)
        self.moe_vfield = bool(moe_vfield)
        self.moe_experts = int(moe_experts)
        self.heavy_tailed_prior = bool(heavy_tailed_prior)
        self.heavy_tailed_df = float(heavy_tailed_df)
        self.obs_dim = int(obs_dim)

        enc_in = lambda_dim + (1 if self.density_cond else 0)
        self.encoder = EventEncoder(input_dim=enc_in, hidden_dim=context_dim, output_dim=context_dim)
        self.set_encoder: Optional[SetContextEncoder] = None
        if self.set_context:
            self.set_encoder = SetContextEncoder(event_dim=3, hidden_dim=context_dim)
        if self.moe_vfield:
            self.vector_field: nn.Module = MoEVectorFieldNet(
                context_dim=context_dim, hidden_dim=hidden_dim, n_experts=moe_experts, obs_dim=self.obs_dim
            )
        elif edge_net:
            self.vector_field = EdgeVectorFieldNet(context_dim=context_dim, hidden_dim=hidden_dim, obs_dim=self.obs_dim)
        else:
            self.vector_field = VectorFieldNet(context_dim=context_dim, hidden_dim=hidden_dim, obs_dim=self.obs_dim)

    def encode_context(
        self,
        lambda_vec: torch.Tensor,
        log_rate: Optional[torch.Tensor] = None,
        set_events: Optional[torch.Tensor] = None,
        set_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build context from Λ (+ optional log_rate and set bag)."""
        if self.density_cond:
            if log_rate is None:
                # Inference fallback: neutral rate feature (log10(1)=0 after centering-ish).
                lr = torch.zeros(lambda_vec.shape[0], 1, device=lambda_vec.device, dtype=lambda_vec.dtype)
            else:
                lr = log_rate
                if lr.dim() == 1:
                    lr = lr.unsqueeze(-1)
                if lr.shape[0] == 1 and lambda_vec.shape[0] > 1:
                    lr = lr.expand(lambda_vec.shape[0], -1)
            enc_in = torch.cat([lambda_vec, lr], dim=-1)
        else:
            enc_in = lambda_vec
        ctx = self.encoder(enc_in)
        if self.set_context and self.set_encoder is not None:
            b = lambda_vec.shape[0]
            if set_events is None or set_mask is None:
                set_events = torch.zeros(b, self.set_context_k, 3, device=lambda_vec.device, dtype=lambda_vec.dtype)
                set_mask = torch.zeros(b, self.set_context_k, device=lambda_vec.device, dtype=lambda_vec.dtype)
            elif set_events.shape[0] == 1 and b > 1:
                set_events = set_events.expand(b, -1, -1)
                set_mask = set_mask.expand(b, -1)
            ctx = self.set_encoder(set_events, set_mask, ctx)
        return ctx

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        lambda_vec: torch.Tensor,
        log_rate: Optional[torch.Tensor] = None,
        set_events: Optional[torch.Tensor] = None,
        set_mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity dx/dt. x: (..., 3), t: (...,), lambda_vec: (..., D_lambda)."""
        if context is None:
            # When x is (B, N, 3), lambda_vec may be (B, D) — encode once per batch row.
            if lambda_vec.dim() == 3:
                # already per-event λ; take first
                lam = lambda_vec[:, 0, :]
            else:
                lam = lambda_vec
            context = self.encode_context(lam, log_rate=log_rate, set_events=set_events, set_mask=set_mask)
        if context.dim() == 2 and x.dim() == 3:
            context = context.unsqueeze(1).expand(-1, x.shape[1], -1)
            if t.dim() == 1:
                t = t.unsqueeze(1).expand(-1, x.shape[1])
            elif t.dim() == 2 and t.shape[1] == 1:
                t = t.expand(-1, x.shape[1])
        return self.vector_field(x, t, context)

    def _sample_base_noise(
        self,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if not self.heavy_tailed_prior:
            return torch.randn(*shape, device=device, dtype=dtype, generator=generator)
        # Student-t: Z * sqrt(df / chi2(df)), one scale per leading batch dim.
        g = torch.randn(*shape, device=device, dtype=dtype, generator=generator)
        df = max(float(self.heavy_tailed_df), 2.01)
        chi2 = torch.distributions.Chi2(torch.tensor(df, device=device, dtype=dtype)).sample((shape[0],))
        scale = torch.sqrt(torch.tensor(df, device=device, dtype=dtype) / chi2.clamp_min(1e-6))
        view = [shape[0]] + [1] * (len(shape) - 1)
        return g * scale.view(*view)

    def _initial_noise(
        self,
        batch_size: int,
        n_samples: int,
        device: torch.device,
        dtype: torch.dtype,
        seeds: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """(B, n_samples, obs_dim) base noise; optional per-row seeds for reproducibility."""
        if seeds is None:
            return self._sample_base_noise((batch_size, n_samples, self.obs_dim), device, dtype)
        x0 = torch.empty(batch_size, n_samples, self.obs_dim, device=device, dtype=dtype)
        for b in range(batch_size):
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seeds[b]))
            if not self.heavy_tailed_prior:
                x0[b] = torch.randn(n_samples, self.obs_dim, generator=gen, device=device, dtype=dtype)
            else:
                x0[b] = self._sample_base_noise((1, n_samples, self.obs_dim), device, dtype, generator=gen)[0]
        return x0

    def sample(
        self,
        lambda_vec: torch.Tensor,
        n_samples: int,
        device: Optional[torch.device] = None,
        seeds: Optional[Sequence[int]] = None,
        *,
        log_rate: Optional[torch.Tensor] = None,
        set_events: Optional[torch.Tensor] = None,
        set_mask: Optional[torch.Tensor] = None,
        n_euler_steps: Optional[int] = None,
        method: str = "dopri5",
    ) -> torch.Tensor:
        """Generate n_samples events per Λ row.

        ``n_euler_steps``: if set, use fixed-step Euler (for reflow / few-NFE eval).
        ``method``: 'dopri5' (default ODE) or 'euler'.
        """
        if device is None:
            device = next(self.parameters()).device
        lambda_vec = lambda_vec.to(device)
        if lambda_vec.dim() == 1:
            lambda_vec = lambda_vec.unsqueeze(0)
        batch_size = lambda_vec.shape[0]
        if seeds is not None and len(seeds) != batch_size:
            raise ValueError(f"seeds length {len(seeds)} != batch size {batch_size}")

        if log_rate is not None:
            log_rate = log_rate.to(device)
            if log_rate.dim() == 0:
                log_rate = log_rate.view(1)
            if log_rate.dim() == 1 and log_rate.shape[0] == 1 and batch_size > 1:
                log_rate = log_rate.expand(batch_size)

        context = self.encode_context(
            lambda_vec, log_rate=log_rate, set_events=set_events, set_mask=set_mask
        )

        x0 = self._initial_noise(batch_size, n_samples, device, lambda_vec.dtype, seeds=seeds)

        use_euler = method == "euler" or n_euler_steps is not None
        n_steps = int(n_euler_steps) if n_euler_steps is not None else 50

        def ode_fn(t, x):
            t_flat = torch.full(
                (x.shape[0], x.shape[1]), t.item(), device=x.device, dtype=x.dtype
            )
            ctx = context.unsqueeze(1).expand(-1, x.shape[1], -1)
            return self.vector_field(x, t_flat, ctx)

        # 2026-11-09: method "rk4" = fixed-step fourth-order Runge-Kutta with n_euler_steps steps (default 16).
        # The adaptive dopri5 solver takes many steps on the sharp PNC velocity field, which made posterior
        # training about 10 times slower than with E5 (scratch_tests/solver_check.py compares the two).
        if method == "rk4":
            from torchdiffeq import odeint
            n_rk4 = int(n_euler_steps) if n_euler_steps is not None else 16
            t_span = torch.tensor([0.0, 1.0], device=device)
            x1 = odeint(ode_fn, x0, t_span, method="rk4", options={"step_size": 1.0 / n_rk4})[-1]
            self._last_nfe = 4 * n_rk4
            return x1.squeeze(0) if batch_size == 1 else x1
        if use_euler:
            x = x0
            for i in range(n_steps):
                t_val = (i + 0.5) / n_steps
                t = torch.full(
                    (batch_size, n_samples),
                    t_val,
                    device=device,
                    dtype=lambda_vec.dtype,
                )
                ctx = context.unsqueeze(1).expand(-1, n_samples, -1)
                v = self.vector_field(x, t, ctx)
                x = x + v * (1.0 / n_steps)
            x1 = x
            self._last_nfe = n_steps
        else:
            try:
                from torchdiffeq import odeint

                # Found 2026-09-21: against a freshly-initialized (or otherwise
                # sharply-varying, e.g. state-gated MoE) vector field, the
                # adaptive dopri5 solver's library defaults (rtol=1e-7,
                # atol=1e-9, no step-count/step-size floor) can shrink its
                # step size toward zero chasing those tolerances against a
                # near-discontinuous field and never practically finish --
                # confirmed via py-spy: a run hung here for 30+ minutes on one
                # single catalog-generation call, fully reproducible,
                # uncontended. Loosened tolerances + a hard max_num_steps/
                # min_step floor bound worst-case cost; imperceptible for the
                # well-behaved (single-expert) vector fields already validated
                # against this codepath.
                t_span = torch.tensor([0.0, 1.0], device=device)
                xt = odeint(
                    ode_fn, x0, t_span, method="dopri5",
                    rtol=1e-5, atol=1e-7,
                    options={"max_num_steps": 2000, "min_step": 1e-3},
                )
                x1 = xt[-1]
                self._last_nfe = -1  # adaptive
            except ImportError:
                x = x0
                n_steps = 50
                for i in range(n_steps):
                    t = torch.full(
                        (batch_size, n_samples),
                        (i + 0.5) / n_steps,
                        device=device,
                        dtype=lambda_vec.dtype,
                    )
                    ctx = context.unsqueeze(1).expand(-1, n_samples, -1)
                    v = self.vector_field(x, t, ctx)
                    x = x + v * (1.0 / n_steps)
                x1 = x
                self._last_nfe = n_steps

        if batch_size == 1:
            return x1.squeeze(0)
        return x1


def generate_catalog(
    lambda_vec: np.ndarray,
    n_events: int,
    model: CFMEmulator,
    normalizer: Dict,
    *,
    log_rate: Optional[float] = None,
    n_euler_steps: Optional[int] = None,
    method: str = "dopri5",
) -> pd.DataFrame:
    """
    Given a hyperparameter vector, generate a synthetic merger catalog.

    Args:
        lambda_vec : np.array of shape (D_lambda,) — the Λ vector
        n_events   : int — how many events to generate
        model      : trained CFMEmulator
        normalizer : loaded from obs_normalizer.json
    Returns:
        catalog : pd.DataFrame with columns [mchirp, q, z]
                  values are in ORIGINAL (denormalized) units
    """
    model.eval()
    lam = torch.from_numpy(np.asarray(lambda_vec, dtype=np.float32))
    if lam.dim() == 1:
        lam = lam.unsqueeze(0)
    lr = None
    if log_rate is not None:
        lr = torch.tensor([float(log_rate)], dtype=torch.float32)
    with torch.inference_mode():
        x = model.sample(
            lam,
            n_events,
            log_rate=lr,
            n_euler_steps=n_euler_steps,
            method=method,
        )
    x_np = x.cpu().numpy()
    x_denorm = denormalize_obs(x_np, normalizer)
    # Clamp to physical bounds (model may extrapolate slightly)
    x_denorm[:, 1] = np.clip(x_denorm[:, 1], 0.0, 1.0)  # q in [0, 1]
    x_denorm[:, 2] = np.maximum(x_denorm[:, 2], 1e-6)  # z > 0
    x_denorm[:, 0] = np.maximum(x_denorm[:, 0], 1e-2)  # mchirp > 0
    # log_metallicity (4th dim, when present) is a training-time-only auxiliary
    # target -- real GW events have no observed formation metallicity, so it's
    # dropped here rather than exposed to any downstream consumer.
    return pd.DataFrame(x_denorm[:, :3], columns=["mchirp", "q", "z"])
