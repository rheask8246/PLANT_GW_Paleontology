"""
Amortized posterior p(Λ, channel | catalog) for SSPC — **architecture** (set encoder + flow + channel head).

**Training data (05_posterior_network.py):** Catalogs are **synthetic draws** from
a **frozen** `CFMEmulator` or `DiffusionEmulator` at each row’s `lambda_*`, not
subsamples of 02’s parquet files (see PopFlow proposal Stage 2 → 4).

**Theta (9-d):** `SSPC_THETA_PARAM_COLS` / `03_rate_network`.

**Channel (3-way):** CE / CHE / SMT categorical head on the catalog embedding
(same rows that supply the emulator’s channel one-hot when drawing catalogs).

**Events (6-d per row):** z-scored observables + three σ-broadcasts from the same
`obs_normalizer` dict bundled in the 04/04b checkpoint.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Same semantic labels as 03_rate_network.SSPC_PARAM_COLS (9 physical parameters).
SSPC_THETA_PARAM_COLS: Tuple[str, ...] = (
    "sspc_sfr_a_mean",
    "sspc_sfr_b_mean",
    "sspc_sfr_c_mean",
    "sspc_sfr_d_mean",
    "sspc_mu0_mean",
    "sspc_muz_mean",
    "sspc_sigma0_mean",
    "sspc_sigmaz_mean",
    "sspc_alpha_skew_mean",
)

THETA_DIM: int = len(SSPC_THETA_PARAM_COLS)

# SSPC formation channels (match scripts/02_build_dataset.SSPC_CHANNEL_*).
SSPC_CHANNEL_ORDER: Tuple[str, ...] = ("CE", "CHE", "SMT")
SSPC_CHANNEL_TO_ID = {"CE": 0, "CHE": 1, "SMT": 2}
N_CHANNELS: int = len(SSPC_CHANNEL_ORDER)


def _mha_key_padding_mask(event_mask: torch.Tensor) -> torch.Tensor:
    """event_mask: (B, L) 1=real, 0=pad -> (B, L) bool True=ignore for PyTorch MHA."""
    return event_mask == 0


class SetTransformerEncoder(nn.Module):
    """Pre-norm Transformer over events; no positional encoding (set structure)."""

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        ffn_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )

    def forward(
        self, events: torch.Tensor, event_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        events: (B, L, input_dim)
        event_mask: (B, L) 1=valid
        returns: (B, L, hidden_dim)
        """
        x = self.in_proj(events)
        key_padding_mask = _mha_key_padding_mask(event_mask)
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


def _masked_mean_pool(
    h: torch.Tensor, event_mask: torch.Tensor
) -> torch.Tensor:
    """h: (B, L, D); event_mask: (B, L) 1=valid -> (B, D)"""
    w = event_mask.unsqueeze(-1).to(h.dtype)
    s = (h * w).sum(dim=1)
    c = event_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return s / c


class MLP2(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for i in range(n_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        tail = nn.Linear(d, out_dim)
        nn.init.normal_(tail.weight, std=1e-3)
        nn.init.zeros_(tail.bias)
        layers.append(tail)
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear) and m is not tail:
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConditionalRealNVP(nn.Module):
    """
    Alternating affine coupling: maps data x (theta, z-scored) to base z ~ N(0,I)
    and back. `context` is the catalog embedding (B, context_dim).
    """

    def __init__(
        self,
        dim: int,
        context_dim: int,
        n_coupling: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_coupling = n_coupling
        self.s_nets = nn.ModuleList()
        self.t_nets = nn.ModuleList()
        # Split: alternate which half is transformed
        for i in range(n_coupling):
            # half fixed, half to transform; alternate 4/5 for dim=9
            d_fix = (dim + i) // 2
            d_trans = dim - d_fix
            in_fix = d_fix
            in_st = in_fix + context_dim
            self.s_nets.append(MLP2(in_st, d_trans, hidden_dim, n_layers=3))
            self.t_nets.append(MLP2(in_st, d_trans, hidden_dim, n_layers=3))
        # Random permutation between layers
        perms: List[torch.Tensor] = []
        gen = torch.Generator()
        gen.manual_seed(12345)
        p = torch.arange(dim, dtype=torch.long)
        for _ in range(n_coupling - 1):
            p = p[torch.randperm(dim, generator=gen)]
            perms.append(p)
        self.register_buffer("perm_0", torch.arange(dim, dtype=torch.long))
        for i, p_ in enumerate(perms):
            self.register_buffer(f"perm_{i+1}", p_)

    def _permute(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        p = self.get_buffer(f"perm_{layer_idx}")
        return x[:, p]

    def _inv_permute(self, y: torch.Tensor, layer_idx: int) -> torch.Tensor:
        p = self.get_buffer(f"perm_{layer_idx}")
        out = torch.empty_like(y)
        out[:, p] = y
        return out

    def _coupling(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        layer: int,
        forward_to_base: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """forward_to_base True: x (data) -> y towards base; return log|dy/dx|."""
        dim = self.dim
        d_fix = (dim + layer) // 2
        x1, x2 = x[:, :d_fix], x[:, d_fix:]
        in_st = torch.cat([x1, context], dim=-1)
        s = self.s_nets[layer](in_st)
        t = self.t_nets[layer](in_st)
        s = torch.tanh(s) * 2.0  # bound scale
        if forward_to_base:
            # y1 = x1, y2 = (x2 - t) * exp(-s)  (inverse of generative y2 = x2*exp(s)+t)
            y1 = x1
            y2 = (x2 - t) * torch.exp(-s)
            log_det = -s.sum(dim=-1)
        else:
            y1 = x1
            y2 = x2 * torch.exp(s) + t
            log_det = s.sum(dim=-1)
        y = torch.cat([y1, y2], dim=-1)
        return y, log_det

    def forward_to_base(
        self, x: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, dim) data (z-scored theta)
        -> z: (B, dim) base, log_det: (B,) log|dz/dx|
        """
        z = x
        total = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for l in range(self.n_coupling):
            z = self._permute(z, l)
            z, logdet = self._coupling(z, context, l, forward_to_base=True)
            total = total + logdet
        return z, total

    def inverse_from_base(
        self, z: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """z ~ N(0,I) -> x in data space."""
        x = z
        for l in range(self.n_coupling - 1, -1, -1):
            x, _ = self._coupling(x, context, l, forward_to_base=False)
            x = self._inv_permute(x, l)
        return x


class PosteriorNet(nn.Module):
    """
    Set encoder + conditional RealNVP for p(theta | catalog), plus a categorical
    head for p(channel | catalog) over CE / CHE / SMT.

    Joint training target (factorized):
        log p(theta, channel | catalog) = log p(theta | catalog) + log p(channel | catalog)

    `theta` in `log_prob` / training must be z-scored with buffers `theta_mean`,
    `theta_std` (register_buffer) matching training data.
    """

    def __init__(
        self,
        event_input_dim: int = 6,
        theta_dim: int = THETA_DIM,
        hidden_dim: int = 128,
        ffn_dim: int = 512,
        num_encoder_layers: int = 2,
        num_heads: int = 4,
        n_coupling: int = 4,
        flow_hidden_dim: int = 64,
        dropout: float = 0.1,
        n_channels: int = N_CHANNELS,
        count_aware: bool = False,
        count_ref: float = 1024.0,
    ) -> None:
        super().__init__()
        self.count_aware = bool(count_aware)
        # 2026-11-22: log(N) is divided by log(count_ref). Old checkpoints used 1024.
        self.count_ref = float(count_ref)
        self.event_input_dim = event_input_dim
        self.theta_dim = theta_dim
        self.hidden_dim = hidden_dim
        self.n_channels = int(n_channels)
        self.encoder = SetTransformerEncoder(
            input_dim=event_input_dim,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            num_layers=num_encoder_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.flow = ConditionalRealNVP(
            dim=theta_dim,
            context_dim=hidden_dim,
            n_coupling=n_coupling,
            hidden_dim=flow_hidden_dim,
        )
        self.channel_head = nn.Linear(hidden_dim, self.n_channels)
        # 2026-10-08: a mean over events looks the same for 32 and 1024 events, so the
        # network cannot tell how much evidence it has. Optionally add a learned embedding
        # of log(number of events) to the pooled summary.
        self.n_embed = (nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                        if self.count_aware else None)
        self.prior_low = None
        self.prior_high = None
        self.register_buffer("theta_mean", torch.zeros(theta_dim))
        self.register_buffer("theta_std", torch.ones(theta_dim))

        for m in self.modules():
            if isinstance(m, nn.Linear) and not isinstance(m, MLP2):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def combine_losses(
        self, nll_theta: torch.Tensor, nll_channel: torch.Tensor, channel_loss_weight: float = 10.0
    ) -> torch.Tensor:
        """
        Combine the two per-batch-item loss terms into one scalar to backprop.

        Tried a learned-uncertainty-weighting scheme here (Kendall et al.
        2018) to avoid hand-picking channel_loss_weight -- it backfired: the
        flow's NLL is unbounded below (a flow can always concentrate more
        density and drive its own NLL to -infinity), so the learned weight
        for it collapsed and blew its precision up to 673x within 200 epochs,
        which is the opposite of what we wanted. A fixed constant is simpler
        and does not have that failure mode. Picking channel_loss_weight=10 is
        itself a guess (the flow NLL for this data sits around -20 to -150,
        cross-entropy around 1.0-3.0), not a solved problem -- but a simple
        wrong guess is easier to notice and fix than a fancy mechanism with
        its own bug.
        """
        return nll_theta.mean() + float(channel_loss_weight) * nll_channel.mean()

    def set_theta_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.theta_mean.copy_(mean.to(self.theta_mean.device))
        self.theta_std.copy_(std.to(self.theta_std.device).clamp_min(1e-8))

    def set_prior_box(self, low: torch.Tensor, high: torch.Tensor) -> None:
        """
        2026-11-02: keep the posterior inside the prior. The flow then works on
        logit((theta - low) / (high - low)), so its samples cannot leave the box.
        Without this, 42-56% of samples left it (docs/posterior_audit_2026-11-02.md).
        """
        self.prior_low = low.to(self.theta_mean.device)
        self.prior_high = high.to(self.theta_mean.device)

    def set_logistic_base(self, on: bool = True) -> None:
        """
        2026-11-09: base distribution of the flow. With the prior box, the flow works on
        logit(u) / (pi / sqrt(3)), and for theta uniform in the box that is exactly a logistic
        distribution of scale sqrt(3) / pi. A logistic base therefore makes the untrained flow
        equal to the prior, where a Gaussian base has thinner tails than the prior
        (docs/posterior_audit_2026-11-02.md, joint coverage of v3_post_mixed2).
        """
        self.logistic_base = bool(on)

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "logistic_base", False):
            return -0.5 * (z**2 + math.log(2 * math.pi)).sum(dim=-1)
        scale = math.sqrt(3.0) / math.pi
        y = z / scale
        return (-y - 2.0 * F.softplus(-y) - math.log(scale)).sum(dim=-1)

    def _base_sample(self, n: int, k: int, device, dtype) -> torch.Tensor:
        if not getattr(self, "logistic_base", False):
            return torch.randn(n, k, device=device, dtype=dtype)
        scale = math.sqrt(3.0) / math.pi
        u = torch.rand(n, k, device=device, dtype=dtype).clamp(1e-6, 1.0 - 1e-6)
        return scale * (torch.log(u) - torch.log1p(-u))

    def _unit_position(self, theta: torch.Tensor) -> torch.Tensor:
        u = (theta - self.prior_low) / (self.prior_high - self.prior_low)
        return u.clamp(1e-6, 1.0 - 1e-6)

    def _zscore(self, theta: torch.Tensor) -> torch.Tensor:
        if self.prior_low is not None:
            u = self._unit_position(theta)
            theta = torch.log(u) - torch.log1p(-u)
        return (theta - self.theta_mean) / self.theta_std

    def _zscore_inv(self, z: torch.Tensor) -> torch.Tensor:
        theta = z * self.theta_std + self.theta_mean
        if self.prior_low is not None:
            theta = self.prior_low + (self.prior_high - self.prior_low) * torch.sigmoid(theta)
        return theta

    def _theta_log_det(self, theta: torch.Tensor) -> torch.Tensor:
        """log |d(flow coordinates) / d(theta)| per row. Turns flow density into density in physical units."""
        log_det = -self.theta_std.log().sum() * torch.ones(theta.shape[:-1], device=theta.device, dtype=theta.dtype)
        if self.prior_low is not None:
            u = self._unit_position(theta)
            log_det = log_det + (-torch.log(u) - torch.log1p(-u) - torch.log(self.prior_high - self.prior_low)).sum(dim=-1)
        return log_det

    def encode_catalog(
        self, events: torch.Tensor, event_mask: torch.Tensor
    ) -> torch.Tensor:
        # events always arrive with 6 columns; the last 3 are constants, dropped when event_input_dim = 3
        h = self.encoder(events[..., : self.event_input_dim], event_mask)
        pooled = _masked_mean_pool(h, event_mask)
        if self.n_embed is not None:
            n = event_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            pooled = pooled + self.n_embed(torch.log(n) / math.log(self.count_ref))
        return pooled

    def channel_logits(
        self, events: torch.Tensor, event_mask: torch.Tensor
    ) -> torch.Tensor:
        """Return (B, n_channels) logits for CE / CHE / SMT."""
        c = self.encode_catalog(events, event_mask)
        return self.channel_head(c)

    def channel_log_prob(
        self,
        channel_id: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        channel_id: (B,) int64 in {0,1,2}
        -> (B,) log p(channel | catalog)
        """
        logits = self.channel_logits(events, event_mask)
        return -F.cross_entropy(logits, channel_id.long(), reduction="none")

    def loss_components(
        self,
        theta: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        channel_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single catalog encode → (nll_theta, nll_channel) each shape (B,).

        Prefer this in training so dropout is applied once per batch item.
        """
        c = self.encode_catalog(events, event_mask)
        x = self._zscore(theta)
        z, logdet = self.flow.forward_to_base(x, c)
        log_pz = self._base_log_prob(z)
        nll_theta = -(log_pz + logdet + self._theta_log_det(theta))
        logits = self.channel_head(c)
        nll_channel = F.cross_entropy(logits, channel_id.long(), reduction="none")
        return nll_theta, nll_channel

    def bnpe_log_q_pairs(
        self,
        theta: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Balanced NPE terms (Delaunoy et al. 2023, arXiv:2304.10978), added 2026-10-08.
        Returns (log q(theta_i | x_i), log q(theta_perm(i) | x_i)), each (B,), in
        physical-unit density (z-scoring Jacobian included). The second term pairs
        each catalog with another batch item's theta: a sample from p(theta)p(x).
        """
        c = self.encode_catalog(events, event_mask)
        x = self._zscore(theta)
        perm = torch.randperm(x.shape[0], device=x.device)
        out = []
        for xx, tt in ((x, theta), (x[perm], theta[perm])):
            z, logdet = self.flow.forward_to_base(xx, c)
            log_pz = self._base_log_prob(z)
            out.append(log_pz + logdet + self._theta_log_det(tt))
        return out[0], out[1]

    def log_prob(
        self,
        theta: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        channel_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        theta: (B, K) in **physical** units (same as CSV)
        events: (B, L, 6)
        event_mask: (B, L)
        channel_id: optional (B,) — when given, returns joint
            log p(theta, channel | catalog)
        -> (B,)
        """
        c = self.encode_catalog(events, event_mask)
        x = self._zscore(theta)
        z, logdet = self.flow.forward_to_base(x, c)
        log_pz = self._base_log_prob(z)
        lp = log_pz + logdet + self._theta_log_det(theta)
        if channel_id is not None:
            logits = self.channel_head(c)
            lp = lp - F.cross_entropy(logits, channel_id.long(), reduction="none")
        return lp

    @torch.no_grad()
    def sample(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        num_samples: int = 1000,
        return_channel: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        events: (B, L, 6), event_mask: (B, L)
        -> (B, num_samples, K) physical units
        If return_channel: also (B, num_samples) int64 channel ids sampled from p(c|catalog).
        """
        self.eval()
        c = self.encode_catalog(events, event_mask)  # (B, H)
        B = c.shape[0]
        K = self.theta_dim
        H = c.shape[1]
        c_rep = c.unsqueeze(1).expand(-1, num_samples, -1).reshape(
            B * num_samples, H
        )
        z = self._base_sample(B * num_samples, K, events.device, events.dtype)
        x = self.flow.inverse_from_base(z, c_rep)
        x = x.view(B, num_samples, K)
        theta = self._zscore_inv(x)
        if not return_channel:
            return theta
        logits = self.channel_head(c)  # (B, C)
        probs = F.softmax(logits, dim=-1)
        ch = torch.multinomial(probs, num_samples=int(num_samples), replacement=True)
        return theta, ch


class LitePosteriorNet(PosteriorNet):
    """Small defaults for CPU smoke tests and debugging."""

    def __init__(self, count_aware: bool = False, event_input_dim: int = 6, count_ref: float = 1024.0,
                 hidden_dim: int = 128, ffn_dim: int = 512, num_encoder_layers: int = 2, num_heads: int = 4,
                 n_coupling: int = 4, flow_hidden_dim: int = 64) -> None:
        # 2026-12-06: sizes are arguments (for the capacity test); the defaults are the sizes of every earlier network
        super().__init__(
            count_aware=count_aware,
            count_ref=count_ref,
            event_input_dim=event_input_dim,
            theta_dim=THETA_DIM,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            n_coupling=n_coupling,
            flow_hidden_dim=flow_hidden_dim,
            dropout=0.1,
            n_channels=N_CHANNELS,
        )
        self.sizes = dict(hidden_dim=hidden_dim, ffn_dim=ffn_dim, num_encoder_layers=num_encoder_layers,
                          num_heads=num_heads, n_coupling=n_coupling, flow_hidden_dim=flow_hidden_dim)


# Backwards-friendly aliases
LitePosteriorNetwork = LitePosteriorNet
PosteriorNetworkLite = LitePosteriorNet
