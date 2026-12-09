"""
CFM vector-field training animations (blog / talk style).

  LEFT   — p0 = N(0,1)
  CENTER — muted magma streamplot of u_θ + forward particle paths
           (fixed starts; endpoints move as the field learns)
  RIGHT  — p_data
  COLORBAR — |u_x| with frozen global clim

From-ckpt montage: calm prior → trained u_θ. Paths are forward-only so you
can see mass reorganize toward different p_data bumps over "training".
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

OBSERVABLES: Tuple[str, ...] = ("mchirp", "q", "z")
OBS_LABELS: Dict[str, str] = {
    "mchirp": r"$\mathcal{M}_c$ (normalized)",
    "q": r"$q$ (normalized)",
    "z": r"$z$ (normalized)",
}


def auto_anim_interval(total_steps: int, target_frames: int = 120) -> int:
    """Snapshot every N steps so ~target_frames frames cover the run (~10s at 12fps)."""
    return max(1, int(total_steps) // max(int(target_frames), 1))


def _gaussian_pdf(x: np.ndarray, mu: float = 0.0, sigma: float = 1.0) -> np.ndarray:
    z = (x - mu) / sigma
    return (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * z * z)


def _kde_1d(samples: np.ndarray, grid: np.ndarray, bandwidth: Optional[float] = None) -> np.ndarray:
    """Simple Gaussian KDE on a 1D grid (no scipy dependency required)."""
    s = np.asarray(samples, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.zeros_like(grid, dtype=np.float64)
    if bandwidth is None:
        std = float(np.std(s)) + 1e-8
        bandwidth = 1.06 * std * (s.size ** (-0.2))
        bandwidth = max(bandwidth, 0.05)
    if s.size > 8000:
        rng = np.random.default_rng(0)
        s = s[rng.choice(s.size, size=8000, replace=False)]
    diff = (grid[None, :] - s[:, None]) / bandwidth
    dens = np.exp(-0.5 * diff * diff).mean(axis=0) / (bandwidth * np.sqrt(2.0 * np.pi))
    return dens


@torch.no_grad()
def eval_velocity_slice(
    model: torch.nn.Module,
    *,
    obs_idx: int,
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    lambda_vec: np.ndarray,
    device: torch.device,
    log_rate: Optional[float] = None,
) -> np.ndarray:
    """Evaluate 1D velocity component i on a (x, t) grid. Returns V of shape (n_t, n_x)."""
    X, T = np.meshgrid(x_grid, t_grid)
    n_t, n_x = X.shape
    flat_x = X.reshape(-1)
    flat_t = T.reshape(-1)

    state = np.zeros((flat_x.size, 3), dtype=np.float32)
    state[:, obs_idx] = flat_x.astype(np.float32)

    xt = torch.from_numpy(state).to(device)
    tt = torch.from_numpy(flat_t.astype(np.float32)).to(device)

    lam = torch.from_numpy(np.asarray(lambda_vec, dtype=np.float32)).to(device)
    if lam.dim() == 1:
        lam = lam.unsqueeze(0)
    lam = lam.expand(xt.shape[0], -1)

    lr = None
    if log_rate is not None and getattr(model, "density_cond", False):
        lr = torch.full((xt.shape[0], 1), float(log_rate), device=device, dtype=torch.float32)

    if hasattr(model, "encode_context") and hasattr(model, "vector_field"):
        lam0 = lam[:1]
        lr0 = lr[:1] if lr is not None else None
        ctx0 = model.encode_context(lam0, log_rate=lr0)
        ctx = ctx0.expand(xt.shape[0], -1)
        vt = model.vector_field(xt, tt, ctx)
    else:
        vt = model(xt, tt, lam, log_rate=lr)
        if vt.dim() == 3:
            vt = vt.reshape(-1, 3)

    v_i = vt[:, obs_idx].detach().cpu().numpy().reshape(n_t, n_x)
    return v_i.astype(np.float64)


@torch.no_grad()
def integrate_trajectories(
    model: torch.nn.Module,
    *,
    obs_idx: int,
    x0: np.ndarray,
    n_steps: int,
    lambda_vec: np.ndarray,
    device: torch.device,
    log_rate: Optional[float] = None,
) -> np.ndarray:
    """Euler-integrate 1D-slice trajectories (other dims fixed at 0). Prefer integrate_trajectories_3d."""
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = [x.copy()]
    dt = 1.0 / float(n_steps)

    lam = torch.from_numpy(np.asarray(lambda_vec, dtype=np.float32)).to(device)
    if lam.dim() == 1:
        lam = lam.unsqueeze(0)

    if hasattr(model, "encode_context") and hasattr(model, "vector_field"):
        lr0 = None
        if log_rate is not None and getattr(model, "density_cond", False):
            lr0 = torch.tensor([[float(log_rate)]], device=device, dtype=torch.float32)
        ctx0 = model.encode_context(lam[:1], log_rate=lr0)
    else:
        ctx0 = None

    for k in range(n_steps):
        t_val = (k + 0.5) * dt
        state = np.zeros((x.size, 3), dtype=np.float32)
        state[:, obs_idx] = x.astype(np.float32)
        xt = torch.from_numpy(state).to(device)
        tt = torch.full((x.size,), t_val, device=device, dtype=torch.float32)
        if ctx0 is not None:
            ctx = ctx0.expand(x.size, -1)
            vt = model.vector_field(xt, tt, ctx)
        else:
            lam_b = lam.expand(x.size, -1)
            lr = None
            if log_rate is not None and getattr(model, "density_cond", False):
                lr = torch.full((x.size, 1), float(log_rate), device=device, dtype=torch.float32)
            vt = model(xt, tt, lam_b, log_rate=lr)
            if vt.dim() == 3:
                vt = vt.reshape(-1, 3)
        v = vt[:, obs_idx].detach().cpu().numpy()
        x = x + dt * v
        traj.append(x.copy())
    return np.stack(traj, axis=1)


@torch.no_grad()
def integrate_trajectories_3d(
    model: torch.nn.Module,
    *,
    obs_idx: int,
    x0: np.ndarray,
    n_steps: int,
    lambda_vec: np.ndarray,
    device: torch.device,
    log_rate: Optional[float] = None,
    lambda_batch: Optional[np.ndarray] = None,
    log_rate_batch: Optional[np.ndarray] = None,
    reverse: bool = False,
) -> np.ndarray:
    """
    Euler-integrate full 3D CFM trajectories; return the obs_idx component vs time.

    If ``lambda_batch`` has shape (N, D), each particle gets its own context (needed
    to reproduce a *mixture* over Λ matching pooled p_data multimodality).
    ``reverse=True`` integrates t: 1→0 with −u (for mode-covering seeds from data).
    """
    x = np.asarray(x0, dtype=np.float64)
    if x.ndim == 1:
        rng = np.random.default_rng(0)
        x3 = rng.normal(0.0, 1.0, size=(x.size, 3))
        x3[:, obs_idx] = x
        x = x3
    else:
        x = x.copy()
    assert x.ndim == 2 and x.shape[1] == 3

    n = x.shape[0]
    dt = 1.0 / float(n_steps)
    sign = -1.0 if reverse else 1.0

    use_batch = lambda_batch is not None
    if use_batch:
        lam_np = np.asarray(lambda_batch, dtype=np.float32)
        assert lam_np.shape[0] == n
        lam_t = torch.from_numpy(lam_np).to(device)
        lr_t = None
        if log_rate_batch is not None and getattr(model, "density_cond", False):
            lr_t = torch.from_numpy(
                np.asarray(log_rate_batch, dtype=np.float32).reshape(n, 1)
            ).to(device)
        elif log_rate is not None and getattr(model, "density_cond", False):
            lr_t = torch.full((n, 1), float(log_rate), device=device, dtype=torch.float32)
        if hasattr(model, "encode_context") and hasattr(model, "vector_field"):
            ctx_all = model.encode_context(lam_t, log_rate=lr_t)
        else:
            ctx_all = None
    else:
        lam = torch.from_numpy(np.asarray(lambda_vec, dtype=np.float32)).to(device)
        if lam.dim() == 1:
            lam = lam.unsqueeze(0)
        if hasattr(model, "encode_context") and hasattr(model, "vector_field"):
            lr0 = None
            if log_rate is not None and getattr(model, "density_cond", False):
                lr0 = torch.tensor([[float(log_rate)]], device=device, dtype=torch.float32)
            ctx0 = model.encode_context(lam[:1], log_rate=lr0)
            ctx_all = ctx0.expand(n, -1)
            lam_t = None
            lr_t = None
        else:
            ctx_all = None
            lam_t = lam.expand(n, -1)
            lr_t = None
            if log_rate is not None and getattr(model, "density_cond", False):
                lr_t = torch.full((n, 1), float(log_rate), device=device, dtype=torch.float32)

    comp = [x[:, obs_idx].copy()]
    for k in range(n_steps):
        if reverse:
            t_val = 1.0 - (k + 0.5) * dt
        else:
            t_val = (k + 0.5) * dt
        xt = torch.from_numpy(x.astype(np.float32)).to(device)
        tt = torch.full((n,), t_val, device=device, dtype=torch.float32)
        if ctx_all is not None:
            vt = model.vector_field(xt, tt, ctx_all)
        else:
            vt = model(xt, tt, lam_t, log_rate=lr_t)
            if vt.dim() == 3:
                vt = vt.reshape(-1, 3)
        v = vt.detach().cpu().numpy()
        x = x + sign * dt * v
        comp.append(x[:, obs_idx].copy())
    out = np.stack(comp, axis=1)
    if reverse:
        out = out[:, ::-1]  # display as t: 0→1
    return out


def _select_mode_cover_events(
    joint_norm: np.ndarray,
    obs_idx: int,
    n_cover: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Pick event indices whose obs values cover the empirical marginal (all bumps)."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(joint_norm[:, obs_idx], dtype=np.float64)
    # Quantile targets span the full support so secondary / tail lumps get paths.
    qs = np.linspace(0.02, 0.98, max(n_cover, 2))
    targets = np.quantile(vals, qs)
    chosen: List[int] = []
    used = set()
    for tgt in targets:
        # nearest unused event to this quantile
        order = np.argsort(np.abs(vals - float(tgt)))
        for j in order[:50]:
            ji = int(j)
            if ji not in used:
                used.add(ji)
                chosen.append(ji)
                break
    # fill if needed
    while len(chosen) < n_cover:
        j = int(rng.integers(0, len(vals)))
        if j not in used:
            used.add(j)
            chosen.append(j)
    return np.asarray(chosen[:n_cover], dtype=np.int64)


class BlendedFlowModel(torch.nn.Module):
    """
    Display model: u = (1-α)·u_prior + α·u_trained.

    Default prior is *calm*: near-zero velocity with a tiny low-frequency
    undulation. That gives horizontal, presentation-friendly early frames
    (no spaghetti / hot magnitude bands). High-frequency noise looks random
    but reads as visual clutter in a talk GIF.
    """

    def __init__(
        self,
        trained: torch.nn.Module,
        *,
        alpha: float = 1.0,
        seed: int = 0,
        noise_scale: float = 1.0,
        n_features: int = 24,
        prior: str = "calm",
        calm_frac: float = 0.06,
    ) -> None:
        super().__init__()
        self.trained = trained
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.density_cond = bool(getattr(trained, "density_cond", False))
        self.prior = str(prior)
        self.calm_frac = float(calm_frac)
        rng = np.random.default_rng(int(seed))
        # Low-frequency RFF only (W~0.35) — gentle swells, not spaghetti.
        self.register_buffer(
            "_W", torch.tensor(rng.normal(0.0, 0.35, size=(n_features, 4)), dtype=torch.float32)
        )
        self.register_buffer(
            "_b", torch.tensor(rng.uniform(0.0, 2.0 * np.pi, size=(n_features,)), dtype=torch.float32)
        )
        self.register_buffer(
            "_A", torch.tensor(rng.normal(0.0, 1.0, size=(3, n_features)), dtype=torch.float32)
        )
        self.noise_scale = float(noise_scale)

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))

    def encode_context(self, lam: torch.Tensor, log_rate: Optional[torch.Tensor] = None):
        return self.trained.encode_context(lam, log_rate=log_rate)

    def _prior_field(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.prior in ("zero", "none"):
            return torch.zeros_like(x)
        # calm: tiny smooth undulation ≪ trained |u|
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        inp = torch.cat([x, t], dim=-1)
        phi = torch.cos(inp @ self._W.T + self._b) * (2.0 / float(self._W.shape[0])) ** 0.5
        amp = self.noise_scale * self.calm_frac
        return (phi @ self._A.T) * amp

    def vector_field(self, x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        v_t = self.trained.vector_field(x, t, ctx)
        if self.alpha >= 1.0 - 1e-8:
            return v_t
        v_p = self._prior_field(x, t)
        if self.alpha <= 1e-8:
            return v_p
        return (1.0 - self.alpha) * v_p + self.alpha * v_t



def render_frame(
    model: torch.nn.Module,
    *,
    obs_name: str,
    obs_idx: int,
    step: int,
    lambda_vec: np.ndarray,
    train_marginal_1d: np.ndarray,
    out_path: Path,
    device: Optional[torch.device] = None,
    log_rate: Optional[float] = None,
    x_lim: Tuple[float, float] = (-3.5, 3.5),
    n_x: int = 80,
    n_t: int = 56,
    n_particles: int = 96,
    traj_steps: int = 48,
    dpi: int = 180,
    v_clim: Optional[float] = None,
    seed: int = 0,
    # Mixture-Λ / mode-covering (pooled multimodal p_data):
    lambda_bank: Optional[np.ndarray] = None,
    log_rate_bank: Optional[np.ndarray] = None,
    lambda_weights: Optional[np.ndarray] = None,
    joint_events_norm: Optional[np.ndarray] = None,
    joint_grid_idx: Optional[np.ndarray] = None,
) -> Tuple[Path, float]:
    """Render one blog-style VF frame. Returns (path, |u_x| p95)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "mathtext.fontset": "dejavusans",
            "axes.linewidth": 0.8,
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    if device is None:
        device = next(model.parameters()).device

    x_grid = np.linspace(x_lim[0], x_lim[1], n_x)
    t_grid = np.linspace(0.0, 1.0, n_t)
    V_xt = eval_velocity_slice(
        model,
        obs_idx=obs_idx,
        x_grid=x_grid,
        t_grid=t_grid,
        lambda_vec=lambda_vec,
        device=device,
        log_rate=log_rate,
    )
    # V_xt: (n_t, n_x); for pcolormesh / streamplot we want (n_x, n_t) or matching mesh.
    Ux = V_xt  # u_x(t, x)

    dens_x = np.linspace(x_lim[0], x_lim[1], 320)
    p0 = _gaussian_pdf(dens_x)
    p1 = _kde_1d(train_marginal_1d, dens_x)
    p0 = p0 / (p0.max() + 1e-12)
    p1 = p1 / (p1.max() + 1e-12)

    ux_abs_p95 = float(np.percentile(np.abs(Ux), 95))
    clim = float(v_clim) if v_clim is not None and v_clim > 0 else max(ux_abs_p95, 0.35)

    # Forward paths (mixture Λ) + dense streamplot — restore 21-22-32 look,
    # but emphasize curved streamlines over straight path chords.
    rng = np.random.default_rng(seed + 17 * obs_idx)
    use_mixture = lambda_bank is not None and len(lambda_bank) > 0
    # Keep particle guides sparse so the visualization reads as
    # "contour-like streamlines" (vector-field picture) rather than
    # "straight spaghetti chords" (pairing illusion).
    n_show = max(12, min(18, int(n_particles) if n_particles > 0 else 24))
    x0 = rng.normal(0.0, 1.0, size=(n_show, 3))
    n_grid = max(6, n_show // 3)
    x0[:n_grid, obs_idx] = np.linspace(-2.2, 2.2, n_grid)

    lambda_batch = None
    log_rate_batch = None
    if use_mixture:
        bank = np.asarray(lambda_bank, dtype=np.float32)
        n_bank = int(bank.shape[0])
        if lambda_weights is not None and len(lambda_weights) == n_bank:
            w = np.asarray(lambda_weights, dtype=np.float64)
            w = np.maximum(w, 0.0)
            w = w / (w.sum() + 1e-12)
            picks = rng.choice(n_bank, size=n_show, replace=True, p=w)
        else:
            picks = rng.choice(n_bank, size=n_show, replace=True)
        lambda_batch = bank[picks]
        if log_rate_bank is not None and len(log_rate_bank) == n_bank:
            log_rate_batch = np.asarray(log_rate_bank, dtype=np.float32)[picks]

    traj = integrate_trajectories_3d(
        model,
        obs_idx=obs_idx,
        x0=x0,
        n_steps=max(traj_steps, 64),
        lambda_vec=lambda_vec,
        device=device,
        log_rate=log_rate,
        lambda_batch=lambda_batch,
        log_rate_batch=log_rate_batch,
    )
    t_traj = np.linspace(0.0, 1.0, traj.shape[1])
    x_end = traj[:, -1]
    dens_at_end = np.interp(x_end, dens_x, p1)
    dens_at_end = dens_at_end / (float(np.max(dens_at_end)) + 1e-12)
    dens_norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    path_cmap = plt.get_cmap("YlOrRd")

    # Dark / transparent theme (matches presentation overlays; ink pops on black).
    ink = "#E8EEF7"
    muted = "#A8B3C4"
    src_fill, src_line = "#3AA0FF", "#7EC8FF"
    tgt_fill, tgt_line = "#FF5A4E", "#FF9A8B"

    fig = plt.figure(figsize=(10.2, 5.6), facecolor="none", dpi=dpi)
    gs = GridSpec(
        1,
        4,
        width_ratios=[0.95, 5.0, 0.95, 0.20],
        wspace=0.08,
        left=0.07,
        right=0.96,
        top=0.86,
        bottom=0.12,
    )
    ax_l = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[0, 2])
    ax_cb = fig.add_subplot(gs[0, 3])

    for ax in (ax_l, ax_c, ax_r, ax_cb):
        ax.set_facecolor("none")
        ax.patch.set_alpha(0.0)

    ax_l.fill_betweenx(dens_x, 0.0, p0, color=src_fill, alpha=0.92, linewidth=0, zorder=1)
    ax_l.plot(p0, dens_x, color=src_line, lw=2.2, zorder=2)
    ax_l.set_xlim(0.0, 1.18)
    ax_l.set_ylim(x_lim)
    ax_l.invert_xaxis()
    ax_l.set_xticks([])
    ax_l.set_ylabel(OBS_LABELS.get(obs_name, r"normalized $x$"), fontsize=11, color=ink)
    ax_l.set_title(r"$p_0=\mathcal{N}(0,1)$", fontsize=12, color=src_line, pad=8)
    for spine in ("top", "right", "bottom"):
        ax_l.spines[spine].set_visible(False)
    ax_l.spines["left"].set_color(muted)
    ax_l.tick_params(axis="y", colors=ink, length=3)

    ax_r.fill_betweenx(dens_x, 0.0, p1, color=tgt_fill, alpha=0.92, linewidth=0, zorder=1)
    ax_r.plot(p1, dens_x, color=tgt_line, lw=2.2, zorder=2)
    ax_r.set_xlim(0.0, 1.18)
    ax_r.set_ylim(x_lim)
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    ax_r.set_title(r"$p_{\mathrm{data}}$", fontsize=12, color=tgt_line, pad=8)
    for spine in ("top", "left", "bottom"):
        ax_r.spines[spine].set_visible(False)

    # --- Center: magma |u| + dense curved streamlines + soft mixture paths ---
    Tm, Xm = np.meshgrid(t_grid, x_grid)  # both (n_x, n_t)
    Ux_Tx = Ux.T  # (n_x, n_t)
    Mag = np.abs(Ux_Tx)

    norm = mcolors.Normalize(vmin=0.0, vmax=clim)
    magma = plt.get_cmap("magma")
    hm = ax_c.pcolormesh(
        Tm,
        Xm,
        Mag,
        cmap=magma,
        norm=norm,
        shading="auto",
        alpha=0.32,
        zorder=1,
        rasterized=True,
    )

    field_strength = float(ux_abs_p95 / max(clim, 1e-6))
    # Contour-y curved lines are the main story (not straight path chords).
    try:
        sp = ax_c.streamplot(
            t_grid,
            x_grid,
            np.ones_like(Ux_Tx),
            Ux_Tx,
            color=Mag,
            cmap=magma,
            norm=norm,
            density=2.0 + 0.8 * min(field_strength, 1.0),
            linewidth=1.28,
            arrowsize=1.08,
            arrowstyle="-|>",
            minlength=0.08,
            maxlength=5.0,
            zorder=3,
        )
        if hasattr(sp, "lines"):
            sp.lines.set_alpha(0.78)
    except Exception:
        step_t = max(1, n_t // 14)
        step_x = max(1, n_x // 16)
        Tt = Tm[::step_x, ::step_t]
        Xx = Xm[::step_x, ::step_t]
        Vx = Ux_Tx[::step_x, ::step_t]
        Mm = Mag[::step_x, ::step_t]
        x_span = float(x_lim[1] - x_lim[0])
        Vx_disp = Vx * (1.0 / max(x_span, 1e-6)) * 4.0
        ax_c.quiver(
            Tt,
            Xx,
            np.ones_like(Tt),
            Vx_disp,
            Mm,
            cmap=magma,
            norm=norm,
            angles="xy",
            scale_units="xy",
            scale=6.5,
            width=0.003,
            alpha=0.70,
            zorder=3,
        )

    # Soft mixture guide paths (secondary to streamlines) — thin, not dominant.
    path_alpha_base = 0.12 + 0.18 * min(field_strength, 1.0)
    order = np.argsort(dens_at_end)
    for i in order:
        d = float(dens_at_end[i])
        c = path_cmap(dens_norm(d))
        a = path_alpha_base * (0.22 + 0.58 * d)
        lw = 0.45 + 0.55 * d
        ax_c.plot(
            t_traj,
            traj[i],
            color="#0B1220",
            lw=lw + 0.35,
            alpha=0.18,
            zorder=4,
            solid_capstyle="round",
        )
        ax_c.plot(
            t_traj,
            traj[i],
            color=c,
            lw=lw,
            alpha=a,
            zorder=5,
            solid_capstyle="round",
        )
        ax_c.plot(
            [0.97, 1.0],
            [traj[i, -1], traj[i, -1]],
            color=c,
            lw=max(0.7, 1.2 * d),
            alpha=min(1.0, 0.35 + 0.35 * d),
            zorder=6,
            solid_capstyle="butt",
            clip_on=False,
        )
    ax_c.scatter(
        np.zeros(traj.shape[0]),
        traj[:, 0],
        s=16,
        c=src_line,
        edgecolors="white",
        linewidths=0.35,
        zorder=7,
        alpha=0.85,
    )
    ax_c.scatter(
        np.ones(traj.shape[0]),
        traj[:, -1],
        s=10.0 + 30.0 * dens_at_end,
        c=[path_cmap(dens_norm(float(d))) for d in dens_at_end],
        edgecolors="white",
        linewidths=0.40,
        zorder=7,
    )

    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(x_lim)
    ax_c.set_xlabel(r"flow time $t$", fontsize=11, labelpad=6, color=ink)
    ax_c.set_yticks([])
    ax_c.set_title(
        rf"Learning  $u_\theta$  —  {obs_name}",
        fontsize=13,
        pad=8,
        color=ink,
    )
    ax_c.text(
        0.98,
        0.02,
        (
            r"streamlines + mixture-$\Lambda$ guides; color $\propto p_{\mathrm{data}}$"
            if use_mixture
            else r"streamlines; path color $\propto p_{\mathrm{data}}$ at end"
        ),
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=muted,
        zorder=10,
    )
    for spine in ax_c.spines.values():
        spine.set_color("#4B5568")
    ax_c.tick_params(axis="x", colors=ink, length=3)

    ax_c.text(
        0.02,
        0.98,
        f"step {step:,}",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=ink,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#0B1220",
            "edgecolor": "#4B5568",
            "alpha": 0.78,
        },
        zorder=10,
    )

    cb = fig.colorbar(hm, cax=ax_cb)
    cb.set_label(r"magnitude  $|u_x(x,t)|$", fontsize=10, labelpad=8, color=ink)
    cb.ax.tick_params(labelsize=8, length=2, colors=ink)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#6B7280")
    cb.ax.yaxis.set_tick_params(color=ink)
    cb.ax.set_facecolor("none")
    cb.ax.patch.set_alpha(0.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # RGBA PNG with true transparency (same convention as prior vf_anim frames).
    fig.savefig(
        out_path,
        dpi=dpi,
        facecolor="none",
        edgecolor="none",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)
    return out_path, ux_abs_p95


class VFAnimWriter:
    """Accumulate per-observable frames and stitch GIF/MP4 at finalize()."""

    def __init__(
        self,
        out_dir: Path,
        *,
        observables: Sequence[str] = OBSERVABLES,
        fps: int = 12,
        dpi: int = 180,
        n_x: int = 80,
        n_t: int = 56,
        n_particles: int = 96,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.observables = tuple(observables)
        self.fps = int(fps)
        self.dpi = int(dpi)
        self.n_x = int(n_x)
        self.n_t = int(n_t)
        self.n_particles = int(n_particles)
        self.frame_dirs = {name: self.out_dir / "frames" / name for name in self.observables}
        for d in self.frame_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.frames: Dict[str, List[Path]] = {name: [] for name in self.observables}
        self._frame_count = 0
        # Frozen global |u_x| color scale (set via set_global_v_clim / lock_v_clim_from_model).
        self._v_clim: Dict[str, float] = {name: 0.0 for name in self.observables}
        self._clim_locked: bool = False
        # Optional mixture-Λ / mode-cover context (set via set_mixture_context).
        self.lambda_bank: Optional[np.ndarray] = None
        self.log_rate_bank: Optional[np.ndarray] = None
        self.lambda_weights: Optional[np.ndarray] = None
        self.joint_events_norm: Optional[np.ndarray] = None
        self.joint_grid_idx: Optional[np.ndarray] = None

    def set_mixture_context(
        self,
        *,
        lambda_bank: np.ndarray,
        log_rate_bank: Optional[np.ndarray] = None,
        lambda_weights: Optional[np.ndarray] = None,
        joint_events_norm: Optional[np.ndarray] = None,
        joint_grid_idx: Optional[np.ndarray] = None,
    ) -> None:
        """Enable mixture-Λ trajectories + reverse seeds from real events (multimodal)."""
        self.lambda_bank = np.asarray(lambda_bank, dtype=np.float32)
        self.log_rate_bank = (
            None if log_rate_bank is None else np.asarray(log_rate_bank, dtype=np.float32)
        )
        self.lambda_weights = (
            None if lambda_weights is None else np.asarray(lambda_weights, dtype=np.float64)
        )
        self.joint_events_norm = (
            None if joint_events_norm is None else np.asarray(joint_events_norm, dtype=np.float32)
        )
        self.joint_grid_idx = (
            None if joint_grid_idx is None else np.asarray(joint_grid_idx, dtype=np.int64)
        )

    def set_global_v_clim(self, clim_by_obs: Dict[str, float]) -> None:
        """Freeze a constant colorbar range for every frame (recommended)."""
        for name, val in clim_by_obs.items():
            if name in self._v_clim:
                self._v_clim[name] = max(float(val), 0.5)
        self._clim_locked = True

    def lock_v_clim_from_model(
        self,
        model: torch.nn.Module,
        *,
        lambda_vec: np.ndarray,
        device: Optional[torch.device] = None,
        log_rate: Optional[float] = None,
        x_lim: Tuple[float, float] = (-3.5, 3.5),
        pad: float = 1.15,
    ) -> Dict[str, float]:
        """Evaluate |u_x| p95 on the (final) model and freeze that as the GIF clim."""
        if device is None:
            device = next(model.parameters()).device
        x_grid = np.linspace(x_lim[0], x_lim[1], self.n_x)
        t_grid = np.linspace(0.0, 1.0, self.n_t)
        out: Dict[str, float] = {}
        model.eval()
        for name in self.observables:
            V = eval_velocity_slice(
                model,
                obs_idx=OBSERVABLES.index(name),
                x_grid=x_grid,
                t_grid=t_grid,
                lambda_vec=lambda_vec,
                device=device,
                log_rate=log_rate,
            )
            p95 = float(np.percentile(np.abs(V), 95))
            out[name] = max(pad * p95, 0.5)
        self.set_global_v_clim(out)
        return out

    def snapshot(
        self,
        model: torch.nn.Module,
        *,
        step: int,
        lambda_vec: np.ndarray,
        marginals_norm: Dict[str, np.ndarray],
        device: Optional[torch.device] = None,
        log_rate: Optional[float] = None,
    ) -> None:
        """Render one frame per observable at the given training step."""
        model.eval()
        for name in self.observables:
            idx = OBSERVABLES.index(name)
            out = self.frame_dirs[name] / f"frame_{self._frame_count:05d}_step{step:06d}.png"
            # Prefer frozen global clim; otherwise use whatever we have so far.
            clim = self._v_clim[name] if self._v_clim[name] > 0 else None
            _, v_p95 = render_frame(
                model,
                obs_name=name,
                obs_idx=idx,
                step=step,
                lambda_vec=lambda_vec,
                train_marginal_1d=marginals_norm[name],
                out_path=out,
                device=device,
                log_rate=log_rate,
                v_clim=clim,
                dpi=self.dpi,
                n_x=self.n_x,
                n_t=self.n_t,
                n_particles=self.n_particles,
                lambda_bank=self.lambda_bank,
                log_rate_bank=self.log_rate_bank,
                lambda_weights=self.lambda_weights,
                joint_events_norm=self.joint_events_norm,
                joint_grid_idx=self.joint_grid_idx,
            )
            if not self._clim_locked:
                # Bootstrap only (first frame); then freeze so the bar never drifts.
                if self._v_clim[name] <= 0:
                    self._v_clim[name] = max(1.15 * float(v_p95), 0.5)
                    # Lock as soon as all observables have a clim.
                    if all(self._v_clim[n] > 0 for n in self.observables):
                        self._clim_locked = True
            self.frames[name].append(out)
        self._frame_count += 1

    def finalize(self) -> Dict[str, Path]:
        """Stitch frames → GIF (and MP4 if ffmpeg available). Returns path map."""
        results: Dict[str, Path] = {}
        for name in self.observables:
            paths = self.frames[name]
            if not paths:
                continue
            gif_path = self.out_dir / f"cfm_vf_{name}.gif"
            self._write_gif(paths, gif_path)
            results[name] = gif_path
            mp4_path = self.out_dir / f"cfm_vf_{name}.mp4"
            if self._write_mp4(paths, mp4_path):
                results[f"{name}_mp4"] = mp4_path
        return results

    @staticmethod
    def _composite_on_black(im: "Image.Image") -> "Image.Image":
        """RGBA → RGB on pure black. Avoids GIF chroma-key pink flashes."""
        from PIL import Image

        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")

    def _write_gif(self, frame_paths: List[Path], out_gif: Path) -> None:
        """GIF on solid black (PNG frames stay transparent for slides/editors)."""
        from PIL import Image

        rgba_frames = [Image.open(p).convert("RGBA") for p in frame_paths]
        if not rgba_frames:
            return
        max_w = 1600
        if rgba_frames[0].width > max_w:
            ratio = max_w / float(rgba_frames[0].width)
            new_size = (max_w, max(1, int(rgba_frames[0].height * ratio)))
            rgba_frames = [
                im.resize(new_size, Image.Resampling.LANCZOS) for im in rgba_frames
            ]

        frames = [self._composite_on_black(im) for im in rgba_frames]
        duration_ms = int(round(1000.0 / max(self.fps, 1)))
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
            disposal=2,
        )

    def _write_mp4(self, frame_paths: List[Path], out_mp4: Path) -> bool:
        """MP4 has no alpha — composite transparent frames onto black."""
        from PIL import Image

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None or not frame_paths:
            return False

        tmp_dir = out_mp4.parent / f".mp4_frames_{out_mp4.stem}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        composited: List[Path] = []
        try:
            for i, p in enumerate(frame_paths):
                out = self._composite_on_black(Image.open(p))
                dest = tmp_dir / f"frame_{i:05d}.png"
                out.save(dest)
                composited.append(dest)

            list_file = out_mp4.with_suffix(".txt")
            with open(list_file, "w") as f:
                for p in composited:
                    f.write(f"file '{p.resolve()}'\n")
                    f.write(f"duration {1.0 / max(self.fps, 1):.6f}\n")
                f.write(f"file '{composited[-1].resolve()}'\n")
            vf = "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos,format=yuv420p"
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-vf",
                vf,
                "-r",
                str(self.fps),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "medium",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            list_file.unlink(missing_ok=True)
            return out_mp4.exists()
        except (subprocess.CalledProcessError, OSError):
            return False
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def cache_normalized_marginals(
    marginal_obs: np.ndarray,
    normalizer: Dict,
    *,
    max_samples: int = 100_000,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Build per-observable normalized 1D arrays for the right-hand density strips."""
    from models.cfm_emulator import normalize_obs

    x = np.asarray(marginal_obs, dtype=np.float32)
    if len(x) > max_samples:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    xn = normalize_obs(x, normalizer)
    return {name: xn[:, i].astype(np.float64) for i, name in enumerate(OBSERVABLES)}
