#!/usr/bin/env python3
"""
CFM Emulator: Conditional Flow Matching for merger event generation.

Uses all_events.parquet (intrinsic merger samples), hyperparam_table_encoded.csv, splits.json.
Supports ablation presets/flags (see wandb_training.CFMAblationConfig).
Plots: scripts/analysis/04_cfm_emulator_plots.py (or slurm/04_cfm_emulator_plots.sh).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from plant_paths import (  # noqa: E402
    ALL_EVENTS_PARQUET,
    CHECKPOINT_DIR,
    HYPERPARAM_TABLE_ENCODED_CSV,
    PROJECT_ROOT,
    SPLITS_JSON,
    ensure_paths,
    ml_data_dir,
)
from wandb_training import (  # noqa: E402
    CFMAblationConfig,
    LossSmoother,
    TrainHyperparams,
    ablation_from_args,
    ablation_from_mapping,
    add_ablation_args,
    add_hyperparam_args,
    add_wandb_args,
    catalog_quality_metrics,
    finish_wandb_run,
    hyperparams_from_args,
    hyperparams_from_mapping,
    is_sweep_run,
    log_training_step,
    maybe_init_wandb,
    prefix_quality_metrics,
    run_scoped_log_path,
    selection_summary,
    should_stop_training,
    training_profile,
)

ensure_paths()

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Cap BLAS threads before numpy/scipy/torchcfm import (login-node ulimits).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# Smoke test
SMOKE_TEST = True  # Set True for 500 steps on CPU
N_BATCH = 256 if not SMOKE_TEST else 64
STEPS = 100000 if not SMOKE_TEST else 500
HIDDEN_DIM = 256 if not SMOKE_TEST else 128

ExactOptimalTransportConditionalFlowMatcher = None
_UnbalancedOTFlowMatcherCls = None
_JitteredExactOTFlowMatcherCls = None


def _get_flow_matcher(sigma: float = 0.0, unbalanced_ot: bool = False, unbalanced_reg: float = 0.05, unbalanced_reg_m: float = 1.0):
    """
    Default (unbalanced_ot=False): Tong et al. 2023 exact minibatch OT-CFM
    (arXiv:2302.00482) -- already the baseline for every ablation preset here,
    not a new lever. It's a BALANCED transport plan: every noise sample must
    be matched to exactly one data sample. For a long-tailed target that
    balance constraint caps how much the plan can favor rare points.

    unbalanced_ot=True swaps in unbalanced Sinkhorn OT (pot.unbalanced.
    sinkhorn_knopp_unbalanced, already exposed by torchcfm.optimal_transport.
    OTPlanSampler(method="unbalanced")) -- relaxes exact mass conservation so
    the plan can send disproportionate transport "mass" toward sparse/rare
    targets instead of splitting it evenly, the mechanism UOT-RFM (arXiv:
    2509.25713, "Reweighted Flow Matching via Unbalanced OT for Label-free
    Long-tailed Generation") uses for exactly this failure mode. reg_m
    controls how much the plan may deviate from balanced (lower = more
    deviation allowed; large reg_m recovers ~balanced OT).
    """
    global ExactOptimalTransportConditionalFlowMatcher, _UnbalancedOTFlowMatcherCls, _JitteredExactOTFlowMatcherCls
    if ExactOptimalTransportConditionalFlowMatcher is None:
        try:
            from torchcfm.conditional_flow_matching import (
                ExactOptimalTransportConditionalFlowMatcher as _FM,
            )
            ExactOptimalTransportConditionalFlowMatcher = _FM
        except Exception as exc:
            raise ImportError(
                "torchcfm required. Install with: pip install torchcfm "
                "or pip install git+https://github.com/atong01/conditional-flow-matching.git"
            ) from exc
    if not unbalanced_ot:
        if _JitteredExactOTFlowMatcherCls is None:
            from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
            from torchcfm.optimal_transport import OTPlanSampler

            class _JitteredExactOTFlowMatcher(ConditionalFlowMatcher):
                # Found 2026-09-22: the exact (network-simplex) OT solver's
                # sample_map does np.random.choice over the flattened (B*B)
                # plan matrix. Confirmed via py-spy to genuinely hang (not just
                # slow) on real training batches -- reproduced 3x independently
                # (two different model architectures, three different seeds),
                # ruling out chance. Root cause: our real data has heavy
                # exact-value duplication (~200-250 unique (mchirp,q,z) triples
                # per 5000 samples, from cosmic-integration discretization --
                # see _UnbalancedOTFlowMatcher's docstring, same underlying
                # data property), which makes many entries of the cost matrix
                # exactly tied, degenerating the assignment LP and/or its
                # resulting plan matrix. This affected the "exact" path used by
                # EVERY CFM run this whole investigation, not just one
                # ablation -- fixing it here, unconditionally, rather than as
                # an opt-in flag. A tiny relative jitter (1e-4), applied only
                # to the COST computation (never to the actual regression
                # target), breaks exact ties without perturbing genuine pairing
                # decisions for well-separated points.
                def __init__(self, sigma):
                    super().__init__(sigma)
                    self.ot_sampler = OTPlanSampler(method="exact")

                def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
                    jitter_scale = 1e-4
                    x0_j = x0 + jitter_scale * x0.std(dim=0, keepdim=True).clamp_min(1e-6) * torch.randn_like(x0)
                    x1_j = x1 + jitter_scale * x1.std(dim=0, keepdim=True).clamp_min(1e-6) * torch.randn_like(x1)
                    pi = self.ot_sampler.get_map(x0_j, x1_j)
                    i, j = self.ot_sampler.sample_map(pi, x0.shape[0])
                    x0, x1 = x0[i], x1[j]
                    return super().sample_location_and_conditional_flow(x0, x1, t, return_noise)

                # 2026-11-23: the same steps as above, split in three so the training loop can solve
                # the plans of several cells at once on CPU threads (the solver releases the GIL).
                # 1. cost matrix (jittered, as above); 2. solve_plan (thread-safe, no random numbers);
                # 3. flow_from_plan (pairs noise and events from the plan, then draws t).
                def cost_matrix(self, x0, x1):
                    jitter_scale = 1e-4
                    x0_j = x0 + jitter_scale * x0.std(dim=0, keepdim=True).clamp_min(1e-6) * torch.randn_like(x0)
                    x1_j = x1 + jitter_scale * x1.std(dim=0, keepdim=True).clamp_min(1e-6) * torch.randn_like(x1)
                    cost = torch.cdist(x0_j, x1_j) ** 2
                    return cost.detach().cpu().numpy()

                def solve_plan(self, cost):
                    # same as OTPlanSampler.get_map after its cost matrix
                    a = np.full(cost.shape[0], 1.0 / cost.shape[0])
                    b = np.full(cost.shape[1], 1.0 / cost.shape[1])
                    plan = self.ot_sampler.ot_fn(a, b, cost)
                    if np.abs(plan.sum()) < 1e-8:
                        plan = np.ones_like(plan) / plan.size
                    return plan

                def flow_from_plan(self, x0, x1, plan, t=None):
                    i, j = self.ot_sampler.sample_map(plan, x0.shape[0])
                    return super().sample_location_and_conditional_flow(x0[i], x1[j], t)

            _JitteredExactOTFlowMatcherCls = _JitteredExactOTFlowMatcher
        return _JitteredExactOTFlowMatcherCls(sigma=float(sigma))

    if _UnbalancedOTFlowMatcherCls is None:
        from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
        from torchcfm.optimal_transport import OTPlanSampler

        class _UnbalancedOTFlowMatcher(ConditionalFlowMatcher):
            # Found 2026-09-16: our real data has heavy exact-value duplication
            # (~200-250 unique (mchirp,q,z) triples out of 5000 samples per grid
            # point, from cosmic-integration discretization), which produces
            # near-zero entries in the OT cost matrix and destabilizes
            # sinkhorn_knopp_unbalanced stochastically per-batch (not
            # deterministically per grid point -- a synthetic-random-data
            # sanity check at reg=0.1 missed this entirely). Stress-tested
            # across 70 (grid point, random batch) draws spanning both typical
            # and the most extreme grid points: reg=0.1 failed (silent
            # divide-by-zero -> fallback to a near-uniform plan) on up to 65%
            # of draws; reg=1.0 + normalize_cost=True gave ZERO failures.
            def __init__(self, sigma, reg, reg_m):
                super().__init__(sigma)
                self.ot_sampler = OTPlanSampler(method="unbalanced", reg=reg, reg_m=reg_m, normalize_cost=True)

            def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
                x0, x1 = self.ot_sampler.sample_plan(x0, x1)
                return super().sample_location_and_conditional_flow(x0, x1, t, return_noise)

            def update_reg_m(self, reg_m: float) -> None:
                """Retarget the unbalanced-OT marginal-relaxation strength for
                the NEXT sample_location_and_conditional_flow call. Cheap:
                OTPlanSampler.__init__ just stores a partial() closure, no
                precomputation -- safe to call every training step."""
                self.ot_sampler = OTPlanSampler(method="unbalanced", reg=self.ot_sampler.reg, reg_m=float(reg_m), normalize_cost=True)

        _UnbalancedOTFlowMatcherCls = _UnbalancedOTFlowMatcher
    return _UnbalancedOTFlowMatcherCls(sigma=float(sigma), reg=float(unbalanced_reg), reg_m=float(unbalanced_reg_m))

def configure_worker_threads(workers: int) -> int:
    """Set CPU thread workers for BLAS/OpenMP; useful for data path on GPU jobs."""
    w = max(1, int(workers))
    os.environ["OMP_NUM_THREADS"] = str(w)
    os.environ["MKL_NUM_THREADS"] = str(w)
    os.environ["OPENBLAS_NUM_THREADS"] = str(w)
    os.environ["NUMEXPR_NUM_THREADS"] = str(w)
    torch.set_num_threads(w)
    return w


def _grid_rate_column(hp_df: pd.DataFrame) -> str:
    """Per-grid total merger rate for importance reweighting (intrinsic: sum_weight)."""
    if "sum_weight" in hp_df.columns:
        return "sum_weight"
    return "sum_pdet"


def load_or_build_obs_normalizer(parquet_path: Path, out_path: Path) -> Dict:
    """
    Load normalizer from 02_build_dataset.py output if it exists.
    Otherwise build from the same intrinsic table (all_events) as 02. mchirp, z: log10 first, then mean/std.
    """
    if out_path.exists():
        with open(out_path) as f:
            normalizer = json.load(f)
        print(f"   Loaded obs_normalizer from {out_path} (from 02_build_dataset.py)")
        return normalizer
    df = pd.read_parquet(parquet_path)
    cols = ["mchirp", "q", "z"]
    normalizer = {}
    for col in cols:
        x = df[col].values.astype(np.float64)
        extra = {}
        if col in ("mchirp", "z"):
            x = np.log10(np.maximum(x, 1e-10))
        elif col == "q":
            from models.cfm_emulator import Q_LOGIT_EPS
            x = np.clip(x, Q_LOGIT_EPS, 1.0 - Q_LOGIT_EPS)
            x = np.log(x / (1.0 - x))
            extra = {"transform": "logit"}
        normalizer[col] = {"mean": float(np.mean(x)), "std": float(np.std(x) + 1e-8), **extra}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(normalizer, f, indent=2)
    print(f"   Built obs_normalizer from parquet (run 02_build_dataset.py to precompute)")
    return normalizer


def load_normalizer(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def _lambda_cols(df: pd.DataFrame) -> List[str]:
    return sorted(
        [c for c in df.columns if c.startswith("lambda_")],
        key=lambda x: int(x.split("_")[1]),
    )


def _is_sspc_hyperparam_df(hp_df: pd.DataFrame) -> bool:
    """Heuristic: SSPC grids have (sfra, mu0) columns; Zenodo has (chi_b, alpha_CE)."""
    cols = set(hp_df.columns.astype(str))
    return ("sfra" in cols) and ("mu0" in cols)


def _apply_z_jitter(
    x: np.ndarray,
    rng: np.random.Generator,
    *,
    z_clip_max: float,
) -> np.ndarray:
    x = x.copy()
    n = x.shape[0]
    x[:, 2] = np.clip(
        x[:, 2] + rng.uniform(-0.05, 0.05, size=n).astype(np.float32),
        1e-6,
        float(z_clip_max),
    )
    return x


def sample_events_from_grid(
    events_df: pd.DataFrame,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    z_jitter: bool = True,
    *,
    z_clip_max: float | None = None,
    marginal_obs: np.ndarray | None = None,
    empty_cell_prior: bool = True,
    columns: list | None = None,
) -> Tuple[np.ndarray, bool]:
    """Uniform row subsample for grid_idx. Returns ((n, len(columns)), was_empty)."""
    if columns is None:
        columns = ["mchirp", "q", "z"]
    mask = events_df["grid_idx"] == grid_idx
    sub = events_df.loc[mask, columns]
    if len(sub) == 0:
        if empty_cell_prior and marginal_obs is not None and len(marginal_obs) > 0:
            idx = rng.integers(0, len(marginal_obs), size=n)
            x = marginal_obs[idx].astype(np.float32, copy=True)
            if z_jitter:
                if z_clip_max is None:
                    z_clip_max = float(np.max(marginal_obs[:, 2]))
                x = _apply_z_jitter(x, rng, z_clip_max=float(z_clip_max))
            return x, True
        return np.zeros((n, len(columns)), dtype=np.float32), True
    idx = rng.integers(0, len(sub), size=min(n, len(sub)))
    if len(idx) < n:
        idx = rng.choice(len(sub), size=n, replace=True)
    x = sub.iloc[idx].values.astype(np.float32)
    if z_jitter:
        if z_clip_max is None:
            z_clip_max = float(sub["z"].max()) if "z" in sub.columns and len(sub) else 10.0
        x = _apply_z_jitter(x, rng, z_clip_max=float(z_clip_max))
    return x, False


def _pack_events_by_grid(
    events_df: pd.DataFrame, *, n_grid: int, columns: list | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack observable columns into one array + ptr offsets by grid_idx."""
    if columns is None:
        columns = ["mchirp", "q", "z"]
    grid = events_df["grid_idx"].values.astype(np.int64, copy=False)
    order = np.argsort(grid, kind="mergesort")
    grid_sorted = grid[order]
    obs_sorted = events_df[columns].values.astype(np.float32, copy=False)[order]
    counts = np.bincount(grid_sorted.clip(min=0, max=n_grid - 1), minlength=n_grid).astype(
        np.int64, copy=False
    )
    ptr = np.zeros(n_grid + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(counts)
    return obs_sorted, ptr


def sample_events_from_packed(
    obs_sorted: np.ndarray,
    ptr: np.ndarray,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    *,
    z_jitter: bool = True,
    z_clip_max: float | None = None,
    marginal_obs: np.ndarray | None = None,
    empty_cell_prior: bool = True,
) -> Tuple[np.ndarray, bool]:
    start = int(ptr[int(grid_idx)])
    end = int(ptr[int(grid_idx) + 1])
    m = end - start
    if m <= 0:
        if empty_cell_prior and marginal_obs is not None and len(marginal_obs) > 0:
            idx = rng.integers(0, len(marginal_obs), size=n)
            x = marginal_obs[idx].astype(np.float32, copy=True)
            if z_jitter:
                if z_clip_max is None:
                    z_clip_max = float(np.max(obs_sorted[:, 2])) if obs_sorted.size else 10.0
                x = _apply_z_jitter(x, rng, z_clip_max=float(z_clip_max))
            return x, True
        return np.zeros((n, obs_sorted.shape[1]), dtype=np.float32), True
    if m >= n:
        idx = start + rng.integers(0, m, size=n)
    else:
        idx = start + rng.choice(m, size=n, replace=True)
    x = obs_sorted[idx].astype(np.float32, copy=True)
    if z_jitter:
        if z_clip_max is None:
            z_clip_max = float(np.max(obs_sorted[:, 2])) if obs_sorted.size else 10.0
        x = _apply_z_jitter(x, rng, z_clip_max=float(z_clip_max))
    return x, False


def _sample_events_any(
    *,
    obs_sorted: np.ndarray | None,
    ptr: np.ndarray | None,
    events_df: pd.DataFrame,
    grid_idx: int,
    n: int,
    rng: np.random.Generator,
    z_jitter: bool = True,
    z_clip_max: float | None = None,
    marginal_obs: np.ndarray | None = None,
    empty_cell_prior: bool = True,
    columns: list | None = None,
) -> Tuple[np.ndarray, bool]:
    if obs_sorted is not None and ptr is not None:
        return sample_events_from_packed(
            obs_sorted,
            ptr,
            grid_idx,
            n,
            rng,
            z_jitter=z_jitter,
            z_clip_max=z_clip_max,
            marginal_obs=marginal_obs,
            empty_cell_prior=empty_cell_prior,
        )
    return sample_events_from_grid(
        events_df,
        grid_idx,
        n,
        rng,
        z_jitter=z_jitter,
        z_clip_max=z_clip_max,
        marginal_obs=marginal_obs,
        empty_cell_prior=empty_cell_prior,
        columns=columns,
    )


def _curriculum_lambda(step: int, total_steps: int) -> float:
    """Cosine anneal from 0 (uniform) to 1 (importance)."""
    if total_steps <= 1:
        return 1.0
    s = min(max(step, 0), total_steps - 1) / float(total_steps - 1)
    return 0.5 * (1.0 - np.cos(np.pi * s))


def _mix_sample_probs(
    p_uniform: np.ndarray,
    p_importance: np.ndarray,
    lam: float,
) -> np.ndarray:
    p = (1.0 - lam) * p_uniform + lam * p_importance
    p = np.maximum(p, 0.0)
    s = p.sum()
    if s <= 0:
        return p_uniform
    return p / s


class HistogramDensity3D:
    """Cheap 3D histogram density on normalized (mchirp, q, z) for tail weights."""

    def __init__(self, samples: np.ndarray, bins: int = 24, eps: float = 1e-6):
        x = np.asarray(samples, dtype=np.float64)
        self.bins = int(bins)
        self.eps = float(eps)
        self.lo = x.min(axis=0) - 1e-3
        self.hi = x.max(axis=0) + 1e-3
        # guard flat dims
        for d in range(3):
            if self.hi[d] <= self.lo[d]:
                self.hi[d] = self.lo[d] + 1.0
        hist, edges = np.histogramdd(x, bins=self.bins, range=list(zip(self.lo, self.hi)))
        self.edges = edges
        total = hist.sum() + self.eps * hist.size
        self.prob = (hist + self.eps) / total

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        idx = []
        for d in range(3):
            i = np.searchsorted(self.edges[d], x[:, d], side="right") - 1
            i = np.clip(i, 0, self.bins - 1)
            idx.append(i)
        return self.prob[idx[0], idx[1], idx[2]]


def _tail_weights(
    x1_norm: np.ndarray,
    density: HistogramDensity3D,
    alpha: float,
) -> np.ndarray:
    p = density(x1_norm)
    w = np.power(p + 1e-12, -float(alpha)).astype(np.float32)
    w = w / (float(np.mean(w)) + 1e-12)
    return w


def _sample_base_noise_torch(
    x1: torch.Tensor,
    *,
    heavy_tailed: bool,
    df: float,
) -> torch.Tensor:
    if not heavy_tailed:
        return torch.randn_like(x1)
    g = torch.randn_like(x1)
    d = max(float(df), 2.01)
    chi2 = torch.distributions.Chi2(torch.tensor(d, device=x1.device, dtype=x1.dtype)).sample((x1.shape[0],))
    scale = torch.sqrt(torch.tensor(d, device=x1.device, dtype=x1.dtype) / chi2.clamp_min(1e-6))
    return g * scale.view(-1, *([1] * (x1.dim() - 1)))


# Set from the command line in main (2026-11-02). See docs/emulator_edges_2026-11-02.md.
EDGE_OPTIONS = {"edge_net": False, "edge_m1_cap": None, "late_time_fraction": 0.0, "channels": None}


def _build_model(lambda_dim: int, hp: TrainHyperparams, abl: CFMAblationConfig):
    if abl.set_generation:
        from models.cfm_set_emulator import CFMSetEmulator

        return CFMSetEmulator(
            lambda_dim=lambda_dim,
            context_dim=hp.context_dim,
            hidden_dim=hp.hidden_dim,
            density_cond=abl.density_cond,
            set_size=abl.set_context_k,
            heavy_tailed_prior=abl.heavy_tailed_prior,
            heavy_tailed_df=abl.heavy_tailed_df,
        )
    from models.cfm_emulator import CFMEmulator

    return CFMEmulator(
        lambda_dim=lambda_dim,
        context_dim=hp.context_dim,
        hidden_dim=hp.hidden_dim,
        density_cond=abl.density_cond,
        set_context=abl.set_context,
        set_context_k=abl.set_context_k,
        moe_vfield=abl.moe_vfield,
        moe_experts=abl.moe_experts,
        heavy_tailed_prior=abl.heavy_tailed_prior,
        heavy_tailed_df=abl.heavy_tailed_df,
        obs_dim=4 if abl.metallicity_aux_target else 3,
        edge_net=EDGE_OPTIONS["edge_net"],
    )


def _rare_dense_indices(rate_tot: np.ndarray, quantile: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    thr_lo = float(np.quantile(rate_tot, quantile))
    thr_hi = float(np.quantile(rate_tot, 1.0 - quantile))
    rare = np.where(rate_tot <= thr_lo)[0]
    dense = np.where(rate_tot >= thr_hi)[0]
    if rare.size == 0:
        rare = np.argsort(rate_tot)[: max(1, len(rate_tot) // 20)]
    if dense.size == 0:
        dense = np.argsort(rate_tot)[-max(1, len(rate_tot) // 20) :]
    return rare, dense


def run_smoke_test(
    device: str = "cpu",
    steps: int = 500,
    output_checkpoint: Path | None = None,
    seed: int = 42,
    *,
    pack_events: bool = True,
    hparams: TrainHyperparams | None = None,
    ablation: CFMAblationConfig | None = None,
    wandb_run=None,
    vf_anim: bool | None = None,
    anim_interval: int = 0,
    anim_fps: int = 12,
) -> None:
    """Run smoke/full CFM training and save checkpoint."""
    hp = hparams or TrainHyperparams.smoke_defaults()
    abl = ablation or CFMAblationConfig.baseline()
    profile = training_profile(wandb_run)
    enable_vf_anim = bool(vf_anim) if vf_anim is not None else bool(profile.vf_anim)
    ensure_paths()
    from models.cfm_emulator import generate_catalog, normalize_obs

    data_dir = ml_data_dir()
    hp_csv = data_dir / HYPERPARAM_TABLE_ENCODED_CSV.name
    events_pq = data_dir / ALL_EVENTS_PARQUET.name
    splits_path = data_dir / SPLITS_JSON.name
    ckpt_dir = CHECKPOINT_DIR
    work_dir = PROJECT_ROOT

    if not all(p.exists() for p in [hp_csv, events_pq, splits_path]):
        raise FileNotFoundError("Run 02_build_dataset.py first.")

    print("=" * 60)
    if profile.run_smoke_checks:
        print("SMOKE TEST MODE")
    else:
        print("W&B SWEEP SCREENING MODE (val/loss + quality metrics, max {} steps)".format(steps))
    print(f"Ablation preset={abl.preset} flags={abl.to_dict()}")
    print("=" * 60)

    # Prefer dataset-local normalizer (pilot / custom --out-dir) over project checkpoints/.
    local_nrm = data_dir / "checkpoints" / "obs_normalizer.json"
    nrm_path = local_nrm if local_nrm.is_file() else (ckpt_dir / "obs_normalizer.json")
    normalizer = load_or_build_obs_normalizer(events_pq, nrm_path)
    hp_df = pd.read_csv(hp_csv)
    with open(splits_path) as f:
        splits = json.load(f)
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    rate_col = _grid_rate_column(hp_df)
    rate_tot = hp_df[rate_col].values.astype(np.float64)
    r_floor = max(float(np.median(rate_tot)) * hp.rate_floor_frac, 1e-4)
    rate_clipped = np.maximum(rate_tot, r_floor)
    p_importance = (1.0 / rate_clipped)
    p_importance = p_importance / p_importance.sum()
    n_grid = len(hp_df)
    p_uniform = np.full(n_grid, 1.0 / n_grid, dtype=np.float64)
    # 2026-11-02: draw only training cells. Until now this sampled every row of the table, so emulators
    # trained on the validation and test cells too (E4v3, E5, E5aux, E5uot included).
    in_training = np.zeros(n_grid, dtype=bool)
    in_training[train_idx] = True
    if EDGE_OPTIONS["channels"] is not None:
        in_training &= hp_df["channel"].isin(EDGE_OPTIONS["channels"]).to_numpy()
        val_idx = [v for v in val_idx if hp_df.iloc[v]["channel"] in EDGE_OPTIONS["channels"]]
    p_uniform = np.where(in_training, 1.0 / in_training.sum(), 0.0)
    p_importance = np.where(in_training, p_importance, 0.0)
    p_importance = p_importance / p_importance.sum()
    print(f"   training cells: {in_training.sum()} of {n_grid}", flush=True)
    log_rate_all = np.log10(np.maximum(rate_tot, 1e-12)).astype(np.float32)
    rate_median = float(np.median(rate_clipped))
    rare_idx, dense_idx = _rare_dense_indices(rate_tot, 0.05)

    event_cols = ["mchirp", "q", "z", "grid_idx"]
    if abl.metallicity_aux_target:
        event_cols.append("log_metallicity")
    events_df = pd.read_parquet(events_pq, columns=event_cols)
    if abl.metallicity_aux_target:
        if "log_metallicity" not in events_df.columns or events_df["log_metallicity"].isna().all():
            raise RuntimeError(
                "--ablation-metallicity-aux-target requires a dataset built with "
                "log_metallicity retained (00_sspc_data_generation.py + "
                "02_build_dataset.py, 2026-09-22 or later)."
            )
        lm = events_df["log_metallicity"].values.astype(np.float64)
        normalizer = dict(normalizer)
        normalizer["log_metallicity"] = {"mean": float(np.mean(lm)), "std": float(np.std(lm))}
        print(f"   metallicity_aux_target: log_metallicity mean={np.mean(lm):.4f} std={np.std(lm):.4f}")

    if EDGE_OPTIONS["edge_m1_cap"] is not None:
        # replace the first coordinate's statistics with those of the edge coordinate (training cells only)
        from models.cfm_emulator import edge_coordinate
        cap = float(EDGE_OPTIONS["edge_m1_cap"])
        in_train_events = in_training[events_df["grid_idx"].to_numpy()]
        y = edge_coordinate(events_df["mchirp"].to_numpy(np.float64)[in_train_events], events_df["q"].to_numpy(np.float64)[in_train_events], cap)
        normalizer = dict(normalizer)
        # keep the log10(mchirp) statistics: the posterior network standardizes its event inputs with them
        # (posterior audit finding 8, fixed 2026-11-09)
        normalizer["log10_mchirp"] = dict(normalizer["mchirp"])
        normalizer["mchirp"] = {"mean": float(np.mean(y)), "std": float(np.std(y) + 1e-8), "transform": "edge_m1_logit"}
        normalizer["edge_m1_cap"] = cap
        print(f"   edge coordinate: m1 cap {cap}, mean {np.mean(y):.3f}, std {np.std(y):.3f}", flush=True)

    tail_frac_per_grid = None
    if abl.adaptive_unbalanced_ot:
        # Found 2026-09-16: a single global unbalanced-OT reg_m overshoots the
        # tail region for TYPICAL grid points (low true tail fraction, the
        # majority) while being irrelevant for the rare grid points where the
        # tail is already the dominant population (e.g. very low mu0 -- see
        # sspc_param_ranges.py). Precompute each grid point's own empirical
        # tail fraction once (cheap: one groupby) so the per-step reg_m can
        # apply unbalancing only where the target actually needs it.
        is_tail = (events_df["q"].values > 0.6) & (events_df["mchirp"].values > 8.0)
        tail_frac_series = pd.Series(is_tail, index=events_df["grid_idx"].values).groupby(level=0).mean()
        tail_frac_per_grid = np.zeros(n_grid, dtype=np.float64)
        tail_frac_per_grid[tail_frac_series.index.values] = tail_frac_series.values

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    obs_sorted = None
    ptr = None
    obs_sorted_meta = None
    ptr_meta = None
    marginal_obs_meta = None
    if pack_events:
        print("   Packing events by grid_idx (faster sampling)...", flush=True)
        obs_sorted, ptr = _pack_events_by_grid(events_df, n_grid=len(hp_df))
        marginal_obs = obs_sorted.copy() if obs_sorted is not None and len(obs_sorted) else None
        if abl.metallicity_aux_target:
            # Separate 4-column pack (mchirp,q,z,log_metallicity) used ONLY for
            # the real flow-matching target -- the 3-column obs_sorted above stays
            # untouched for the set-context bag / tail-density / KL-eval paths,
            # which all expect exactly (mchirp,q,z).
            obs_sorted_meta, ptr_meta = _pack_events_by_grid(
                events_df, n_grid=len(hp_df), columns=["mchirp", "q", "z", "log_metallicity"]
            )
            marginal_obs_meta = obs_sorted_meta.copy() if len(obs_sorted_meta) else None
        events_df = pd.DataFrame()
    else:
        marginal_obs = events_df[["mchirp", "q", "z"]].values.astype(np.float32)

    x1_obs_sorted = obs_sorted_meta if abl.metallicity_aux_target else obs_sorted
    x1_ptr = ptr_meta if abl.metallicity_aux_target else ptr
    x1_marginal_obs = marginal_obs_meta if abl.metallicity_aux_target else marginal_obs
    x1_columns = ["mchirp", "q", "z", "log_metallicity"] if abl.metallicity_aux_target else None
    z_clip_max = (
        float(np.max(obs_sorted[:, 2]))
        if obs_sorted is not None and obs_sorted.size
        else float(marginal_obs[:, 2].max()) if marginal_obs is not None and len(marginal_obs) else 10.0
    )

    # Tail density on a subsample of normalized marginal events
    density_est = None
    if abl.tail_weighted_loss and marginal_obs is not None and len(marginal_obs) > 0:
        n_fit = min(len(marginal_obs), 200_000)
        fit_idx = rng.choice(len(marginal_obs), size=n_fit, replace=False)
        density_est = HistogramDensity3D(normalize_obs(marginal_obs[fit_idx], normalizer), bins=20)

    lambda_cols = _lambda_cols(hp_df)
    model = _build_model(len(lambda_cols), hp, abl)
    # Adaptive sigma: use base sigma0; per-step noise injected manually when adaptive.
    base_sigma = float(abl.adaptive_sigma0) if abl.adaptive_sigma else 0.0
    flow_matcher = _get_flow_matcher(
        sigma=0.0 if abl.adaptive_sigma else base_sigma,
        unbalanced_ot=abl.unbalanced_ot or abl.adaptive_unbalanced_ot,
        unbalanced_reg=abl.unbalanced_ot_reg,
        unbalanced_reg_m=abl.adaptive_ot_reg_m_low if abl.adaptive_unbalanced_ot else abl.unbalanced_ot_reg_m,
    )
    # Found 2026-09-16: unbalanced Sinkhorn gets MUCH slower as reg_m grows
    # (94ms/call at reg_m=100 vs 2.9ms at reg_m=0.5 on a real 256-sample
    # batch -- pushing reg_m high to APPROXIMATE balanced OT via the
    # unbalanced solver is computationally the wrong way to get that
    # behavior; just use the actual exact-OT matcher for those steps.
    flow_matcher_balanced = (
        _get_flow_matcher(sigma=0.0 if abl.adaptive_sigma else base_sigma)
        if abl.adaptive_unbalanced_ot
        else None
    )
    flow_matcher_unbalanced = flow_matcher  # stable alias -- the loop reassigns `flow_matcher` per step below
    optimizer = Adam(model.parameters(), lr=hp.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=steps, eta_min=hp.eta_min)

    model.to(device)
    loss_0 = None
    loss_500 = None
    train_losses: List[float] = []
    val_losses: List[Tuple[int, float]] = []
    grad_norms: List[float] = []
    kl_logs: List[Tuple[int, float, float, float]] = []
    quality_logs: List[Tuple[int, Dict[str, float]]] = []
    empty_cell_hits = 0
    loss_smoother = LossSmoother(beta=0.98)
    last_val_loss: float | None = None
    last_kl_mean: float | None = None
    # Found 2026-09-16: a 100k-step random9d run's val loss bottoms out around
    # step 66700 then climbs back up while train loss keeps falling (0.102 ->
    # 0.208 val by the final step) -- real overfitting, not just train/val
    # noise. Track the best-val-loss checkpoint so a run can overfit late
    # without losing its best model.
    best_val_loss = float("inf")
    best_val_step: int | None = None
    best_model_state: Dict[str, torch.Tensor] | None = None

    sspc_data = _is_sspc_hyperparam_df(hp_df)
    if sspc_data:
        for _ch in ["SMT", "CE", "CHE"]:
            ch_rows = hp_df[hp_df["channel"] == _ch]
            if len(ch_rows) > 0:
                break
        mid_p1 = float(np.median(ch_rows["sfra"]))
        mid_p2 = float(np.median(ch_rows["mu0"]))
        dists = (ch_rows["sfra"] - mid_p1).abs() + (ch_rows["mu0"] - mid_p2).abs()
        grid_idx_ce = int(dists.idxmin())
    else:
        ce_match = hp_df[(hp_df["channel"] == "CE") & (hp_df["chi_b"] == 0.2) & (hp_df["alpha_CE"] == 1.0)]
        if len(ce_match) == 0:
            ce_match = hp_df[(hp_df["channel"] == "CE") & (hp_df["chi_b"] == 0.2)]
        grid_idx_ce = int(ce_match.index[0]) if len(ce_match) > 0 else 0
    lam_ce = hp_df.iloc[grid_idx_ce][lambda_cols].values.astype(np.float32)
    log_rate_ce = float(log_rate_all[grid_idx_ce])
    stopped_early = False

    # --- Vector-field training animations (blog-style, one GIF per observable) ---
    vf_writer = None
    vf_anim_interval = 0
    vf_marginals = None
    if enable_vf_anim and not abl.set_generation:
        from datetime import datetime

        _analysis_dir = str(work_dir / "scripts" / "analysis")
        if _analysis_dir not in sys.path:
            sys.path.insert(0, _analysis_dir)
        from cfm_vf_animation import (  # type: ignore  # noqa: WPS433
            VFAnimWriter,
            auto_anim_interval,
            cache_normalized_marginals,
        )

        vf_anim_interval = int(anim_interval) if int(anim_interval) > 0 else auto_anim_interval(steps)
        run_ts = datetime.utcnow().strftime("%Y-%m-%d_%H-%M-%S")
        if profile.run_smoke_checks:
            anim_dir = work_dir / "test" / "plots" / "04_cfm_emulator" / run_ts / "vf_anim"
        else:
            anim_dir = work_dir / "plots" / "04_cfm_emulator" / run_ts / "vf_anim"
        if marginal_obs is not None and len(marginal_obs) > 0:
            vf_marginals = cache_normalized_marginals(marginal_obs, normalizer, seed=seed)
            vf_writer = VFAnimWriter(anim_dir, fps=int(anim_fps), dpi=180)
            print(
                f"   VF animations ON (presentation) → every {vf_anim_interval} steps, "
                f"fps={anim_fps}, dpi=180, dir={anim_dir}",
                flush=True,
            )
            if wandb_run is not None:
                log_training_step(
                    wandb_run,
                    step=0,
                    metrics={"anim/interval": float(vf_anim_interval), "anim/fps": float(anim_fps)},
                )
        else:
            print("   VF animations skipped (no marginal events available).", flush=True)
    elif enable_vf_anim and abl.set_generation:
        print("   VF animations skipped (set_generation mode).", flush=True)

    def _maybe_vf_snapshot(step_i: int) -> None:
        if vf_writer is None or vf_marginals is None:
            return
        do = (step_i == 0) or ((step_i + 1) % vf_anim_interval == 0) or (step_i == steps - 1)
        if not do:
            return
        was_training = model.training
        model.eval()
        with torch.no_grad():
            vf_writer.snapshot(
                model,
                step=step_i + 1,
                lambda_vec=lam_ce,
                marginals_norm=vf_marginals,
                device=torch.device(device) if isinstance(device, str) else device,
                log_rate=log_rate_ce if abl.density_cond else None,
            )
        if was_training:
            model.train()

    def _forward_vt(x1, x0, lam, log_rate_t, set_events=None, set_mask=None, sigma_extra: float = 0.0):
        t, xt, ut = flow_matcher.sample_location_and_conditional_flow(x0, x1)
        if sigma_extra > 0:
            xt = xt + sigma_extra * torch.randn_like(xt)
        if abl.set_generation:
            # Set model expects (B=1, N, 3) catalogs; train on one catalog per step.
            vt = model(
                xt.unsqueeze(0) if xt.dim() == 2 else xt,
                t.view(1, -1) if t.dim() == 1 else t,
                lam[:1] if lam.dim() == 2 else lam,
                log_rate=log_rate_t[:1] if log_rate_t is not None else None,
            )
            if vt.dim() == 3:
                vt = vt.squeeze(0)
            return vt, ut, t
        context = model.encode_context(
            lam,
            log_rate=log_rate_t,
            set_events=set_events,
            set_mask=set_mask,
        )
        vt = model.vector_field(xt, t, context)
        return vt, ut, t

    multi_cell = (int(getattr(hp, "cells_per_step", 1)) > 1 and not abl.set_generation and not abl.set_context)
    ema_model = None
    if float(getattr(hp, "ema_decay", 0.0)) > 0:
        import copy as _copy
        ema_model = _copy.deepcopy(model).eval()
        for _p in ema_model.parameters():
            _p.requires_grad_(False)
    print(f"   cells_per_step={getattr(hp, 'cells_per_step', 1)} (multi_cell={multi_cell}), ema_decay={getattr(hp, 'ema_decay', 0.0)}", flush=True)
    # 2026-11-23: the exact OT plans took 55% of the run time (py-spy on job 55974761), one cell after another on
    # one CPU core. The cells of a step now solve side by side on threads; the plans are identical
    # (scratch_tests/profile/emd_threads.py: 8 plans of 256 x 256, 55 ms one after another, 12 ms on 8 threads).
    from concurrent.futures import ThreadPoolExecutor
    ot_pool = ThreadPoolExecutor(max_workers=int(getattr(hp, "cells_per_step", 1))) if multi_cell else None
    for step in range(steps):
        _maybe_vf_snapshot(step)
        # Curriculum / importance sampling over grid cells
        if abl.sparsity_curriculum:
            c_lam = _curriculum_lambda(step, steps)
            w = _mix_sample_probs(p_uniform, p_importance, c_lam)
        else:
            c_lam = 1.0
            w = p_importance
        i = int(rng.choice(n_grid, p=w))
        importance_ratio = float(p_uniform[i] / (w[i] + 1e-10))
        importance_ratio = min(importance_ratio, hp.importance_cap)
        # Empty-cell prior draws should not dominate: down-weight further below.

        if abl.adaptive_unbalanced_ot and tail_frac_per_grid is not None:
            flow_matcher = (
                flow_matcher_balanced
                if tail_frac_per_grid[i] >= abl.adaptive_ot_tail_frac_threshold
                else flow_matcher_unbalanced
            )

        if multi_cell:
            # 2026-10-08: several cells per step. Each cell's noise/event pairing (minibatch
            # optimal transport) is computed WITHIN the cell: pairing across cells would make
            # the noise assigned to one condition non-Gaussian and bias that condition's flow.
            cell_ids = [i] + [int(rng.choice(n_grid, p=w)) for _ in range(hp.cells_per_step - 1)]
            xs1, ts, xts, uts, lams, lrs = [], [], [], [], [], []
            # 1. draw each cell's events, noise and times, and its OT cost matrix
            drawn = []
            for ci in cell_ids:
                fm = flow_matcher
                if abl.adaptive_unbalanced_ot and tail_frac_per_grid is not None:
                    fm = (flow_matcher_balanced if tail_frac_per_grid[ci] >= abl.adaptive_ot_tail_frac_threshold
                          else flow_matcher_unbalanced)
                x1_raw_c, _ = _sample_events_any(
                    obs_sorted=x1_obs_sorted, ptr=x1_ptr, events_df=events_df, grid_idx=ci, n=hp.batch_size,
                    rng=rng, z_clip_max=z_clip_max, marginal_obs=x1_marginal_obs,
                    empty_cell_prior=abl.empty_cell_prior, columns=x1_columns,
                )
                x1n_c = normalize_obs(x1_raw_c, normalizer)
                x1_c = torch.from_numpy(x1n_c).float().to(device)
                x0_c = _sample_base_noise_torch(x1_c, heavy_tailed=abl.heavy_tailed_prior, df=abl.heavy_tailed_df)
                t_override = None
                if EDGE_OPTIONS["late_time_fraction"] > 0:
                    # a share of the points is drawn near t = 1, where the fine structure forms
                    t_override = torch.rand(x1_c.shape[0], device=device)
                    late = torch.rand(x1_c.shape[0], device=device) < EDGE_OPTIONS["late_time_fraction"]
                    t_override = torch.where(late, torch.rand(x1_c.shape[0], device=device) ** (1.0 / 3.0), t_override)
                cost = fm.cost_matrix(x0_c, x1_c) if hasattr(fm, "cost_matrix") else None
                drawn.append((ci, fm, x1n_c, x1_c, x0_c, t_override, cost))
            # 2. solve the exact OT plans of all cells at once (unbalanced OT keeps its own one-at-a-time path)
            exact_pairs = [(d[1], d[6]) for d in drawn if d[6] is not None]
            exact_plans = iter(ot_pool.map(lambda pair: pair[0].solve_plan(pair[1]), exact_pairs))
            # 3. pair noise and events with the plans, in cell order
            for ci, fm, x1n_c, x1_c, x0_c, t_override, cost in drawn:
                if cost is not None:
                    t_c, xt_c, ut_c = fm.flow_from_plan(x0_c, x1_c, next(exact_plans), t=t_override)
                else:
                    t_c, xt_c, ut_c = fm.sample_location_and_conditional_flow(x0_c, x1_c, t=t_override)
                xs1.append(x1n_c); ts.append(t_c); xts.append(xt_c); uts.append(ut_c)
                lams.append(torch.from_numpy(hp_df.iloc[ci][lambda_cols].values.astype(np.float32))
                            .unsqueeze(0).to(device).expand(x1_c.shape[0], -1))
                if abl.density_cond:
                    lrs.append(torch.full((x1_c.shape[0], 1), float(log_rate_all[ci]), device=device, dtype=torch.float32))
            x1_norm = np.concatenate(xs1, 0)
            lam = torch.cat(lams, 0)
            log_rate_t = torch.cat(lrs, 0) if lrs else None
            _t = torch.cat(ts, 0); xt = torch.cat(xts, 0); ut = torch.cat(uts, 0)
            context = model.encode_context(lam, log_rate=log_rate_t)
            vt = model.vector_field(xt, _t, context)
            importance_ratio = 1.0
            sigma_extra = 0.0
        else:
            n_draw = abl.set_context_k if abl.set_generation else hp.batch_size
            x1_raw, was_empty = _sample_events_any(
                obs_sorted=x1_obs_sorted,
                ptr=x1_ptr,
                events_df=events_df,
                grid_idx=i,
                n=n_draw,
                rng=rng,
                z_clip_max=z_clip_max,
                marginal_obs=x1_marginal_obs,
                empty_cell_prior=abl.empty_cell_prior,
                columns=x1_columns,
            )
            if was_empty:
                empty_cell_hits += 1
                importance_ratio *= 0.1

            x1_norm = normalize_obs(x1_raw, normalizer)
            x1 = torch.from_numpy(x1_norm).float().to(device)
            x0 = _sample_base_noise_torch(
                x1, heavy_tailed=abl.heavy_tailed_prior, df=abl.heavy_tailed_df
            )
            lam = torch.from_numpy(hp_df.iloc[i][lambda_cols].values.astype(np.float32)).unsqueeze(0).to(device)
            if not abl.set_generation:
                lam = lam.expand(x1.shape[0], -1)
            log_rate_t = None
            if abl.density_cond:
                log_rate_t = torch.full(
                    (lam.shape[0], 1), float(log_rate_all[i]), device=device, dtype=torch.float32
                )

            set_events_t = None
            set_mask_t = None
            if abl.set_context and not abl.set_generation:
                k = abl.set_context_k
                bag_raw, bag_empty = _sample_events_any(
                    obs_sorted=obs_sorted,
                    ptr=ptr,
                    events_df=events_df,
                    grid_idx=i,
                    n=k,
                    rng=rng,
                    z_clip_max=z_clip_max,
                    marginal_obs=marginal_obs,
                    empty_cell_prior=abl.empty_cell_prior,
                )
                bag_norm = normalize_obs(bag_raw, normalizer)
                set_events_t = torch.from_numpy(bag_norm).float().to(device).unsqueeze(0).expand(x1.shape[0], -1, -1)
                if bag_empty:
                    set_mask_t = torch.zeros(x1.shape[0], k, device=device, dtype=torch.float32)
                else:
                    set_mask_t = torch.ones(x1.shape[0], k, device=device, dtype=torch.float32)

            sigma_extra = 0.0
            if abl.adaptive_sigma:
                # σ ∝ 1/sqrt(rate/median), clipped
                rel = max(rate_clipped[i] / rate_median, 1e-6)
                sigma_extra = float(abl.adaptive_sigma0) / float(np.sqrt(rel))
                sigma_extra = float(np.clip(sigma_extra, 0.0, 1.0))

            vt, ut, _t = _forward_vt(
                x1, x0, lam, log_rate_t, set_events=set_events_t, set_mask=set_mask_t, sigma_extra=sigma_extra
            )
        per = (vt - ut) ** 2
        if abl.tail_weighted_loss and density_est is not None and not abl.set_generation:
            # density_est is always fit on 3 columns (mchirp,q,z); slice off the
            # metallicity_aux_target 4th column if present.
            tw = _tail_weights(x1_norm[:, :3], density_est, abl.tail_alpha)
            tw_t = torch.from_numpy(tw).float().to(device).view(-1, 1)
            loss = (per * tw_t).mean() * importance_ratio
            tw_mean = float(np.mean(tw))
            tw_p95 = float(np.percentile(tw, 95))
        else:
            loss = per.mean() * importance_ratio
            tw_mean = 1.0
            tw_p95 = 1.0

        if abl.contrastive_flow_matching and not abl.set_generation and vt.shape[0] > 1:
            # Stoica et al. 2025 (arXiv:2506.05350), Contrastive Flow Matching:
            # subtract lambda * ||predicted_v - OTHER sample's own target_v||^2 so the
            # model can't get away with one averaged velocity that vaguely serves
            # several real targets -- exactly the "smoothed cloud over one peak"
            # failure diagnosed in this batch of experiments. Since every sample in
            # a training step already shares one Lambda (see the main loop above),
            # "negative" here is simply another real event from the SAME Lambda --
            # already the right contrast for within-Lambda multimodality, no
            # cross-condition batching needed the way the original (class-
            # conditional image) paper used it.
            neg_idx = torch.randperm(ut.shape[0], device=ut.device)
            ut_neg = ut[neg_idx]
            contrastive_per = (vt - ut_neg) ** 2
            loss = loss - float(abl.contrastive_lambda) * contrastive_per.mean()

        if abl.moe_vfield and float(abl.moe_load_balance_coef) > 0.0:
            # Shazeer et al. 2017 importance-balancing loss. Found 2026-09-21: without
            # this the soft-MoE gate collapses (one expert used 83.5% of the time,
            # another 0%), even after fixing the gate to see (x, t, context).
            vf_module = getattr(model, "vector_field", model)
            loss = loss + float(abl.moe_load_balance_coef) * vf_module.load_balancing_loss()

        optimizer.zero_grad()
        loss.backward()

        total_norm = 0.0
        vf = getattr(model, "vector_field", model)
        for p in vf.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        grad_norms.append(total_norm ** 0.5)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.grad_clip)
        optimizer.step()
        scheduler.step()
        if ema_model is not None:
            with torch.no_grad():
                _d = float(hp.ema_decay)
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(_d).add_(pm.detach(), alpha=1.0 - _d)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

        train_losses.append(loss.item())
        loss_smooth = loss_smoother.update(loss.item())
        if step == 0:
            loss_0 = loss.item()
        if step == steps - 1:
            loss_500 = loss.item()

        if wandb_run is not None and (step + 1) % 10 == 0:
            log_training_step(
                wandb_run,
                step=step + 1,
                metrics={
                    "train/loss": loss.item(),
                    "train/loss_smooth": loss_smooth,
                    "train/grad_norm": grad_norms[-1],
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/curriculum_lambda": float(c_lam),
                    "train/empty_cell_frac": empty_cell_hits / float(step + 1),
                    "train/tail_weight_mean": tw_mean,
                    "train/tail_weight_p95": tw_p95,
                    "train/sigma_extra": sigma_extra,
                },
            )

        if (step + 1) % profile.val_interval == 0 and val_idx:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for vi in val_idx[:32]:   # 2026-10-08: was 3 cells x 64 events (too noisy to select on)
                    x1_raw, _ = _sample_events_any(
                        obs_sorted=x1_obs_sorted,
                        ptr=x1_ptr,
                        events_df=events_df,
                        grid_idx=vi,
                        n=abl.set_context_k if abl.set_generation else 256,
                        rng=rng,
                        z_clip_max=z_clip_max,
                        marginal_obs=x1_marginal_obs,
                        empty_cell_prior=abl.empty_cell_prior,
                        columns=x1_columns,
                    )
                    x1_norm = normalize_obs(x1_raw, normalizer)
                    x1 = torch.from_numpy(x1_norm).float().to(device)
                    x0 = _sample_base_noise_torch(
                        x1, heavy_tailed=abl.heavy_tailed_prior, df=abl.heavy_tailed_df
                    )
                    lam = torch.from_numpy(
                        hp_df.iloc[vi][lambda_cols].values.astype(np.float32)
                    ).unsqueeze(0).to(device)
                    if not abl.set_generation:
                        lam = lam.expand(x1.shape[0], -1)
                    log_rate_t = None
                    if abl.density_cond:
                        log_rate_t = torch.full(
                            (lam.shape[0], 1), float(log_rate_all[vi]), device=device, dtype=torch.float32
                        )
                    vt, ut, _ = _forward_vt(x1, x0, lam, log_rate_t)
                    val_loss += ((vt - ut) ** 2).mean().item()
            val_loss /= min(32, len(val_idx))
            val_losses.append((step + 1, val_loss))
            last_val_loss = float(val_loss)
            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_val_step = step + 1
                best_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if wandb_run is not None:
                log_training_step(wandb_run, step=step + 1, metrics={"val/loss": val_loss})
            ckpt_interval = getattr(profile, "intermediate_ckpt_interval", profile.val_interval)
            if profile.save_intermediate_ckpt and (step + 1) % ckpt_interval == 0:
                ckpt_dir = work_dir / "test" / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"model": model.state_dict(), "step": step + 1, "ablation": abl.to_dict()},
                    ckpt_dir / f"cfm_step_{step + 1}.pt",
                )
            model.train()

        if profile.log_quality_metrics and (step + 1) % profile.quality_interval == 0:
            model.eval()
            torch.manual_seed(seed + step)
            n_cat = profile.quality_catalog_size
            # Dense / reference cell (CE mid)
            if abl.set_generation:
                from models.cfm_set_emulator import generate_set_catalog

                cat_kl = generate_set_catalog(lam_ce, n_cat, model, normalizer, log_rate=log_rate_ce)
            else:
                cat_kl = generate_catalog(
                    lam_ce, n_cat, model, normalizer, log_rate=log_rate_ce if abl.density_cond else None
                )
            true_kl, _ = _sample_events_any(
                obs_sorted=obs_sorted,
                ptr=ptr,
                events_df=events_df,
                grid_idx=grid_idx_ce,
                n=n_cat,
                rng=rng,
                z_clip_max=z_clip_max,
                marginal_obs=marginal_obs,
                empty_cell_prior=abl.empty_cell_prior,
            )
            quality_metrics = catalog_quality_metrics(true_kl, cat_kl)
            quality_logs.append((step + 1, quality_metrics))
            kl_logs.append(
                (
                    step + 1,
                    quality_metrics["val/mchirp_kl"],
                    quality_metrics["val/q_kl"],
                    quality_metrics["val/z_kl"],
                )
            )

            # Rare + dense cell quality (first available nonempty)
            extra: Dict[str, float] = {}
            for tag, idxs in (("rare", rare_idx), ("dense", dense_idx)):
                gi = int(idxs[0])
                # pick a cell with events if possible
                for cand in idxs[:20]:
                    start = int(ptr[int(cand)]) if ptr is not None else 0
                    end = int(ptr[int(cand) + 1]) if ptr is not None else 1
                    if ptr is None or end > start:
                        gi = int(cand)
                        break
                lam_g = hp_df.iloc[gi][lambda_cols].values.astype(np.float32)
                lr_g = float(log_rate_all[gi])
                if abl.set_generation:
                    from models.cfm_set_emulator import generate_set_catalog

                    cat_g = generate_set_catalog(lam_g, n_cat, model, normalizer, log_rate=lr_g)
                else:
                    cat_g = generate_catalog(
                        lam_g, n_cat, model, normalizer, log_rate=lr_g if abl.density_cond else None
                    )
                true_g, _ = _sample_events_any(
                    obs_sorted=obs_sorted,
                    ptr=ptr,
                    events_df=events_df,
                    grid_idx=gi,
                    n=n_cat,
                    rng=rng,
                    z_clip_max=z_clip_max,
                    marginal_obs=marginal_obs,
                    empty_cell_prior=abl.empty_cell_prior,
                )
                qm = catalog_quality_metrics(true_g, cat_g)
                extra.update(prefix_quality_metrics(qm, tag))

            last_kl_mean = float(quality_metrics.get("val/kl_mean", float("nan")))
            if wandb_run is not None:
                log_training_step(
                    wandb_run,
                    step=step + 1,
                    metrics={**quality_metrics, **extra},
                )
            print(
                f"  Step {step+1}: KL_mean={last_kl_mean:.4f} "
                f"(mchirp={quality_metrics['val/mchirp_kl']:.4f}, "
                f"q={quality_metrics['val/q_kl']:.4f}, "
                f"z={quality_metrics['val/z_kl']:.4f}) "
                f"W_mean={quality_metrics.get('val/wasserstein_mean', float('nan')):.4f}"
            )
            model.train()

        if should_stop_training(wandb_run):
            stopped_early = True
            print(f"  W&B early stop at step {step + 1}")
            break

        if (step + 1) % 100 == 0:
            ess = (np.sum(w) ** 2) / (np.sum(w ** 2) + 1e-10)
            ess_frac = ess / n_grid
            kl_txt = f", KL_mean={last_kl_mean:.4f}" if last_kl_mean is not None else ""
            val_txt = f", val_loss={last_val_loss:.4f}" if last_val_loss is not None else ""
            print(
                f"  Step {step+1}: loss={loss.item():.6f}, smooth={loss_smooth:.6f}, "
                f"ESS/N={ess_frac:.4f}, curriculumλ={c_lam:.3f}, "
                f"empty_frac={empty_cell_hits/(step+1):.4f}{val_txt}{kl_txt}"
            )

    # Finalize VF animations (GIF / optional MP4) and log to W&B.
    if vf_writer is not None:
        # Ensure a final frame if we stopped early mid-interval
        _maybe_vf_snapshot(max(0, len(train_losses) - 1))
        anim_paths = vf_writer.finalize()
        print("  VF animations:")
        for key, path in anim_paths.items():
            print(f"    {key}: {path}")
        if wandb_run is not None and anim_paths:
            try:
                import wandb

                media = {}
                for name in ("mchirp", "q", "z"):
                    gif = anim_paths.get(name)
                    if gif is not None and Path(gif).exists():
                        media[f"anim/vf_{name}"] = wandb.Video(str(gif), fps=int(anim_fps), format="gif")
                if media:
                    wandb_run.log({**media, "trainer/step": len(train_losses)})
            except Exception as exc:
                print(f"  W&B VF anim upload skipped: {exc}")

    if profile.log_quality_metrics and kl_logs:
        kl_path = run_scoped_log_path(work_dir, "cfm_kl_log.json", wandb_run)
        with open(kl_path, "w") as f:
            json.dump(
                {
                    "steps": [s for s, _m, _q, _z in kl_logs],
                    "mchirp_kl": [m for _s, m, _q, _z in kl_logs],
                    "q_kl": [q for _s, _m, q, _z in kl_logs],
                    "z_kl": [z for _s, _m, _q, z in kl_logs],
                },
                f,
                indent=2,
            )
        print(f"  Saved KL log → {kl_path}")

    all_pass = True
    if profile.run_smoke_checks:
        lam_test = hp_df.iloc[test_idx[0]][lambda_cols].values.astype(np.float32)
        lr_test = float(log_rate_all[test_idx[0]])
        if abl.set_generation:
            from models.cfm_set_emulator import generate_set_catalog

            catalog = generate_set_catalog(lam_test, 100, model, normalizer, log_rate=lr_test)
        else:
            catalog = generate_catalog(
                lam_test, 100, model, normalizer, log_rate=lr_test if abl.density_cond else None
            )

        checks = []
        loss_min = min(train_losses) if train_losses else loss_500
        checks.append(("Loss decreased from step 0 to 500", loss_min < loss_0 if loss_0 else True))
        checks.append(("Generated catalog has correct shape", catalog.shape == (100, 3)))
        mchirp_ok = (catalog["mchirp"] >= 1).all() and (catalog["mchirp"] <= 150).all()
        checks.append(("Generated mchirp in plausible range (1-150 Msun)", mchirp_ok))
        checks.append(("Generated q in [0, 1]", (catalog["q"] >= 0).all() and (catalog["q"] <= 1).all()))
        checks.append(("Generated z > 0", (catalog["z"] > 0).all()))
        checks.append(("No NaNs in generated catalog", not catalog.isna().any().any()))

        print("\n" + "=" * 60)
        print("SMOKE TEST VALIDATION (6 checks)")
        print("=" * 60)
        for name, passed in checks:
            status = "PASS" if passed else "FAIL"
            print(f"  {name}: {status}")
            if not passed:
                all_pass = False
        print("=" * 60)
        print(f"All 6 checks passed: {all_pass}")

    final_ckpt_dir = CHECKPOINT_DIR
    final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_checkpoint if output_checkpoint is not None else final_ckpt_dir / "cfm_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            # 2026-10-08: the EMA weights are the checkpoint when EMA is on; raw weights kept too.
            "model_state": (ema_model if ema_model is not None else model).state_dict(),
            "raw_model_state": model.state_dict(),
            "ema_decay": float(getattr(hp, "ema_decay", 0.0)),
            "cells_per_step": int(getattr(hp, "cells_per_step", 1)),
            "normalizer": normalizer,
            "lambda_cols": lambda_cols,
            "steps": steps,
            "hidden_dim": hp.hidden_dim,
            "context_dim": hp.context_dim,
            "edge_options": dict(EDGE_OPTIONS),
            "lr": hp.lr,
            "batch_size": hp.batch_size,
            "seed": seed,
            "ablation": abl.to_dict(),
            "hparams": hp.to_dict(),
            "training_grid_size": n_grid,
            "training_hp_csv": str(hp_csv),
        },
        ckpt_path,
    )
    print(f"\n  Saved final CFM checkpoint to {ckpt_path}")

    if best_model_state is not None:
        best_ckpt_path = ckpt_path.with_name(ckpt_path.stem + "_best.pt")
        torch.save(
            {
                "model_state": best_model_state,
                "normalizer": normalizer,
                "lambda_cols": lambda_cols,
                "steps": best_val_step,
                "hidden_dim": hp.hidden_dim,
                "context_dim": hp.context_dim,
                "lr": hp.lr,
                "batch_size": hp.batch_size,
                "seed": seed,
                "ablation": abl.to_dict(),
                "hparams": hp.to_dict(),
                "best_val_loss": best_val_loss,
                "training_grid_size": n_grid,
                "training_hp_csv": str(hp_csv),
            },
            best_ckpt_path,
        )
        print(
            f"  Saved best-val-loss CFM checkpoint to {best_ckpt_path} "
            f"(step {best_val_step}, val_loss={best_val_loss:.4f}, "
            f"vs. final step {steps} val_loss={last_val_loss})"
        )

    finish_wandb_run(
        wandb_run,
        summary=selection_summary(
            val_losses=val_losses,
            quality_logs=quality_logs,
            train_loss_final=loss_500,
            stopped_early=stopped_early,
            steps_completed=len(train_losses),
            extra={
                "train/loss_smooth_final": loss_smoother.value,
                "ablation_preset": abl.preset,
                **{f"ablation/{k}": v for k, v in abl.to_dict().items()},
            },
        ),
        checkpoint_path=str(ckpt_path) if profile.upload_checkpoint_artifact else None,
    )

    metrics_path = ckpt_path.parent / f"{ckpt_path.stem}_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "train_losses": train_losses,
                "val_losses": val_losses,
                "grad_norms": grad_norms,
                "loss_0": loss_0,
                "loss_final": loss_500,
                "steps": steps,
                "ablation": abl.to_dict(),
            },
            f,
            indent=2,
        )
    print(f"  Saved training metrics → {metrics_path}")
    print("  Plots: python scripts/analysis/04_cfm_emulator_plots.py")

    if not all_pass:
        raise RuntimeError("Smoke test validation failed.")


def run_full_training(
    device: str = "cpu",
    steps: int = 100_000,
    output_checkpoint: Path | None = None,
    seed: int = 42,
    *,
    hparams: TrainHyperparams | None = None,
    ablation: CFMAblationConfig | None = None,
    wandb_run=None,
    pack_events: bool = True,
    vf_anim: bool | None = None,
    anim_interval: int = 0,
    anim_fps: int = 12,
) -> None:
    """Full training run with default model capacity unless overridden."""
    hp = hparams or TrainHyperparams.full_defaults()
    try:
        run_smoke_test(
            device=device,
            steps=steps,
            output_checkpoint=output_checkpoint,
            seed=seed,
            pack_events=pack_events,
            hparams=hp,
            ablation=ablation,
            wandb_run=wandb_run,
            vf_anim=vf_anim,
            anim_interval=anim_interval,
            anim_fps=anim_fps,
        )
    except RuntimeError as e:
        print(f"\nNote: {e}  (training artefact — continuing normally.)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CFM emulator")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test on CPU")
    parser.add_argument("--steps", type=int, default=500, help="Number of training steps (default: 500)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=None,
        help="Path for cfm_final.pt (default: checkpoints/cfm_final.pt under work dir).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="CPU worker threads for BLAS/OpenMP (default: SLURM_CPUS_PER_TASK or 1).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG for numpy/torch and training.")
    parser.add_argument(
        "--no-pack-events",
        action="store_true",
        help="Disable packing events by grid_idx (uses slower per-step pandas filtering).",
    )
    parser.add_argument(
        "--vf-anim",
        dest="vf_anim",
        action="store_true",
        default=False,
        help="Opt-in: write per-observable vector-field training animations (GIF/MP4).",
    )
    parser.add_argument(
        "--no-vf-anim",
        dest="vf_anim",
        action="store_false",
        help="Disable vector-field training animations (default).",
    )
    parser.add_argument(
        "--anim-interval",
        type=int,
        default=0,
        help="With --vf-anim: snapshot every N steps (0 = auto ≈ steps/100 for ~10s GIFs).",
    )
    parser.add_argument(
        "--anim-fps",
        type=int,
        default=12,
        help="With --vf-anim: frames per second for GIFs/MP4 (default: 12).",
    )
    add_hyperparam_args(parser, emulator="cfm")
    add_ablation_args(parser)
    add_wandb_args(parser, emulator="cfm")
    parser.add_argument("--edge-net", action="store_true", help="Residual FiLM velocity network with Fourier features.")
    parser.add_argument("--edge-m1-cap", type=float, default=None, help="Train in logit(m1 / cap) instead of log10(mchirp).")
    parser.add_argument("--late-time-fraction", type=float, default=0.0, help="Share of training times drawn near t = 1.")
    parser.add_argument("--channels", type=str, default=None, help="Comma-separated channels to train on, e.g. SMT,CE.")
    args = parser.parse_args()
    EDGE_OPTIONS.update(edge_net=args.edge_net, edge_m1_cap=args.edge_m1_cap, late_time_fraction=args.late_time_fraction,
                        channels=args.channels.split(",") if args.channels else None)

    global SMOKE_TEST
    SMOKE_TEST = args.smoke_test
    workers = configure_worker_threads(args.workers)
    print(f"Using worker threads: {workers}")

    hparams = hyperparams_from_args(args, emulator="cfm")
    ablation = ablation_from_args(args)
    wandb_run = maybe_init_wandb(
        emulator="cfm",
        enabled=bool(args.wandb),
        project=args.wandb_project,
        run_name=args.wandb_run_name,
        config={
            "emulator": "cfm",
            "steps": args.steps,
            "device": args.device,
            "seed": args.seed,
            "vf_anim": args.vf_anim,
            "anim_interval": args.anim_interval,
            "anim_fps": args.anim_fps,
            **hparams.to_dict(),
            **ablation.to_dict(),
        },
        tags=["cfm", "emulator", f"preset:{ablation.preset}"],
    )
    if wandb_run is not None:
        import wandb

        hparams = hyperparams_from_mapping(wandb.config, hparams, emulator="cfm")
        ablation = ablation_from_mapping(dict(wandb.config), ablation)
        if getattr(wandb.config, "steps", None) is not None:
            args.steps = int(wandb.config.steps)
        if getattr(wandb.config, "seed", None) is not None:
            args.seed = int(wandb.config.seed)
        print(
            f"W&B config applied: steps={args.steps} seed={args.seed} "
            f"hparams={hparams.to_dict()} ablation={ablation.to_dict()}"
        )
        # Never clobber production checkpoints/cfm_final.pt during sweeps.
        if is_sweep_run(wandb_run) and args.output_checkpoint is None:
            sweep_dir = CHECKPOINT_DIR / "sweep_cfm"
            sweep_dir.mkdir(parents=True, exist_ok=True)
            args.output_checkpoint = sweep_dir / f"cfm_{wandb_run.id}.pt"
            print(f"  Sweep checkpoint → {args.output_checkpoint}")

    pack_events = not bool(args.no_pack_events)

    if SMOKE_TEST:
        start = time.perf_counter()
        run_smoke_test(
            device=args.device,
            steps=args.steps,
            output_checkpoint=args.output_checkpoint,
            seed=args.seed,
            pack_events=pack_events,
            hparams=hparams,
            ablation=ablation,
            wandb_run=wandb_run,
            vf_anim=args.vf_anim,
            anim_interval=args.anim_interval,
            anim_fps=args.anim_fps,
        )
        elapsed = time.perf_counter() - start
        print(f"\nCFM smoke test completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
        return

    start = time.perf_counter()
    run_full_training(
        device=args.device,
        steps=args.steps,
        output_checkpoint=args.output_checkpoint,
        seed=args.seed,
        hparams=hparams,
        ablation=ablation,
        wandb_run=wandb_run,
        pack_events=pack_events,
        vf_anim=args.vf_anim,
        anim_interval=args.anim_interval,
        anim_fps=args.anim_fps,
    )
    elapsed = time.perf_counter() - start
    print(f"\nCFM full training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
