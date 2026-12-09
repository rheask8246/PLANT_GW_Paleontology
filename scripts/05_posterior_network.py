#!/usr/bin/env python3
"""
Amortized posterior p(Λ, channel | catalog) over 9 SSPC parameters + formation channel.

**Training data (PopFlow / proposal):** The loss is **not** computed on batches
read from 02’s `all_events.parquet` (or `all_detected_events.parquet`). For each hyperparameter row Λ, a **synthetic
catalog** is generated on the fly with a **trained, frozen** generative
emulator—either the CFM (04) or the diffusion emulator (04b). The posterior
network learns to invert that forward process (fast synthetic catalogs →
settings + channel), matching the proposal’s Stage-2-then-Stage-4 pipeline: emulator
replaces the expensive simulator; the transformer+flow (+ channel head) is trained
*through* synthetic data produced by the emulator, not in parallel to it.

**Required inputs:** `hyperparam_table_encoded.csv`, `splits.json`, and a
**completed** 04/04b checkpoint (`cfm_final.pt` or `diffusion_final.pt`).

**Event features (6-d):** z-scored observables (mchirp, q, z) plus three σ-broadcast channels—
using the `obs_normalizer` **stored inside the emulator checkpoint** (consistent
with 04).

**Targets:** 9 SSPC means (RealNVP) + CE/CHE/SMT channel id (categorical head).
Joint NLL = −log p(θ|catalog) − λ_ch · log p(channel|catalog).

**Checkpoints:** `posterior_network_best.pt`, `posterior_network_config.json`

Use `--num-workers 0` (default); catalog generation runs in the training loop with
batched CFM ODE calls when possible.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from plant_paths import (  # noqa: E402
    CHECKPOINT_DIR,
    HYPERPARAM_TABLE_ENCODED_CSV,
    PROJECT_ROOT,
    SPLITS_JSON,
    ensure_paths,
    ml_data_dir,
    plot_run_dir,
)
from wandb_training import (  # noqa: E402
    add_wandb_args,
    finish_wandb_run,
    is_sweep_run,
    log_training_step,
    maybe_init_wandb,
    posterior_selection_summary,
    should_stop_training,
)

ensure_paths()

import argparse
import json
import random
from contextlib import nullcontext
import math
import time
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

# -----------------------------------------------------------------------------
# Paths (run from PLANT_GW_Paleontology/)
# -----------------------------------------------------------------------------
HYPERPARAM_CSV = HYPERPARAM_TABLE_ENCODED_CSV
DEFAULT_CFM_CKPT = CHECKPOINT_DIR / "cfm_final.pt"
DEFAULT_DIFF_CKPT = CHECKPOINT_DIR / "diffusion_final.pt"
DEFAULT_NB_CKPT = CHECKPOINT_DIR / "naive_bayes_final.pt"

SSPC_THETA_PARAM_COLS = [
    "sspc_sfr_a_mean",
    "sspc_sfr_b_mean",
    "sspc_sfr_c_mean",
    "sspc_sfr_d_mean",
    "sspc_mu0_mean",
    "sspc_muz_mean",
    "sspc_sigma0_mean",
    "sspc_sigmaz_mean",
    "sspc_alpha_skew_mean",
]





# 2026-11-09: ODE solver for drawing emulator catalogs during training. dopri5 (adaptive) is the default;
# "rk4" with a fixed number of steps is much faster on the PNC emulator (scratch_tests/solver_check.py).
SAMPLER = {"method": "dopri5", "steps": None}

# 2026-11-17: measurement errors (report section 18.1 item 4). When a table of per-event relative uncertainties is
# given (data/o4_measurement_errors.csv: 1-sigma of ln chirp mass, ln q and ln z for the 190 O4 BBHs of GWTC-5.0),
# every generated event borrows the uncertainties of a random O4 event and is perturbed like a point estimate:
# ln z gets Gaussian noise; the source-frame chirp mass follows the noisy z (source = detector-frame / (1 + z), the
# dominant and correlated error) plus the remaining detector-frame part; ln q gets Gaussian noise and is folded back
# below 1. Off (None) by default, so every earlier network is unchanged.
NOISE = {"table": None}

# 2026-12-05: mass-ratio model from the GWTC-5.0 posterior samples (scripts/selection/fit_pe_q_likelihood.py ->
# data/o4_measurement_errors_v2.csv). Tables with a "sigma_ln_q_like" column switch it on:
#   - sigma_ln_q_like: width of each event's likelihood in ln q (posterior divided by the PE prior), not the width
#     of its posterior. A Gaussian in ln q times the prior reproduces each real posterior's 5%, 50% and 95% points
#     of q to 0.003 on average (Gaussians in q or eta: 0.007 / 0.013 at the median, worse in the tails;
#     scratch_tests/q_likelihood_family_2026-12-05.py, logs/q_likelihood_family_v2.56274317.out). The old sigma_ln_q (posterior widths of m1 and m2 added in quadrature) was too narrow, and
#     the old model could not reproduce the observed point estimates (37% above q = 0.8 vs 6% observed).
#   - the reported q is the median of likelihood x LVK PE prior (uniform in component masses, q from 0.05 to 1),
#     so a poorly measured q falls back toward the middle of the prior, as in the catalog.
#   - each generated event borrows the errors of one of the Q_NEIGHBORS O4 events closest in chirp mass (errors
#     grow with mass), instead of a random O4 event.
Q_PRIOR_MIN = 0.05
Q_NEIGHBORS = 20
# Variable in which each event's q likelihood is Gaussian: "ln_q" (used) or "eta" (symmetric mass ratio
# q / (1 + q)^2, expected from a Fisher-matrix likelihood, Cutler & Flanagan 1994). In eta the fitted peaks fall far
# outside the allowed range, so eta is not used (scratch_tests/noise_q_scatter_scan_2026-12-05.py).
Q_LIKE_VARIABLE = "ln_q"
# Peak scatter as a fraction of the likelihood width. q trades off against spin and the likelihood is averaged over
# the spin prior, so the width overstates how far the peak moves between noise realizations. Set from the spread of
# the 188 real fitted peaks: var(peak) = var(true ln q) + kappa^2 mean(width^2), with var(true ln q) from LVK's
# detected population at beta_q = 1.0 (GWTC-5.0). All 188 events: 0.36 (robust spread), 0.50 (sd); data bound ~0.66-0.74.
Q_PEAK_SCATTER = 0.36


# 2026-12-05 late (v3 table, data/o4_measurement_errors_v3.csv; scratch_tests/noise_remaining_2026-12-05.py):
#   - redshift gets the same treatment as q: each event's likelihood in ln z (posterior / PE distance prior) has a peak
#     and a width; the reported z is the median of likelihood x prior (uniform in comoving volume and source-frame time).
#   - the simulated likelihood peak is offset from the truth: for detected events the ln z peak lies below the true
#     value (louder-than-average, often face-on sources look closer), the ln q peak above it when q is poorly measured
#     (the q likelihood averaged over the spin prior rises toward q = 1). Offsets and scatter fitted to the 188 real
#     peaks and reported medians with LVK's GWTC-5.0 population (beta_q = 1.0).
#   - errors are borrowed from one of the 20 O4 events nearest in (ln chirp mass, ln z): q and z widths grow with distance.
#   - each event's own prior limits (q_min, z_max).
#   - final values from job 56277506 (per-event priors): q offset 0.6 * width^2, scatter 0.35 * width (KS vs real medians 0.045,
#     q<0.5 0.078 vs 0.064 observed); z offset -1.3 widths (interior optimum of -2..0), scatter 0.25 (0.0 scores 0.145 vs 0.149
#     but means no noise around the peak); median z 0.427 vs 0.428 observed.
NOISE_V3 = {"q_offset": 0.6, "q_offset_power": 2, "q_scatter": 0.35, "z_offset": -1.3, "z_scatter": 0.25}


def load_noise_table(path):
    table = pd.read_csv(path)
    NOISE["q_like"] = None
    NOISE["version"] = 3 if "sigma_ln_z_like" in table.columns else 1
    if NOISE["version"] == 3:
        from astropy.cosmology import Planck15
        NOISE["v3"] = {
            "ln_mchirp": table["ln_mchirp"].to_numpy(np.float64),
            "ln_z": np.log(table["z_median_pe"].to_numpy(np.float64)),
            "sigma_q": table["sigma_ln_q_like"].to_numpy(np.float64),
            "sigma_z": table["sigma_ln_z_like"].to_numpy(np.float64),
            "ln_q_min": np.log(table["q_min"].to_numpy(np.float64)),
            "ln_z_max": np.log(table["z_max_prior"].to_numpy(np.float64)),
            "sigma_mc": table["sigma_ln_mchirp"].to_numpy(np.float64),
            "sigma_z_posterior": table["sigma_ln_z"].to_numpy(np.float64),
        }
        z_grid = np.geomspace(1e-3, 5.0, 1000)
        NOISE["v3"]["z_grid"] = np.log(z_grid)
        NOISE["v3"]["z_log_prior"] = np.log(z_grid * Planck15.differential_comoving_volume(z_grid).value / (1.0 + z_grid))
        # starts at the smallest per-event prior limit (three events have q_min 0.037-0.041)
        NOISE["v3"]["q_grid"] = np.linspace(min(np.log(0.05), NOISE["v3"]["ln_q_min"].min()), 0.0, 400)
        NOISE["v3"]["q_log_prior"] = pe_prior_q(np.exp(NOISE["v3"]["q_grid"])) + NOISE["v3"]["q_grid"]
        NOISE["table"] = table[["sigma_ln_mchirp", "sigma_ln_q", "sigma_ln_z"]].to_numpy(np.float64)
        return
    column = f"sigma_{Q_LIKE_VARIABLE}_like"
    if column in table.columns:
        table = table.sort_values("ln_mchirp")
        NOISE["q_like"] = table[column].to_numpy(np.float64)
        NOISE["q_variable"] = Q_LIKE_VARIABLE
        NOISE["ln_mchirp"] = table["ln_mchirp"].to_numpy(np.float64)
    NOISE["table"] = table[["sigma_ln_mchirp", "sigma_ln_q", "sigma_ln_z"]].to_numpy(np.float64)


def noise_table_of(checkpoint_dir):
    """The measurement-error table a posterior network was trained with (networks before 2026-12-05: the v1 table)."""
    # FIXED 2026-12-06: training saves the table under norm_meta, not at the top level, so this used to return the v1
    # table for every network; the v3-noise networks were then tested with v1 noise (joint coverage 0.16 instead of 0.91).
    config = json.load(open(Path(checkpoint_dir) / "posterior_network_config.json"))
    table = config.get("measurement_errors") or (config.get("norm_meta") or {}).get("measurement_errors")
    return table or "data/o4_measurement_errors.csv"


def observed_q(events, q_catalog, table_path):
    """Observed mass ratios as the network expects them. With the v2 table: the median of each event's q samples
    (what the v2 noise model imitates); events without samples, and older tables: the catalog m2 / m1."""
    table = pd.read_csv(table_path)
    if "q_median_pe" not in table.columns:
        return q_catalog
    pe = dict(zip(table["event"], table["q_median_pe"]))
    return np.array([pe.get(e, qc) for e, qc in zip(events, q_catalog)])


def observed_z(events, z_catalog, table_path):
    """Observed redshifts as the v3 noise model imitates them: the median of each event's z samples.
    Events without samples, and tables without z_median_pe: the catalog value."""
    table = pd.read_csv(table_path)
    if "z_median_pe" not in table.columns:
        return z_catalog
    pe = dict(zip(table["event"], table["z_median_pe"]))
    return np.array([pe.get(e, zc) for e, zc in zip(events, z_catalog)])


def observed_mchirp(events, mchirp_catalog, table_path):
    """Observed source-frame chirp masses for the v3 table: the median of each event's chirp_mass_source samples.
    Events without samples, and tables without z_median_pe (v1, v2): the catalog value."""
    table = pd.read_csv(table_path)
    if "z_median_pe" not in table.columns:
        return mchirp_catalog
    pe = dict(zip(table["event"], np.exp(table["ln_mchirp"])))
    return np.array([pe.get(e, mc) for e, mc in zip(events, mchirp_catalog)])


def pe_prior_q(q):
    """Log of the LVK PE prior on q (uniform in component masses): p(q) ~ (1 + q)^(2/5) q^(-6/5)."""
    return 0.4 * np.log1p(q) - 1.2 * np.log(q)


def q_like_variable(q, variable):
    """The variable in which the q likelihood is Gaussian: ln q, or eta = q / (1 + q)^2."""
    if variable == "eta":
        return q / (1.0 + q) ** 2
    return np.log(q)


def pe_median_q(peak_in, sigma_like, variable="ln_q", chunk=200_000):
    """Median q of a Gaussian likelihood in ln q or eta (peak, width) times the PE prior, on q in [Q_PRIOR_MIN, 1].
    Works on a grid in ln q, so the prior there is p(q) * q."""
    grid = np.linspace(np.log(Q_PRIOR_MIN), 0.0, 400)
    log_prior = pe_prior_q(np.exp(grid)) + grid
    y = q_like_variable(np.exp(grid), variable)
    peak = peak_in.ravel()
    width = sigma_like.ravel()
    out = np.empty_like(peak)
    for start in range(0, len(peak), chunk):
        p = peak[start:start + chunk, None]
        s = width[start:start + chunk, None]
        log_post = -0.5 * ((y[None, :] - p) / s) ** 2 + log_prior[None, :]
        post = np.exp(log_post - log_post.max(axis=1, keepdims=True))
        cdf = np.cumsum(post, axis=1)
        cdf = cdf / cdf[:, -1:]
        # first grid point with cdf >= 0.5, then linear interpolation from the point before it
        k = np.clip((cdf < 0.5).sum(axis=1), 1, len(grid) - 1)
        rows = np.arange(len(k))
        c_low = cdf[rows, k - 1]
        c_high = cdf[rows, k]
        frac = np.clip((0.5 - c_low) / np.maximum(c_high - c_low, 1e-12), 0.0, 1.0)
        out[start:start + chunk] = grid[k - 1] + frac * (grid[k] - grid[k - 1])
    return np.exp(out).reshape(peak_in.shape)


def _volume_prior_slope_table():
    # d ln p(ln z) / d ln z for the LVK default distance prior, uniform in comoving volume and source-frame time:
    # p(z) proportional to dVc/dz / (1 + z), so p(ln z) = z p(z). About 3 at low z, smaller at high z.
    from astropy.cosmology import Planck18
    z_grid = np.geomspace(1e-3, 10.0, 400)
    ln_p = np.log(z_grid * Planck18.differential_comoving_volume(z_grid).value / (1.0 + z_grid))
    slope = np.gradient(ln_p, np.log(z_grid))
    return np.log(z_grid), slope


def median_of_gaussian_times_prior(peak, width, grid, log_prior, low, high, n_points=100, span=6.0):
    """Median (in the grid variable) of Gaussian(peak, width) x prior, the prior cut to [low, high]; 1-d arrays.
    Each event gets its own grid of n_points over the part of [low, high] within span * width of its peak (moved
    inside the limits when the peak lies outside); the prior is interpolated from (grid, log_prior); trapezoid CDF.
    2026-12-05: replaces one shared grid (1000 points in z, 400 in q): 7x faster, max error 0.0015 in ln z instead
    of 0.007 (checked against a 20,000-point grid; backup scratch_tests/05_posterior_network.backup_2026-12-05_before_local_median.py)."""
    center = np.clip(peak, low, high)
    start = np.maximum(low, center - span * width)
    stop = np.minimum(high, center + span * width)
    u = np.linspace(0.0, 1.0, n_points)
    x = start[:, None] + (stop - start)[:, None] * u[None]
    log_post = -0.5 * ((x - peak[:, None]) / width[:, None]) ** 2 + np.interp(x, grid, log_prior)
    density = np.exp(log_post - log_post.max(axis=1, keepdims=True))
    cdf = np.concatenate([np.zeros((len(x), 1)), np.cumsum(0.5 * (density[:, 1:] + density[:, :-1]), axis=1)], axis=1)
    cdf = cdf / cdf[:, -1:]
    k = np.clip((cdf < 0.5).sum(axis=1), 1, n_points - 1)
    rows = np.arange(len(k))
    frac = np.clip((0.5 - cdf[rows, k - 1]) / np.maximum(cdf[rows, k] - cdf[rows, k - 1], 1e-12), 0.0, 1.0)
    return x[rows, k - 1] + frac * (x[rows, k] - x[rows, k - 1])


def add_measurement_noise_v3(mchirp, q, z, rng):
    """Point estimates as GWTC medians, v3 table (see NOISE_V3 above). mchirp, q, z: arrays of true values."""
    t = NOISE["v3"]
    shape = mchirp.shape
    ln_mc = np.log(mchirp).ravel()
    ln_z = np.log(z).ravel()
    # one of the 20 real events nearest in (ln Mc, ln z), distances in units of the real events' spread
    idx = np.empty(len(ln_mc), dtype=np.int64)
    for start in range(0, len(ln_mc), 20_000):
        sl = slice(start, start + 20_000)
        d2 = ((ln_mc[sl, None] - t["ln_mchirp"][None]) / t["ln_mchirp"].std()) ** 2 \
            + ((ln_z[sl, None] - t["ln_z"][None]) / t["ln_z"].std()) ** 2
        nearest = np.argpartition(d2, Q_NEIGHBORS, axis=1)[:, :Q_NEIGHBORS]
        idx[sl] = nearest[np.arange(len(nearest)), rng.integers(0, Q_NEIGHBORS, size=len(nearest))]
    # redshift
    sigma_z = t["sigma_z"][idx]
    peak_z = ln_z + NOISE_V3["z_offset"] * sigma_z + NOISE_V3["z_scatter"] * sigma_z * rng.normal(size=len(idx))
    z_noisy = np.exp(median_of_gaussian_times_prior(peak_z, sigma_z, t["z_grid"], t["z_log_prior"],
                                                    np.full(len(idx), t["z_grid"][0]), t["ln_z_max"][idx]))
    # source-frame chirp mass: detector-frame value / (1 + reported z), with the detector-frame error
    explained = z.ravel() / (1.0 + z.ravel()) * t["sigma_z_posterior"][idx]
    sigma_detector = np.sqrt(np.maximum(t["sigma_mc"][idx] ** 2 - explained ** 2, 0.01 ** 2))
    mchirp_noisy = mchirp.ravel() * (1.0 + z.ravel()) / (1.0 + z_noisy) * np.exp(rng.normal(size=len(idx)) * sigma_detector)
    # mass ratio
    sigma_q = t["sigma_q"][idx]
    peak_q = (np.log(np.clip(q.ravel(), 1e-4, 1.0)) + NOISE_V3["q_offset"] * sigma_q ** NOISE_V3["q_offset_power"]
              + NOISE_V3["q_scatter"] * sigma_q * rng.normal(size=len(idx)))
    q_noisy = np.exp(median_of_gaussian_times_prior(peak_q, sigma_q, t["q_grid"], t["q_log_prior"],
                                                    t["ln_q_min"][idx], np.zeros(len(idx))))
    return mchirp_noisy.reshape(shape), q_noisy.reshape(shape), z_noisy.reshape(shape)


def add_measurement_noise(mchirp, q, z, rng):
    """mchirp, q, z: arrays (B, L) of true values. Returns noisy point estimates of the same shape.

    2026-11-24: the point estimates now mimic how the GWTC values are made, as medians of each event's posterior
    under the LVK default prior, instead of truth + symmetric noise:
      - ln q: the likelihood peak scatters around the truth (Gaussian, width sigma_q); the posterior is that Gaussian
        cut at q = 1, and the reported value is its median, always below 1. Before, ln q was folded at 1, which put
        about half of the equal-mass events above q = 0.85; the O4 catalog has 2% there (4 of 190).
      - ln z: the likelihood peak scatters around the truth (width sigma_z); the volume prior pulls the posterior
        outward, by slope * sigma_z^2 for a Gaussian likelihood (slope = d ln p / d ln z, about 3 at low z).
      - source-frame chirp mass: detector-frame value / (1 + reported z), with the remaining detector-frame error.
    Previous version: scratch_tests/05_posterior_network.backup_2026-11-24_before_pe_medians.py.
    """
    from scipy.special import ndtr, ndtri
    if NOISE.get("version") == 3:
        return add_measurement_noise_v3(mchirp, q, z, rng)
    if "slope" not in NOISE:
        NOISE["slope"] = _volume_prior_slope_table()
    n_events = len(NOISE["table"])
    if NOISE.get("q_like") is None:
        idx = rng.integers(n_events, size=mchirp.shape)
    else:
        # one of the Q_NEIGHBORS O4 events closest in chirp mass
        centre = np.searchsorted(NOISE["ln_mchirp"], np.log(mchirp))
        offset = rng.integers(-Q_NEIGHBORS // 2, Q_NEIGHBORS // 2, size=mchirp.shape)
        idx = np.clip(centre + offset, 0, n_events - 1)
    sigmas = NOISE["table"][idx]
    sigma_mc, sigma_q, sigma_z = sigmas[..., 0], sigmas[..., 1], sigmas[..., 2]
    # redshift: likelihood peak, then the median of the posterior under the volume prior
    ln_z_peak = np.log(z) + rng.normal(0.0, 1.0, z.shape) * sigma_z
    slope = np.interp(ln_z_peak, NOISE["slope"][0], NOISE["slope"][1])
    z_noisy = np.exp(ln_z_peak + slope * sigma_z ** 2)
    # part of the source-frame chirp-mass error not explained by the redshift error (at least 1%)
    explained = z / (1.0 + z) * sigma_z
    sigma_detector = np.sqrt(np.maximum(sigma_mc ** 2 - explained ** 2, 0.01 ** 2))
    mchirp_noisy = mchirp * (1.0 + z) / (1.0 + z_noisy) * np.exp(rng.normal(0.0, 1.0, mchirp.shape) * sigma_detector)
    if NOISE.get("q_like") is not None:
        # mass ratio (2026-12-05): likelihood peak, then the median of likelihood x PE prior
        sigma_like = NOISE["q_like"][idx]
        variable = NOISE["q_variable"]
        true_value = q_like_variable(np.clip(q, 1e-4, 1.0), variable)
        peak = true_value + rng.normal(0.0, 1.0, q.shape) * sigma_like * NOISE.get("q_scatter", Q_PEAK_SCATTER)
        return mchirp_noisy, pe_median_q(peak, sigma_like, variable), z_noisy
    # mass ratio: likelihood peak, then the median of that Gaussian cut at ln q = 0
    ln_q_peak = np.log(np.clip(q, 1e-4, 1.0)) + rng.normal(0.0, 1.0, q.shape) * sigma_q
    mass_below_one = ndtr(-ln_q_peak / sigma_q)
    ln_q_median = ln_q_peak + sigma_q * ndtri(np.clip(0.5 * mass_below_one, 1e-12, 0.5))
    q_noisy = np.exp(np.minimum(ln_q_median, 0.0))
    return mchirp_noisy, q_noisy, z_noisy


def build_events_6d(
    mchirp: np.ndarray,
    q: np.ndarray,
    z: np.ndarray,
    nrm: Dict[str, Any],
) -> np.ndarray:
    return build_events_6d_batch(
        mchirp[None, :], q[None, :], z[None, :], nrm
    )[0]


def build_events_6d_batch(
    mchirp: np.ndarray,
    q: np.ndarray,
    z: np.ndarray,
    nrm: Dict[str, Any],
) -> np.ndarray:
    """(B, L) physical observables → (B, L, 6) z-scored features + σ channels."""
    m = np.log10(np.maximum(mchirp.astype(np.float64), 1e-3))
    # FIXED 2026-10-08: z floor was 0.1 (clipped all z < 0.1); data z starts near 0.
    zr = np.log10(np.maximum(z.astype(np.float64), 1e-3))
    qd = q.astype(np.float64)
    # FIXED 2026-10-08: when the bundled normalizer stores logit(q) statistics (v2 data),
    # apply logit before z-scoring. Raw q was being standardized with logit-space
    # mean/std, squeezing every q into about [-0.72, -0.06].
    if nrm.get("q", {}).get("transform") == "logit":
        qc = np.clip(qd, 1e-4, 1 - 1e-4)
        qd = np.log(qc / (1.0 - qc))

    # FIXED 2026-11-09 (posterior audit finding 8): an edge-coordinate emulator's normalizer["mchirp"]
    # holds the statistics of logit(m1 / cap), not of log10(mchirp). Its log10(mchirp) statistics are
    # stored under "log10_mchirp" by 04_cfm_emulator.py.
    if "edge_m1_cap" in nrm:
        if "log10_mchirp" not in nrm:
            raise KeyError("edge-coordinate emulator without normalizer['log10_mchirp']; retrain it with 04_cfm_emulator.py of 2026-11-09 or later")
        mchirp_stats = nrm["log10_mchirp"]
    else:
        mchirp_stats = nrm["mchirp"]

    x0 = (m - mchirp_stats["mean"]) / mchirp_stats["std"]
    x1 = (qd - nrm["q"]["mean"]) / nrm["q"]["std"]
    x2 = (zr - nrm["z"]["mean"]) / nrm["z"]["std"]

    sig = np.array(
        [float(mchirp_stats["std"]), float(nrm["q"]["std"]), float(nrm["z"]["std"])],
        dtype=np.float64,
    )
    s_ch = np.broadcast_to(sig, m.shape + (3,))
    return np.concatenate(
        [x0[..., None], x1[..., None], x2[..., None], s_ch], axis=-1
    ).astype(np.float32)


def catalog_seed(base: int, dataset_idx: int, epoch: int) -> int:
    """Per-row RNG seed (matches the legacy ``__getitem__`` recipe)."""
    return (base + 97 * int(dataset_idx) + 100_003 * (epoch + 1)) % (2**31 - 1)


def _physical_from_normalized_batch(
    x_norm: np.ndarray,
    nrm: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from models.cfm_emulator import denormalize_obs

    b, length, _ = x_norm.shape
    flat = denormalize_obs(x_norm.reshape(b * length, 3), nrm)
    flat[:, 1] = np.clip(flat[:, 1], 0.0, 1.0)
    flat[:, 2] = np.maximum(flat[:, 2], 1e-6)
    flat[:, 0] = np.maximum(flat[:, 0], 1e-2)
    flat = flat.reshape(b, length, 3)
    return flat[..., 0], flat[..., 1], flat[..., 2]


@dataclass
class ThetaStats:
    mean: np.ndarray
    std: np.ndarray


def compute_theta_stats(
    df: pd.DataFrame, train_idx: List[int]
) -> ThetaStats:
    sub = df.iloc[train_idx]
    t = sub[SSPC_THETA_PARAM_COLS].values.astype(np.float64)
    mean = t.mean(axis=0)
    std = np.clip(t.std(axis=0), 1e-8, None)
    return ThetaStats(mean=mean, std=std)


def load_frozen_emulator(
    ckpt_path: Path,
    device: torch.device,
    kind: str,
) -> Tuple[nn.Module, List[str], Dict[str, Any]]:
    """Load CFM or DiffusionEmulator; freeze weights. Returns (model, lambda_cols, normalizer)."""
    if not ckpt_path.is_file():
        print(
            f"ERROR: emulator checkpoint not found: {ckpt_path}\n"
            f"Train/fit the generative model first: 04_cfm_emulator.py, 04b_diffusion_emulator.py, or 04c_naive_bayes_emulator.py",
            file=sys.stderr,
        )
        sys.exit(1)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    lambda_cols: List[str] = ck["lambda_cols"]
    nrm: Dict[str, Any] = ck["normalizer"]
    hdim = int(ck.get("hidden_dim", 256))
    ctxd = int(ck.get("context_dim", 128))
    abl = ck.get("ablation") or {}
    if not isinstance(abl, dict):
        abl = {}
    if kind == "cfm":
        from models.cfm_emulator import CFMEmulator

        m = CFMEmulator(
            lambda_dim=len(lambda_cols),
            context_dim=ctxd,
            hidden_dim=hdim,
            density_cond=bool(abl.get("density_cond", False)),
            set_context=bool(abl.get("set_context", False)),
            set_context_k=int(abl.get("set_context_k", 32)),
            moe_vfield=bool(abl.get("moe_vfield", False)),
            moe_experts=int(abl.get("moe_experts", 4)),
            heavy_tailed_prior=bool(abl.get("heavy_tailed_prior", False)),
            heavy_tailed_df=float(abl.get("heavy_tailed_df", 5.0)),
            # 2026-11-09: the new velocity network of the edge pilots (PNC); without it a PNC checkpoint cannot load
            edge_net=bool((ck.get("edge_options") or {}).get("edge_net", False)),
        )
    elif kind == "diffusion":
        from models.diffusion_emulator import DiffusionEmulator

        nt = int(ck.get("n_timesteps", 100))
        m = DiffusionEmulator(
            lambda_dim=len(lambda_cols),
            context_dim=ctxd,
            hidden_dim=hdim,
            n_timesteps=nt,
        )
        m.load_state_dict(ck["model_state"], strict=True)
    elif kind == "naive_bayes":
        from models.naive_bayes_emulator import load_from_checkpoint

        m, lambda_cols, nrm = load_from_checkpoint(ck, device=device)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        return m, lambda_cols, nrm
    else:
        sys.exit(f"ERROR: --emulator must be cfm, diffusion, or naive_bayes, got {kind!r}.")
    m.load_state_dict(ck["model_state"], strict=True)
    m.to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m, lambda_cols, nrm


def _generate_dataframe(
    emulator: nn.Module, kind: str, lambda_vec: np.ndarray, n_events: int, nrm: Dict[str, Any]
) -> pd.DataFrame:
    if kind == "cfm":
        from models.cfm_emulator import generate_catalog
    elif kind == "diffusion":
        from models.diffusion_emulator import generate_catalog
    elif kind == "naive_bayes":
        from models.naive_bayes_emulator import generate_catalog
    else:
        raise ValueError(f"Unknown emulator kind {kind!r}")
    return generate_catalog(
        np.asarray(lambda_vec, dtype=np.float32), n_events, emulator, nrm
    )


@torch.inference_mode()
def generate_synthetic_batch(
    emulator: nn.Module,
    kind: str,
    lams: torch.Tensor,
    n_max: int,
    nrm: Dict[str, Any],
    dataset_indices: Sequence[int],
    base_seed: int,
    epoch: int,
    device: torch.device,
    log_rate: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Draw fresh synthetic catalogs for one DataLoader batch.

    CFM uses a **single batched ODE** (major speedup). Diffusion / naive Bayes
    fall back to per-row sampling with the same seeds as the legacy dataset path.

    ``log_rate``: real per-row log10(rate), required for any CFM checkpoint
    trained with density_cond=True (see HyperparamRowDataset -- omitting this
    silently substitutes a fixed, badly out-of-distribution placeholder).
    Ignored for diffusion/naive_bayes, which don't support density_cond.
    """
    batch_size = lams.shape[0]
    seeds = [catalog_seed(base_seed, idx, epoch) for idx in dataset_indices]
    lams = lams.to(device=device, dtype=torch.float32)

    if kind == "cfm":
        lr = log_rate.to(device=device, dtype=torch.float32) if log_rate is not None else None
        x = emulator.sample(lams, n_max, device=device, seeds=seeds, log_rate=lr,
                            method=SAMPLER["method"], n_euler_steps=SAMPLER["steps"])
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x_np = x.detach().cpu().numpy()
    elif kind == "diffusion":
        chunks: List[np.ndarray] = []
        for b in range(batch_size):
            x_b = emulator.sample(
                lams[b : b + 1], n_max, device=device, seed=seeds[b]
            )
            chunks.append(x_b.unsqueeze(0).detach().cpu().numpy())
        x_np = np.concatenate(chunks, axis=0)
    elif kind == "naive_bayes":
        chunks = []
        for b in range(batch_size):
            torch.manual_seed(seeds[b])
            x_b = emulator.sample(lams[b : b + 1], n_max, device=device)
            chunks.append(x_b.unsqueeze(0).detach().cpu().numpy())
        x_np = np.concatenate(chunks, axis=0)
    else:
        raise ValueError(f"Unknown emulator kind {kind!r}")

    m, q, z = _physical_from_normalized_batch(x_np, nrm)
    if NOISE["table"] is not None:
        m, q, z = add_measurement_noise(m, q, z, np.random.default_rng((base_seed, epoch, int(dataset_indices[0]), 17)))
    x6 = build_events_6d_batch(m, q, z, nrm)
    return torch.from_numpy(x6), torch.ones(batch_size, n_max, dtype=torch.float32)


class MixedCatalogMaker:
    """Draws SMT and CE events for each Lambda of a batch and mixes them by rate."""

    def __init__(self, rate_model_path, hp, lambda_cols):
        import mixed_catalogs
        self.mc = mixed_catalogs
        self.rates = mixed_catalogs.RateFractions(rate_model_path)
        self.columns, self.per_channel = mixed_catalogs.channel_columns(hp, lambda_cols)
        # 2026-11-17: positions of the physics columns in the emulator input, for a rate model with physics inputs
        self.physics_index = []
        for name in getattr(self.rates, "extra_columns", []):
            values = hp[name].to_numpy(np.float64)
            self.physics_index.append(next(k for k, c in enumerate(lambda_cols)
                                           if np.allclose(hp[c].to_numpy(np.float64), values)))

    def generate(self, theta, emulator, kind, lams, n_max, nrm, ds_idx, base_seed, epoch, device, log_rate=None):
        physics = lams.numpy()[:, self.physics_index] if self.physics_index else None
        fraction = self.rates.smt_fraction(theta.numpy(), physics)
        lams_smt = self.mc.lambda_for_channel(lams, self.columns, self.per_channel, "SMT")
        lams_ce = self.mc.lambda_for_channel(lams, self.columns, self.per_channel, "CE")
        ev_smt, msk = generate_synthetic_batch(emulator, kind, lams_smt, n_max, nrm, ds_idx, base_seed, epoch, device, log_rate=log_rate)
        ev_ce, _ = generate_synthetic_batch(emulator, kind, lams_ce, n_max, nrm, ds_idx, base_seed + 1000003, epoch, device, log_rate=log_rate)
        rng = np.random.default_rng((base_seed, epoch, int(ds_idx[0])))
        mixed, _ = self.mc.mix_two_channels(ev_smt, ev_ce, fraction, rng)
        return mixed, msk


class HyperparamRowDataset(Dataset):
    """
    One hyperparameter-table row per item. Catalogs are generated in the training
    loop (batched) rather than inside ``__getitem__``.
    """

    def __init__(
        self,
        split_indices: List[int],
        hp_df: pd.DataFrame,
        lambda_cols: List[str],
        base_seed: int = 0,
    ) -> None:
        self._split = [int(x) for x in split_indices]
        self.hp = hp_df.reset_index(drop=True)
        self.lambda_cols = lambda_cols
        self.base_seed = int(base_seed)
        self._epoch = 0

        # Real per-row log10(rate), for CFM checkpoints trained with
        # density_cond=True. BUG FOUND 2026-09-15: this used to not exist at
        # all, so every synthetic catalog generated during posterior-network
        # training silently used log_rate=0 regardless of the row's actual
        # rate -- and 0 sits at the 0.5th percentile of the real training
        # distribution (median ~8.6 for the zenodo_smt_only grid), i.e. every
        # catalog was generated in a badly out-of-distribution regime for the
        # emulator's own conditioning. Same "sum_weight or sum_pdet" rate
        # column convention used in 04_c2st_emulator.py / 05_recovery_check.py.
        rate_col = "sum_weight" if "sum_weight" in self.hp.columns else "sum_pdet"
        if rate_col in self.hp.columns:
            self.log_rate = np.log10(
                np.maximum(self.hp[rate_col].to_numpy(dtype=np.float64), 1e-12)
            ).astype(np.float32)
        else:
            self.log_rate = None

    def set_epoch(self, epoch: int) -> None:
        """Call each training epoch so CFM ODE / diffusion noise varies across epochs."""
        self._epoch = int(epoch)

    @property
    def epoch(self) -> int:
        return self._epoch

    def __len__(self) -> int:
        return len(self._split)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        row_i = self._split[i]
        row = self.hp.iloc[row_i]
        theta = torch.from_numpy(
            row[SSPC_THETA_PARAM_COLS].values.astype(np.float32)
        )
        lam = torch.from_numpy(row[self.lambda_cols].values.astype(np.float32))
        if "channel_id" in self.hp.columns:
            ch = int(row["channel_id"])
        elif "channel" in self.hp.columns:
            from models.posterior_network_lite import SSPC_CHANNEL_TO_ID

            ch = int(SSPC_CHANNEL_TO_ID[str(row["channel"])])
        else:
            raise KeyError(
                "hyperparam table needs 'channel_id' or 'channel' for channel inference"
            )
        channel_id = torch.tensor(ch, dtype=torch.int64)
        log_rate = torch.tensor(
            float(self.log_rate[row_i]) if self.log_rate is not None else 0.0
        )
        return theta, lam, channel_id, log_rate, int(i)


PHYSICS_COLUMNS = ["phys_alpha", "phys_kick", "phys_thermal"]   # scripts/build_v5_physics.py (2026-11-17)


class ContinuousPriorDataset(Dataset):
    """
    2026-10-08. Each item is a NEW Λ drawn uniformly from the prior box
    (sspc_param_ranges.grid_range) and a channel drawn uniformly from the channels
    present in the table. The emulator input vector (lambda_*) is built with the
    exact affine encoding used by 02_build_dataset, recovered from the table itself:
    every lambda_k column is either a channel one-hot or an affine function of one
    physical parameter; the fit is checked to be exact (max residual < 1e-5).
    """

    def __init__(self, n_items: int, hp_df: pd.DataFrame, lambda_cols: List[str], base_seed: int = 0) -> None:
        from sspc_param_ranges import grid_range
        self.n = int(n_items); self.base_seed = int(base_seed); self._epoch = 0
        self.lambda_cols = lambda_cols
        hp = hp_df.reset_index(drop=True)
        self.channels = sorted(hp["channel"].astype(str).unique())
        from models.posterior_network_lite import SSPC_CHANNEL_TO_ID
        self.ch_id = {c: int(SSPC_CHANNEL_TO_ID[c]) for c in self.channels}
        self.ranges = [grid_range(c.replace("sspc_", "").replace("_mean", "")) for c in SSPC_THETA_PARAM_COLS]
        theta = hp[SSPC_THETA_PARAM_COLS].to_numpy(np.float64)
        L = hp[lambda_cols].to_numpy(np.float64)
        self.onehot = {c: L[(hp["channel"] == c).to_numpy()][0].copy() for c in self.channels}
        self.map = []   # per lambda col: ("const", value-per-channel) or ("affine", theta_index, slope, intercept)
        for k in range(L.shape[1]):
            col = L[:, k]
            best = None
            for j in range(theta.shape[1]):
                A = np.column_stack([theta[:, j], np.ones(len(col))])
                coef, *_ = np.linalg.lstsq(A, col, rcond=None)
                res = np.max(np.abs(A @ coef - col))
                if best is None or res < best[0]:
                    best = (res, j, coef[0], coef[1])
            physics_name = next((c for c in PHYSICS_COLUMNS if c in hp.columns
                                 and np.allclose(hp[c].to_numpy(np.float64), col)), None)
            if physics_name is not None and hp[physics_name].nunique() > 1:
                # 2026-11-17: a binary-physics column; each catalog draws one of the table's physics models
                self.map.append(("physics", PHYSICS_COLUMNS.index(physics_name)))
            elif best[0] < 1e-5 and abs(best[2]) > 1e-12:
                self.map.append(("affine", best[1], best[2], best[3]))
            else:
                per = {c: float(self.onehot[c][k]) for c in self.channels}
                ok = all(np.allclose(col[(hp["channel"] == c).to_numpy()], per[c]) for c in self.channels)
                if not ok:
                    raise ValueError(f"lambda column {lambda_cols[k]} is neither channel-constant nor affine in one θ")
                self.map.append(("const", per))
        self.log_rate = None
        present = [c for c in PHYSICS_COLUMNS if c in hp.columns]
        self.physics_models = hp[present].drop_duplicates().to_numpy(np.float64) if present else None

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    @property
    def epoch(self) -> int:
        return self._epoch

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        r = np.random.default_rng((self.base_seed, self._epoch, int(i)))
        th = np.array([r.uniform(lo, hi) for lo, hi in self.ranges], dtype=np.float64)
        ch = self.channels[int(r.integers(len(self.channels)))]
        physics = None
        if self.physics_models is not None:
            physics = self.physics_models[int(r.integers(len(self.physics_models)))]
        lam = np.empty(len(self.map), dtype=np.float32)
        for k, m in enumerate(self.map):
            if m[0] == "physics":
                lam[k] = physics[m[1]]
            else:
                lam[k] = m[1][ch] if m[0] == "const" else m[2] * th[m[1]] + m[3]
        return (torch.from_numpy(th.astype(np.float32)), torch.from_numpy(lam), torch.tensor(self.ch_id[ch]),
                torch.tensor(0.0), int(i))


def _collate_rows(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    thetas = torch.stack([b[0] for b in batch], dim=0)
    lams = torch.stack([b[1] for b in batch], dim=0)
    channels = torch.stack([b[2] for b in batch], dim=0)
    log_rates = torch.stack([b[3] for b in batch], dim=0).unsqueeze(-1)
    ds_idx = [int(b[4]) for b in batch]
    return thetas, lams, channels, log_rates, ds_idx


def _build_catalog_cache(
    ds: "HyperparamRowDataset",
    *,
    batch_size: int,
    emulator: nn.Module,
    emulator_kind: str,
    n_max: int,
    nrm: Dict[str, Any],
    device: torch.device,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Precompute synthetic catalogs once (used when --freeze-catalogs)."""
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_rows,
    )
    cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for _theta, lams, _channels, log_rates, ds_idx in loader:
        ev, msk = generate_synthetic_batch(
            emulator,
            emulator_kind,
            lams,
            n_max,
            nrm,
            ds_idx,
            ds.base_seed,
            0,
            device,
            log_rate=log_rates,
        )
        for j, idx in enumerate(ds_idx):
            cache[int(idx)] = (ev[j].detach().cpu(), msk[j].detach().cpu())
    return cache


def _batch_from_catalog_cache(
    cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    ds_idx: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    evs = [cache[int(i)][0] for i in ds_idx]
    msks = [cache[int(i)][1] for i in ds_idx]
    return torch.stack(evs, dim=0), torch.stack(msks, dim=0)


def _eval_nll(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    emulator: nn.Module,
    emulator_kind: str,
    nrm: Dict[str, Any],
    n_max: int,
    base_seed: int,
    epoch: int,
    catalog_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    channel_loss_weight: float = 10.0,
    mixer: Optional["MixedCatalogMaker"] = None,
    val_sizes: Optional[List[int]] = None,
    fixed_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> float:
    # 2026-11-23: fixed_cache keeps each validation batch after its first generation. With --val-sizes the validation
    # catalogs are fixed (seeded by row and epoch 0, loader not shuffled), so later epochs get exactly the same events
    # without running the emulator again. Large-catalog runs spent ~22 of ~29 min per epoch regenerating them.
    model.eval()
    tot, nb = 0.0, 0
    with torch.no_grad():
        for batch_number, (theta, lams, channels, log_rates, ds_idx) in enumerate(loader):
            if catalog_cache is not None:
                ev, msk = _batch_from_catalog_cache(catalog_cache, ds_idx)
            elif fixed_cache is not None and batch_number in fixed_cache:
                ev, msk = fixed_cache[batch_number]
            elif mixer is not None:
                ev, msk = mixer.generate(theta, emulator, emulator_kind, lams, n_max, nrm, ds_idx, base_seed, epoch, device, log_rate=log_rates)
            else:
                ev, msk = generate_synthetic_batch(
                    emulator,
                    emulator_kind,
                    lams,
                    n_max,
                    nrm,
                    ds_idx,
                    base_seed,
                    epoch,
                    device,
                    log_rate=log_rates,
                )
            if fixed_cache is not None and batch_number not in fixed_cache:
                fixed_cache[batch_number] = (ev.cpu(), msk.cpu())
            theta = theta.to(device)
            channels = channels.to(device)
            ev, msk = ev.to(device), msk.to(device)
            ctx = (
                torch.amp.autocast("cuda", enabled=use_amp)
                if device.type == "cuda"
                else nullcontext()
            )
            sizes = val_sizes if val_sizes is not None else [ev.shape[1]]
            with ctx:
                # the first n events of a catalog are themselves a catalog of n events
                for n in sizes:
                    # 2026-11-22: keep only the first n events (masked events add nothing to the
                    # loss), and score a few catalogs at a time, because the attention matrix
                    # grows as n^2 (16 catalogs of 8192 events needed 16 GiB per layer).
                    ev_n = ev[:, :n]
                    msk_n = msk[:, :n]
                    chunk = max(1, (16 * 1024) // n)
                    n_cat = ev_n.shape[0]
                    loss_n = 0.0
                    for b0 in range(0, n_cat, chunk):
                        b1 = min(b0 + chunk, n_cat)
                        nll_theta, nll_ch = model.loss_components(theta[b0:b1], ev_n[b0:b1], msk_n[b0:b1], channels[b0:b1])
                        loss = model.combine_losses(nll_theta, nll_ch, channel_loss_weight)
                        loss_n += float(loss.cpu()) * (b1 - b0) / n_cat
                    tot += loss_n / len(sizes)
            nb += 1
    return tot / max(nb, 1)


def save_posterior_ckpt(
    model: nn.Module,
    out_dir: Path,
    norm_meta: Dict[str, Any],
    weights_path: Path | None = None,
) -> None:
    """
    Save weights + config. If `weights_path` is set, that file is used and
    `posterior_network_config.json` is written to `weights_path.parent`.
    """
    state = model.state_dict() if not hasattr(model, "module") else model.module.state_dict()
    if weights_path is not None:
        wpath = Path(weights_path)
        wpath.parent.mkdir(parents=True, exist_ok=True)
        path = wpath
        cfg_dir = wpath.parent
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "posterior_network_best.pt"
        cfg_dir = out_dir
    torch.save({"state_dict": state}, path)
    from models.posterior_network_lite import SSPC_CHANNEL_ORDER

    cfg = {
        "sspc_theta_param_cols": SSPC_THETA_PARAM_COLS,
        "sspc_channels": list(SSPC_CHANNEL_ORDER),
        "infer_channel": True,
        "input_event_dim": int(getattr(model, "event_input_dim", 6)),
        "norm_meta": norm_meta,
        "count_aware": bool(getattr(model, "count_aware", False)),
        "count_ref": float(getattr(model, "count_ref", 1024.0)),
        "model": "full" if type(model).__name__.startswith("Full") else "lite",
        "lite_sizes": getattr(model, "sizes", {}),
    }
    with open(cfg_dir / "posterior_network_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"  Saved {path}")


def _resolve(p: Path, root: Path) -> Path:
    return p if p.is_absolute() else root / p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train posterior on emulator-synthetic catalogs (frozen 04/04b)."
    )
    # default=None here on purpose: the real default is resolved in main()
    # from the LIVE ml_data_dir() (respects PLANT_ML_DATA_DIR at run time).
    # BUG FOUND 2026-09-15: this used to default straight to HYPERPARAM_CSV /
    # SPLITS_JSON, which are computed once from a hardcoded ML_DATA_DIR =
    # PROJECT_ROOT / "data" constant in plant_paths.py -- NOT from
    # ml_data_dir(). Since those are absolute paths, _resolve() below passed
    # them through unchanged, silently ignoring PLANT_ML_DATA_DIR entirely.
    # Every posterior-network run this session that relied on the env var
    # instead of explicitly passing --hyperparam-csv/--splits-json was
    # actually training on a stale, unrelated data/hyperparam_table_encoded.csv
    # (7,500 rows, 3 balanced channels -- not the intended per-variant data).
    parser.add_argument("--hyperparam-csv", type=Path, default=None)
    parser.add_argument("--splits-json", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--emulator",
        type=str,
        default="cfm",
        choices=("cfm", "diffusion", "naive_bayes"),
        help="Which generative model (Step 04, 04b, or 04c baseline) produced the training path.",
    )
    parser.add_argument(
        "--emulator-checkpoint",
        type=Path,
        default=None,
        help="Path to cfm_final.pt or diffusion_final.pt (default: checkpoints/…).",
    )
    parser.add_argument("--model", type=str, default="lite", choices=("lite", "full"))
    parser.add_argument("--lite-sizes", type=str, default=None,
                        help='JSON of LitePosteriorNet sizes, e.g. {"hidden_dim": 256, "num_encoder_layers": 4} (2026-12-06 capacity test)')
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    # 2026-11-28: with a constant rate the network keeps moving (validation loss swings 0.2-0.4 between epochs on fixed
    # catalogs) and the best epoch is picked on that noise. "cosine" lowers the rate from --lr to --lr-min over --epochs.
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument(
        "--channel-loss-weight",
        type=float,
        default=10.0,
        help="Fixed multiplier on the channel cross-entropy loss relative to the "
        "flow NLL (default: 10, a guess -- see PosteriorNet.combine_losses).",
    )
    parser.add_argument("--n-max-events", type=int, default=256)
    parser.add_argument(
        "--n-min-events", type=int, default=0,
        help="If >0, each TRAINING catalog is truncated (via the event mask) to a uniform random "
             "size in [n_min, n_max] -- one posterior then covers all catalog sizes (2026-10-08). "
             "Validation catalogs stay at n_max.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers (keep 0; catalogs are generated on GPU in the train loop).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--amp", action="store_true",
        help="Use CUDA autocast (mixed precision). WARNING (found 2026-09-15): "
        "this script has no GradScaler, which autocast normally needs -- small "
        "gradients (e.g. channel_head's) can silently underflow to zero in fp16 "
        "during backward(), before clipping even runs. This is the textbook "
        "reason GradScaler exists. Suspected contributor to the channel-head "
        "training failure; leave this off until a scaler is added, or verify "
        "gradients aren't underflowing before relying on it."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto | cpu | cuda (emulator+posterior on same device).",
    )
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--count-ref", type=float, default=1024.0,
                        help="Catalog size that maps to 1 in the log(N) embedding: log(N)/log(count_ref) (2026-11-22).")
    parser.add_argument("--count-aware", action="store_true",
                        help="Add a log(number of events) embedding to the catalog summary (2026-10-08).")
    # 2026-11-02, fixes from the training audit (docs/posterior_audit_2026-11-02.md)
    parser.add_argument("--bound-to-prior", action="store_true", help="Keep the flow inside the prior box.")
    parser.add_argument("--ode-method", choices=("dopri5", "rk4"), default="dopri5",
                        help="ODE solver for emulator catalogs (2026-11-09).")
    parser.add_argument("--ode-steps", type=int, default=None, help="Steps for --ode-method rk4 (default 16).")
    parser.add_argument("--measurement-errors", type=str, default=None,
                        help="CSV of per-event relative uncertainties (data/o4_measurement_errors.csv); adds "
                             "point-estimate noise to every training catalog (2026-11-17).")
    parser.add_argument("--logistic-base", action="store_true",
                        help="Logistic base distribution for the flow (with --bound-to-prior; 2026-11-09).")
    parser.add_argument("--drop-constant-inputs", action="store_true", help="Use only the three observables per event.")
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="Directory of a trained posterior network to start from (2026-11-22).")
    parser.add_argument("--size-per-batch", action="store_true",
                        help="One log-uniform catalog size per training batch; generate only that many events (2026-11-22).")
    parser.add_argument("--log-uniform-n", action="store_true", help="Draw catalog sizes log-uniformly instead of uniformly.")
    parser.add_argument("--val-sizes", type=str, default=None, help="Comma-separated catalog sizes to score validation at, on fixed catalogs.")
    parser.add_argument("--channels", type=str, default=None,
                        help="Comma-separated channels to use, e.g. SMT,CE. Default: all in the table.")
    parser.add_argument("--mixed-rate-model", type=Path, default=None,
                        help="Rate model checkpoint. If given: catalogs mix SMT and CE by rate (scripts/mixed_catalogs.py), "
                             "and the channel head is switched off. Needs --continuous-prior.")
    parser.add_argument("--continuous-prior", type=int, default=0,
                        help="If >0: number of Λ drawn fresh from the uniform prior per epoch (2026-10-08).")
    parser.add_argument(
        "--bnpe-lambda", type=float, default=0.0,
        help="Balanced NPE regularization strength (Delaunoy et al. 2023; paper default 100). "
             "0 = plain NPE. Prior is uniform on the sspc_param_ranges box.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap on train-split rows (W&B screening uses a subsample).",
    )
    parser.add_argument(
        "--max-val-rows",
        type=int,
        default=None,
        help="Optional cap on val-split rows (W&B screening uses a subsample).",
    )
    parser.add_argument(
        "--freeze-catalogs",
        action="store_true",
        default=False,
        help="Reuse the same synthetic catalogs every epoch (much faster screening).",
    )
    parser.add_argument(
        "--output-checkpoint-pt",
        type=Path,
        default=None,
        help=(
            "Optional path for the saved .pt file (e.g. checkpoints/posterior_ensemble/2/posterior_network_best.pt). "
            "Config JSON is written next to it. If omitted, uses --checkpoint-dir/posterior_network_best.pt."
        ),
    )
    add_wandb_args(parser, emulator="posterior")
    args = parser.parse_args()

    if args.num_workers != 0:
        print(
            "  Forcing --num-workers 0 (catalog generation uses the GPU emulator in-process).",
            file=sys.stderr,
        )
        args.num_workers = 0

    # Sweep agents inject hyperparams via wandb.config after init.
    wandb_run = maybe_init_wandb(
        emulator="posterior",
        enabled=bool(args.wandb),
        project=args.wandb_project,
        run_name=args.wandb_run_name,
        config={
            "emulator": args.emulator,
            "model": args.model,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "n_max_events": args.n_max_events,
            "max_grad_norm": args.max_grad_norm,
            "amp": bool(args.amp),
            "seed": args.seed,
            "accum_steps": args.accum_steps,
            "max_train_rows": args.max_train_rows,
            "max_val_rows": args.max_val_rows,
            "freeze_catalogs": bool(args.freeze_catalogs),
        },
        tags=["posterior", args.emulator, args.model],
    )
    if wandb_run is not None:
        import wandb

        cfg = wandb.config
        if getattr(cfg, "lr", None) is not None:
            args.lr = float(cfg.lr)
        if getattr(cfg, "batch_size", None) is not None:
            args.batch_size = int(cfg.batch_size)
        if getattr(cfg, "model", None) is not None:
            args.model = str(cfg.model)
        if getattr(cfg, "n_max_events", None) is not None:
            args.n_max_events = int(cfg.n_max_events)
        if getattr(cfg, "epochs", None) is not None:
            args.epochs = int(cfg.epochs)
        if getattr(cfg, "patience", None) is not None:
            args.patience = int(cfg.patience)
        if getattr(cfg, "max_grad_norm", None) is not None:
            args.max_grad_norm = float(cfg.max_grad_norm)
        if getattr(cfg, "seed", None) is not None:
            args.seed = int(cfg.seed)
        if getattr(cfg, "emulator", None) is not None:
            args.emulator = str(cfg.emulator)
        if getattr(cfg, "amp", None) is not None:
            args.amp = bool(cfg.amp)
        if getattr(cfg, "max_train_rows", None) is not None:
            args.max_train_rows = int(cfg.max_train_rows)
        if getattr(cfg, "max_val_rows", None) is not None:
            args.max_val_rows = int(cfg.max_val_rows)
        if getattr(cfg, "freeze_catalogs", None) is not None:
            v = cfg.freeze_catalogs
            if isinstance(v, str):
                args.freeze_catalogs = v.strip().lower() in ("1", "true", "yes", "on")
            else:
                args.freeze_catalogs = bool(v)
        # Screening sweeps: never upload large checkpoints by default.
        if is_sweep_run(wandb_run):
            print(
                f"W&B SWEEP SCREENING MODE (val/nll, max {args.epochs} epochs, "
                f"patience={args.patience}, model={args.model}, "
                f"max_train_rows={args.max_train_rows}, max_val_rows={args.max_val_rows}, "
                f"freeze_catalogs={args.freeze_catalogs})"
            )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data_root = ml_data_dir()
    hyperparam_csv = args.hyperparam_csv if args.hyperparam_csv is not None else data_root / "hyperparam_table_encoded.csv"
    splits_json = args.splits_json if args.splits_json is not None else data_root / "splits.json"
    csv_p = _resolve(hyperparam_csv, data_root)
    sp_p = _resolve(splits_json, data_root)
    ckpt_dir = _resolve(args.checkpoint_dir, PROJECT_ROOT)

    emu_path = args.emulator_checkpoint
    if emu_path is None:
        if args.emulator == "cfm":
            default_ckpt = DEFAULT_CFM_CKPT
        elif args.emulator == "diffusion":
            default_ckpt = DEFAULT_DIFF_CKPT
        else:
            default_ckpt = DEFAULT_NB_CKPT
        emu_path = _resolve(default_ckpt, PROJECT_ROOT)
    else:
        emu_path = _resolve(emu_path, PROJECT_ROOT)

    print("1. Load hyperparameters + frozen emulator (Step 04/04b)…")
    hp = pd.read_csv(csv_p)
    with open(sp_p) as f:
        sp = json.load(f)

    missing = [c for c in SSPC_THETA_PARAM_COLS if c not in hp.columns]
    if missing:
        sys.exit(
            f"ERROR: expected SSPC mean columns; missing: {missing}. "
            "Re-run 02 with --data-source sspc."
        )

    emulator, lambda_cols, obs_nrm = load_frozen_emulator(emu_path, device, args.emulator)
    for c in lambda_cols:
        if c not in hp.columns:
            sys.exit(
                f"ERROR: column {c!r} in emulator checkpoint but missing from {csv_p}. "
                "Re-run 02 and train 04/04b on the same table."
            )

    print(
        f"   Emulator: {args.emulator}  |  Λ dim={len(lambda_cols)}  |  {emu_path.name}"
    )
    print(
        "   Training posterior on **synthetic** catalogs from this model (emulator frozen)."
    )

    train_i = [int(x) for x in sp["train"]]
    val_i = [int(x) for x in sp["val"]]
    if args.channels is not None:
        # splits.json holds row numbers of the full table, so the rows are selected, not renumbered
        keep_channels = args.channels.split(",")
        train_i = [i for i in train_i if hp.iloc[i]["channel"] in keep_channels]
        val_i = [i for i in val_i if hp.iloc[i]["channel"] in keep_channels]
        print(f"   Channels {keep_channels}: {len(train_i)} train rows, {len(val_i)} val rows", flush=True)
    mixer = None
    if args.mixed_rate_model is not None:
        if args.continuous_prior <= 0 or args.freeze_catalogs:
            raise ValueError("--mixed-rate-model needs --continuous-prior and fresh catalogs")
        mixer = MixedCatalogMaker(_resolve(args.mixed_rate_model, PROJECT_ROOT), hp, lambda_cols)
        args.channel_loss_weight = 0.0
        # one validation catalog per Lambda: the SMT and CE rows of a Lambda would give the same mixture
        val_i = [i for i in val_i if hp.iloc[i]["channel"] == "SMT"]
        print(f"   Mixed catalogs: channel head off; {len(val_i)} validation Lambda", flush=True)
    rng_split = random.Random(args.seed)
    if args.max_train_rows is not None and int(args.max_train_rows) < len(train_i):
        train_i = rng_split.sample(train_i, int(args.max_train_rows))
        print(f"   Subsampled train rows → {len(train_i)}")
    if args.max_val_rows is not None and int(args.max_val_rows) < len(val_i):
        val_i = rng_split.sample(val_i, int(args.max_val_rows))
        print(f"   Subsampled val rows → {len(val_i)}")
    tstats = compute_theta_stats(hp, train_i)

    from models.posterior_network_lite import LitePosteriorNet, PosteriorNet
    from models.posterior_network_full import FullPosteriorNet

    if args.model == "lite":
        sizes = json.loads(args.lite_sizes) if args.lite_sizes else {}
        model: PosteriorNet = LitePosteriorNet(count_aware=args.count_aware, event_input_dim=3 if args.drop_constant_inputs else 6, count_ref=args.count_ref, **sizes)
    else:
        model = FullPosteriorNet(count_aware=args.count_aware)

    # Uniform-prior log density (physical units) for --bnpe-lambda (2026-10-08).
    from sspc_param_ranges import grid_range as _grid_range
    bnpe_log_prior = -float(sum(
        np.log(_grid_range(c.replace("sspc_", "").replace("_mean", ""))[1]
               - _grid_range(c.replace("sspc_", "").replace("_mean", ""))[0])
        for c in SSPC_THETA_PARAM_COLS))
    if args.bnpe_lambda > 0:
        print(f"   BNPE on: lambda={args.bnpe_lambda}, uniform log prior={bnpe_log_prior:.3f}", flush=True)
    prior_low, prior_high = None, None
    if args.bound_to_prior:
        # a uniform variable has logit with mean 0 and standard deviation pi / sqrt(3)
        prior_low = np.array([_grid_range(c.replace("sspc_", "").replace("_mean", ""))[0] for c in SSPC_THETA_PARAM_COLS], dtype=np.float32)
        prior_high = np.array([_grid_range(c.replace("sspc_", "").replace("_mean", ""))[1] for c in SSPC_THETA_PARAM_COLS], dtype=np.float32)
        tstats = ThetaStats(mean=np.zeros(len(prior_low)), std=np.full(len(prior_low), math.pi / math.sqrt(3.0)))
    model.set_theta_stats(
        torch.from_numpy(tstats.mean.astype(np.float32)),
        torch.from_numpy(tstats.std.astype(np.float32)),
    )
    model = model.to(device)
    if args.bound_to_prior:
        model.set_prior_box(torch.from_numpy(prior_low).to(device), torch.from_numpy(prior_high).to(device))
    SAMPLER.update(method=args.ode_method, steps=args.ode_steps)
    if args.measurement_errors:
        load_noise_table(_resolve(Path(args.measurement_errors), PROJECT_ROOT))
        print(f"   measurement errors: {len(NOISE['table'])} O4 events' uncertainties ({args.measurement_errors})", flush=True)
    print(f"   emulator ODE solver: {SAMPLER}", flush=True)
    if args.logistic_base:
        if not args.bound_to_prior:
            raise SystemExit("--logistic-base needs --bound-to-prior")
        model.set_logistic_base(True)
    val_sizes = [int(n) for n in args.val_sizes.split(",")] if args.val_sizes else None
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"2. Posterior parameters: {n_params:,}  |  device={device}")

    if args.continuous_prior > 0:
        # 2026-10-08: draw a NEW Λ from the uniform prior box for every training catalog,
        # instead of reusing the ~700 training-cell Λ values. Needs an emulator that is not
        # conditioned on the cell's total rate (the rate is only known on simulated cells).
        hp_for_prior = hp if args.channels is None else hp[hp["channel"].isin(args.channels.split(","))]
        tr_ds = ContinuousPriorDataset(args.continuous_prior, hp_for_prior, lambda_cols, base_seed=args.seed)
        print(f"   continuous prior: {args.continuous_prior} fresh Λ per epoch", flush=True)
    else:
        tr_ds = HyperparamRowDataset(train_i, hp, lambda_cols, base_seed=args.seed)
    va_ds = HyperparamRowDataset(val_i, hp, lambda_cols, base_seed=args.seed + 1)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_rows,
        pin_memory=device.type == "cuda",
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_rows,
    )

    if args.init_checkpoint is not None:
        # 2026-11-22: start from a trained posterior network (fine-tuning), same architecture.
        init_path = Path(args.init_checkpoint) / "posterior_network_best.pt"
        init_state = torch.load(init_path, map_location=device, weights_only=False)["state_dict"]
        model.load_state_dict(init_state, strict=True)
        print(f"   initialised from {init_path}", flush=True)

    opt = Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr_min)
        print(f"   learning rate: cosine from {args.lr:g} to {args.lr_min:g} over {args.epochs} epochs", flush=True)
    best_val = float("inf")
    bad = 0
    t_loss_hist: List[float] = []
    v_loss_hist: List[float] = []
    stopped_early = False

    use_amp = bool(args.amp and device.type == "cuda")
    tr_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    va_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    # fixed validation catalogs (--val-sizes) are generated in the first epoch and reused (see _eval_nll)
    fixed_val_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {} if val_sizes is not None else None
    if args.freeze_catalogs:
        print("   Precomputing frozen synthetic catalogs (one-time CFM cost)…")
        tr_cache = _build_catalog_cache(
            tr_ds,
            batch_size=args.batch_size,
            emulator=emulator,
            emulator_kind=args.emulator,
            n_max=args.n_max_events,
            nrm=obs_nrm,
            device=device,
        )
        va_cache = _build_catalog_cache(
            va_ds,
            batch_size=args.batch_size,
            emulator=emulator,
            emulator_kind=args.emulator,
            n_max=args.n_max_events,
            nrm=obs_nrm,
            device=device,
        )
        print(f"   Cached {len(tr_cache)} train + {len(va_cache)} val catalogs.")

    print(
        f"3. Train posterior (NLL)…  batch={args.batch_size}  "
        f"batched_{args.emulator}_catalogs={'yes' if args.emulator == 'cfm' else 'per-row'}"
        f"  freeze_catalogs={bool(args.freeze_catalogs)}"
    )
    for ep in range(1, args.epochs + 1):
        t_epoch_start = time.time()  # 2026-11-22: epoch timing in the log
        tr_ds.set_epoch(ep)
        va_ds.set_epoch(ep)
        catalog_ep = 0 if args.freeze_catalogs else ep
        model.train()
        tot_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (theta, lams, channels, log_rates, ds_idx) in enumerate(tr_loader):
            # 2026-11-22 (--size-per-batch): draw one log-uniform catalog size for the whole
            # batch and generate only that many events, instead of n_max events then a mask.
            n_gen = args.n_max_events
            if args.size_per_batch:
                log_low = math.log(args.n_min_events)
                log_high = math.log(args.n_max_events + 1)
                n_gen = int(math.exp(log_low + (log_high - log_low) * random.random()))
                n_gen = min(max(n_gen, args.n_min_events), args.n_max_events)
            if tr_cache is not None:
                ev, msk = _batch_from_catalog_cache(tr_cache, ds_idx)
            elif mixer is not None:
                ev, msk = mixer.generate(theta, emulator, args.emulator, lams, n_gen, obs_nrm, ds_idx, tr_ds.base_seed, catalog_ep, device, log_rate=log_rates)
            else:
                ev, msk = generate_synthetic_batch(
                    emulator,
                    args.emulator,
                    lams,
                    n_gen,
                    obs_nrm,
                    ds_idx,
                    tr_ds.base_seed,
                    catalog_ep,
                    device,
                    log_rate=log_rates,
                )
            theta = theta.to(device)
            channels = channels.to(device)
            ev, msk = ev.to(device), msk.to(device)
            if args.n_min_events > 0 and not args.size_per_batch:
                if args.log_uniform_n:
                    log_low, log_high = math.log(args.n_min_events), math.log(ev.shape[1] + 1)
                    n_keep = torch.exp(log_low + (log_high - log_low) * torch.rand(ev.shape[0], 1, device=device)).long()
                else:
                    n_keep = torch.randint(args.n_min_events, ev.shape[1] + 1, (ev.shape[0], 1), device=device)
                msk = msk * (torch.arange(ev.shape[1], device=device)[None, :] < n_keep).to(msk.dtype)
            ctx = (
                torch.amp.autocast("cuda", enabled=use_amp) if device.type == "cuda" else nullcontext()
            )
            with ctx:
                nll_theta, nll_ch = model.loss_components(theta, ev, msk, channels)
                nll = model.combine_losses(nll_theta, nll_ch, args.channel_loss_weight) / float(args.accum_steps)
                if args.bnpe_lambda > 0:
                    # Balanced NPE: d = sigmoid(log q(θ|x) - log p(θ)); push
                    # E_joint[d] + E_marginal[d] -> 1 (conservative posteriors).
                    lq_j, lq_m = model.bnpe_log_q_pairs(theta, ev, msk)
                    d_j = torch.sigmoid(lq_j - bnpe_log_prior)
                    d_m = torch.sigmoid(lq_m - bnpe_log_prior)
                    bal = (d_j.mean() + d_m.mean() - 1.0) ** 2
                    nll = nll + args.bnpe_lambda * bal / float(args.accum_steps)
            nll.backward()
            if ep == 1 and step < 5:
                # Temporary diagnostic: is channel_head's gradient underflowing
                # to zero before it even reaches clipping? (see --amp/GradScaler
                # note above -- remove this print once the question is settled.)
                g = model.channel_head.weight.grad
                print(f"   [diag] step={step} channel_head grad norm BEFORE clip = "
                      f"{0.0 if g is None else g.norm().item():.3e}", flush=True)
            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(tr_loader):
                if args.max_grad_norm and args.max_grad_norm > 0:
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    if ep == 1 and step < 5:
                        g = model.channel_head.weight.grad
                        print(f"   [diag] step={step} TOTAL grad norm (all params) = "
                              f"{total_norm.item():.3e}  channel_head grad norm AFTER clip = "
                              f"{0.0 if g is None else g.norm().item():.3e}", flush=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(nll.detach().cpu()) * args.accum_steps
            nb += 1
        tr_loss = tot_loss / max(nb, 1)
        t_loss_hist.append(tr_loss)
        t_train_end = time.time()
        v_loss = _eval_nll(
            model,
            va_loader,
            device,
            use_amp,
            emulator,
            args.emulator,
            obs_nrm,
            args.n_max_events,
            va_ds.base_seed,
            0 if val_sizes is not None else catalog_ep,  # fixed catalogs, so scores compare across epochs
            catalog_cache=va_cache,
            channel_loss_weight=args.channel_loss_weight,
            mixer=mixer,
            val_sizes=val_sizes,
            fixed_cache=fixed_val_cache,
        )
        v_loss_hist.append(v_loss)
        current_lr = opt.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        log_training_step(
            wandb_run,
            step=ep,
            step_key="trainer/epoch",
            metrics={
                "train/nll": tr_loss,
                "val/nll": v_loss,
                "train/lr": float(current_lr),
                "train/best_val_nll": float(min(best_val, v_loss)),
            },
        )
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or v_loss < best_val:
            print(
                f"   epoch {ep:4d}  train_nll {tr_loss:.4f}  val_nll {v_loss:.4f}"
                + f"  train {t_train_end - t_epoch_start:.0f} s  val {time.time() - t_train_end:.0f} s  lr {current_lr:.2e}"
                + (f"  *best*" if v_loss < best_val - 1e-6 else "")
            )
        if v_loss < best_val - 1e-6:
            best_val = v_loss
            bad = 0
            norm_meta = {
                "theta_mean": tstats.mean.tolist(),
                "theta_std": tstats.std.tolist(),
                "prior_low": prior_low.tolist() if prior_low is not None else None,
                "prior_high": prior_high.tolist() if prior_high is not None else None,
                # 2026-11-09: the whole normalizer (edge_m1_cap is a number, so the old dict-only filter dropped it)
                "obs_normalizer": dict(obs_nrm),
                "data_dir": os.path.relpath(Path(csv_p).parent),  # e.g. data/v4
                "logistic_base": bool(args.logistic_base),
                "ode_method": args.ode_method,
                "measurement_errors": args.measurement_errors,
                "ode_steps": args.ode_steps,
                "emulator": args.emulator,
                "emulator_checkpoint": str(emu_path.resolve()),
                "lambda_columns": lambda_cols,
                "channel_loss_weight": float(args.channel_loss_weight),
                "infer_channel": True,
            }
            save_posterior_ckpt(
                model, ckpt_dir, norm_meta, weights_path=args.output_checkpoint_pt
            )
        else:
            bad += 1
            if bad >= args.patience:
                stopped_early = True
                print(f"   Early stop at epoch {ep} (patience={args.patience}).")
                break

        if should_stop_training(wandb_run):
            stopped_early = True
            print(f"   W&B early stop at epoch {ep}")
            break

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    plot_d = plot_run_dir(Path(__file__), timestamp=ts)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(t_loss_hist, label="train NLL")
        ax.plot(v_loss_hist, label="val NLL")
        ax.set_xlabel("epoch")
        ax.set_ylabel("NLL")
        ax.legend()
        fig.savefig(plot_d / "learning_curves.png", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved {plot_d / 'learning_curves.png'}")
        if wandb_run is not None:
            import wandb

            wandb_run.log({"plots/learning_curves": wandb.Image(str(plot_d / "learning_curves.png"))})
    except Exception as ex:  # noqa: BLE001
        print(f"  (no plot) {ex}")

    ckpt_out = (
        args.output_checkpoint_pt
        if args.output_checkpoint_pt is not None
        else ckpt_dir / "posterior_network_best.pt"
    )
    finish_wandb_run(
        wandb_run,
        summary=posterior_selection_summary(
            train_nll_hist=t_loss_hist,
            val_nll_hist=v_loss_hist,
            stopped_early=stopped_early,
            epochs_completed=len(t_loss_hist),
            extra={
                "emulator": args.emulator,
                "posterior_model": args.model,
                "n_params": n_params,
                "batch_size": args.batch_size,
                "n_max_events": args.n_max_events,
                "lr": args.lr,
            },
        ),
        checkpoint_path=(
            None
            if is_sweep_run(wandb_run) or not Path(ckpt_out).is_file()
            else str(ckpt_out)
        ),
    )

    print("Done.")


if __name__ == "__main__":
    main()
