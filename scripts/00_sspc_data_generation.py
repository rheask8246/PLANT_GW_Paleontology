#!/usr/bin/env python3
"""
SSPC-based GW event data generation  (intrinsic / pdet-free).

Performs cosmic integration of COMPAS/GROWL BPS output over the Madau-Dickinson
star formation rate and a log-skew-normal metallicity distribution (Neijssel+19),
using ``syntheticstellarpopconvolve`` (Hendriks et al.; GitLab ``dhendriks/syntheticstellarpopconvolve``)
for those two ingredients.  Merger-rate integration over delay times / shells remains
in ``compute_merger_weights`` (same numerics as before).  Sampling: INTRINSIC merger-rate
distribution across redshifts.

No detection-probability weighting is applied: the output represents the full
physical population of merging compact binaries, regardless of observability.

════════════════════════════════════════════════════════════════════════════════
INPUTS
────────────────────────────────────────────────────────────────────────────────
data/bps_output.h5
    COMPAS/GROWL binary population.  Columns per row:
        dco_mass_1                      [Msun]  primary remnant mass
        dco_mass_2                      [Msun]  secondary remnant mass
        delay_time                      [Myr]   inspiral delay time
        metallicity                     [Z_sun] progenitor metallicity
        formation_efficiency_per_solar_mass  [Msun^-1]  BPS formation weight
        formation_channel               (int)   1=SMT, 2=CE, 3=CHE, 4→SMT, -1=skip

    Spin columns in BPS are ignored for this pipeline: observables are (mchirp, q, z) only.

════════════════════════════════════════════════════════════════════════════════
HYPERPARAMETER GRID (the "λ" training axes)
────────────────────────────────────────────────────────────────────────────────
Primary grid axes (varied on a dense regular grid):
    sfr_a  (aSF)  SFR Madau-Dickinson amplitude  van Son ±1σ, >0 only   N_SFRA values
    mu0           mean metallicity at z = 0       van Son ±1σ, >0 only   N_MU0 values

Nuisance parameters (one random draw per grid point, stored as sspc_* columns).
Ranges are van Son et al. (2022) Table 1 best-fit ± 1σ (DOI:10.3847/1538-4357/acbf51),
clipped to physically valid values (see ``scripts/sspc_param_ranges.py``).

════════════════════════════════════════════════════════════════════════════════
OUTPUTS
────────────────────────────────────────────────────────────────────────────────
data/sspc/models_sspc.hdf5  (pandas HDFStore, format="table")

HDF5 key structure:
    /CE/sfra{NNNN}/mu0{MMMM}   — CE channel, aSF=NNNN/10000, mu0=MMMM/10000
    /CHE/sfra{NNNN}/mu0{MMMM}  — CHE channel
    /SMT/sfra{NNNN}/mu0{MMMM}  — SMT channel

Columns per key:
    mchirp              [Msun]   source-frame chirp mass
    q                   [—]      mass ratio m2/m1 ∈ (0,1]
    z                   [—]      merger redshift (intrinsic p(z|binary) unless --fixed-z); z=0 stored as max(z, Z_LOG_FLOOR)
    weight              [—]      intrinsic merger rate weight (merger/yr/binary)
    intrinsic_rate_yr   [yr⁻¹]   total intrinsic merger rate for this Λ (sum over all BPS binaries, pre-sampling)
    rate_per_gpc3_yr    [Gpc⁻³ yr⁻¹]  intrinsic_rate_yr / V_comov(z ≤ MAX_REDSHIFT)
    sspc_sfr_a/b/c/d    [—]      Madau-Dickinson SFR parameters used
    sspc_mu0/muz/sigma0/sigmaz  [—] metallicity distribution parameters used
    sspc_alpha_skew     [—]      metallicity skewness parameter used

════════════════════════════════════════════════════════════════════════════════
PIPELINE COMPATIBILITY
────────────────────────────────────────────────────────────────────────────────
The output is consumed by 02_build_dataset.py:
    python 02_build_dataset.py --hdf5 data/sspc/models_sspc.hdf5 --data-source sspc
════════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from plant_paths import (  # noqa: E402
    PROJECT_ROOT,
    REPO_ROOT,
    SCRIPTS_DIR,
    ensure_paths,
    find_data_dir,
    find_work_dir,
    load_posterior_network_module,
)

ensure_paths()

import argparse
import importlib.util
import os
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18 as cosmology
from scipy.interpolate import interp1d
from scipy.stats import genpareto

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════


# Synthetic Stellar Pop Convolve (SSPC): MD14 SFR + COMPAS log-skew-normal metallicity.
# Prefer installed package; else load sibling clone (avoids importing package __init__
# which pulls optional deps like voluptuous for ``convolve``).
_SSRC_DIR = REPO_ROOT / "syntheticstellarpopconvolve" / "syntheticstellarpopconvolve"


def _load_sspc_submodule(module_basename: str) -> Any:
    path = _SSRC_DIR / f"{module_basename}.py"
    if not path.is_file():
        raise ImportError(
            f"Missing {path}.  pip install syntheticstellarpopconvolve  OR  "
            "git clone https://gitlab.com/dhendriks/syntheticstellarpopconvolve.git "
            f"next to {REPO_ROOT}."
        ) from None
    spec = importlib.util.spec_from_file_location(f"_plant_sspc_{module_basename}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SSPC module from {path}") from None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sspc_madau_and_compas_metal() -> Tuple[
    Callable[..., Any],
    Callable[..., np.ndarray],
]:
    """Load SSPC physics helpers without requiring full package deps (e.g. voluptuous)."""
    if (_SSRC_DIR / "starformation_rate_distributions.py").is_file():
        sfr_mod = _load_sspc_submodule("starformation_rate_distributions")
        metal_mod = _load_sspc_submodule("metallicity_distributions")
        return (
            sfr_mod.madau_dickinson_sfr,
            metal_mod.compas_log_skew_normal_distribution_metallicity_distribution,
        )
    try:
        from syntheticstellarpopconvolve.metallicity_distributions import (
            compas_log_skew_normal_distribution_metallicity_distribution,
        )
        from syntheticstellarpopconvolve.starformation_rate_distributions import (
            madau_dickinson_sfr,
        )
    except ImportError as exc:
        raise ImportError(
            "Synthetic Stellar Pop Convolve (SSPC) not found. Clone next to this repo:\n"
            "  git clone https://gitlab.com/dhendriks/syntheticstellarpopconvolve.git\n"
            "or pip install syntheticstellarpopconvolve with its requirements.txt (incl. voluptuous)."
        ) from exc
    return madau_dickinson_sfr, compas_log_skew_normal_distribution_metallicity_distribution


madau_dickinson_sfr, compas_log_skew_normal_distribution_metallicity_distribution = (
    _sspc_madau_and_compas_metal()
)

BPS_PATH_DEFAULT = PROJECT_ROOT / "data" / "bps_output.h5"
OUT_PATH_DEFAULT = PROJECT_ROOT / "data" / "sspc" / "models_sspc.hdf5"

# Formation channel integer → channel name
CHANNEL_MAP: Dict[int, str] = {1: "SMT", 2: "CE", 3: "CHE", 4: "SMT"}
# CHE dropped 2026-11-02: about 0.01% of the rate and too few systems to learn from. data/v3 still holds its old CHE cells.
CHANNEL_NAMES = ["CE", "SMT"]

# van Son et al. (2022) TNG100 ranges — single source of truth in sspc_param_ranges.py
from sspc_param_ranges import (  # noqa: E402
    DEFAULT_N_MU0,
    DEFAULT_N_SFRA,
    MU0_RANGE,
    NUISANCE_RANGES,
    SFRA_RANGE,
    TNG100_BEST_FIT_NUISANCE,
    VAN_SON_BEST_FIT,
    linspace_grid,
)

# Cosmological integration grid
MAX_REDSHIFT  = 10.0   # integrate to z=10 (covers all significant SF history)
REDSHIFT_STEP = 0.1    # coarse grid for speed
Z_FIRST_SF    = 10.0   # first star-formation redshift
# z=0 stays on the integration grid (ages, comoving volumes, SFR(z_form) interp); do not
# replace it with Z_LOG_FLOOR here — that floor is only for persisted merger z and log10(z).
Z_LOG_FLOOR = 1e-6


def configure_worker_threads(workers: int) -> int:
    """Set common threaded-kernel env vars for reproducible CPU parallelism."""
    w = max(1, int(workers))
    os.environ["OMP_NUM_THREADS"] = str(w)
    os.environ["MKL_NUM_THREADS"] = str(w)
    os.environ["OPENBLAS_NUM_THREADS"] = str(w)
    os.environ["NUMEXPR_NUM_THREADS"] = str(w)
    return w


# ═════════════════════════════════════════════════════════════════════════════
# COSMOLOGICAL UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def build_redshift_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Build redshift, time, and comoving shell-volume arrays.

    `redshifts` includes 0.0 as the first node so cosmology and SFR interpolation use the
    physical low-z limit. ``Z_LOG_FLOOR`` is applied only when writing sampled merger
    redshifts to disk (see main loop), not to this grid.
    """
    redshifts    = np.arange(0.0, MAX_REDSHIFT + REDSHIFT_STEP, REDSHIFT_STEP)
    times_Myr    = cosmology.age(redshifts).to(u.Myr).value
    volumes_Gpc3 = cosmology.comoving_volume(redshifts).to(u.Gpc**3).value
    shell_volumes = np.diff(volumes_Gpc3)
    shell_volumes = np.append(shell_volumes, shell_volumes[-1])
    time_first_SF = cosmology.age(Z_FIRST_SF).to(u.Myr).value
    return redshifts, times_Myr, shell_volumes, time_first_SF


def find_sfr(redshifts: np.ndarray, a: float, b: float,
             c: float, d: float) -> np.ndarray:
    """
    Madau & Dickinson 2014 SFRD in Msun/yr/Gpc³.
    ψ(z) = a (1+z)^b / [1 + ((1+z)/c)^d]
    Delegates to syntheticstellarpopconvolve.starformation_rate_distributions.madau_dickinson_sfr.
    """
    q = madau_dickinson_sfr(
        redshifts=np.asarray(redshifts, dtype=np.float64), a=a, b=b, c=c, d=d
    )
    return np.asarray(q.to(u.Msun / u.yr / u.Gpc**3).value, dtype=np.float64)


def find_metallicity_distribution(
    redshifts:    np.ndarray,
    min_logZ_bps: float,
    max_logZ_bps: float,
    mu0:    float = 0.035,
    muz:    float = -0.23,
    sigma0: float = 0.39,
    sigmaz: float = 0.0,
    alpha:  float = 0.0,
    min_logZ:  float = -12.0,
    max_logZ:  float =   0.0,
    step_logZ: float =   0.01,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Log-skew-normal metallicity distribution dP/dlogZ(z).
    Returns dPdlogZ [n_z × n_Z], metallicities [n_Z], p_draw.
    Delegates to syntheticstellarpopconvolve.metallicity_distributions.compas_log_skew_normal_distribution_metallicity_distribution
    (Neijssel+19 / Langer & Norman 2007).
    """
    log_centers = np.arange(min_logZ, max_logZ + step_logZ, step_logZ)
    n_res = max(1, int(round((max_logZ - min_logZ) / step_logZ)))
    dPdlogZ = compas_log_skew_normal_distribution_metallicity_distribution(
        redshifts=np.asarray(redshifts, dtype=np.float64),
        log_metallicity_centers=log_centers,
        mu0=mu0,
        muz=muz,
        sigma_0=sigma0,
        sigma_z=sigmaz,
        alpha=alpha,
        global_logZ_distribution_min=min_logZ,
        global_logZ_distribution_max=max_logZ,
        global_logZ_distribution_res=n_res,
    )
    met_grid = np.exp(log_centers).astype(np.float64)
    dPdlogZ = np.asarray(dPdlogZ, dtype=np.float64)
    p_draw = 1.0 / (max_logZ_bps - min_logZ_bps)
    return dPdlogZ, met_grid, p_draw


# ═════════════════════════════════════════════════════════════════════════════
# VECTORISED COSMIC INTEGRATION (intrinsic rate only — no pdet)
# ═════════════════════════════════════════════════════════════════════════════

def psis_smooth_weights(weight: np.ndarray) -> np.ndarray:
    """
    Truncated importance sampling (Ionides 2008, "Truncated Importance
    Sampling", J. Comput. Graph. Statist. 17:2, 295-311).

    Diagnosed 2026-09-14: per-grid-cell resampling via rng.choice(p=weight/
    weight.sum()) collapses onto a handful of raw systems when the importance
    weights are heavy-tailed (measured Gini=0.95, Pareto k-hat=1.03 for the
    CE channel of the Broekgaarden Zenodo data -- k>=0.7 is the Vehtari et al.
    PSIS literature threshold for "unreliable", k>1 means the tail's mean
    doesn't converge).

    NOTE (kept as a live lesson, not scrubbed): the first attempt here used
    full Pareto-Smoothed Importance Sampling (fit a generalized Pareto to the
    tail, replace the largest weights with the fitted distribution's expected
    order statistics). Tested directly against the real CE weight array
    before committing to a retrain: it made effective sample size *worse*
    (48.3 -> 10.1), not better. Reason: PSIS's own validity requires a
    reasonably-behaved tail (informally k < 0.7-1); our measured k-hat=1.03 is
    already past that boundary, so fitting a GPD to an already-pathological
    tail and extrapolating "expected order statistics" from it can produce
    replacement values *more* extreme than the raw ones -- applying a tool
    outside the regime it's designed for backfired exactly as the theory
    would predict on reflection.

    Truncated importance sampling is the more robust choice here: hard-cap
    each weight at threshold = sqrt(n) * mean(weight) (Ionides' recommended
    rate). No distributional fitting, so it can't misbehave the way PSIS did
    regardless of how heavy the true tail is -- it directly caps the
    mechanism causing duplicate-domination (a handful of weights dominating
    the resampling mass) rather than trying to model the tail's shape.

    Only used to build the *resampling* probability `prob` for drawing events
    -- the true per-system rate contributions (formation_efficiency_per_solar_
    mass) are never modified, so total rate estimates (intrinsic_rate_yr,
    rate_per_gpc3_yr) are computed from the ORIGINAL weights, unaffected.
    """
    n = len(weight)
    if n < 50:
        return weight
    threshold = np.sqrt(n) * np.mean(weight)
    return np.minimum(weight, threshold)



# ── Mass-plane smoothing kernel (2026-11-09, advisor request of 2026-11-04) ──
# Gaussian in (m1, m2) with a width of 1-2 solar masses, replacing Silverman's rule
# (which assumes Gaussian data). "fixed": one width for every event. "adaptive": the
# width follows the local density (Abramson 1982; Sadiq, Dent & Wysocki 2022),
# width = clip(pilot_width * (pilot density / geometric mean)^(-1/2), min, max).
# Masses are sorted after smoothing (= reflection across m1 = m2) and m2 is
# reflected at the channel's lowest m2. See docs/kernel_choice_2026-11-09.md.
PILOT_GRID_STEP = 0.25  # solar masses


def pilot_density(m1: np.ndarray, m2: np.ndarray, floor: float, width: float) -> np.ndarray:
    """Fixed-width Gaussian density of the drawn events, read at each event.
    Built on a 0.25 solar-mass grid (fast); the swapped copy gives the m1 = m2
    reflection and mode='reflect' at the grid's lower edge gives the floor reflection."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    top = float(max(m1.max(), m2.max())) + 5 * width
    edges = np.arange(floor, top + PILOT_GRID_STEP, PILOT_GRID_STEP)
    a = np.concatenate([m1, m2])
    b = np.concatenate([m2, m1])
    counts = np.histogram2d(a, b, bins=[edges, edges])[0]
    smooth = gaussian_filter(counts, sigma=width / PILOT_GRID_STEP, mode="reflect")
    smooth = smooth / (len(m1) * PILOT_GRID_STEP ** 2)
    i = (m1 - floor) / PILOT_GRID_STEP - 0.5
    j = (m2 - floor) / PILOT_GRID_STEP - 0.5
    return map_coordinates(smooth, [i, j], order=1, mode="nearest")


def kernel_widths(m1: np.ndarray, m2: np.ndarray, floor: float, kind: str,
                  width: float, width_min: float, width_max: float) -> np.ndarray:
    """Per-event kernel width in solar masses."""
    if kind == "fixed":
        return np.full(len(m1), width)
    pilot = np.maximum(pilot_density(m1, m2, floor, width), 1e-300)
    geometric_mean = np.exp(np.mean(np.log(pilot)))
    widths = width * (pilot / geometric_mean) ** -0.5
    return np.clip(widths, width_min, width_max)


def smooth_masses(m1: np.ndarray, m2: np.ndarray, widths: np.ndarray, floor: float,
                  rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Add Gaussian noise of the given widths to both masses, reflect at the floor, sort."""
    a = m1 + rng.normal(0.0, 1.0, len(m1)) * widths
    b = m2 + rng.normal(0.0, 1.0, len(m1)) * widths
    a = np.where(a < floor, 2 * floor - a, a)
    b = np.where(b < floor, 2 * floor - b, b)
    return np.maximum(a, b), np.minimum(a, b)


def compute_merger_weights(
    delay_times_Myr: np.ndarray,
    metallicities:   np.ndarray,
    formation_eff:   np.ndarray,
    sfr_z:           np.ndarray,
    dPdlogZ:         np.ndarray,
    met_grid:        np.ndarray,
    p_draw:          float,
    times_Myr:       np.ndarray,
    redshifts:       np.ndarray,
    shell_volumes:   np.ndarray,
    time_first_SF:   float,
    chunk_size:      int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorised computation of per-binary intrinsic merger rate weights.

    For each binary i:
      weight[i]  = Σ_z  feff * sfr(z_form) * dP/p_draw * shell_vol / (1+z)   [merger/yr, detector frame]
      pz[i, z]   = rate[i, z] / weight[i]  (probability distribution over z for sampling)

    The 1/(1+z) cosmological time-dilation factor (added 2026-10-07) converts the
    source-frame rate per shell into mergers per unit OBSERVER time, matching
    COMPAS's FastCosmicIntegration detection-rate convention. Without it the
    population over-weights high z (median z 2.0 vs 1.6-1.7 with it; see
    docs/emulator_fidelity_2026-10-07.md). Shell j spans [z_j, z_j + REDSHIFT_STEP),
    so the factor is evaluated at the shell midpoint.

    No detection-probability weighting is applied; all redshifts contribute.
    """
    n_binary = len(delay_times_Myr)
    n_z      = len(redshifts)

    t_to_z = interp1d(
        times_Myr[::-1], redshifts[::-1],
        bounds_error=False, fill_value=(redshifts[-1], 0.0),
    )

    Z_idx_all = np.clip(np.searchsorted(met_grid, metallicities) - 1,
                        0, len(met_grid) - 1)

    time_dilation = 1.0 / (1.0 + redshifts + 0.5 * REDSHIFT_STEP)   # (n_z,)

    weight = np.zeros(n_binary, dtype=np.float64)
    pz     = np.zeros((n_binary, n_z), dtype=np.float32)

    for i0 in range(0, n_binary, chunk_size):
        i1 = min(i0 + chunk_size, n_binary)
        nc = i1 - i0

        td    = delay_times_Myr[i0:i1]
        feff  = formation_eff[i0:i1]
        Z_idx = Z_idx_all[i0:i1]

        t_form = times_Myr[np.newaxis, :] - td[:, np.newaxis]   # (nc, n_z)
        valid  = (t_form > time_first_SF) & (t_form < times_Myr[0])

        t_form_safe = np.where(valid, t_form, times_Myr[0])
        z_form      = t_to_z(t_form_safe)

        sfr_at_form = np.interp(z_form.ravel(), redshifts, sfr_z).reshape(nc, n_z)

        # Use ceil to map z_form → metallicity grid index (matches FastCosmicIntegration)
        z_form_idx = np.clip(
            np.ceil(z_form / REDSHIFT_STEP).astype(np.int32), 0, n_z - 1
        )
        dP = dPdlogZ[z_form_idx, Z_idx[:, np.newaxis]]

        # Merger rate per z bin (observer frame): feff × sfr × dP/p_draw × shell_vol / (1+z)
        rate = np.where(
            valid,
            feff[:, np.newaxis] * sfr_at_form * dP / p_draw
            * (shell_volumes * time_dilation)[np.newaxis, :],
            0.0,
        )                                                         # (nc, n_z)

        w = rate.sum(axis=1)
        weight[i0:i1] = w

        w_safe = np.where(w > 0, w, 1.0)
        pz[i0:i1] = (rate / w_safe[:, np.newaxis]).astype(np.float32)

    return weight, pz


# ═════════════════════════════════════════════════════════════════════════════
# BPS DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def _is_git_lfs_pointer(path: Path) -> bool:
    """True if `path` is a checked-in Git LFS stub instead of real file contents."""
    try:
        with path.open("rb") as f:
            head = f.read(128)
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def load_bps(path: Path) -> pd.DataFrame:
    """Load COMPAS/GROWL BPS output from HDF5 (pandas format)."""
    if not path.is_file():
        raise FileNotFoundError(f"BPS HDF5 not found: {path}")
    if _is_git_lfs_pointer(path):
        raise RuntimeError(
            f"{path} is a Git LFS pointer (small text stub), not the real HDF5. "
            "After clone/pull, run:  git lfs install && git lfs pull\n"
            "Or copy the actual bps_output.h5 onto this machine / set --bps-hdf5."
        ) from None
    df = pd.read_hdf(str(path), key="input_data")
    if "formation_channel" not in df.columns:
        raise KeyError("BPS file missing 'formation_channel' column.")
    df["formation_channel"] = df["formation_channel"].astype(int)

    m1 = df["dco_mass_1"].values
    m2 = df["dco_mass_2"].values
    df["mchirp"] = (m1 * m2)**0.6 / (m1 + m2)**0.2
    df["q"]      = np.minimum(m1, m2) / np.maximum(m1, m2)  # q ∈ (0,1]

    df["channel"] = df["formation_channel"].map(CHANNEL_MAP)
    df = df[df["channel"].notna()].copy()

    print(f"Loaded {len(df):,} DCO systems from {path.name}")
    for ch in CHANNEL_NAMES:
        n = (df["channel"] == ch).sum()
        print(f"  {ch}: {n:,}  ({100*n/len(df):.1f}%)")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# KEY FORMATTING
# ═════════════════════════════════════════════════════════════════════════════

def _sfra_key(sfr_a: float) -> str:
    return f"sfra{int(round(sfr_a * 10_000)):04d}"

def _mu0_key(mu0: float) -> str:
    return f"mu0{int(round(mu0 * 10_000)):04d}"


def nuisance_tng100_params() -> Dict[str, float]:
    """Fixed nuisance SSPC parameters from DOI:10.3847/1538-4357/acbf51."""
    return dict(TNG100_BEST_FIT_NUISANCE)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN: GENERATE DATA
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SSPC-based GW event data generation (intrinsic, pdet-free)"
    )
    parser.add_argument("--bps-hdf5", type=Path, default=BPS_PATH_DEFAULT)
    parser.add_argument("--output-hdf5", type=Path, default=OUT_PATH_DEFAULT)
    parser.add_argument("--n-sfra",   type=int, default=DEFAULT_N_SFRA)
    parser.add_argument("--n-mu0",    type=int, default=DEFAULT_N_MU0)
    parser.add_argument("--n-events", type=int, default=50_000)
    parser.add_argument(
        "--lambda-table",
        type=Path,
        default=None,
        help=(
            "CSV of explicit 9D Λ rows (lam_id + sfr_a,sfr_b,sfr_c,sfr_d,mu0,muz,"
            "sigma0,sigmaz,alpha_skew). Overrides --n-sfra/--n-mu0 grid. "
            "HDF5 keys become /{channel}/lam{lam_id:05d}."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="CPU worker threads for OMP/MKL/OpenBLAS/NumExpr (default: SLURM_CPUS_PER_TASK or 1).",
    )
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument(
        "--sampling-truncation", choices=("none", "ionides"), default="none",
        help="Weight truncation for the event-resampling distribution only (rates always "
             "use raw weights). 'ionides' = legacy sqrt(n)*mean cap (biased, see 2026-10-07 note).",
    )
    parser.add_argument(
        "--fixed-nuisance-tng100",
        action="store_true",
        help=(
            "Hold sfr_b,c,d, muz, sigma0, sigmaz, alpha_skew at fixed best-fit "
            "values on every grid cell (only sfr_a and mu0 vary)."
        ),
    )
    parser.add_argument(
        "--fixed-nuisance-mid",
        action="store_true",
        help="Deprecated alias for --fixed-nuisance-tng100.",
    )
    parser.add_argument(
        "--fixed-z",
        type=float,
        default=None,
        metavar="Z",
        help=(
            "Assign every sampled event this merger redshift (no draw from p(z|binary)). "
            f"Must lie in [0, {MAX_REDSHIFT}]. Cosmic weights still use the full z grid."
        ),
    )
    parser.add_argument(
        "--kernel", choices=("silverman", "fixed", "adaptive"), default="silverman",
        help="Event smoothing: 'silverman' = old Gaussian in ln(mchirp), q (v3 data); "
             "'fixed' / 'adaptive' = Gaussian in (m1, m2) in solar masses (2026-11-09).",
    )
    parser.add_argument("--kernel-width", type=float, default=1.5,
                        help="Fixed width, or pilot width for 'adaptive' (solar masses).")
    parser.add_argument("--kernel-min", type=float, default=1.0,
                        help="Smallest adaptive width (solar masses).")
    parser.add_argument("--kernel-max", type=float, default=2.0,
                        help="Largest adaptive width (solar masses).")
    parser.add_argument(
        "--pdet-table", type=Path, default=None,
        help="Detected population (2026-11-17): weight every binary's merger rate in every redshift shell by the "
             "O4 detection probability of this table (scripts/selection/pdet_o4.py), and draw each event's z "
             "inside its shell in proportion to p_det at its final masses. The intrinsic rate columns are kept; "
             "detected_rate_yr (detections per year of O4a+O4b-like observing) is added.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail if output HDF5 already exists (default: overwrite).",
    )
    args = parser.parse_args()
    workers = configure_worker_threads(args.workers)

    fixed_z: float | None = args.fixed_z
    if fixed_z is not None:
        if not (0.0 <= fixed_z <= MAX_REDSHIFT):
            raise ValueError(
                f"--fixed-z must be in [0, {MAX_REDSHIFT}], got {fixed_z}"
            )
        fixed_z = float(fixed_z)

    out = args.output_hdf5
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and args.no_overwrite:
        raise FileExistsError(f"{out} exists. Omit --no-overwrite to replace.")

    rng = np.random.default_rng(args.seed)

    # ── 1. Load BPS data ────────────────────────────────────────────────────
    bps_full = load_bps(args.bps_hdf5)

    # ── 2. Build cosmological grid ──────────────────────────────────────────
    print("\nBuilding cosmological grid …")
    redshifts, times_Myr, shell_volumes, time_first_SF = build_redshift_grid()
    # 2026-11-22: fine table of the comoving volume per unit redshift, for the within-shell redshift draw (detected data)
    z_fine = np.linspace(0.0, MAX_REDSHIFT + REDSHIFT_STEP, 20001)
    dvdz_fine = 4.0 * np.pi * cosmology.differential_comoving_volume(z_fine).to(u.Gpc**3 / u.sr).value
    n_z = len(redshifts)

    logZ_min = np.log(bps_full["metallicity"].min())
    logZ_max = np.log(bps_full["metallicity"].max())

    # ── 3. Define parameter grid / table ─────────────────────────────────────
    lambda_rows: list[dict] | None = None
    if args.lambda_table is not None:
        lam_path = Path(args.lambda_table)
        if not lam_path.is_file():
            raise FileNotFoundError(f"--lambda-table not found: {lam_path}")
        lam_df = pd.read_csv(lam_path)
        required = {
            "lam_id",
            "sfr_a",
            "sfr_b",
            "sfr_c",
            "sfr_d",
            "mu0",
            "muz",
            "sigma0",
            "sigmaz",
            "alpha_skew",
        }
        missing = required - set(lam_df.columns)
        if missing:
            raise ValueError(f"--lambda-table missing columns: {sorted(missing)}")
        lambda_rows = lam_df.to_dict(orient="records")
        print(f"\nSSPC Λ table: {len(lambda_rows)} param sets × {len(CHANNEL_NAMES)} "
              f"channels = {len(lambda_rows) * len(CHANNEL_NAMES)} grid points")
        print(f"  source: {lam_path}")
        print(f"  events per grid point: {args.n_events:,}")
        print(f"  worker threads: {workers}")
        print(f"  Sampling: INTRINSIC merger rate (no pdet weighting)")
        use_fixed_nuisance = False
        fixed_nuisance = None
    else:
        sfra_vals = linspace_grid("sfr_a", args.n_sfra)
        mu0_vals = linspace_grid("mu0", args.n_mu0)

        print(f"\nSSPC grid: {args.n_sfra} × {args.n_mu0} = {args.n_sfra * args.n_mu0} "
              f"param sets × {len(CHANNEL_NAMES)} channels = "
              f"{args.n_sfra * args.n_mu0 * len(CHANNEL_NAMES)} grid points")
        print(f"  sfr_a  : [{SFRA_RANGE[0]:.6g}, {SFRA_RANGE[1]:.6g}]  "
              f"(van Son best-fit {VAN_SON_BEST_FIT['sfr_a']})")
        print(f"  mu0    : [{MU0_RANGE[0]:.6g}, {MU0_RANGE[1]:.6g}]  "
              f"(van Son best-fit {VAN_SON_BEST_FIT['mu0']})")
        print(f"  events per grid point: {args.n_events:,}")
        print(f"  worker threads: {workers}")
        print(f"  Sampling: INTRINSIC merger rate (no pdet weighting)")
        use_fixed_nuisance = args.fixed_nuisance_tng100 or args.fixed_nuisance_mid
        if args.fixed_nuisance_mid and not args.fixed_nuisance_tng100:
            warnings.warn(
                "--fixed-nuisance-mid is deprecated; using fixed best-fit nuisances.",
                stacklevel=2,
            )
        fixed_nuisance = nuisance_tng100_params() if use_fixed_nuisance else None
        if fixed_nuisance:
            print("  Nuisance parameters: FIXED at best-fit values (same on every cell):")
            for k in sorted(fixed_nuisance):
                print(f"    {k:15s}: {fixed_nuisance[k]:.6g}")
        else:
            print("  Nuisance parameter ranges (random draw per grid cell):")
            for k, (lo, hi) in NUISANCE_RANGES.items():
                print(f"    {k:15s}: [{lo}, {hi}]")

    if fixed_z is not None:
        z_store = max(fixed_z, Z_LOG_FLOOR)
        print(f"  Event redshift: FIXED at z = {fixed_z:g} (stored as {z_store:g})")
    else:
        print(f"  Event redshift: drawn from intrinsic p(z|binary); grid 0 – {MAX_REDSHIFT}")

    # ── 4. Write output ──────────────────────────────────────────────────────
    n_written = 0
    with pd.HDFStore(str(out), mode="w") as store:
        for channel in CHANNEL_NAMES:
            bps_ch = bps_full[bps_full["channel"] == channel].reset_index(drop=True)
            if len(bps_ch) == 0:
                warnings.warn(f"No BPS systems for channel {channel}, skipping.")
                continue

            n_ch = len(bps_ch)
            delay_times   = bps_ch["delay_time"].values
            metallicities = bps_ch["metallicity"].values
            formation_eff = bps_ch["formation_efficiency_per_solar_mass"].values
            mchirp_bps    = bps_ch["mchirp"].values.astype(np.float32)
            q_bps         = bps_ch["q"].values.astype(np.float32)
            m1_bps        = bps_ch["dco_mass_1"].values.astype(np.float32)
            m2_bps        = bps_ch["dco_mass_2"].values.astype(np.float32)
            m1_sorted     = np.maximum(m1_bps, m2_bps).astype(np.float64)
            m2_sorted     = np.minimum(m1_bps, m2_bps).astype(np.float64)
            mass_floor    = float(m2_sorted.min())  # m2 is reflected here by the mass-plane kernel
            pdet_shells = None
            if args.pdet_table is not None:
                # p_det of each binary in each redshift shell, averaged over 4 points inside the shell (2026-11-17).
                # Parent masses are used here; the event's own masses choose its z inside the shell below.
                from scripts.selection.pdet_o4 import PdetO4
                pdet_model = PdetO4(str(args.pdet_table))
                pdet_shells = np.zeros((n_ch, len(redshifts)), dtype=np.float32)
                for k in range(4):
                    z_point = np.maximum(redshifts + (k + 0.5) / 4 * REDSHIFT_STEP, Z_LOG_FLOOR)
                    for j, z_value in enumerate(z_point):
                        if z_value > pdet_model.z_max:
                            continue   # p_det = 0 beyond the table
                        pdet_shells[:, j] += pdet_model(m1_sorted, m2_sorted, np.full(n_ch, z_value)) / 4
                print(f"  p_det matrix for {channel}: mean {pdet_shells.mean():.4g}", flush=True)

            # UPDATED 2026-10-07: the jitter is now applied per Λ cell (see the
            # sampling block below): multiplicative in mchirp (log space), additive in q
            # with reflection at q=1, Silverman bandwidth from the cell's own
            # resampling effective sample size instead of the raw channel size n_ch.
            # The per-channel bandwidths below are only printed for reference.
            # Original rationale, still valid:
            # Silverman-bandwidth jitter (2026-09-14): when STROOPWAFEL's
            # importance weights concentrate on a handful of raw systems for a
            # given grid cell, rng.choice(..., p=prob) below returns many EXACT
            # duplicate (mchirp,q) pairs -- verified pervasive (95% of grid
            # cells, median unique-fraction ~1-2%) even with 1M raw systems per
            # channel via scripts/analysis/02_diversity_diagnostic.py. This is
            # importance-sampling effective-sample-size collapse (cf. Farr 2019,
            # arXiv:1904.10879), not a raw-data-volume problem. Fix: perturb
            # each drawn event by a small, physically-motivated amount (~a
            # measurement-uncertainty-scale smoothing of the intrinsic
            # population) using a per-channel Silverman bandwidth, so repeated
            # draws of the same raw system don't collapse onto one exact point
            # -- this fixes the *training* data, not just an eval-side patch
            # like 04_c2st_emulator.py's --cap-duplicates.
            mchirp_bw = 1.06 * float(np.std(mchirp_bps)) * n_ch ** (-1.0 / 5.0)
            q_bw = 1.06 * float(np.std(q_bps)) * n_ch ** (-1.0 / 5.0)
            print(f"  (reference only) raw-n_ch Silverman bandwidths: mchirp_bw={mchirp_bw:.4g}, q_bw={q_bw:.4g}")

            print(f"\n{'='*70}")
            print(f"Channel: {channel}  ({n_ch:,} binaries)")

            # Build per-Λ parameter iterator (explicit table or 2D grid).
            if lambda_rows is not None:
                param_iter = [
                    {
                        "lam_id": int(row["lam_id"]),
                        "sfr_a": float(row["sfr_a"]),
                        "sfr_b": float(row["sfr_b"]),
                        "sfr_c": float(row["sfr_c"]),
                        "sfr_d": float(row["sfr_d"]),
                        "mu0": float(row["mu0"]),
                        "muz": float(row["muz"]),
                        "sigma0": float(row["sigma0"]),
                        "sigmaz": float(row["sigmaz"]),
                        "alpha_skew": float(row["alpha_skew"]),
                        "key_mode": "lam",
                    }
                    for row in lambda_rows
                ]
            else:
                param_iter = []
                for sfr_a in sfra_vals:
                    for mu0 in mu0_vals:
                        if fixed_nuisance:
                            nu = fixed_nuisance
                        else:
                            nu = {
                                "sfr_b": float(rng.uniform(*NUISANCE_RANGES["sfr_b"])),
                                "sfr_c": float(rng.uniform(*NUISANCE_RANGES["sfr_c"])),
                                "sfr_d": float(rng.uniform(*NUISANCE_RANGES["sfr_d"])),
                                "muz": float(rng.uniform(*NUISANCE_RANGES["muz"])),
                                "sigma0": float(rng.uniform(*NUISANCE_RANGES["sigma0"])),
                                "sigmaz": float(rng.uniform(*NUISANCE_RANGES["sigmaz"])),
                                "alpha_skew": float(
                                    rng.uniform(*NUISANCE_RANGES["alpha_skew"])
                                ),
                            }
                        param_iter.append(
                            {
                                "lam_id": None,
                                "sfr_a": float(sfr_a),
                                "mu0": float(mu0),
                                **nu,
                                "key_mode": "sfra_mu0",
                            }
                        )

            for params in param_iter:
                sfr_a = params["sfr_a"]
                mu0 = params["mu0"]
                sfr_b = params["sfr_b"]
                sfr_c = params["sfr_c"]
                sfr_d = params["sfr_d"]
                muz = params["muz"]
                sigma0 = params["sigma0"]
                sigmaz = params["sigmaz"]
                alpha_skew = params["alpha_skew"]

                # ── SFR(z) ───────────────────────────────────────────────
                sfr_z_vals = find_sfr(redshifts, sfr_a, sfr_b, sfr_c, sfr_d)

                # ── Metallicity distribution ─────────────────────────────
                dPdlogZ, met_grid, p_draw = find_metallicity_distribution(
                    redshifts, logZ_min, logZ_max,
                    mu0=mu0, muz=muz, sigma0=sigma0, sigmaz=sigmaz,
                    alpha=alpha_skew,
                )

                # ── Per-binary intrinsic merger rate weights ──────────────
                weight, pz = compute_merger_weights(
                    delay_times, metallicities, formation_eff,
                    sfr_z_vals, dPdlogZ, met_grid, p_draw,
                    times_Myr, redshifts, shell_volumes, time_first_SF,
                )

                weight = np.where(np.isfinite(weight), weight, 0.0)

                total_rate = weight.sum()
                detected_rate = np.nan
                if pdet_shells is not None:
                    # 2026-11-22: keep the intrinsic per-shell distribution; the within-shell redshift draw below
                    # interpolates the binary's merger rate per unit volume from it.
                    pz_intrinsic = pz.copy()
                    # detected rate per binary and shell = intrinsic rate x p_det; events are then drawn from it
                    rate_shells = weight[:, np.newaxis] * pz * pdet_shells
                    weight = rate_shells.sum(axis=1)
                    detected_rate = float(weight.sum())
                    pz = (rate_shells / np.where(weight > 0, weight, 1.0)[:, np.newaxis]).astype(np.float32)
                if total_rate < 1e-30:
                    tag = (
                        f"lam={params['lam_id']}"
                        if params["key_mode"] == "lam"
                        else f"sfra={sfr_a:.4f}/mu0={mu0:.4f}"
                    )
                    warnings.warn(
                        f"  {channel}/{tag}: zero intrinsic weight, skipping."
                    )
                    continue

                # ── Sample events from the intrinsic population ──────────
                # PSIS-smoothed weights for the RESAMPLING distribution only --
                # total_rate/rate_per_gpc3_yr above already used the raw
                # (unsmoothed) weight and are unaffected by this.
                # 2026-10-07: truncation is now OFF by default. Measured on the v2
                # smoke test, the sqrt(n)*mean cap removed 10-68% of each cell's
                # rate from the resampling distribution (trunc_frac), i.e. it
                # systematically under-sampled exactly the systems that carry most
                # of the merger rate -- far outside the regime where truncated IS is
                # a small-bias trade. Unbiased resampling ∝ raw weight; the honest
                # (lower) ESS then widens the KDE jitter below, and low-ESS cells are
                # flagged rather than silently biased.
                if args.sampling_truncation == "ionides":
                    weight_for_sampling = psis_smooth_weights(weight)
                else:
                    weight_for_sampling = weight
                prob = weight_for_sampling / weight_for_sampling.sum()
                ev_idx = rng.choice(n_ch, size=args.n_events, replace=True, p=prob)
                # Diagnostics (2026-10-07): Kish ESS of the resampling distribution and
                # the fraction of the true (raw-weight) rate whose sampling mass was
                # removed by truncation -- i.e. how far the drawn population is from the
                # exact rate-weighted one.
                ess_cell = float(1.0 / np.sum(prob ** 2))
                trunc_frac = float(np.sum(weight - weight_for_sampling) / total_rate)

                # Merger redshift: fixed value or draw from intrinsic-rate distribution
                if fixed_z is not None:
                    z_ev = np.full(
                        args.n_events,
                        max(fixed_z, Z_LOG_FLOOR),
                        dtype=np.float32,
                    )
                else:
                    pz_ev = pz[ev_idx].astype(np.float64)
                    pz_ev /= pz_ev.sum(axis=1, keepdims=True) + 1e-30
                    cum = np.cumsum(pz_ev, axis=1)
                    u_draw = rng.random(args.n_events)[:, np.newaxis]
                    z_idx = (cum < u_draw).sum(axis=1)
                    z_idx = np.clip(z_idx, 0, n_z - 1)
                    # Continuous merger redshift (2026-10-07): shell j covers
                    # [z_j, z_j + REDSHIFT_STEP); draw uniformly within it instead of
                    # snapping every event to the grid node (which left only ~40-80
                    # distinct z values per cell and let a classifier separate real
                    # from emulated on z alone at AUC~0.95).
                    z_ev = redshifts[z_idx] + rng.uniform(0.0, REDSHIFT_STEP, size=args.n_events)
                    z_ev = np.clip(z_ev, Z_LOG_FLOOR, MAX_REDSHIFT).astype(np.float32)

                # ── Observables: per-cell KDE jitter (2026-10-07) ─────────
                # Silverman's rule h = 0.9 min(sd, IQR/1.34) n^(-1/5) with n = this
                # cell's resampling ESS (the number of effectively independent parent
                # systems), not the raw channel size. mchirp is jittered
                # multiplicatively (log space, scale-consistent at low and high mass);
                # q additively with reflection at q=1 (clipping piled ~15% of CE events
                # onto exactly q=1).
                def _silverman(x: np.ndarray) -> float:
                    sd = float(np.std(x))
                    iqr = float(np.subtract(*np.percentile(x, [75, 25]))) / 1.34
                    s = min(sd, iqr) if iqr > 0 else sd
                    return 0.9 * s * max(ess_cell, 2.0) ** (-0.2)

                lmc_parent = np.log(mchirp_bps[ev_idx].astype(np.float64))
                q_parent = q_bps[ev_idx].astype(np.float64)
                h_lmc = _silverman(lmc_parent)
                h_q = _silverman(q_parent)
                if args.kernel == "silverman":
                    mchirp_ev = np.exp(lmc_parent + rng.normal(0.0, h_lmc, size=args.n_events)).astype(np.float32)
                    q_ev = q_parent + rng.normal(0.0, h_q, size=args.n_events)
                    q_ev = np.where(q_ev > 1.0, 2.0 - q_ev, q_ev)
                    q_ev = np.clip(q_ev, 1e-3, 1.0).astype(np.float32)
                    width_ev = np.full(args.n_events, np.nan, dtype=np.float32)
                else:
                    m1_parent = m1_sorted[ev_idx]
                    m2_parent = m2_sorted[ev_idx]
                    width_ev = kernel_widths(m1_parent, m2_parent, mass_floor, args.kernel,
                                             args.kernel_width, args.kernel_min, args.kernel_max)
                    m1_ev, m2_ev = smooth_masses(m1_parent, m2_parent, width_ev, mass_floor, rng)
                    mchirp_ev = ((m1_ev * m2_ev) ** 0.6 / (m1_ev + m2_ev) ** 0.2).astype(np.float32)
                    q_ev = (m2_ev / m1_ev).astype(np.float32)
                    width_ev = width_ev.astype(np.float32)
                    if pdet_shells is not None and fixed_z is None:
                        # Redraw z inside the event's shell. 2026-11-22 fix: the density inside the shell is
                        #   p_det(event masses, z) x dV_c/dz / (1 + z) x r(z),
                        # where r(z) is the binary's intrinsic merger rate per unit comoving volume, interpolated
                        # linearly between neighbouring shell centres. Before, candidates were weighted by p_det only,
                        # which ignored the volume, time-dilation and rate factors and left a sawtooth in z at every
                        # shell edge (docs/advisor_requests_2026-11-17.md, 2026-11-18). 16 uniform candidates per event.
                        n_candidates = 16
                        shell_start = redshifts[z_idx]
                        candidates = shell_start[:, np.newaxis] + rng.uniform(0.0, REDSHIFT_STEP, size=(args.n_events, n_candidates))
                        candidates = np.clip(candidates, Z_LOG_FLOOR, MAX_REDSHIFT)
                        p_det_candidates = np.stack([pdet_model(m1_ev, m2_ev, candidates[:, k]) for k in range(n_candidates)], axis=1)
                        volume_factor = np.interp(candidates, z_fine, dvdz_fine) / (1.0 + candidates)
                        # merger rate per unit volume of each event's parent binary, in every shell (any constant factor
                        # per binary cancels inside a shell)
                        shell_centres = redshifts + 0.5 * REDSHIFT_STEP
                        per_volume = pz_intrinsic[ev_idx] * (1.0 + shell_centres) / shell_volumes
                        rows = np.arange(args.n_events)
                        lower = np.clip(z_idx - 1, 0, n_z - 1)
                        upper = np.clip(z_idx + 1, 0, n_z - 1)
                        r_here = per_volume[rows, z_idx][:, np.newaxis]
                        r_lower = per_volume[rows, lower][:, np.newaxis]
                        r_upper = per_volume[rows, upper][:, np.newaxis]
                        offset = (candidates - shell_centres[z_idx][:, np.newaxis]) / REDSHIFT_STEP    # -0.5 to 0.5
                        rate_candidates = np.where(offset < 0, r_here + offset * (r_here - r_lower),
                                                   r_here + offset * (r_upper - r_here))
                        rate_candidates = np.clip(rate_candidates, 0.0, None)
                        p_candidates = p_det_candidates * volume_factor * rate_candidates + 1e-30
                        pick = (np.cumsum(p_candidates, axis=1) / p_candidates.sum(axis=1, keepdims=True)
                                < rng.random(args.n_events)[:, np.newaxis]).sum(axis=1)
                        z_ev = candidates[rows, np.minimum(pick, n_candidates - 1)].astype(np.float32)
                weight_ev = weight[ev_idx].astype(np.float32)
                # Natal formation metallicity per event -- computed above (it drives
                # ev_idx's selection probability via compute_merger_weights) but never
                # previously stored. Found 2026-09-22: within a single Lambda, real GW
                # populations mix several metallicity sub-populations with genuinely
                # different (mchirp,q) relationships (e.g. CE median q swings from ~0.46
                # at low Z to ~0.98 at high Z at a typical grid point) -- Lambda only sets
                # the *mixture weight* over this spread, not which slice each event comes
                # from, which is exactly the missing coordinate a Lambda-conditioned-only
                # flow has to paper over as smoothed multimodality. Stored so it can be
                # used as an auxiliary flow-matching target (dropped at inference, since
                # real GW events have no directly observed formation metallicity).
                log_metallicity_ev = np.log10(np.maximum(metallicities[ev_idx], 1e-12)).astype(np.float32)

                v_gpc3 = cosmology.comoving_volume(MAX_REDSHIFT).to(u.Gpc**3).value
                rate_per_gpc3_yr = float(total_rate / v_gpc3) if v_gpc3 > 0.0 else 0.0

                # ── Assemble DataFrame ───────────────────────────────────
                df_out = pd.DataFrame({
                    "mchirp": mchirp_ev,
                    "q": q_ev,
                    "z": z_ev,
                    "log_metallicity": log_metallicity_ev,
                    "weight": weight_ev,
                    # Provenance / diagnostics (2026-10-07)
                    "parent_idx": ev_idx.astype(np.int32),
                    "m1": m1_bps[ev_idx],
                    "m2": m2_bps[ev_idx],
                    "delay_time": delay_times[ev_idx].astype(np.float32),
                    "ess": np.float32(ess_cell),
                    "trunc_frac": np.float32(trunc_frac),
                    "h_logmchirp": np.float32(h_lmc),
                    "h_q": np.float32(h_q),
                    "kernel_width": width_ev,  # solar masses; NaN for the old silverman kernel
                    # Total merger rate, observer frame (1/(1+z) included), raw untruncated weights
                    "intrinsic_rate_yr": np.float64(total_rate),
                    "detected_rate_yr": np.float64(detected_rate),
                    "rate_per_gpc3_yr": np.float64(rate_per_gpc3_yr),
                    "sspc_sfr_a": np.float32(sfr_a),
                    "sspc_sfr_b": np.float32(sfr_b),
                    "sspc_sfr_c": np.float32(sfr_c),
                    "sspc_sfr_d": np.float32(sfr_d),
                    "sspc_mu0": np.float32(mu0),
                    "sspc_muz": np.float32(muz),
                    "sspc_sigma0": np.float32(sigma0),
                    "sspc_sigmaz": np.float32(sigmaz),
                    "sspc_alpha_skew": np.float32(alpha_skew),
                })

                if params["key_mode"] == "lam":
                    key = f"/{channel}/lam{int(params['lam_id']):05d}"
                else:
                    key = f"/{channel}/{_sfra_key(sfr_a)}/{_mu0_key(mu0)}"
                store.put(key, df_out, format="table", data_columns=True)
                n_written += 1

                print(
                    f"  {key}  | total_w={total_rate:.3e} "
                    f"| median_z={np.median(z_ev):.2f} "
                    f"| ESS={ess_cell:.0f} trunc={trunc_frac:.3f} h_lmc={h_lmc:.3f} h_q={h_q:.4f} "
                    f"| m1=[{mchirp_ev.min():.1f},{mchirp_ev.max():.1f}]"
                )
    print(f"\n{'='*70}")
    print("Done.")
    print(f"Output HDF5 : {out}")
    print(f"Grid points : {n_written}")
    print(f"Events/grid : {args.n_events:,}")
    print(f"\nNext step:")
    print(f"  python 02_build_dataset.py --hdf5 {out} --data-source sspc")


if __name__ == "__main__":
    main()
