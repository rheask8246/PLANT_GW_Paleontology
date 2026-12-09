"""
Van Son et al. (2022) TNG100 SSPC parameter ranges (Table 1, DOI:10.3847/1538-4357/acbf51).

All grid / nuisance sampling ranges are the published best-fit ± 1σ, clipped to
physically valid intervals (strictly positive where required for SFR/metallicity models).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# DOI: https://doi.org/10.3847/1538-4357/acbf51
VAN_SON_DOI = "10.3847/1538-4357/acbf51"

# Lower bound for parameters that must be > 0 (log-safe, positive SFR / metallicity scale).
SSPC_PARAM_EPS: float = 1e-6

# Table 1 best-fit values (TNG100).
VAN_SON_BEST_FIT: Dict[str, float] = {
    "sfr_a": 0.02,
    "mu0": 0.025,
    "sfr_b": 1.48,
    "sfr_c": 4.44,
    "sfr_d": 5.90,
    "muz": -0.049,
    "sigma0": 1.122,
    "sigmaz": 0.049,
    "alpha_skew": -1.778,
}

# Table 1 fit uncertainties (1σ).
VAN_SON_SIGMA: Dict[str, float] = {
    "sfr_a": 0.072,
    "mu0": 0.036,
    "sfr_b": 0.002,
    "sfr_c": 0.001,
    "sfr_d": 0.002,
    "muz": 0.006,
    "sigma0": 0.001,
    "sigmaz": 0.009,
    "alpha_skew": 0.002,
}

# Primary grid axes only: van Son ±1σ includes unphysical ≤0 values for these two.
STRICTLY_POSITIVE: frozenset[str] = frozenset({"sfr_a", "mu0"})

NUISANCE_KEYS: Tuple[str, ...] = (
    "sfr_b",
    "sfr_c",
    "sfr_d",
    "muz",
    "sigma0",
    "sigmaz",
    "alpha_skew",
)

DEFAULT_N_SFRA: int = 50
DEFAULT_N_MU0: int = 50


# Found 2026-09-15 (SBC on the trained posterior): the 7 nuisance parameters'
# published 1-sigma fit uncertainties are so tight (e.g. sigma0: 1.122+/-0.001,
# a 0.09% relative range) that two grid cells' random draws differ only by
# rounding noise -- there's no real variation in the training set for a model
# to learn from, regardless of architecture or training procedure. That's
# very likely why sfr_a and mu0 were chosen as the two grid axes in the first
# place (they're the two parameters van Son's own fit left poorly
# constrained) -- but it also means we can't test whether a GW catalog could
# INDEPENDENTLY constrain the other 7 shape parameters, which is a real,
# separate scientific question (matching what several real GW population
# papers try to do).
#
# Fix: use van Son et al. 2022's OWN Table 2 "reasonable variation" bounds
# instead of their Table 1 statistical fit-uncertainty. Table 2 is a
# DIFFERENT, wider range the same authors used for their own sensitivity
# study in that paper's Section 4 -- chosen to span what's allowed by
# observations and independently cross-checked against the low/high-
# metallicity extreme models of Chruslinska et al. 2021 (their Section 4.1
# explicitly describes this cross-check). This is a real literature-derived
# range, not a made-up multiplier.
#
# For mu0, muz, alpha_skew, sigma0, sigmaz: Table 2 gives explicit min/max
# for each, varied independently ("we vary every parameter... independently",
# Section 4.1) -- used directly below.
#
# For sfr_b, sfr_c, sfr_d: Table 2 varies all four SFRD(z) parameters
# TOGETHER as two discrete alternative models (approximating the Chruslinska
# low-Z / high-Z extremes), not independently -- our code samples each
# nuisance parameter independently, so as the closest honest match we take
# the union of the two alternative models' values as each parameter's
# independent range: (a,b)_low=(0.01,2.60), (a,b)_high=(0.03,2.6);
# (c,d)_low=(3.20,6.20), (c,d)_high=(3.3,5.9). sfr_a itself keeps its own
# (wider) grid range unchanged -- it's already a deliberate grid axis, not a
# nuisance parameter, and already shows real learnable signal.
VAN_SON_TABLE2_RANGE: Dict[str, Tuple[float, float]] = {
    "mu0": (0.007, 0.035),
    "muz": (-0.5, 0.0),
    "alpha_skew": (-6.0, 0.0),
    "sigma0": (0.7, 2.0),
    "sigmaz": (0.0, 0.1),
    "sfr_b": (1.48, 2.60),
    "sfr_c": (3.20, 4.44),
    "sfr_d": (5.90, 6.20),
}


def van_son_1sigma_range(name: str) -> Tuple[float, float]:
    """
    Best-fit +/- sigma interval from van Son Table 1 -- used for sfr_a and
    mu0, the deliberate grid axes. For the 7 nuisance parameters, use van
    Son's own Table 2 "reasonable variation" bounds instead (see comment
    above); mu0 has entries in both tables -- Table 2 duplicates it as the
    "vary metallicity params independently" reference point, so for mu0 we
    keep the wider Table 1 range (mu0 is a grid axis here, not a nuisance
    parameter).
    """
    if name in NUISANCE_KEYS and name in VAN_SON_TABLE2_RANGE:
        return VAN_SON_TABLE2_RANGE[name]
    center = VAN_SON_BEST_FIT[name]
    sigma = VAN_SON_SIGMA[name]
    return center - sigma, center + sigma


# Lower prior bound on mu0 (mean metallicity of star formation today), set 2026-10-10.
# Below about 0.001 nearly all star formation falls under COMPAS's lowest metallicity
# (1e-4) and the merger rate drops by many orders of magnitude as mu0 -> 0, which no
# finite training set can cover. Van Son's best fit is 0.025 and their Table 2 range
# starts at 0.007, so 0.001 is still far below anything considered plausible.
MU0_MIN: float = 0.001


def physical_range(name: str, lo: float, hi: float) -> Tuple[float, float]:
    """Clip to physically valid bounds (strict positivity where required)."""
    if name in STRICTLY_POSITIVE:
        lo = max(float(lo), SSPC_PARAM_EPS)
    if name == "mu0":
        lo = max(float(lo), MU0_MIN)
    return float(lo), float(hi)


def grid_range(name: str) -> Tuple[float, float]:
    """Published ± 1σ range, excluding unphysical values."""
    return physical_range(name, *van_son_1sigma_range(name))


def linspace_grid(name: str, n: int) -> np.ndarray:
    """``n`` evenly spaced points over the physical grid range for ``name``."""
    lo, hi = grid_range(name)
    return np.linspace(lo, hi, int(n), dtype=np.float64)


# Primary (sfr_a, mu0) training axes — re-exported by 00_sspc_data_generation.py.
SFRA_RANGE: Tuple[float, float] = grid_range("sfr_a")
MU0_RANGE: Tuple[float, float] = grid_range("mu0")

# Nuisance sampling ranges (one draw per grid cell unless fixed).
NUISANCE_RANGES: Dict[str, Tuple[float, float]] = {
    key: grid_range(key) for key in NUISANCE_KEYS
}

# Fixed nuisance values at van Son best-fit (``--fixed-nuisance-tng100``).
TNG100_BEST_FIT_NUISANCE: Dict[str, float] = {
    key: VAN_SON_BEST_FIT[key] for key in NUISANCE_KEYS
}
