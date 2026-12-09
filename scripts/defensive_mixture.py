"""
Defensive-mixture importance sampling for our own COMPAS runs.

Why this exists: we want good outcome-tail coverage (rare, high-mass BBH
mergers -- these are exactly the systems real GW detectors preferentially
see, since heavier binaries are visible to greater distance) without
reintroducing the heavy-tailed, opaque importance weights that caused this
project's whole "duplicate-domination" saga with the Zenodo/STROOPWAFEL
data. The fix (Hesterberg 1995, "Weighted average importance sampling and
defensive mixture distributions", Technometrics 37:2) is to sample from a
known MIXTURE of two simple distributions instead of one adaptive black box:

  - a "baseline" component: the real Kroupa IMF / log-uniform metallicity
    prior, over our full simulated range -- gives correctly-weighted
    typical-case behavior.
  - a "tail-boost" component: the same families, but restricted to a
    higher-mass / lower-metallicity sub-range known to produce the most
    massive BHs -- gives many more raw examples of the rare, astrophysically
    important tail.

Every system's importance weight is then a simple, closed-form ratio of
KNOWN densities (no adaptive fitting, no heavy tails by construction, since
the mixture's denominator can never be smaller than the smaller component's
own share of its density). See `importance_weight` below for the formula.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PowerLawRange:
    """A Kroupa-style power-law density truncated to [low, high]."""

    low: float
    high: float
    alpha: float = 2.3  # Kroupa 2001 high-mass slope (dN/dM ~ M^-alpha)

    def density(self, m: np.ndarray) -> np.ndarray:
        """p(m), zero outside [low, high]."""
        m = np.asarray(m, dtype=np.float64)
        # Closed form: p(m) = (1-alpha) * m^-alpha / (high^(1-alpha) - low^(1-alpha))
        norm = self.high ** (1.0 - self.alpha) - self.low ** (1.0 - self.alpha)
        p = (1.0 - self.alpha) * m ** (-self.alpha) / norm
        return np.where((m >= self.low) & (m <= self.high), p, 0.0)


@dataclass(frozen=True)
class LogUniformRange:
    """A log-uniform (flat in ln Z) density truncated to [low, high]."""

    low: float
    high: float

    def density(self, z: np.ndarray) -> np.ndarray:
        """p(z), zero outside [low, high]."""
        z = np.asarray(z, dtype=np.float64)
        norm = np.log(self.high / self.low)
        p = 1.0 / (z * norm)
        return np.where((z >= self.low) & (z <= self.high), p, 0.0)


def importance_weight(
    m1: np.ndarray,
    metallicity: np.ndarray,
    baseline_mass: PowerLawRange,
    baseline_metallicity: LogUniformRange,
    tailboost_mass: PowerLawRange,
    tailboost_metallicity: LogUniformRange,
    tailboost_fraction: float,
) -> np.ndarray:
    """
    Per-system importance weight w_i = p_true(x_i) / p_mixture(x_i).

    p_true is just the baseline component (the real astrophysical prior over
    our full simulated mass/metallicity range). p_mixture is the actual
    distribution we sampled from: a (1-f) / f mix of baseline and tailboost.

    Mass ratio and orbital period are drawn from the SAME distribution in
    both the baseline and tailboost runs, so their density factors are
    identical top and bottom and cancel out of this ratio -- only mass and
    metallicity (the two dimensions we actually skew) need to appear here.

    On average over the mixture, E[w_i] = 1 (standard self-normalizing
    importance-sampling property) -- this is what lets us use one global
    total-simulated-mass normalization constant instead of Broekgaarden's
    per-metallicity-bin bookkeeping (see 00d_convert_own_compas.py).
    """
    p_base = baseline_mass.density(m1) * baseline_metallicity.density(metallicity)
    p_tail = tailboost_mass.density(m1) * tailboost_metallicity.density(metallicity)
    f = tailboost_fraction
    p_mixture = (1.0 - f) * p_base + f * p_tail
    return p_base / p_mixture
