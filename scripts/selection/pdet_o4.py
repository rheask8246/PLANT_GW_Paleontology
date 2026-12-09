"""
Detection probability p_det(m1, m2, z) for the LVK O4a + O4b searches, from the LVK's own sensitivity injections
(GWTC-5.0 O4a+O4b Search Sensitivity Estimates, Zenodo 19500064; Essick 2025, PRD 112, 102001). 2026-11-16.

Method: the estimator recommended in the data release, applied bin by bin. For any population `foo`,
    p_det(foo) = sum over found injections of  weights * foo / p_draw  /  total_generated,
where an injection counts as found if its smallest false-alarm rate over all searches is below 1 per year (the
threshold of the GWTC population analyses). Choosing for `foo` a population that is uniform inside one bin of
(ln m1, q, ln z) gives the detection probability averaged over that bin. Spins, sky position and orientation keep
the injections' own distribution (they cancel between foo and p_draw), so p_det is averaged over them: our
simulations have no spins, and this is the usual way to marginalise. The density of foo in (m1, m2, z) is
1 / volume * 1 / (m1 * m1 * z), from the change of variables (ln m1, q, ln z) -> (m1, m2, z).

Bins with fewer than 50 effective injections (Kish n_eff of the weighted sum) take the average over a larger block of
neighbouring bins (2 x 2 x 2, then 3 x 5 x 4; added 2026-11-17), or are unknown if that is sparse too, and p_det is
made non-increasing in z for each (m1, q): every bin takes the largest reliable value at the same or larger z. This
fills the very-low-z bins, where the injections are sparse, with the near-z plateau (about 0.7: the network duty
cycle), and smooths noise slightly upwards.

Output: scripts/selection uses the table data/lvk_sensitivity/pdet_o4ab.npz:
    edges_log_m1, edges_q, edges_log_z, pdet (bin averages), found (number of found injections per bin)
and pdet_o4ab(m1, m2, z) interpolates it (linear between bin centres; 0 above the highest z bin, which holds
no found injections).

Usage:  python scripts/selection/pdet_o4.py     (reads the 2.9 GB injection file; run on a compute node)
"""
import os
import sys

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

FOLDER = "data/lvk_sensitivity"
INJECTIONS = f"{FOLDER}/samples-rpo4ab-1366933504-55469568-clipped.hdf"
TABLE = f"{FOLDER}/pdet_o4ab_v2.npz"   # v2 (2026-11-17): with the block fallback; pdet_o4ab.npz is the old table
FAR_THRESHOLD = 1.0   # per year
EDGES_LOG_M1 = np.linspace(np.log(3.0), np.log(150.0), 31)
EDGES_Q = np.linspace(0.0, 1.0, 11)
EDGES_LOG_Z = np.linspace(np.log(0.005), np.log(4.0), 41)
MIN_EFFECTIVE = 50   # bins with fewer effective injections are treated as unknown (10 let 15-30% noise through, 2026-11-16)
BLOCKS = [(2, 2, 2), (3, 5, 4)]   # fallback block sizes in (m1, q, z) bins, finer first


def block_total(values, factors):
    """Sum over blocks of factors[0] x factors[1] x factors[2] bins, spread back onto every bin of the block."""
    n1, n2, n3 = values.shape
    f1, f2, f3 = factors
    blocks = values.reshape(n1 // f1, f1, n2 // f2, f2, n3 // f3, f3).sum(axis=(1, 3, 5))
    return np.repeat(np.repeat(np.repeat(blocks, f1, axis=0), f2, axis=1), f3, axis=2)


def build_table():
    with h5py.File(INJECTIONS, "r") as f:
        total_generated = float(f.attrs["total_generated"])
        searches = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["searches"]]
        events = f["events"]
        far = np.min([events[f"{s}_far"][:] for s in searches], axis=0)
        found = far < FAR_THRESHOLD
        m1 = events["mass1_source"][:][found]
        m2 = events["mass2_source"][:][found]
        z = events["z"][:][found]
        weights = events["weights"][:][found]
        ln_p_draw = (events["lnpdraw_mass1_source"][:] + events["lnpdraw_mass2_source_GIVEN_mass1_source"][:]
                     + events["lnpdraw_z"][:])[found]
        print(f"searches {searches}; total generated {total_generated:.4g}; found (FAR < {FAR_THRESHOLD}/yr) "
              f"{found.sum()} of {len(found)} recorded", flush=True)
    log_m1 = np.log(m1)
    q = m2 / m1
    log_z = np.log(z)
    # each found injection's contribution: weight * exp(ln foo - ln p_draw) / total_generated, with foo uniform in
    # one (ln m1, q, ln z) bin; the 1 / bin volume is applied per bin below
    contribution = weights * np.exp(-2 * log_m1 - log_z - ln_p_draw) / total_generated
    points = np.column_stack([log_m1, q, log_z])
    bins = [EDGES_LOG_M1, EDGES_Q, EDGES_LOG_Z]
    sums, _ = np.histogramdd(points, bins=bins, weights=contribution)
    sums_of_squares, _ = np.histogramdd(points, bins=bins, weights=contribution ** 2)
    counts, _ = np.histogramdd(points, bins=bins)
    volume = np.diff(EDGES_LOG_M1)[0] * np.diff(EDGES_Q)[0] * np.diff(EDGES_LOG_Z)[0]
    raw = sums / volume
    # effective number of injections behind each bin's estimate (Kish); few injections are placed at very low z,
    # so those bins are pure noise (values up to 247 were seen)
    with np.errstate(divide="ignore", invalid="ignore"):
        n_effective = np.where(sums_of_squares > 0, sums ** 2 / sums_of_squares, 0.0)
    reliable = n_effective >= MIN_EFFECTIVE
    print(f"bins with n_eff >= {MIN_EFFECTIVE}: {reliable.sum()} of {reliable.size}; largest raw value in them "
          f"{raw[reliable].max():.3f}", flush=True)
    estimate = np.where(reliable, raw, np.nan)
    # Fallback for sparse bins (added 2026-11-17): before, 116 of 300 (m1, q) rows had no reliable bin at any z and
    # so got p_det = 0 everywhere, although their raw values near z = 0.1 are 0.3-0.5 (light or unequal-mass
    # binaries). A sparse bin now takes the average over a larger block of neighbouring bins, if that block has
    # enough effective injections: first blocks of 2 x 2 x 2 bins (m1, q, z), then 3 x 5 x 4.
    for factors in BLOCKS:
        block_sums = block_total(sums, factors)
        block_squares = block_total(sums_of_squares, factors)
        with np.errstate(divide="ignore", invalid="ignore"):
            block_effective = np.where(block_squares > 0, block_sums ** 2 / block_squares, 0.0)
        block_raw = block_sums / (volume * np.prod(factors))
        use = np.isnan(estimate) & (block_effective >= MIN_EFFECTIVE)
        estimate[use] = block_raw[use]
        print(f"blocks {factors}: {use.sum()} sparse bins filled", flush=True)
    # p_det can only fall with distance: each bin takes the largest reliable value at the same or larger z
    pdet = np.nan_to_num(estimate, nan=0.0)
    pdet = np.maximum.accumulate(pdet[:, :, ::-1], axis=2)[:, :, ::-1]
    print(f"bins raised by the envelope: {np.sum(pdet > np.nan_to_num(estimate, nan=0.0) + 1e-12)}")
    rows_without_value = np.sum(pdet.max(axis=2) == 0)
    print(f"(m1, q) rows with p_det = 0 at every z: {rows_without_value} of {pdet.shape[0] * pdet.shape[1]}")
    pdet = np.clip(pdet, 0, 1)
    np.savez(TABLE, edges_log_m1=EDGES_LOG_M1, edges_q=EDGES_Q, edges_log_z=EDGES_LOG_Z, pdet=pdet, found=counts,
             n_effective=n_effective, raw=raw)
    print("wrote", TABLE)


class PdetO4:
    """p_det(m1, m2, z) for source-frame masses in solar masses; linear interpolation between bin centres."""

    def __init__(self, table=TABLE):
        data = np.load(table)
        centres = [0.5 * (data[k][1:] + data[k][:-1]) for k in ["edges_log_m1", "edges_q", "edges_log_z"]]
        self.interpolate = RegularGridInterpolator(centres, data["pdet"], bounds_error=False, fill_value=None)
        self.low = [c[0] for c in centres]
        self.high = [c[-1] for c in centres]
        self.z_max = float(np.exp(data["edges_log_z"][-1]))

    def __call__(self, m1, m2, z):
        m1 = np.asarray(m1, dtype=np.float64)
        points = np.column_stack([np.log(m1), np.asarray(m2) / m1, np.log(np.asarray(z, dtype=np.float64))])
        inside = points.copy()
        for k in range(3):
            inside[:, k] = np.clip(points[:, k], self.low[k], self.high[k])   # flat extrapolation inside the table
        values = np.clip(self.interpolate(inside), 0, 1)
        values[np.asarray(z) > self.z_max] = 0.0
        return values


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    build_table()
