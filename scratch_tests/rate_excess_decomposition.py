"""
Why does our fiducial COMPAS model predict ~34x the observed BBH merger rate? (2026-11-23, user question)

The excess splits into (ours / van Son 2023) x (van Son 2023 / observed) at the same cosmic history and with the same
cosmic-integration code. This script decomposes the first factor. For both simulations (SMT + CE only), at the van Son
best-fit cosmic history, it computes each binary's local merger rate (0.1 < z < 0.3, as in
scripts/pipeline_plots/step3b_van_son_2023_variations.py) and splits the total by channel, birth metallicity, primary
mass and delay time. It also prints the metallicity-flat yield per solar mass by metallicity bin, which does not depend
on the cosmic history.

Usage:  python scratch_tests/rate_excess_decomposition.py      (compute node: loads 1.6 million van Son binaries)
Writes: scratch_tests/results/rate_excess_decomposition.json
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/pipeline_plots")
from reference_data import load_van_son_bbh

generator = import_module("00_sspc_data_generation")

FIDUCIAL = {"mu0": 0.025, "muz": -0.049, "alpha_skew": -1.79, "sigma0": 1.129, "sigmaz": 0.048,
            "sfr_a": 0.017, "sfr_b": 1.487, "sfr_c": 4.442, "sfr_d": 5.886}
CHANNELS = ["SMT", "CE"]
OBSERVED = 30.4   # GWTC-5.0 local rate, Gpc^-3 yr^-1


def load_ours():
    sim = generator.load_bps(Path("data/own_compas_v2/bps_output_fiducial.h5"))
    sim = sim[sim["channel"].isin(CHANNELS)].copy()
    sim["m1"] = np.maximum(sim["dco_mass_1"], sim["dco_mass_2"])
    return sim


def load_theirs():
    sim = load_van_son_bbh()
    sim = sim[sim["channel"].isin(CHANNELS)].copy()
    sim["m1"] = np.maximum(sim["m1"], sim["m2"]) if "m2" in sim else sim["m1"]
    return sim


def local_rate_per_binary(sim):
    redshifts, times, shell_volumes, time_first = generator.build_redshift_grid()
    centres = redshifts + 0.5 * generator.REDSHIFT_STEP
    log_z_min = np.log(sim["metallicity"].min())
    log_z_max = np.log(sim["metallicity"].max())
    lam = FIDUCIAL
    star_formation = generator.find_sfr(redshifts, lam["sfr_a"], lam["sfr_b"], lam["sfr_c"], lam["sfr_d"])
    dP, z_grid, p_draw = generator.find_metallicity_distribution(
        redshifts, log_z_min, log_z_max, mu0=lam["mu0"], muz=lam["muz"], sigma0=lam["sigma0"],
        sigmaz=lam["sigmaz"], alpha=lam["alpha_skew"])
    weight, shell_probability = generator.compute_merger_weights(
        sim["delay_time"].to_numpy(), sim["metallicity"].to_numpy(),
        sim["formation_efficiency_per_solar_mass"].to_numpy(),
        star_formation, dP, z_grid, p_draw, times, redshifts, shell_volumes, time_first)
    # shells 1 and 2 cover 0.1 < z < 0.3; undo the volume and the 1/(1+z) time dilation
    rate = (weight * shell_probability[:, 1] * (1 + centres[1]) + weight * shell_probability[:, 2] * (1 + centres[2]))
    return rate / (shell_volumes[1] + shell_volumes[2])


def split(sim, rate, column, edges):
    values = sim[column].to_numpy()
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (values >= low) & (values < high)
        out.append(float(rate[inside].sum()))
    return out


ours = load_ours()
theirs = load_theirs()
ours["rate"] = local_rate_per_binary(ours)
theirs["rate"] = local_rate_per_binary(theirs)
result = {}
total_ours = ours["rate"].sum()
total_theirs = theirs["rate"].sum()
result["total"] = {"ours": float(total_ours), "van_son": float(total_theirs), "ratio": float(total_ours / total_theirs),
                   "van_son_over_observed": float(total_theirs / OBSERVED), "ours_over_observed": float(total_ours / OBSERVED)}
print(f"local rate (0.1<z<0.3), van Son best-fit history: ours {total_ours:.1f}, van Son {total_theirs:.1f} "
      f"Gpc^-3 yr^-1; ratio {total_ours / total_theirs:.1f}; van Son / observed {total_theirs / OBSERVED:.2f}")

splits = {
    "channel": None,
    "metallicity": ("metallicity", np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3.1e-2])),
    "m1": ("m1", np.array([0, 10, 20, 30, 40, 50, 200])),
    "delay_Myr": ("delay_time", np.array([0, 100, 1000, 3000, 1e5])),
}
for name, spec in splits.items():
    rows = []
    if name == "channel":
        for channel in CHANNELS:
            a = float(ours.loc[ours["channel"] == channel, "rate"].sum())
            b = float(theirs.loc[theirs["channel"] == channel, "rate"].sum())
            rows.append({"bin": channel, "ours": a, "van_son": b})
    else:
        column, edges = spec
        a = split(ours, ours["rate"].to_numpy(), column, edges)
        b = split(theirs, theirs["rate"].to_numpy(), column, edges)
        for k in range(len(a)):
            rows.append({"bin": f"{edges[k]:g}-{edges[k + 1]:g}", "ours": a[k], "van_son": b[k]})
    print(f"\nsplit by {name}:  bin | ours | van Son | ratio | share of the excess (ours - van Son)")
    excess = total_ours - total_theirs
    for r in rows:
        ratio = r["ours"] / r["van_son"] if r["van_son"] > 0 else float("inf")
        r["ratio"] = ratio
        r["share_of_excess"] = (r["ours"] - r["van_son"]) / excess
        print(f"  {r['bin']:>14s} | {r['ours']:8.1f} | {r['van_son']:7.1f} | {ratio:6.1f} | {r['share_of_excess']:6.2f}")
    result[name] = rows

# metallicity-flat yield per solar mass by metallicity bin (no cosmic history)
edges = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3.1e-2])
print("\nyield per solar mass formed (SMT+CE), metallicity-flat, by metallicity bin: ours | van Son | ratio")
yields = []
for sim, label in [(ours, "ours"), (theirs, "van_son")]:
    log_z = np.log10(sim["metallicity"].to_numpy())
    span = log_z.max() - log_z.min()
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (sim["metallicity"] >= low) & (sim["metallicity"] < high)
        fraction = (np.log10(high) - np.log10(low)) / span
        out.append(float(sim.loc[inside, "formation_efficiency_per_solar_mass"].sum() / fraction))
    yields.append(out)
for k in range(len(edges) - 1):
    print(f"  {edges[k]:g}-{edges[k + 1]:g} | {yields[0][k]:.3e} | {yields[1][k]:.3e} | {yields[0][k] / yields[1][k]:.1f}")
result["yield_by_metallicity"] = {"edges": edges.tolist(), "ours": yields[0], "van_son": yields[1]}
json.dump(result, open("scratch_tests/results/rate_excess_decomposition.json", "w"), indent=1)
print("\nwrote scratch_tests/results/rate_excess_decomposition.json")
