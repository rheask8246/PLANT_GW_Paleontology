"""
Posterior predictive check of the v5 posterior on GWTC-5.0 (O4 BBHs), 2026-11-18.

Question: do catalogs simulated at the GWTC-5.0 posterior look like the 190 observed O4 BBHs?

Input:
  scratch_tests/results/gwtc5_o4_posterior_<name>.npz  (scripts/selection/infer_gwtc5.py: 20,000 draws of the 9
      parameters "with_count" and one physics model per draw)
  data/gwtc50_cumulative_default_pe.csv                (observed catalog, same cuts as infer_gwtc5.py)
For each of N_DRAWS posterior draws, one replicated catalog of 190 events is made the way the posterior saw its
training catalogs (scripts/05_posterior_network.py): the emulator checkpoints/cfm_v5_physics.pt is sampled for SMT
and CE (rk4, 16 steps, as in training), the two channels are mixed by the rate model's SMT fraction, and O4
measurement noise is added (data/o4_measurement_errors.csv).

Checks, per observable (chirp mass, q, z):
  1. Histogram of the observed catalog against the full range (min-max per bin) of the replicated catalogs.
  2. Predictive p-value of the KS distance: D(observed, rep_i) against D(rep_j, rep_i), j an independent draw.
     p = fraction of draws with D(rep_j, rep_i) >= D(observed, rep_i). Small p (< 0.05) = the observed catalog is
     further from the model's catalogs than they are from each other.
  3. Predictive p-value of the median: fraction of replicated catalogs with median >= observed median (two-sided
     values near 0 or 1 are a warning).

Usage:  python scratch_tests/ppc_gwtc5_v5.py [posterior name, default v5_post]
        SMOKE=1 ...  draws the 9 parameters from the prior instead (posterior file not needed), 8 draws
Writes: scratch_tests/results/ppc_gwtc5_<name>.json, plots/selection/ppc_gwtc5_<name>.png/.pdf
"""
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from mixed_catalogs import RateFractions
from paper_style import EMULATOR, TWO_COLUMN, plt
from sspc_param_ranges import grid_range

posterior_script = import_module("05_posterior_network")

name = sys.argv[1] if len(sys.argv) > 1 else "v5_post"
SMOKE = os.environ.get("SMOKE") == "1"
N_DRAWS = 8 if SMOKE else 400
BATCH = 8 if SMOKE else 50
PARAMS = ["sfr_a", "sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]
PHYSICS = {"fiducial": (0.0, 0.0, 0.0), "low_alpha": (-1.0, 0.0, 0.0), "high_alpha": (np.log10(4.0), 0.0, 0.0),
           "low_kick": (0.0, -1.0, 0.0), "high_kick": (0.0, 0.5, 0.0), "low_thermal": (0.0, 0.0, -1.0),
           "high_thermal": (0.0, 0.0, np.log10(3.0) / np.log10(10.0 / 3.0))}   # same as infer_gwtc5.py
rng = np.random.default_rng(0)
torch.manual_seed(0)
device = torch.device("cpu")

# ---- observed catalog (same cuts as scripts/selection/infer_gwtc5.py) ----
catalog = pd.read_csv("data/gwtc50_cumulative_default_pe.csv")
o4 = catalog[catalog["release"].isin(["GWTC-4.1", "GWTC-5.0"]) & (catalog["far"] < 1.0)]
bbh = o4.dropna(subset=["mass_1_source", "mass_2_source", "redshift"])
bbh = bbh[bbh["mass_2_source"] >= 3.0]
m1 = bbh["mass_1_source"].to_numpy(np.float64)
m2 = bbh["mass_2_source"].to_numpy(np.float64)
observed = {"mchirp": (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, "q": m2 / m1, "z": bbh["redshift"].to_numpy(np.float64)}
# 2026-12-05: q as the network was trained to see it (median of the q samples with the v2 noise table)
observed["q"] = posterior_script.observed_q(bbh["event"].to_numpy(), observed["q"], posterior_script.noise_table_of(f"checkpoints/{name}"))
observed["z"] = posterior_script.observed_z(bbh["event"].to_numpy(), observed["z"], posterior_script.noise_table_of(f"checkpoints/{name}"))
observed["mchirp"] = posterior_script.observed_mchirp(bbh["event"].to_numpy(), observed["mchirp"], posterior_script.noise_table_of(f"checkpoints/{name}"))
n_events = len(m1)
print(f"observed O4 BBHs: {n_events}")

# ---- posterior draws ----
if SMOKE:
    theta = np.column_stack([rng.uniform(*grid_range(p), N_DRAWS) for p in PARAMS])
    physics_names = rng.choice(list(PHYSICS), N_DRAWS)
else:
    draws = np.load(f"scratch_tests/results/gwtc5_o4_posterior_{name}.npz")
    pick = rng.choice(len(draws["with_count"]), N_DRAWS, replace=False)
    theta = draws["with_count"][pick]
    physics_names = draws["physics_model"][pick]
physics = np.array([PHYSICS[str(m)] for m in physics_names])

# ---- emulator, input mapping, rate model, noise (as in training) ----
emulator, lambda_cols, nrm = posterior_script.load_frozen_emulator(Path("checkpoints/cfm_v5_physics.pt"), device, "cfm")
table = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
mapping = posterior_script.ContinuousPriorDataset(1, table, lambda_cols).map
rates = RateFractions("checkpoints/rate_model_v5_physics.pt")
posterior_script.load_noise_table(posterior_script.noise_table_of(f"checkpoints/{name}"))  # 2026-12-05: table of the network
CHANNEL_CODE = {}
for channel in ["SMT", "CE"]:
    CHANNEL_CODE[channel] = table[table["channel"] == channel][lambda_cols].to_numpy(np.float64)[0]


def emulator_input(th, phys, channel):
    lam = np.empty(len(mapping), dtype=np.float32)
    for k, m in enumerate(mapping):
        if m[0] == "physics":
            lam[k] = phys[m[1]]
        elif m[0] == "affine":
            lam[k] = m[2] * th[m[1]] + m[3]
        else:
            lam[k] = CHANNEL_CODE[channel][k]     # channel code
    return lam


def sample_channel(th_batch, phys_batch, channel, seed):
    lams = torch.from_numpy(np.stack([emulator_input(t, p, channel) for t, p in zip(th_batch, phys_batch)]))
    seeds = [seed + i for i in range(len(lams))]
    with torch.no_grad():
        x = emulator.sample(lams, n_events, device=device, seeds=seeds, log_rate=torch.zeros(len(lams), 1),
                            method="rk4", n_euler_steps=16)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    return posterior_script._physical_from_normalized_batch(x.numpy(), nrm)


replicated = {"mchirp": [], "q": [], "z": []}
for start in range(0, N_DRAWS, BATCH):
    th = theta[start:start + BATCH]
    ph = physics[start:start + BATCH]
    smt = sample_channel(th, ph, "SMT", 1000 + start)
    ce = sample_channel(th, ph, "CE", 5000000 + start)
    fraction = rates.smt_fraction(th, ph)
    n_smt = rng.binomial(n_events, fraction)
    for i in range(len(th)):
        m = np.concatenate([smt[0][i, :n_smt[i]], ce[0][i, :n_events - n_smt[i]]])
        q = np.concatenate([smt[1][i, :n_smt[i]], ce[1][i, :n_events - n_smt[i]]])
        z = np.concatenate([smt[2][i, :n_smt[i]], ce[2][i, :n_events - n_smt[i]]])
        m, q, z = posterior_script.add_measurement_noise(m[None], q[None], z[None], rng)
        replicated["mchirp"].append(m[0])
        replicated["q"].append(q[0])
        replicated["z"].append(z[0])
    print(f"replicated {min(start + BATCH, N_DRAWS)} / {N_DRAWS}", flush=True)
for key in replicated:
    replicated[key] = np.array(replicated[key])     # (draws, events)

# ---- predictive p-values ----
results = {"posterior": name, "smoke": SMOKE, "n_draws": N_DRAWS, "n_events": n_events,
           "physics_share": {m: float(np.mean(physics_names == m)) for m in PHYSICS}, "observables": {}}
for key in ["mchirp", "q", "z"]:
    rep = replicated[key]
    partner = np.roll(np.arange(N_DRAWS), 1)        # an independent draw for each draw
    d_observed = np.array([stats.ks_2samp(observed[key], rep[i]).statistic for i in range(N_DRAWS)])
    d_replicated = np.array([stats.ks_2samp(rep[partner[i]], rep[i]).statistic for i in range(N_DRAWS)])
    p_ks = float(np.mean(d_replicated >= d_observed))
    medians = np.median(rep, axis=1)
    p_median = float(np.mean(medians >= np.median(observed[key])))
    results["observables"][key] = {"p_ks": p_ks, "p_median_ge_observed": p_median,
                                   "observed_median": float(np.median(observed[key])),
                                   "replicated_median_range": [float(medians.min()), float(medians.max())],
                                   "ks_observed_median": float(np.median(d_observed)),
                                   "ks_replicated_median": float(np.median(d_replicated))}
    print(f"{key:7s} p_KS = {p_ks:.3f}  p(median >= observed) = {p_median:.3f}  "
          f"observed median {np.median(observed[key]):.3g}, replicated {medians.min():.3g}-{medians.max():.3g}")

tag = "_smoke" if SMOKE else ""
json.dump(results, open(f"scratch_tests/results/ppc_gwtc5_{name}{tag}.json", "w"), indent=1)
# replicated and observed catalogs, for replotting (scripts/paper_figures/thesis_ch6_gwtc5.py)
np.savez_compressed(f"scratch_tests/results/ppc_gwtc5_{name}{tag}_catalogs.npz",
                    rep_mchirp=replicated["mchirp"], rep_q=replicated["q"], rep_z=replicated["z"],
                    obs_mchirp=observed["mchirp"], obs_q=observed["q"], obs_z=observed["z"])

# ---- figure: observed histogram vs full range of replicated histograms ----
BINS = {"mchirp": np.geomspace(3, 100, 26), "q": np.linspace(0, 1, 21), "z": np.linspace(0, 2.0, 21)}
XLABEL = {"mchirp": r"source chirp mass $\mathcal{M}$ [$M_\odot$]", "q": r"mass ratio $q$", "z": r"redshift $z$"}
fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN, TWO_COLUMN * 0.32))
for ax, key in zip(axes, ["mchirp", "q", "z"]):
    bins = BINS[key]
    counts = np.array([np.histogram(r, bins)[0] for r in replicated[key]])
    ax.fill_between(bins[:-1], counts.min(axis=0), counts.max(axis=0), step="post", color=EMULATOR, alpha=0.35,
                    lw=0, label=f"replicated, full range ({N_DRAWS})")
    ax.stairs(np.histogram(observed[key], bins)[0], bins, color="black", lw=1.2, label=f"GWTC-5.0 O4 ({n_events})")
    if key == "mchirp":
        ax.set_xscale("log")
    ax.set_xlabel(XLABEL[key], fontsize=8)
    r = results["observables"][key]
    ax.set_title(f"$p_{{KS}}$ = {r['p_ks']:.2f}, $p_{{med}}$ = {r['p_median_ge_observed']:.2f}", fontsize=7)
axes[0].set_ylabel("events per bin", fontsize=8)
axes[1].legend(fontsize=6, loc="upper left")
fig.tight_layout()
Path("plots/selection").mkdir(exist_ok=True)
fig.savefig(f"plots/selection/ppc_gwtc5_{name}{tag}.png", dpi=200)
fig.savefig(f"plots/selection/ppc_gwtc5_{name}{tag}.pdf")
print(f"wrote plots/selection/ppc_gwtc5_{name}{tag}")
