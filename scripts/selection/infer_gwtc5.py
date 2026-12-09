"""
Posterior for the cosmic history from the O4 BBHs of GWTC-5.0 (report section 18.1 item 5), 2026-11-17.

Data: the O4 events of GWTC-5.0 (GWOSC releases GWTC-4.1 and GWTC-5.0) with FAR < 1/yr and m2 >= 3 Msun, as default-PE
point estimates (data/gwtc50_cumulative_default_pe.csv): 190 BBHs. Source-frame chirp mass, q = m2 / m1, redshift.

Step 1, shape: the detected-catalog posterior network (checkpoints/v5_post; trained with O4-like measurement errors and
a physics model drawn per catalog, so its posterior is marginal over the seven COMPAS models) gives 20,000 samples.
It is uninformative about a (the SFR normalization), which only scales the rate.

Step 2, count (item 3): the number of detections N = 190 in T = 1.678 yr of O4 analysis time. The detected rate is
a * R'_m(theta) for physics model m (rate model checkpoints/rate_model_v5_physics.pt, SMT + CE). With the uniform prior
on a in [a_min, a_max]:
    P(N | theta, m) proportional to  [G(a_max) - G(a_min)] / (T R'_m),   G = CDF of Gamma(N + 1, rate T R'_m),
so each shape sample is reweighted by the average of this over the seven models (each model equally likely; an
approximation, because the shape posterior's own weight of each model is not available), one model is drawn per
sample in proportion to its term, and a is drawn from that Gamma truncated to the prior.

Usage:  python scripts/selection/infer_gwtc5.py [posterior name, default v5_post]
Writes: scratch_tests/results/gwtc5_o4_posterior_<name>.npz and .json, plots/selection/gwtc5_o4_posterior_<name>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from importlib import import_module

from models.ensemble_posterior import load_posterior_member, posterior_setup
from mixed_catalogs import RateFractions
from paper_style import EMULATOR, GREY, SIMULATOR, TWO_COLUMN, plt, save
from sspc_param_ranges import grid_range

posterior_script = import_module("05_posterior_network")
name = sys.argv[1] if len(sys.argv) > 1 else "v5_post"
PARAMS = ["sfr_a", "sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]
LABELS = {"sfr_a": "$a$", "sfr_b": "$b$", "sfr_c": "$c$", "sfr_d": "$d$", "mu0": "$\\mu_0$", "muz": "$\\mu_z$",
          "sigma0": "$\\sigma_0$", "sigmaz": "$\\sigma_z$", "alpha_skew": "$\\alpha$"}
PHYSICS = {"fiducial": (0.0, 0.0, 0.0), "low_alpha": (-1.0, 0.0, 0.0), "high_alpha": (np.log10(4.0), 0.0, 0.0),
           "low_kick": (0.0, -1.0, 0.0), "high_kick": (0.0, 0.5, 0.0), "low_thermal": (0.0, 0.0, -1.0),
           "high_thermal": (0.0, 0.0, np.log10(3.0) / np.log10(10.0 / 3.0))}
T_YEARS = 1.6782903642862574   # O4a + O4b analysis time of the LVK injection set
N_SAMPLES = 20000
rng = np.random.default_rng(0)
torch.manual_seed(0)

# ---- data ----
catalog = pd.read_csv("data/gwtc50_cumulative_default_pe.csv")
o4 = catalog[catalog["release"].isin(["GWTC-4.1", "GWTC-5.0"]) & (catalog["far"] < 1.0)]
bbh = o4.dropna(subset=["mass_1_source", "mass_2_source", "redshift"])
bbh = bbh[bbh["mass_2_source"] >= 3.0]
m1 = bbh["mass_1_source"].to_numpy(np.float64)
m2 = bbh["mass_2_source"].to_numpy(np.float64)
mchirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
q = m2 / m1
# 2026-12-05: q as the network was trained to see it (median of the q samples with the v2 noise table)
q = posterior_script.observed_q(bbh["event"].to_numpy(), q, posterior_script.noise_table_of(f"checkpoints/{name}"))
z = bbh["redshift"].to_numpy(np.float64)
# v3 table: z and chirp mass as the v3 noise model imitates them (medians of the PE samples); no change for v1/v2 tables
z = posterior_script.observed_z(bbh["event"].to_numpy(), z, posterior_script.noise_table_of(f"checkpoints/{name}"))
mchirp = posterior_script.observed_mchirp(bbh["event"].to_numpy(), mchirp, posterior_script.noise_table_of(f"checkpoints/{name}"))
n_observed = len(bbh)
print(f"O4 events with FAR < 1/yr: {len(o4)}; BBHs with PE: {n_observed}")

# ---- step 1: shape posterior ----
posterior = load_posterior_member(Path(f"checkpoints/{name}"), "lite", torch.device("cpu"))
posterior.eval()
normalizer, _ = posterior_setup(f"checkpoints/{name}")
events = torch.from_numpy(posterior_script.build_events_6d(mchirp, q, z, normalizer)).float().view(1, -1, 6)
with torch.no_grad():
    samples = posterior.sample(events, torch.ones(1, events.shape[1]), num_samples=N_SAMPLES)[0].numpy().astype(np.float64)

# ---- step 2: the count ----
rates = RateFractions("checkpoints/rate_model_v5_physics.pt")
a_low, a_high = grid_range("sfr_a")
terms = []
expected_per_a = []
for model, knobs in PHYSICS.items():
    physics = np.tile(knobs, (N_SAMPLES, 1))
    theta_unit_a = samples.copy()
    theta_unit_a[:, 0] = 1.0
    per_a = T_YEARS * rates.total_rate(theta_unit_a, physics)            # expected detections per unit a
    inside = stats.gamma.cdf(a_high, n_observed + 1, scale=1 / per_a) - stats.gamma.cdf(a_low, n_observed + 1, scale=1 / per_a)
    terms.append(inside / per_a)
    expected_per_a.append(per_a)
terms = np.array(terms)                     # (models, samples)
expected_per_a = np.array(expected_per_a)
weights = terms.mean(axis=0)
weights = weights / weights.sum()
n_effective = 1.0 / np.sum(weights ** 2)
keep = rng.choice(N_SAMPLES, size=N_SAMPLES, replace=True, p=weights)
final = samples[keep].copy()
model_names = list(PHYSICS)
chosen_model = np.array([rng.choice(len(model_names), p=terms[:, k] / terms[:, k].sum()) for k in keep])
for i, (k, m) in enumerate(zip(keep, chosen_model)):
    rate_per_a = expected_per_a[m, k]
    low = stats.gamma.cdf(a_low, n_observed + 1, scale=1 / rate_per_a)
    high = stats.gamma.cdf(a_high, n_observed + 1, scale=1 / rate_per_a)
    final[i, 0] = stats.gamma.ppf(rng.uniform(low, high), n_observed + 1, scale=1 / rate_per_a)

# ---- summary ----
summary = {"posterior": name, "n_observed": int(n_observed), "analysis_years": T_YEARS,
           "count_reweighting_effective_samples": float(n_effective),
           "physics_model_share": {model_names[m]: float(np.mean(chosen_model == m)) for m in range(len(model_names))},
           "shape_only": {}, "with_count": {}}
for j, p in enumerate(PARAMS):
    for key, values in [("shape_only", samples[:, j]), ("with_count", final[:, j])]:
        q05, q50, q95 = np.percentile(values, [5, 50, 95])
        summary[key][p] = {"median": float(q50), "q05": float(q05), "q95": float(q95), "prior": list(grid_range(p))}
print(json.dumps({k: v for k, v in summary.items() if k != "shape_only"}, indent=1))
np.savez(f"scratch_tests/results/gwtc5_o4_posterior_{name}.npz", params=PARAMS, shape_only=samples, with_count=final,
         physics_model=np.array(model_names)[chosen_model])
json.dump(summary, open(f"scratch_tests/results/gwtc5_o4_posterior_{name}.json", "w"), indent=1)

fig, axes = plt.subplots(3, 3, figsize=(TWO_COLUMN, TWO_COLUMN * 0.75))
for j, (ax, p) in enumerate(zip(axes.flat, PARAMS)):
    low, high = grid_range(p)
    bins = np.linspace(low, high, 41)
    ax.axhline(1 / (high - low), color=GREY, ls="--", lw=0.8, label="prior")
    ax.hist(samples[:, j], bins=bins, density=True, histtype="step", color=EMULATOR, lw=1.0, label="shape only")
    ax.hist(final[:, j], bins=bins, density=True, histtype="step", color=SIMULATOR, lw=1.0, label="with the count")
    ax.set_xlim(low, high)
    ax.set_yticks([])
    ax.set_xlabel(LABELS[p], fontsize=8)
axes.flat[0].legend(fontsize=6)
fig.tight_layout()
Path("plots/selection").mkdir(exist_ok=True)
fig.savefig(f"plots/selection/gwtc5_o4_posterior_{name}.png")
fig.savefig(f"plots/selection/gwtc5_o4_posterior_{name}.pdf")
print("wrote plots/selection/gwtc5_o4_posterior_" + name)
