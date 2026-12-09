"""
Thesis Chapter 4, single-point figures of the data checks and the detected training set (2026-11-22; replaces the
multi-panel figures step1b_compas_diagnostic, step3b_van_son_2023_variations, pdet_o4 and v5_detected_population).

  ch4_yield_tests          Changing groups of settings to van Son's brings our merging-BBH yield down toward theirs.
                           Input: plots/pipeline/step1b_compas_diagnostic.csv (six runs of 50,000 binaries).
  ch4_rate_check           Our cosmic integration reproduces van Son's published local rates to within 5%.
                           Input: plots/thesis/ch4_rate_check.csv (printed by step3b, log 54826161).
  ch4_pdet                 O4 detection probability against redshift for four primary masses (q = 0.7-0.8).
                           Input: data/lvk_sensitivity/pdet_o4ab_v2.npz.
  ch4_expected_detections  Every training model predicts far more O4 detections than the 190 observed.
                           Input: data/v5_physics/hyperparam_table_encoded.csv.
  ch4_detected_chirp_mass  The detected chirp-mass distribution of the models lacks the observed 8-9 Msun peak.
                           Input: data/v5_physics/all_events.parquet (80 million events), O4 BBHs from GWTC-5.0.

Usage:  python scripts/paper_figures/thesis_ch4_data.py   (compute node: reads the 80-million-event file)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, SINGLE, WIDE, COLORS

# V5_DIR (environment): the multi-physics detected data; data/v5zbug_physics is the copy built before the redshift fix,
# whose detected rates and chirp masses the fix does not change (2026-11-22)
V5_DIR = os.environ.get("V5_DIR", "data/v5_physics")
T_YEARS = 1.6782903642862574      # O4a + O4b analysis time
OBSERVED = 190
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
MODEL_LABELS = {
    "fiducial": r"Fiducial",
    "low_alpha": r"$\alpha_{\rm CE}=0.1$",
    "high_alpha": r"$\alpha_{\rm CE}=4$",
    "low_kick": r"Kick multiplier 50",
    "high_kick": r"Kick multiplier 400",
    "low_thermal": r"$C=3$",
    "high_thermal": r"$C=30$",
}

apply_style()

# ---- yield tests ----
tests = pd.read_csv("plots/pipeline/step1b_compas_diagnostic.csv")
names = {"control": "Our settings", "separation": "Van Son separations", "winds": "Van Son winds",
         "remnants_kicks": "Van Son remnants and kicks", "pair_instability": "Van Son pair instability",
         "all_van_son": "All four groups"}
ratio = tests["ratio_to_van_son"].to_numpy()
ratio_error = ratio * tests["fraction_error"].to_numpy() / tests["fraction"].to_numpy()
fig, ax = plt.subplots(figsize=WIDE)
y = np.arange(len(tests))
ax.barh(y, ratio, xerr=ratio_error, color="#9ecae1", edgecolor="black", linewidth=0.6, capsize=2)
for k in range(len(tests)):
    ax.text(ratio[k] + 0.25, y[k], f"{ratio[k]:.1f}", va="center", fontsize=8.5)
ax.axvline(1.0, color=COLORS["van Son"], linestyle="--", linewidth=1.0)
ax.set_yticks(y)
ax.set_yticklabels([names[t] for t in tests["test"]])
ax.invert_yaxis()
ax.set_xlim(0, 7.2)
ax.set_xlabel("Merging-BBH yield relative to van Son et al. (2023)")
save_figure(fig, "ch4_yield_tests")

# ---- cosmic-integration check ----
check = pd.read_csv("plots/thesis/ch4_rate_check.csv")
labels = {"fiducial": "Fiducial", "mu0 = 0.007": r"$\mu_0=0.007$", "mu0 = 0.035": r"$\mu_0=0.035$",
          "muz = -0.5": r"$\mu_z=-0.5$", "muz = 0": r"$\mu_z=0$", "sigma0 = 0.7": r"$\sigma_0=0.7$",
          "sigma0 = 2.0": r"$\sigma_0=2.0$", "sigmaz = 0": r"$\sigma_z=0$", "sigmaz = 0.1": r"$\sigma_z=0.1$",
          "alpha = -6": r"$\alpha=-6$", "alpha = 0": r"$\alpha=0$", "low star formation": "Low star formation",
          "high star formation": "High star formation"}
fig, ax = plt.subplots(figsize=SINGLE)
y = np.arange(len(check))
ax.axvspan(0.95, 1.05, color="grey", alpha=0.15, linewidth=0)
ax.axvline(1.0, color="grey", linewidth=0.8)
ax.plot(check["ratio"], y, "o", color="black", markersize=4)
ax.set_yticks(y)
ax.set_yticklabels([labels[h] for h in check["history"]])
ax.invert_yaxis()
ax.set_xlim(0.9, 1.1)
ax.set_xlabel(r"Local merger rate ($0.1<z<0.3$): this work / van Son et al. (2023)")
save_figure(fig, "ch4_rate_check")

# ---- detection probability ----
table = np.load("data/lvk_sensitivity/pdet_o4ab_v2.npz")
m1_edges = np.exp(table["edges_log_m1"])
z_centres = np.exp(0.5 * (table["edges_log_z"][1:] + table["edges_log_z"][:-1]))
q_bin = 7                                    # q from 0.7 to 0.8
fig, ax = plt.subplots(figsize=SINGLE)
for colour, mass in zip(["#9ecae1", "#4292c6", "#2171b5", "#08306b"], [10, 20, 35, 60]):
    i = np.searchsorted(m1_edges, mass) - 1
    ax.plot(z_centres, table["pdet"][i, q_bin, :], color=colour, label=rf"$m_1={mass}\,M_\odot$")
ax.set_xscale("log")
ax.set_xlim(0.01, 3)
ax.set_ylim(0, 1)
ax.set_xlabel(r"Redshift $z$")
ax.set_ylabel(r"Detection probability $p_{\rm det}$")
ax.legend(title=r"$q$ from 0.7 to 0.8", loc="upper right")
save_figure(fig, "ch4_pdet")

# ---- expected O4 detections per cosmic history ----
cells = pd.read_csv(V5_DIR + "/hyperparam_table_encoded.csv")
cells["lam"] = cells["key"].str.split("/").str[-1]
test_cells = cells.iloc[json.load(open(V5_DIR + "/splits.json"))["test"]]     # the 252 test cosmic histories
fig, ax = plt.subplots(figsize=WIDE)
rng = np.random.default_rng(0)
for k, model in enumerate(MODELS):
    part = test_cells[test_cells["physics_model"] == model]
    expected = T_YEARS * part.groupby("lam")["detected_rate_yr"].sum().to_numpy()
    ax.scatter(expected, k + rng.uniform(-0.25, 0.25, len(expected)), s=1.5, color="#4292c6", linewidth=0, alpha=0.5)
    ax.plot([np.median(expected)] * 2, [k - 0.35, k + 0.35], color="black", linewidth=1.4)
    print(f"{model:13s} expected O4 detections: median {np.median(expected):.4g}, range {expected.min():.3g}-{expected.max():.3g}")
ax.axvline(OBSERVED, color=COLORS["van Son"], linewidth=1.0)
ax.text(OBSERVED / 1.25, len(MODELS) - 0.6, "190 observed", color=COLORS["van Son"], ha="right", fontsize=8.5)
ax.set_xscale("log")
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS])
ax.set_ylim(len(MODELS) - 0.5, -0.5)
ax.set_xlabel("Expected O4 detections per test cosmic history")
save_figure(fig, "ch4_expected_detections")

# ---- detected chirp mass: models against the O4 catalog ----
catalog = pd.read_csv("data/gwtc50_cumulative_default_pe.csv")
o4 = catalog[catalog["release"].isin(["GWTC-4.1", "GWTC-5.0"]) & (catalog["far"] < 1.0)]
o4 = o4.dropna(subset=["mass_1_source", "mass_2_source", "redshift"])
o4 = o4[o4["mass_2_source"] >= 3.0]
m1 = o4["mass_1_source"].to_numpy()
m2 = o4["mass_2_source"].to_numpy()
observed_mchirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
print("O4 BBHs:", len(observed_mchirp))

events = pq.read_table(V5_DIR + "/all_events.parquet", columns=["mchirp", "grid_idx"]).to_pandas()
rows = events["grid_idx"].to_numpy()
per_cell = events.groupby("grid_idx").size()
weight_per_cell = cells["detected_rate_yr"].to_numpy()[per_cell.index] / per_cell.to_numpy()
events["weight"] = weight_per_cell[np.searchsorted(per_cell.index.to_numpy(), rows)]
events["model"] = cells["physics_model"].to_numpy()[rows]
bins = np.geomspace(3, 60, 36)
densities = []
for model in MODELS:
    chosen = events["model"] == model
    density = np.histogram(events.loc[chosen, "mchirp"], bins=bins, weights=events.loc[chosen, "weight"], density=True)[0]
    densities.append(density)
densities = np.array(densities)
fig, ax = plt.subplots(figsize=SINGLE)
ax.hist(observed_mchirp, bins=bins, density=True, color="#d9d9d9", label=f"O4 BBHs ({len(observed_mchirp)})")
ax.stairs(densities.max(axis=0), bins, baseline=densities.min(axis=0), fill=True, color="#4292c6", alpha=0.5,
          label="Seven training models (full range)")
ax.set_xscale("log")
ax.set_xticks([3, 5, 10, 20, 40])
ax.set_xticklabels(["3", "5", "10", "20", "40"])
ax.minorticks_off()
ax.set_xlabel(r"Chirp mass $\mathcal{M}$ [$M_\odot$]")
ax.set_ylabel("Probability density")
ax.legend(loc="upper right")
save_figure(fig, "ch4_detected_chirp_mass")
