"""
Thesis Chapter 4, checks of the main training set (2026-11-23, user request): single-point figures.

  ch4_sobol_coverage  The training, validation and test cosmic histories cover the prior box evenly (Sobol design):
                      one projection (mu0 against muz) of the 1,385 histories, scaled to the prior box. The text quotes
                      a Kolmogorov-Smirnov test against uniform for all nine parameters of the training set.
  (ch4_m1m2_smt_ce    moved 2026-11-30 to thesis_ch4_properties.py, GROWL style.) The expected features of the two channels appear in the training data: primary against secondary
                      mass of the detected events of the fiducial model, pooled over the 252 test cosmic histories,
                      SMT and CE side by side (the same comparison, so two panels).
  ch4_neff_cells      Every cell of the main training set has a large effective sample size: distribution of the
                      Kish effective sample size per detected cell, all seven training models, by channel.

Inputs: data/v5_physics/hyperparam_table_encoded.csv and splits.json (rebuilt 2026-11-22 after the redshift fix),
data/v5_fiducial/sspc_v5_fiducial.hdf5 (masses rebuilt from mchirp and q), scripts/sspc_param_ranges.py (prior box).
Usage:  python scripts/paper_figures/thesis_ch4_checks.py   (compute node)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from sspc_param_ranges import grid_range
from thesis_style import apply_style, save_figure, SINGLE, DOUBLE, COLORS

PARAMS = ["sfr_a", "sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]
apply_style()

table = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
splits = json.load(open("data/v5_physics/splits.json"))
one_model = (table["physics_model"] == "fiducial") & (table["channel"] == "SMT")

# ---- coverage of the prior box ----
fig, ax = plt.subplots(figsize=(3.8, 3.6))
styles = {"train": ("#9ecae1", 6, "Training (1,007)"), "val": ("#08306b", 10, "Validation (126)"),
          "test": ("#eb6834", 10, "Test (252)")}
for split, (color, size, label) in styles.items():
    rows = table.iloc[splits[split]]
    rows = rows[(rows["physics_model"] == "fiducial") & (rows["channel"] == "SMT")]
    low, high = grid_range("mu0")
    x = (rows["sspc_mu0_mean"] - low) / (high - low)
    low, high = grid_range("muz")
    y = (rows["sspc_muz_mean"] - low) / (high - low)
    ax.scatter(x, y, s=size, color=color, linewidth=0, label=label)
    print(f"{split}: {len(rows)} cosmic histories")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xlabel(r"$\mu_0$, scaled to its prior range")
ax.set_ylabel(r"$\mu_z$, scaled to its prior range")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, handletextpad=0.1, columnspacing=0.6, markerscale=1.5)
save_figure(fig, "ch4_sobol_coverage")

train = table.iloc[splits["train"]]
train = train[(train["physics_model"] == "fiducial") & (train["channel"] == "SMT")]
print("KS test of each training parameter against uniform on its prior range:")
for p in PARAMS:
    low, high = grid_range(p)
    scaled = (train[f"sspc_{p}_mean"].to_numpy() - low) / (high - low)
    result = kstest(scaled, "uniform")
    print(f"  {p:10s} D = {result.statistic:.3f}  p = {result.pvalue:.2f}  range {scaled.min():.3f}-{scaled.max():.3f}")

# ---- SMT and CE in the m1-m2 plane: moved to thesis_ch4_properties.py (GROWL style), 2026-11-30 ----

# ---- effective sample size of every cell ----
fig, ax = plt.subplots(figsize=SINGLE)
bins = np.logspace(1, 5.5, 46)
for channel in ["SMT", "CE"]:
    ess = table.loc[table["channel"] == channel, "ess"].to_numpy()
    ax.hist(ess, bins=bins, histtype="step", color=COLORS[channel], linewidth=1.4, label=channel)
    print(f"{channel}: {len(ess)} cells, ESS median {np.median(ess):,.0f}, min {ess.min():,.0f}, "
          f"share below 1,000 {np.mean(ess < 1000):.4f}")
ax.set_xscale("log")
ax.set_xlim(300, 3e5)
ax.set_xlabel(r"Effective sample size per cell, $N_{\rm eff}$")
ax.set_ylabel("Number of cells")
ax.legend(loc="upper left")
save_figure(fig, "ch4_neff_cells")
