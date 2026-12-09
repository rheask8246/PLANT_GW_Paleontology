"""
Rate-model figure for the thesis (2026-12-06, user: "should show a plot on the rate model as well since we mention it").
No training; evaluates the saved rate model on the test cells.

  ch5_rate_model   (a) Predicted against true detected rate per test cell (log10 of the detected rate over the
                   star-formation normalization a), SMT and CE, all seven physics models.
                   (b) Distribution of the error (predicted - true, dex) per channel, with the Poisson scatter of a
                   190-event catalog (1/sqrt(190) = 7%, 0.030 dex) shaded for scale.
                   Input: checkpoints/rate_model_v5_physics.pt (rebuilt 2026-11-22 after the redshift fix),
                   data/v5_physics/hyperparam_table_encoded.csv, data/v5_physics/splits.json (test split).
                   Same computation as scripts/paper_figures/fig_selection_v5.py figure_rate_model.
                   Prints rms and 95th percentile of |error| per channel (Table tab:emu-rate).

Usage:  python scripts/paper_figures/thesis_ch5_rate_model.py   (imports torch; compute node if login node fails)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from mixed_catalogs import RateFractions, THETA_NAMES
from thesis_style import apply_style, save_figure, COLORS

apply_style()
cells = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
rates = RateFractions("checkpoints/rate_model_v5_physics.pt")
test = cells.iloc[json.load(open("data/v5_physics/splits.json"))["test"]]

true_values = {}
predicted_values = {}
for channel in ["SMT", "CE"]:
    part = test[test["channel"] == channel]
    theta = part[[f"sspc_{p}_mean" for p in THETA_NAMES]].to_numpy(np.float64)
    physics = part[rates.extra_columns].to_numpy(np.float64)
    # the network predicts log10(rate / a); compare in that quantity, as the network sees it
    predicted_values[channel] = rates.log_rate_over_sfr_a(theta, channel, physics)
    true_values[channel] = np.log10(part["sum_weight"].to_numpy()) - np.log10(theta[:, 0])
    error = predicted_values[channel] - true_values[channel]
    rms = np.sqrt(np.mean(error ** 2))
    p95 = np.percentile(np.abs(error), 95)
    print(f"{channel}: {len(error)} test cells, rms {rms:.3f} dex ({10 ** rms - 1:.0%}), "
          f"95th percentile |error| {p95:.3f} dex ({10 ** p95 - 1:.0%}), max {np.abs(error).max():.3f}, "
          f"true range {true_values[channel].min():.2f} to {true_values[channel].max():.2f}")
print(f"total test cells: {len(test)}")

poisson = np.log10(1 + 1 / np.sqrt(190))
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0))
ax = axes[0]
for channel in ["SMT", "CE"]:
    ax.plot(true_values[channel], predicted_values[channel], "o", color=COLORS[channel], markersize=1.5,
            markeredgewidth=0, alpha=0.5, label=channel)
everything = np.concatenate([true_values["SMT"], true_values["CE"]])
limits = [everything.min() - 0.2, everything.max() + 0.2]
ax.plot(limits, limits, color="#555555", linestyle="--", linewidth=0.8)
ax.set_xlim(limits)
ax.set_ylim(limits)
ax.set_xlabel(r"True $\log_{10}(\mathcal{R}_c/a)$")
ax.set_ylabel(r"Predicted $\log_{10}(\mathcal{R}_c/a)$")
ax.legend(loc="upper left", markerscale=4)
ax.set_title("(a)", loc="left")

ax = axes[1]
bins = np.linspace(-0.25, 0.25, 51)
ax.axvspan(-poisson, poisson, color="#dddddd", linewidth=0, label="Poisson scatter, 190 events")
for channel in ["SMT", "CE"]:
    error = predicted_values[channel] - true_values[channel]
    ax.hist(error, bins=bins, histtype="step", color=COLORS[channel], linewidth=1.2, label=channel)
ax.axvline(0, color="#555555", linewidth=0.8)
ax.set_xlabel("Predicted $-$ true [dex]")
ax.set_ylabel("Test cells")
ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
ax.legend(loc="upper left", fontsize=7.5)
ax.set_title("(b)", loc="left")
fig.tight_layout()
save_figure(fig, "ch5_rate_model")
