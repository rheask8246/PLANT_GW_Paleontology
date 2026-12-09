"""
Recovery plot of the thesis posterior network (2026-12-06, user: "then should include it").
No network runs; reads saved posterior samples.

  ch6_recovery   For each cosmic-history parameter, true value against posterior median, one point per test catalog,
                 with the central 90% interval as a bar (blue: contains the truth; red: misses it).
                 Fiducial physics, 512 detected mergers, 252 test cosmic histories, simulator catalogs.
                 Input: scratch_tests/results/eval_v5_posterior_<NETWORK>_N512_samples.npz (1,000 samples per catalog),
                 prior ranges from summary_v5_posterior_<NETWORK>.json.
                 Printed for every physics model and size: share of 90% intervals containing the truth, and the
                 correlation between truth and median, to check that the fiducial panel is representative.

Usage:  NETWORK=v5_post_peq python scripts/paper_figures/thesis_ch6_recovery.py   (login node, seconds)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

NETWORK = os.environ.get("NETWORK", "v5_post_peq")
RESULTS = "scratch_tests/results"
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]
INSIDE = "#2a78d6"
OUTSIDE = "#c0392b"

apply_style()
summary = json.load(open(f"{RESULTS}/summary_v5_posterior_{NETWORK}.json"))
low = np.array(summary["prior_low"])
high = np.array(summary["prior_high"])

# ---- check: is the fiducial panel representative of the other models and sizes?
for n in [64, 190, 512]:
    data = np.load(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{n}_samples.npz")
    for model in MODELS:
        samples = data[f"samples_{model}"]
        truth = data[f"truth_{model}"]
        median = np.median(samples, axis=1)
        lower = np.percentile(samples, 5, axis=1)
        upper = np.percentile(samples, 95, axis=1)
        inside = (truth >= lower) & (truth <= upper)
        correlation = [np.corrcoef(truth[:, k], median[:, k])[0, 1] for k in range(9)]
        print(f"N={n:4d} {model:13s} inside 90%: {np.round(inside.mean(axis=0), 2)}  corr: {np.round(correlation, 2)}")

# ---- figure: fiducial physics, 512 mergers
data = np.load(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N512_samples.npz")
samples = data["samples_fiducial"]
truth = data["truth_fiducial"]
median = np.median(samples, axis=1)
lower = np.percentile(samples, 5, axis=1)
upper = np.percentile(samples, 95, axis=1)

fig, axes = plt.subplots(3, 3, figsize=(6.3, 6.0))
for k, ax in enumerate(axes.flat):
    inside = (truth[:, k] >= lower[:, k]) & (truth[:, k] <= upper[:, k])
    for rows, color in [(inside, INSIDE), (~inside, OUTSIDE)]:
        ax.vlines(truth[rows, k], lower[rows, k], upper[rows, k], color=color, alpha=0.12, linewidth=0.5)
        ax.plot(truth[rows, k], median[rows, k], "o", color=color, markersize=2.2, markeredgewidth=0, zorder=3)
    ax.plot([low[k], high[k]], [low[k], high[k]], color="#555555", linestyle="--", linewidth=0.8)
    ax.set_xlim(low[k], high[k])
    ax.set_ylim(low[k], high[k])
    ax.set_title(PARAM_LABELS[k])
    ax.tick_params(labelsize=7.5)
    ax.locator_params(nbins=4)
fig.supxlabel("True value")
fig.supylabel("Posterior median")
handles = [plt.Line2D([], [], marker="o", color=INSIDE, linestyle="", markersize=4, label="Interval contains the truth"),
           plt.Line2D([], [], marker="o", color=OUTSIDE, linestyle="", markersize=4, label="Interval misses the truth"),
           plt.Line2D([], [], color="#555555", linestyle="--", label="Perfect recovery")]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout()
save_figure(fig, "ch6_recovery")
