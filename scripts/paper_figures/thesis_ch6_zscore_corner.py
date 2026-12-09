"""
Two posterior figures for the thesis (2026-12-06, user: add the z-score against shrinkage scatter and a corner plot
with 2D panels). No network runs; reads saved posterior samples.

  ch6_zscore_shrinkage  z-score against shrinkage, one point per simulator catalog, one panel per parameter.
                        All seven training physics models, 512 detected mergers (7 x 252 = 1,764 catalogs).
                        shrinkage = 1 - Var_post / Var_prior (uniform prior: (high - low)^2 / 12);
                        z = (posterior mean - truth) / posterior sd. Same definitions as
                        scratch_tests/summarize_v5_posterior.py; the script checks its medians against that summary.
  ch6_corner            2D marginals (and 1D on the diagonal) of the example posterior of Figure fig:post-example
                        (same test case, chosen the same way as in thesis_ch6_gwtc5.py), 512 events, fiducial physics,
                        for the five parameters with median shrinkage of at least 0.1 at 512 events.
                        Contours: 50% and 90% highest-density regions of a smoothed 2D histogram of the 1,000 samples.
                        Prints the posterior correlation of every pair, for this case and as a median over the
                        1,764 catalogs.

Input: scratch_tests/results/eval_v5_posterior_<NETWORK>_N512_samples.npz, summary_v5_posterior_<NETWORK>.json.
Usage:  NETWORK=v5_post_peq python scripts/paper_figures/thesis_ch6_zscore_corner.py   (login node, seconds)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

NETWORK = os.environ.get("NETWORK", "v5_post_peq")
RESULTS = "scratch_tests/results"
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]
BLUE = "#2a78d6"
DARK_BLUE = "#17386e"
LIGHT_BLUE = "#a9c8ee"

apply_style()
summary = json.load(open(f"{RESULTS}/summary_v5_posterior_{NETWORK}.json"))
low = np.array(summary["prior_low"])
high = np.array(summary["prior_high"])
prior_variance = (high - low) ** 2 / 12
data = np.load(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N512_samples.npz")

# ---------------------------------------------------------------- z-score against shrinkage
samples_all = np.concatenate([data[f"samples_{m}"] for m in MODELS])     # (1764, 1000, 9)
truth_all = np.concatenate([data[f"truth_{m}"] for m in MODELS])
posterior_mean = samples_all.mean(axis=1)
posterior_sd = samples_all.std(axis=1)
shrinkage = 1 - posterior_sd ** 2 / prior_variance
z = (posterior_mean - truth_all) / posterior_sd
print(f"{len(z)} catalogs; share |z| > 2: {np.mean(np.abs(z) > 2):.4f} "
      f"(summary {summary['sizes']['512']['share_abs_z_above_2']:.4f})")
for j, name in enumerate(summary["params"]):
    print(f"  {name:8s} median shrinkage {np.median(shrinkage[:, j]):.3f} "
          f"(summary {summary['sizes']['512']['shrinkage_median'][name]:.3f}), mean z {z[:, j].mean():+.3f}, "
          f"|z| > 2 {np.mean(np.abs(z[:, j]) > 2):.3f}, |z| > 4 {np.sum(np.abs(z[:, j]) > 4)}, "
          f"shrinkage < 0 {np.sum(shrinkage[:, j] < 0)}")

fig, axes = plt.subplots(3, 3, figsize=(6.3, 5.4), sharex=True, sharey=True)
for j, ax in enumerate(axes.flat):
    ax.axhspan(-2, 2, color="#eeeeee", lw=0, zorder=0)
    ax.axhline(0, color="#888888", lw=0.5, zorder=1)
    ax.plot(np.clip(shrinkage[:, j], -0.1, 1), np.clip(z[:, j], -4, 4), "o", color=BLUE, markersize=1.4,
            markeredgewidth=0, alpha=0.35, zorder=2)
    ax.text(0.04, 0.94, PARAM_LABELS[j], transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_xlim(-0.1, 1)
    ax.set_ylim(-4, 4)
    ax.set_yticks([-4, -2, 0, 2, 4])
fig.supxlabel(r"Shrinkage $1-\mathrm{Var}_{\rm post}/\mathrm{Var}_{\rm prior}$", fontsize=9)
fig.supylabel(r"$z$-score (posterior mean $-$ truth) / sd", fontsize=9)
fig.tight_layout()
save_figure(fig, "ch6_zscore_shrinkage")

# ---------------------------------------------------------------- corner plot of the example posterior
fiducial = data["samples_fiducial"]
widths = np.percentile(fiducial, 95, axis=1) - np.percentile(fiducial, 5, axis=1)
mean_width = np.mean(widths[:, [4, 5, 6]] / (high - low)[[4, 5, 6]], axis=1)
case = int(np.argmin(np.abs(mean_width - np.median(mean_width))))      # as in thesis_ch6_gwtc5.py
samples = fiducial[case]
truth = data["truth_fiducial"][case]
print(f"corner: test case {case}, truth {np.round(truth, 4)}")

shown = [j for j, name in enumerate(summary["params"]) if summary["sizes"]["512"]["shrinkage_median"][name] >= 0.1]
print("corner parameters:", [summary["params"][j] for j in shown])

correlation_case = np.corrcoef(samples.T)
correlation_all = np.median([np.corrcoef(s.T) for s in samples_all], axis=0)
for a_index, i in enumerate(shown):
    for j in shown[a_index + 1:]:
        print(f"  corr {summary['params'][i]:7s} {summary['params'][j]:7s}: this case {correlation_case[i, j]:+.2f}, "
              f"median over 1,764 catalogs {correlation_all[i, j]:+.2f}")


def hpd_levels(density, fractions):
    """Density thresholds enclosing the given probability fractions (highest-density regions)."""
    flat = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return [flat[np.searchsorted(cumulative, f)] for f in fractions]


k = len(shown)
fig, axes = plt.subplots(k, k, figsize=(5.6, 5.6))
for row in range(k):
    for col in range(k):
        ax = axes[row, col]
        i, j = shown[row], shown[col]
        if col > row:
            ax.axis("off")
            continue
        if row == col:
            bins = np.linspace(low[i], high[i], 21)
            ax.hist(samples[:, i], bins=bins, density=True, histtype="stepfilled", color=LIGHT_BLUE, lw=0)
            ax.hist(samples[:, i], bins=bins, density=True, histtype="step", color=DARK_BLUE, lw=0.9)
            ax.axhline(1 / (high[i] - low[i]), color="#555555", lw=0.8, ls="--")
            ax.axvline(truth[i], color="black", lw=1.0)
            ax.set_yticks([])
            ax.set_xlim(low[i], high[i])
        else:
            hist, x_edges, y_edges = np.histogram2d(samples[:, j], samples[:, i], bins=25,
                                                    range=[[low[j], high[j]], [low[i], high[i]]])
            hist = gaussian_filter(hist, 1.6)
            levels = hpd_levels(hist, [0.9, 0.5])
            x_mid = 0.5 * (x_edges[1:] + x_edges[:-1])
            y_mid = 0.5 * (y_edges[1:] + y_edges[:-1])
            ax.contourf(x_mid, y_mid, hist.T, levels=[levels[0], levels[1], hist.max() * 1.01],
                        colors=[LIGHT_BLUE, BLUE], alpha=0.9)
            ax.contour(x_mid, y_mid, hist.T, levels=levels, colors=[DARK_BLUE], linewidths=0.6)
            ax.axvline(truth[j], color="black", lw=0.7)
            ax.axhline(truth[i], color="black", lw=0.7)
            ax.plot(truth[j], truth[i], "s", color="black", markersize=2.5)
            ax.set_xlim(low[j], high[j])
            ax.set_ylim(low[i], high[i])
        ax.tick_params(labelsize=6)
        ax.locator_params(axis="x", nbins=3)
        ax.locator_params(axis="y", nbins=3)
        if row == k - 1:
            ax.set_xlabel(PARAM_LABELS[j], fontsize=9)
        else:
            ax.set_xticklabels([])
        if col == 0 and row > 0:
            ax.set_ylabel(PARAM_LABELS[i], fontsize=9)
        elif row != col:
            ax.set_yticklabels([])
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label="50% region"),
           plt.Rectangle((0, 0), 1, 1, color=LIGHT_BLUE, label="90% region"),
           plt.Line2D([], [], color="black", lw=1.0, marker="s", markersize=3, label="Truth"),
           plt.Line2D([], [], color="#555555", lw=0.8, ls="--", label="Prior")]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.95), fontsize=8)
fig.tight_layout(h_pad=0.3, w_pad=0.3)
save_figure(fig, "ch6_corner")
