"""
Two posterior figures over all simulator test catalogs (2026-12-09, user feedback on the thesis):
  - "is there another way we can show fig 6.8 and 6.9 holistically rather than for one example posterior?"
  - "do we show marginal distribution coverage plots at least in the appendix?"
No network runs; reads saved posterior samples (1,000 per catalog).

  ch6_correlations        Median posterior correlation of every parameter pair over the 1,764 simulator catalogs
                          (7 training physics models x 252 cosmic histories) at 512 detected mergers.
                          The all-catalog companion of the single-example corner plot (ch6_corner).
  app_marginal_coverage   Marginal coverage curve of each parameter: for credibility levels 0.05-0.95, the share of
                          catalogs whose truth lies inside the central interval of that level (5th-95th percentile at
                          0.9, as in scratch_tests/eval_v5_posterior.py and Table tab:app-marginal). All seven models
                          pooled (1,764 catalogs), one curve per catalog size (64, 190, 512), drawn as coverage minus
                          credibility so that small departures show. Gray band: 95% binomial range for 1,764 catalogs. The script checks its 0.9 values against the summary JSON.

Input: scratch_tests/results/eval_v5_posterior_<NETWORK>_N{64,190,512}_samples.npz, summary_v5_posterior_<NETWORK>.json.
Usage:  NETWORK=v5_post_peq .venv311/bin/python scripts/paper_figures/thesis_ch6_all_catalogs.py   (login node, seconds)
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
SIZES = [64, 190, 512]
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]
SIZE_COLORS = {64: "#a9c8ee", 190: "#2a78d6", 512: "#17386e"}

apply_style()
summary = json.load(open(f"{RESULTS}/summary_v5_posterior_{NETWORK}.json"))


def load(n):
    data = np.load(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{n}_samples.npz")
    samples = np.concatenate([data[f"samples_{m}"] for m in MODELS])     # (1764, 1000, 9)
    truth = np.concatenate([data[f"truth_{m}"] for m in MODELS])         # (1764, 9)
    return samples, truth


# ---------------------------------------------------------------- median correlation matrix at 512 events
samples, truth = load(512)
correlations = np.array([np.corrcoef(s.T) for s in samples])            # (1764, 9, 9)
median_correlation = np.median(correlations, axis=0)
print(f"{len(samples)} catalogs at 512 events")
for i in range(9):
    for j in range(i):
        if abs(median_correlation[i, j]) >= 0.2:
            low, high = np.percentile(correlations[:, i, j], [5, 95])
            print(f"  {summary['params'][j]:7s} {summary['params'][i]:7s} median {median_correlation[i, j]:+.2f}"
                  f" (5-95% over catalogs {low:+.2f} to {high:+.2f})")

shown = np.tril(np.ones((9, 9), dtype=bool), k=-1)                       # lower triangle, no diagonal
image = np.where(shown, median_correlation, np.nan)
fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
mesh = ax.imshow(image, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
for i in range(9):
    for j in range(i):
        value = median_correlation[i, j]
        color = "white" if abs(value) > 0.35 else "black"
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=7, color=color)
ax.set_xticks(range(9), PARAM_LABELS)
ax.set_yticks(range(9), PARAM_LABELS)
ax.set_xlim(-0.5, 7.5)              # last column (alpha) and first row (a) are empty in the lower triangle
ax.set_ylim(8.5, 0.5)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
bar = fig.colorbar(mesh, ax=ax, shrink=0.8)
bar.set_label("Median posterior correlation, 1,764 catalogs")
save_figure(fig, "ch6_correlations")

# ---------------------------------------------------------------- marginal coverage curves
levels = np.linspace(0.05, 0.95, 19)
band = 1.96 * np.sqrt(levels * (1 - levels) / 1764)
fig, axes = plt.subplots(3, 3, figsize=(6.3, 5.6), sharex=True, sharey=True)
for n in SIZES:
    samples, truth = load(n)
    coverage = np.zeros((len(levels), 9))
    for k, level in enumerate(levels):
        low = np.percentile(samples, 50 * (1 - level), axis=1)
        high = np.percentile(samples, 100 - 50 * (1 - level), axis=1)
        coverage[k] = np.mean((truth >= low) & (truth <= high), axis=0)
    at_90 = coverage[np.argmin(abs(levels - 0.9))]
    per_model = [summary["sizes"][str(n)]["models"][m]["marginal_coverage_90"] for m in MODELS] \
        if "models" in summary["sizes"][str(n)] else None
    print(f"N = {n}: marginal coverage at 0.9 per parameter {np.round(at_90, 3)}")
    if per_model is not None:
        pooled = [np.mean([pm[p] for pm in per_model]) for p in summary["params"]]
        print(f"         summary JSON, mean over models    {np.round(pooled, 3)}")
    for j, ax in enumerate(axes.flat):
        ax.plot(levels, coverage[:, j] - levels, color=SIZE_COLORS[n], lw=1.3, label=f"{n} events")
for j, ax in enumerate(axes.flat):
    ax.fill_between(levels, -band, band, color="#dddddd", lw=0, zorder=0)
    ax.axhline(0, color="#888888", lw=0.6, ls="--", zorder=0)
    ax.text(0.05, 0.93, PARAM_LABELS[j], transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.06, 0.06)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([-0.05, 0, 0.05])
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.supxlabel("Credibility level of the central interval", fontsize=9)
fig.supylabel("Coverage $-$ credibility level", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False)
save_figure(fig, "app_marginal_coverage")
