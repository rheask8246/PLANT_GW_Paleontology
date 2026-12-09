"""
Thesis appendix figures and tables (2026-11-29). No network runs; reads saved evaluation outputs.

  appC_sbc            SBC rank histograms of the final multi-physics posterior (v5_post), one panel per parameter,
                      catalogs of 64, 190 and 512 detected mergers; grey band = 99% binomial range.
                      Input: scratch_tests/results/summary_v5_posterior.json (sbc_counts, sbc_band).
  coverage table      Joint and marginal 90% coverage per training physics model and catalog size, simulator and
                      emulator catalogs, printed as LaTeX rows. Inputs: eval_v5_posterior_v5_post_N{n}.json,
                      eval_v5_posterior_v5_post_<model>_emulator_N{n}.json, ..._largeN_*.

Usage:  python scripts/paper_figures/thesis_appendix.py   (login node, seconds)
"""
import os
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, WIDE

# 2026-12-06: NETWORK (environment) picks the posterior network; v5_post_peq is the thesis network from 2026-12-06
# (measurement model v3). Large-catalog results stay those of v5_post / v5_post_largeN.
NETWORK = os.environ.get("NETWORK", "v5_post")
SUFFIX = "" if NETWORK == "v5_post" else f"_{NETWORK}"


RESULTS = "scratch_tests/results"
SIZES = ["64", "190", "512"]
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]
SHADES = {"64": "#9ecae1", "190": "#4292c6", "512": "#08306b"}

apply_style()

# ---- SBC rank histograms ----
summary = json.load(open(f"{RESULTS}/summary_v5_posterior{SUFFIX}.json"))
fig, axes = plt.subplots(3, 3, figsize=(WIDE[0], WIDE[0] * 0.8), sharex=True, sharey=True)
for k, ax in enumerate(axes.flat):
    for size in SIZES:
        entry = summary["sizes"][size]
        counts = np.array(entry["sbc_counts"][k])
        low, expected, high = entry["sbc_band"]
        bins = np.arange(len(counts) + 1)
        ax.stairs(counts, bins, baseline=None, color=SHADES[size], linewidth=1.0, label=f"{size} events")  # baseline=None: no drop to 0 at the ends
    ax.axhspan(low, high, color="#dddddd", zorder=0)
    ax.axhline(expected, color="#888888", linewidth=0.6)
    ax.set_title(PARAM_LABELS[k], fontsize=9)
    ax.set_ylim(40, 135)
for ax in axes[-1]:
    ax.set_xlabel("Rank bin of the truth")
for ax in axes[:, 0]:
    ax.set_ylabel("Catalogs")
axes[0, 0].legend(fontsize=6, loc="lower left")
fig.tight_layout()
save_figure(fig, "appC_sbc")


# ---- coverage tables (printed as LaTeX rows) ----
def joint(path, model):
    return json.load(open(path))["models"][model]["joint_coverage_at_0.9"]


print("% joint coverage, simulator / emulator catalogs, v5_post")
for model in MODELS:
    cells = []
    for size in SIZES:
        simulator = joint(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{size}.json", model)
        emulator = joint(f"{RESULTS}/eval_v5_posterior_{NETWORK}_{model}_emulator_N{size}.json", model)
        cells.append(f"{simulator:.2f} / {emulator:.2f}")
    print(model.replace("_", r"\_"), "&", " & ".join(cells), r"\\")

print("% joint coverage at large N, v5_post / v5_post_largeN")
for model in MODELS:
    cells = []
    for size in ["1024", "4096"]:
        original = joint(f"{RESULTS}/eval_v5_posterior_v5_post_N{size}.json", model)
        fine_tuned = joint(f"{RESULTS}/eval_v5_posterior_v5_post_largeN_N{size}.json", model)
        cells.append(f"{original:.2f} / {fine_tuned:.2f}")
    original = joint(f"{RESULTS}/eval_v5_posterior_v5_post_{model}_N16384.json", model)
    fine_tuned = joint(f"{RESULTS}/eval_v5_posterior_v5_post_largeN_{model}_N16384.json", model)
    cells.append(f"{original:.2f} / {fine_tuned:.2f}")
    print(model.replace("_", r"\_"), "&", " & ".join(cells), r"\\")

print("% marginal 90% coverage per parameter, simulator catalogs, all models pooled (min-max over models)")
for size in SIZES:
    models = json.load(open(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{size}.json"))["models"]
    params = list(models["fiducial"]["marginal_coverage_90"])
    cells = []
    for p in params:
        values = [models[m]["marginal_coverage_90"][p] for m in MODELS]
        cells.append(f"{min(values):.2f}--{max(values):.2f}")
    print(size, "&", " & ".join(cells), r"\\")
