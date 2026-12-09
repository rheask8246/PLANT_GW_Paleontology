"""
Two thesis tables redrawn as figures (2026-12-06, user: tables with numerical conclusions may read better as plots).
No network runs; reads saved results.

  ch5_emulator_per_model  The emulator is at the noise floor in SMT and slightly above it in CE, for every training
                          physics model, and far below the nearest-cell baseline (was Table tab:emu-results).
                          Inputs: scratch_tests/results/edge_eval_v5_physics_on_<model>_summary_repeated.csv,
                          edge_eval_v5_baseline_nearest_summary_repeated.csv (fiducial cells).
  ch6_large_n             The network trained on 16-512 events loses calibration above 1,024 events; fine-tuning on
                          16-16,384 events restores it (was Table tab:post-large-n).
                          Inputs: scratch_tests/results/eval_v5_posterior_v5_post[_largeN]_N<n>.json,
                          ..._<model>_N16384.json; single-physics reference: plots/pipeline/
                          step7b_coverage_by_channel_N<n>_v4_post.json, scratch_tests/results/posterior_large_n_v4_post_N<n>.json.

Usage:  python scripts/paper_figures/thesis_tables_as_plots.py   (login node, seconds)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, COLORS, DOUBLE, SINGLE

apply_style()
RESULTS = "scratch_tests/results"
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
MODEL_LABELS = ["Fiducial", r"$\alpha_{\rm CE}=0.1$", r"$\alpha_{\rm CE}=4$", "Kick 50", "Kick 400", r"$C=3$", r"$C=30$"]


# ---------------- emulator excess per physics model ----------------
def summary(path, channel, test):
    table = pd.read_csv(path)
    row = table[(table["channel"] == channel) & (table["test"] == test)].iloc[0]
    return row


fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2))
tests = [("C2ST AUC", "C2ST AUC excess over the noise floor"), ("PQMass chi2", r"PQMass $\chi^2$ excess over the noise floor")]
for ax, (test, ylabel) in zip(axes, tests):
    for channel, shift, marker in [("SMT", -0.12, "o"), ("CE", 0.12, "s")]:
        x = np.arange(len(MODELS)) + shift
        medians = []
        lows = []
        highs = []
        for model in MODELS:
            row = summary(f"{RESULTS}/edge_eval_v5_physics_on_{model}_summary_repeated.csv", channel, test)
            medians.append(row["median_excess"])
            lows.append(row["low"])
            highs.append(row["high"])
        medians = np.array(medians)
        errors = [medians - np.array(lows), np.array(highs) - medians]
        ax.errorbar(x, medians, yerr=errors, fmt=marker, color=COLORS[channel], markersize=4, capsize=2,
                    linewidth=1.0, label=f"Emulator, {channel}")
        # bad reference: the nearest training cell, no emulator (fiducial cells)
        nearest = summary(f"{RESULTS}/edge_eval_v5_baseline_nearest_summary_repeated.csv", channel, test)
        ax.axhline(nearest["median_excess"], color=COLORS[channel], linestyle="--", linewidth=0.9,
                   label=f"Nearest training cell, {channel}")
    # uncertainty of one cell's excess (fiducial SMT, corrected standard error)
    single_cell = summary(f"{RESULTS}/edge_eval_v5_physics_on_fiducial_summary_repeated.csv", "SMT", test)["median_se_corrected"]
    ax.axhspan(-single_cell, single_cell, color="grey", alpha=0.15, linewidth=0, label="Single-cell uncertainty")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODEL_LABELS, fontsize=8, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylabel)
axes[0].set_ylim(-0.012, 0.032)
axes[1].set_ylim(-18, 50)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
fig.tight_layout()
save_figure(fig, "ch5_emulator_per_model")


# ---------------- coverage at large catalog sizes ----------------
def coverage(path, model):
    return json.load(open(path))["models"][model]["joint_coverage_at_0.9"]


original = {}
for n in [64, 190, 512, 1024, 4096]:
    original[n] = [coverage(f"{RESULTS}/eval_v5_posterior_v5_post_N{n}.json", m) for m in MODELS]
original[16384] = [coverage(f"{RESULTS}/eval_v5_posterior_v5_post_{m}_N16384.json", m) for m in MODELS]
fine_tuned = {}
for n in [1024, 4096]:
    fine_tuned[n] = [coverage(f"{RESULTS}/eval_v5_posterior_v5_post_largeN_N{n}.json", m) for m in MODELS]
fine_tuned[16384] = [coverage(f"{RESULTS}/eval_v5_posterior_v5_post_largeN_{m}_N16384.json", m) for m in MODELS]
reference_direct = {n: json.load(open(f"plots/pipeline/step7b_coverage_by_channel_N{n}_v4_post.json"))["mixed"]["joint_coverage_at_0.9"]
                    for n in [1024, 4096]}
reference_chunks = {n: json.load(open(f"{RESULTS}/posterior_large_n_v4_post_N{n}.json"))["joint_coverage_at_0.9"]
                    for n in [1024, 4096, 16384]}
for name, values in [("trained on 16-512", original), ("fine-tuned", fine_tuned)]:
    print(name, {n: (round(min(v), 2), round(max(v), 2)) for n, v in values.items()})
print("reference direct", reference_direct, "chunks", reference_chunks)

band = 1.96 * np.sqrt(0.9 * 0.1 / 252)
fig, ax = plt.subplots(figsize=(6.3, 3.4))
ax.axvspan(16, 512, color="grey", alpha=0.08, linewidth=0)
ax.text(90, 0.03, "Training range of the\noriginal network", ha="center", fontsize=8, color="grey")
ax.axhspan(0.9 - band, 0.9 + band, color="grey", alpha=0.2, linewidth=0)
ax.axhline(0.9, color="grey", linewidth=0.8)
# range over the seven training physics models, drawn as a vertical bar; small horizontal offsets keep bars apart
for values, factor, color, label in [(original, 0.94, COLORS["SMT"], "Multi-physics network, trained on 16–512 events"),
                                     (fine_tuned, 1.06, "black", "Multi-physics network, fine-tuned on 16–16,384 events")]:
    sizes = sorted(values)
    for k, n in enumerate(sizes):
        ax.plot([n * factor, n * factor], [min(values[n]), max(values[n])], color=color, linewidth=3.0,
                solid_capstyle="butt", label=label if k == 0 else None)
sizes = sorted(reference_direct)
ax.plot(sizes, [reference_direct[n] for n in sizes], "o--", color="#777777", markersize=4, linewidth=1.0,
        label="Single-physics reference, all events at once")
sizes = sorted(reference_chunks)
ax.plot(sizes, [reference_chunks[n] for n in sizes], "s:", color="#777777", markersize=4, linewidth=1.0,
        label="Single-physics reference, product of 1,024-event chunks")
ax.set_xscale("log")
ax.set_xticks([64, 190, 512, 1024, 4096, 16384])
ax.set_xticklabels(["64", "190", "512", "1,024", "4,096", "16,384"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(14, 26000)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Detected mergers per catalog")
ax.set_ylabel("Joint coverage of the 90% region")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.1), fontsize=7.5)
save_figure(fig, "ch6_large_n")
