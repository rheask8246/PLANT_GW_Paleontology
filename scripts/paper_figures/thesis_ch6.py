"""
Thesis Chapter 6, single-point figures of the multi-physics posterior (checkpoints/v5_post), 2026-11-22.
No network runs; reads scratch_tests/results.

  ch6_coverage           Calibrated for every training physics model and catalog size, on simulator and emulator
                         catalogs alike (joint 90% coverage; binomial band for 252 catalogs).
                         Inputs: eval_v5_posterior_v5_post_N{n}.json, ..._<model>_emulator_N{n}.json.
  ch6_robustness         Coverage stays calibrated for physics near the training models and breaks far outside them.
                         Inputs: eval_v5_posterior_v5_post_heldout_N{n}.json, ..._no_high_alpha_N{n}.json.
  ch6_misspecification   The misspecification test flags every badly calibrated held-out model, but also the outer
                         training models. Input: misspecification_v5_v5_post_N190.json.
  ch6_tarp               The joint posterior is calibrated (TARP). Input: summary_v5_posterior.json.
  ch6_shrinkage          What a catalog constrains, per parameter and catalog size. Input: summary_v5_posterior.json.

Usage:  python scripts/paper_figures/thesis_ch6.py   (login node, seconds)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, SINGLE, WIDE

import os
# RESULTS (environment): folder of the evaluation outputs; scratch_tests/results/v5_zbug holds those of the
# networks trained before the redshift fix (2026-11-22)
RESULTS = os.environ.get("RESULTS", "scratch_tests/results")

# 2026-12-06: NETWORK (environment) picks the posterior network; v5_post_peq is the thesis network from 2026-12-06
# (measurement model v3). Large-catalog results stay those of v5_post / v5_post_largeN.
NETWORK = os.environ.get("NETWORK", "v5_post")
SUFFIX = "" if NETWORK == "v5_post" else f"_{NETWORK}"
SIZES = [64, 190, 512]
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
N_TEST = 252
BAND = 1.96 * np.sqrt(0.9 * 0.1 / N_TEST)
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]

apply_style()


def add_band(ax, x_low, x_high):
    ax.axhspan(0.9 - BAND, 0.9 + BAND, color="grey", alpha=0.15, linewidth=0)
    ax.axhline(0.9, color="grey", linewidth=0.8)
    ax.set_xlim(x_low, x_high)


# ---- calibration across training models: simulator and emulator catalogs ----
fig, ax = plt.subplots(figsize=SINGLE)
offsets = np.linspace(-0.12, 0.12, len(MODELS))
for k, n in enumerate(SIZES):
    simulator = json.load(open(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{n}.json"))["models"]
    for j, model in enumerate(MODELS):
        emulated = json.load(open(f"{RESULTS}/eval_v5_posterior_{NETWORK}_{model}_emulator_N{n}.json"))["models"][model]
        x = k + offsets[j]
        ax.plot(x - 0.02, simulator[model]["joint_coverage_at_0.9"], "o", color="#2a78d6", markersize=4,
                label="Simulator catalogs" if (k == 0 and j == 0) else None)
        ax.plot(x + 0.02, emulated["joint_coverage_at_0.9"], "o", markerfacecolor="none", color="#555555",
                markersize=4, label="Emulator catalogs" if (k == 0 and j == 0) else None)
add_band(ax, -0.5, len(SIZES) - 0.5)
ax.set_xticks(range(len(SIZES)))
ax.set_xticklabels([str(n) for n in SIZES])
ax.set_ylim(0.75, 1.0)
ax.set_xlabel("Detected mergers per catalog")
ax.set_ylabel("Joint coverage of the 90% region")
ax.legend(loc="lower right")
save_figure(fig, "ch6_coverage")

# 2026-12-06: held-out physics figures exist only for v5_post (removed from the thesis on 2026-12-04)
if NETWORK == "v5_post":
    # ---- robustness: held-out and left-out physics ----
    series = {
        # 2026-11-30: leave-one-out series removed (its network predates the current data; thesis shows current results only)
        r"$\alpha_{\rm CE}=0.5$, $C=30$": ("heldout", "alpha_thermal", "#4292c6", "--"),
        "No black-hole kicks": ("heldout", "no_bh_kick", "#08306b", "--"),
        r"$\alpha_{\rm CE}=2$": ("heldout", "mid_alpha", "#eb6834", "-"),
        "Fixed accretion fraction": ("heldout", "fixed_beta", "#c0392b", "-"),
        "Public run, older COMPAS": ("heldout", "zenodo_A", "#7f1d1d", "--"),
    }
    fig, ax = plt.subplots(figsize=WIDE)
    for label, (tag, model, color, style) in series.items():
        values = []
        for n in SIZES:
            # 2026-11-29: the leave-one-out network exists only from before the redshift fix (LOO_RESULTS, marked * in the legend)
            folder = os.environ.get("LOO_RESULTS", "scratch_tests/results/v5_zbug") if tag == "no_high_alpha" else RESULTS
            values.append(json.load(open(f"{folder}/eval_v5_posterior_{NETWORK}_{tag}_N{n}.json"))["models"][model]["joint_coverage_at_0.9"])
        ax.plot(range(len(SIZES)), values, style, marker="o", markersize=3.5, color=color, label=label)
    add_band(ax, -0.2, len(SIZES) - 0.8)
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Detected mergers per catalog")
    ax.set_ylabel("Joint coverage of the 90% region")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save_figure(fig, "ch6_robustness")

    # ---- misspecification test ----
    test = json.load(open(f"{RESULTS}/misspecification_v5_v5_post_N190.json"))
    names = {"fiducial": "Fiducial", "low_alpha": r"$\alpha_{\rm CE}=0.1$", "high_alpha": r"$\alpha_{\rm CE}=4$",
             "low_kick": "Kick multiplier 50", "high_kick": "Kick multiplier 400", "low_thermal": r"$C=3$",
             "high_thermal": r"$C=30$", "alpha_thermal": r"$\alpha_{\rm CE}=0.5$, $C=30$", "no_bh_kick": "No black-hole kicks",
             "mid_alpha": r"$\alpha_{\rm CE}=2$", "fixed_beta": "Fixed accretion fraction", "zenodo_A": "Public run, older COMPAS"}
    heldout_coverage = json.load(open(f"{RESULTS}/eval_v5_posterior_{NETWORK}_heldout_N190.json"))["models"]
    rows = []
    for model, values in test["control"].items():
        rows.append((names[model], values["mmd_over_baseline"], values["pvalue"], "Training model (control)"))
    for model, values in test["heldout"].items():
        calibrated = heldout_coverage[model]["joint_coverage_at_0.9"] >= 0.9 - BAND
        kind = "Held out, calibrated" if calibrated else "Held out, not calibrated"
        rows.append((names[model], values["mmd_over_baseline"], values["pvalue"], kind))
    colors = {"Training model (control)": "#9e9e9e", "Held out, calibrated": "#2a78d6", "Held out, not calibrated": "#c0392b"}
    fig, ax = plt.subplots(figsize=WIDE)
    for k, (name, ratio, pvalue, kind) in enumerate(rows):
        marker = "o" if pvalue < 0.05 else "o"
        face = colors[kind] if pvalue < 0.05 else "none"
        ax.plot(ratio, k, marker, color=colors[kind], markerfacecolor=face, markersize=5)
    for kind, color in colors.items():
        ax.plot([], [], "o", color=color, label=kind)
    ax.plot([], [], "o", color="black", markerfacecolor="none", label=r"Not flagged ($p\geq0.05$)")
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("MMD of catalog summaries / baseline")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save_figure(fig, "ch6_misspecification")

# ---- TARP ----
summary = json.load(open(f"{RESULTS}/summary_v5_posterior{SUFFIX}.json"))
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.plot([0, 1], [0, 1], color="grey", linewidth=0.8)
for n, color in zip(SIZES, ["#9ecae1", "#4292c6", "#08306b"]):
    entry = summary["sizes"][str(n)]
    ax.plot(entry["tarp_levels"], entry["tarp_ecp"], color=color, label=f"{n} mergers")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xlabel("Credibility level")
ax.set_ylabel("Expected coverage")
ax.legend(loc="upper left")
save_figure(fig, "ch6_tarp")

# ---- shrinkage ----
fig, ax = plt.subplots(figsize=WIDE)
width = 0.26
x = np.arange(len(PARAM_LABELS))
for k, (n, color) in enumerate(zip(SIZES, ["#9ecae1", "#4292c6", "#08306b"])):
    values = [summary["sizes"][str(n)]["shrinkage_median"][p] for p in summary["params"]]
    ax.bar(x + (k - 1) * width, values, width=width, color=color, label=f"{n} mergers")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(PARAM_LABELS)
ax.set_ylabel(r"Shrinkage $1-\mathrm{Var}_{\rm post}/\mathrm{Var}_{\rm prior}$")
ax.legend(loc="upper left")
save_figure(fig, "ch6_shrinkage")

# ---- training curve of the posterior network (2026-11-23) ----
# POSTERIOR_LOG (environment): training log of the network; the log prints every 5th epoch and every new best.
import re


# 2026-11-29: the final network trained in two stages: constant learning rate (job 55974762, kept at epoch 256), then
# 120 epochs with a cosine-decaying rate from that network (job 56111571). POSTERIOR_LOGS = "log:offset:last,..."
log_specs = os.environ.get("POSTERIOR_LOGS", "logs/v5_post.55974762.out:0:256,logs/v5_post_final.56111571.out:256:9999")
epochs, train_nll, val_nll = [], [], []
stage_starts = []
for spec in log_specs.split(","):
    log_path, offset, last = spec.split(":")
    stage_starts.append(int(offset))
    for line in open(log_path):
        match = re.search(r"epoch\s+(\d+)\s+train_nll\s+(-?[0-9.]+)\s+val_nll\s+(-?[0-9.]+)", line)
        if match and int(match.group(1)) <= int(last):
            epochs.append(int(match.group(1)) + int(offset))
            train_nll.append(float(match.group(2)))
            val_nll.append(float(match.group(3)))
best = epochs[int(np.argmin(val_nll))]
print(f"posterior training curve: {len(epochs)} logged epochs, last {epochs[-1]}, best validation at epoch {best}")
fig, ax = plt.subplots(figsize=SINGLE)
ax.plot(epochs, train_nll, "-", color="#2a78d6", label="Training loss")
ax.plot(epochs, val_nll, "-", color="#555555", label="Validation loss")
ax.axvline(best, color="grey", linewidth=0.8, linestyle=":")
for start in stage_starts[1:]:
    ax.axvline(start, color="#eb6834", linewidth=0.8, linestyle="--")
ax.set_xlabel("Epoch")
ax.set_ylabel(r"Negative log posterior density")
ax.legend(loc="upper right")
save_figure(fig, "ch6_training")
