"""
Thesis Chapter 5, single-point figures of the multi-physics emulator (checkpoints/cfm_v5_physics.pt), 2026-11-22.

  ch5_training         Validation loss follows training loss: the emulator does not overfit its training cells.
                       Input: logs/cfm_v5_physics.55798059.out ("Step N: loss=..., val_loss=..." every 100 steps).
  ch5_excess_feature   The emulator's excess over the noise floor comes from redshift alone, not from the masses.
                       Input: scratch_tests/results/c2st_by_feature_v5_fiducial.csv (6 fiducial test cells per channel).
  ch5_redshift_cell    The detected simulator cells have a sawtooth in redshift at the 0.1-wide shell edges, which the
                       emulator smooths over. One CE test cell: 20,000 simulator events against 100,000 emulator events.
  ch5_excess_models    (when slurm/v5_main_results.sh part A has finished) C2ST excess over the floor per physics model.

Usage:  python scripts/paper_figures/thesis_ch5.py [figure names]   (compute node: loads torch)
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, SINGLE, WIDE, COLORS

FIGURES = ["ch5_training", "ch5_excess_feature", "ch5_redshift_cell", "ch5_excess_models"]
wanted = sys.argv[1:] or FIGURES
apply_style()

# ---- training curve ----
if "ch5_training" in wanted:
    steps, train, val = [], [], []
    pattern = re.compile(r"Step (\d+): loss=([0-9.]+).*val_loss=([0-9.]+)")
    # 2026-11-29: the retrained emulator (after the redshift fix), job 55974761
    for line in open(os.environ.get("EMULATOR_LOG", "logs/cfm_v5_physics.55974761.out")):
        match = pattern.search(line)
        if match:
            steps.append(int(match.group(1)))
            train.append(float(match.group(2)))
            val.append(float(match.group(3)))
    steps = np.array(steps)
    train = np.array(train)
    val = np.array(val)
    last = steps > 0.9 * steps.max()
    print(f"training curve: {len(steps)} points to step {steps.max()}; last 10%: train {train[last].mean():.4f}, "
          f"validation {val[last].mean():.4f} +- {val[last].std():.4f}")
    # 2026-12-05 (user): same visual choices as the posterior training curve in ch6_training: linear axes, plain
    # lines, same colors and legend. The log has 4,000 entries (every 100 steps), so each line shows the median of
    # the loss in 80 bins of 5,000 steps to make the trend readable.
    edges = np.linspace(0, steps.max(), 81)
    centers = []
    train_median = []
    val_median = []
    for k in range(80):
        inside = (steps > edges[k]) & (steps <= edges[k + 1])
        if inside.any():
            centers.append((edges[k] + edges[k + 1]) / 2)
            train_median.append(np.median(train[inside]))
            val_median.append(np.median(val[inside]))
    fig, ax = plt.subplots(figsize=SINGLE)
    centers = np.array(centers) / 1e5          # steps in units of 10^5
    ax.plot(centers, train_median, "-", color="#2a78d6", label="Training loss")
    ax.plot(centers, val_median, "-", color="#555555", label="Validation loss")
    ax.set_xlabel(r"Training step ($10^5$)")
    ax.set_ylabel("Flow-matching loss")
    ax.legend(loc="upper right")
    save_figure(fig, "ch5_training")

# ---- which observable carries the excess ----
if "ch5_excess_feature" in wanted:
    by_feature = pd.read_csv("scratch_tests/results/c2st_by_feature_v5_fiducial.csv")
    sets = [("excess_all", r"$\ln\mathcal{M}$, $q$, $\ln z$"), ("excess_mchirp_q", r"$\ln\mathcal{M}$, $q$"),
            ("excess_z_only", r"$\ln z$")]
    fig, ax = plt.subplots(figsize=SINGLE)
    for row, (column, name) in enumerate(sets):
        for channel, offset in [("SMT", -0.15), ("CE", 0.15)]:
            values = by_feature.loc[by_feature["channel"] == channel, column].to_numpy()
            ax.scatter(values, np.full(len(values), row + offset), s=12, color=COLORS[channel], linewidth=0,
                       label=channel if row == 0 else None)
            ax.plot([np.median(values)] * 2, [row + offset - 0.12, row + offset + 0.12], color="black", linewidth=1.4)
            print(f"by feature {channel} {column}: median {np.median(values):.4f} ({len(values)} cells)")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([name for _, name in sets])
    ax.set_ylim(len(sets) - 0.5, -0.5)
    ax.set_xlabel("C2ST AUC excess over the noise floor")
    ax.set_ylabel("Observables used by the classifier")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save_figure(fig, "ch5_excess_feature")

# ---- the redshift sawtooth of one detected cell ----
if "ch5_redshift_cell" in wanted:
    import torch
    from models.cfm_emulator import CFMEmulator, generate_catalog
    by_feature = pd.read_csv("scratch_tests/results/c2st_by_feature_v5_fiducial.csv")
    ck = torch.load("checkpoints/cfm_v5_physics.pt", map_location="cpu", weights_only=False)
    model = CFMEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck.get("context_dim", 128)),
                        hidden_dim=int(ck.get("hidden_dim", 256)),
                        edge_net=bool(ck.get("edge_options", {}).get("edge_net", False)))
    model.load_state_dict(ck["model_state"])
    model.eval()
    table = pd.read_csv("data/v5_fiducial/hyperparam_table_encoded.csv")
    key = by_feature.loc[by_feature["channel"] == "CE", "key"].iloc[0]
    row = table[table["key"] == key].iloc[0]
    store = pd.HDFStore("data/v5_fiducial/sspc_v5_fiducial.hdf5", mode="r")
    z_data = store.select(key, columns=["z"])["z"].to_numpy()
    store.close()
    torch.manual_seed(0)
    z_emulator = generate_catalog(row[ck["lambda_cols"]].values.astype(np.float32), 100000, model, ck["normalizer"])["z"].to_numpy()
    bins = np.arange(0, 1.0001, 0.02)
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.hist(z_data, bins=bins, density=True, histtype="stepfilled", color="#d9d9d9", label="Simulator (20,000 events)")
    ax.hist(z_emulator, bins=bins, density=True, histtype="step", color="#2a78d6", linewidth=1.2, label="Emulator")
    for edge in np.arange(0.1, 1.0, 0.1):
        ax.axvline(edge, color="grey", linewidth=0.5, linestyle=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper right")
    save_figure(fig, "ch5_redshift_cell")
    print(f"redshift figure: CE cell {key}")

# ---- excess per physics model ----
if "ch5_excess_models" in wanted:
    models = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal",
              "mid_alpha", "alpha_thermal"]
    labels = {"fiducial": "Fiducial", "low_alpha": r"$\alpha_{\rm CE}=0.1$", "high_alpha": r"$\alpha_{\rm CE}=4$",
              "low_kick": "Kick multiplier 50", "high_kick": "Kick multiplier 400", "low_thermal": r"$C=3$",
              "high_thermal": r"$C=30$", "mid_alpha": r"$\alpha_{\rm CE}=2$ (held out)",
              "alpha_thermal": r"$\alpha_{\rm CE}=0.5$, $C=30$ (held out)"}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=WIDE)
    shown = []
    for k, model in enumerate(models):
        path = f"scratch_tests/results/edge_eval_v5_physics_on_{model}.csv"
        if not os.path.exists(path):
            print("missing", path)
            continue
        shown.append(model)
        cells = pd.read_csv(path)
        for channel, offset in [("SMT", -0.15), ("CE", 0.15)]:
            excess = (cells.loc[cells["channel"] == channel, "auc_emu"] - cells.loc[cells["channel"] == channel, "auc_floor"]).to_numpy()
            medians = [np.median(rng.choice(excess, len(excess))) for _ in range(2000)]
            low, high = np.percentile(medians, [2.5, 97.5])
            y = len(shown) - 1 + offset
            ax.plot([low, high], [y, y], color=COLORS[channel], linewidth=1.4)
            ax.plot(np.median(excess), y, "o", color=COLORS[channel], markersize=4,
                    label=channel if len(shown) == 1 else None)
            print(f"{model:13s} {channel}: median C2ST excess {np.median(excess):+.4f} ({low:+.4f} to {high:+.4f}), {len(excess)} cells")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([labels[m] for m in shown])
    ax.invert_yaxis()
    ax.set_xlabel("C2ST AUC excess over the noise floor (median over test cells)")
    ax.legend(loc="lower right")
    save_figure(fig, "ch5_excess_models")
