"""
Thesis Chapter 4, properties of the main training set (2026-11-30, user request: show the training data as it is, in the
plots of van Son et al. 2023 / GROWL tutorial 2; m1-m2 in the GROWL hexbin style). One point per figure.

  ch4_m1m2_smt_ce      The two channels occupy different parts of the mass plane (GROWL tutorial 2 style: hexagons,
                       viridis, log colour scale, 0-50 Msun, dashed equal-mass line). Replaces the Blues version made by
                       thesis_ch4_checks.py.
  ch4_m1_metallicity   Heavy black holes come only from metal-poor stars, so the mass spectrum records the metallicity
                       history: primary mass against birth metallicity, SMT | CE.
  ch4_history_spread   The cosmic history reshapes the detected population: full range over the 252 test cosmic
                       histories of the normalised m1, q and z distributions (rows SMT, CE), fiducial physics.
  ch4_physics_spread   The binary physics reshapes it too, mostly in CE: the same distributions pooled over the 252 test
                       histories, one line per training physics model.
  ch4_noise_floor      The noise floor that the emulator is measured against: AUC of a classifier separating two
                       parent-disjoint halves of a cell, against the cell's effective sample size, detected cells of the
                       seven training models and intrinsic cells of the fiducial model.

Inputs: data/v5_<model>/sspc_v5_<model>.hdf5, hyperparam_table_encoded.csv, splits.json (detected cells, rebuilt
2026-11-22); scratch_tests/results/edge_eval_v5_physics_on_<model>_splits.csv (5 splits per cell, Chapter 5 evaluation);
scratch_tests/results/edge_eval_v4_PNC_rep25_part*of6_splits.csv and data/v4/hyperparam_table_encoded.csv (intrinsic
cells, 25 splits per cell). Events in a cell are equally weighted, so no weights are used.
Usage:  sbatch slurm/thesis_ch4_properties.sh   (compute node: reads 7 x 504 cells of 20,000 events)
"""
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, DOUBLE, COLORS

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
MODEL_STYLE = {"fiducial": ("black", "-", 1.8),          # 2026-11-30b: same scheme as thesis_ch4_simulator.py
               "low_alpha": ("#2a78d6", "--", 1.1), "high_alpha": ("#2a78d6", "-", 1.1),
               "low_kick": ("#1d7a4c", "--", 1.1), "high_kick": ("#1d7a4c", "-", 1.1),
               "low_thermal": ("#eb6834", "--", 1.1), "high_thermal": ("#eb6834", "-", 1.1)}
CHANNELS = ["SMT", "CE"]
Z_SUN = 0.0142
M1_BINS = np.arange(0, 50.5, 1.0)
Q_BINS = np.linspace(0, 1, 26)
LOGZ_BINS = np.linspace(np.log10(0.005), np.log10(4), 31)

apply_style()


def test_keys(model, channel):
    table = pd.read_csv(f"data/v5_{model}/hyperparam_table_encoded.csv", usecols=["key", "channel"])
    test = table.iloc[json.load(open(f"data/v5_{model}/splits.json"))["test"]]
    return list(test.loc[test["channel"] == channel, "key"])


def read_cells(model, channel):
    """Per test cell: m1, q, log10 z, log10 Z of its 20,000 events."""
    store = pd.HDFStore(f"data/v5_{model}/sspc_v5_{model}.hdf5", mode="r")
    cells = []
    for key in test_keys(model, channel):
        cell = store.select(key, columns=["mchirp", "q", "z", "log_metallicity"])
        mchirp = cell["mchirp"].to_numpy(np.float64)
        q = cell["q"].to_numpy(np.float64)
        m1 = mchirp * q ** -0.6 * (1 + q) ** 0.2
        cells.append({"m1": m1, "m2": q * m1, "q": q, "logz": np.log10(cell["z"].to_numpy(np.float64)),
                      "logZ": cell["log_metallicity"].to_numpy(np.float64)})
    store.close()
    return cells


def density(values, bins):
    counts = np.histogram(values, bins=bins)[0]
    return counts / counts.sum() / np.diff(bins)


data = {}
for model in MODELS:
    for channel in CHANNELS:
        data[model, channel] = read_cells(model, channel)
        print(f"read {model} {channel}: {len(data[model, channel])} cells", flush=True)

# ---- m1 against m2, GROWL tutorial 2 style ----
fig, axes = plt.subplots(1, 2, figsize=DOUBLE, sharey=True)
for ax, channel in zip(axes, CHANNELS):
    m1 = np.concatenate([c["m1"] for c in data["fiducial", channel]])
    m2 = np.concatenate([c["m2"] for c in data["fiducial", channel]])
    share = np.full(len(m1), 1.0 / len(m1))
    image = ax.hexbin(m1, m2, C=share, reduce_C_function=np.sum, gridsize=60, extent=(0, 50, 0, 50), mincnt=1,
                      cmap="viridis", norm=matplotlib.colors.LogNorm(vmin=1e-6, vmax=1e-2), rasterized=True)
    ax.plot([0, 50], [0, 50], color="grey", linewidth=1, linestyle="--")
    ax.set(xlim=(0, 50), ylim=(0, 50), aspect="equal", title=channel)
    ax.set_xlabel(r"Primary mass $m_1$ [$M_\odot$]")
    print(f"{channel}: {len(m1):,} events; m1 99.9th percentile {np.percentile(m1, 99.9):.1f}; "
          f"share m1 40-44 {np.mean((m1 >= 40) & (m1 < 44)):.3f}; median q {np.median(m2 / m1):.2f}")
axes[0].set_ylabel(r"Secondary mass $m_2$ [$M_\odot$]")
colorbar = fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
colorbar.set_label("Share of events per hexagon")
save_figure(fig, "ch4_m1m2_detected_events")   # 2026-11-30b: thesis figure now from thesis_ch4_simulator.py (catalog)

# ---- primary mass against birth metallicity ----
fig, axes = plt.subplots(1, 2, figsize=DOUBLE, sharey=True)
for ax, channel in zip(axes, CHANNELS):
    m1 = np.concatenate([c["m1"] for c in data["fiducial", channel]])
    log_z_rel = np.concatenate([c["logZ"] for c in data["fiducial", channel]]) - np.log10(Z_SUN)
    share = np.full(len(m1), 1.0 / len(m1))
    image = ax.hexbin(log_z_rel, m1, C=share, reduce_C_function=np.sum, gridsize=50, extent=(-2.2, 0.35, 0, 50),
                      mincnt=1, cmap="viridis", norm=matplotlib.colors.LogNorm(vmin=1e-6, vmax=1e-2), rasterized=True)
    ax.set(xlim=(-2.2, 0.35), ylim=(0, 50), title=channel)
    ax.set_xlabel(r"Birth metallicity $\log_{10}(Z/Z_\odot)$")
    for low, high in [(-2.2, -1.5), (-1.5, -1.0), (-1.0, -0.5), (-0.5, 0.35)]:
        rows = (log_z_rel >= low) & (log_z_rel < high)
        if rows.sum() > 100:
            print(f"{channel} log Z/Zsun {low:+.1f} to {high:+.1f}: share {rows.mean():.3f}, "
                  f"m1 median {np.median(m1[rows]):.1f}, 99th pct {np.percentile(m1[rows], 99):.1f}")
axes[0].set_ylabel(r"Primary mass $m_1$ [$M_\odot$]")
colorbar = fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
colorbar.set_label("Share of events per hexagon")
save_figure(fig, "ch4_m1_metallicity_detected_events")   # 2026-11-30b: thesis figure from thesis_ch4_simulator.py

# ---- spread over cosmic histories (fiducial physics) and over physics models (pooled over histories) ----
COLUMNS = [("m1", M1_BINS, r"Primary mass $m_1$ [$M_\odot$]"), ("q", Q_BINS, r"Mass ratio $q$"),
           ("logz", LOGZ_BINS, r"Redshift $z$")]


def axis_values(name, bins):
    centres = 0.5 * (bins[1:] + bins[:-1])
    if name == "logz":
        return 10 ** centres
    return centres


fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.4), sharex="col")
for row, channel in enumerate(CHANNELS):
    for col, (name, bins, label) in enumerate(COLUMNS):
        ax = axes[row, col]
        curves = np.array([density(c[name], bins) for c in data["fiducial", channel]])
        x = axis_values(name, bins)
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=COLORS[channel], alpha=0.35, linewidth=0,
                        step="mid")
        if name == "m1":
            peak = curves.argmax(axis=1)
            print(f"{channel} m1: peak position over histories {x[peak].min():.1f}-{x[peak].max():.1f} Msun")
        if name == "logz":
            medians = [np.median(10 ** c["logz"]) for c in data["fiducial", channel]]
            print(f"{channel} z: median redshift over histories {min(medians):.2f}-{max(medians):.2f}")
            ax.set_xscale("log")
        if name == "q":
            medians = [np.median(c["q"]) for c in data["fiducial", channel]]
            print(f"{channel} q: median q over histories {min(medians):.2f}-{max(medians):.2f}")
        ax.set_yticks([])
        if row == 1:
            ax.set_xlabel(label)
    axes[row, 0].set_ylabel(f"{channel}\nProbability density")
save_figure(fig, "ch4_history_spread_band")   # 2026-11-30: thesis version now from thesis_ch4_simulator.py

fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.6), sharex="col")
for row, channel in enumerate(CHANNELS):
    for col, (name, bins, label) in enumerate(COLUMNS):
        ax = axes[row, col]
        x = axis_values(name, bins)
        for model in MODELS:
            pooled = np.concatenate([c[name] for c in data[model, channel]])
            color, style, width = MODEL_STYLE[model]
            ax.plot(x, density(pooled, bins), color=color, ls=style, lw=width, label=MODEL_LABELS[model])
            if name == "m1":
                print(f"{channel} {model}: pooled median m1 {np.median(pooled):.1f}")
            if name == "q":
                print(f"{channel} {model}: pooled median q {np.median(pooled):.2f}")
        if name == "logz":
            ax.set_xscale("log")
        ax.set_yticks([])
        if row == 1:
            ax.set_xlabel(label)
    axes[row, 0].set_ylabel(f"{channel}: probability density")
    for ax in axes[row]:
        ax.set_ylim(bottom=0)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.82, 0.5), fontsize=7.5, frameon=False)
fig.subplots_adjust(right=0.81, wspace=0.08, hspace=0.25)
save_figure(fig, "ch4_physics_spread")

# ---- noise floor against effective sample size ----
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for channel in CHANNELS:
    xs = []
    ys = []
    for model in MODELS:
        splits = pd.read_csv(f"scratch_tests/results/edge_eval_v5_physics_on_{model}_splits.csv")
        floor = splits.groupby("key")["auc_floor"].mean()
        table = pd.read_csv(f"data/v5_{model}/hyperparam_table_encoded.csv", usecols=["key", "ess"]).set_index("key")
        for key, auc in floor.items():
            if key.split("/")[1] == channel:
                xs.append(table.loc[key, "ess"])
                ys.append(auc)
    ax.scatter(xs, ys, s=7, color=COLORS[channel], linewidth=0, alpha=0.7, label=f"{channel}, detected cells")
    print(f"detected {channel}: {len(xs)} cells, mean floor AUC {np.mean(ys):.4f}, N_eff median {np.median(xs):,.0f}")
intrinsic = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(
    "scratch_tests/results/edge_eval_v4_PNC_rep25_part*of6_splits.csv"))])
floor = intrinsic.groupby("key")["auc_floor"].mean()
table = pd.read_csv("data/v4/hyperparam_table_encoded.csv", usecols=["key", "ess"]).set_index("key")
for channel, marker in [("SMT", "^"), ("CE", "s")]:
    keys = [k for k in floor.index if k.split("/")[1] == channel]
    ax.scatter(table.loc[keys, "ess"], floor[keys], s=12, marker=marker, facecolor="none", edgecolor="grey",
               linewidth=0.7, label=f"{channel}, intrinsic cells")
    print(f"intrinsic {channel}: {len(keys)} cells, mean floor AUC {floor[keys].mean():.4f}")
ax.axhline(0.5, color="black", linewidth=0.8, linestyle=":")
ax.set_xscale("log")
ax.set_xlabel(r"Effective sample size of the cell, $N_{\rm eff}$")
ax.set_ylabel("Noise-floor AUC")
ax.legend(fontsize=7, loc="upper right")
save_figure(fig, "ch4_noise_floor")
