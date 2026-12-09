"""
Thesis Chapter 4 (2026-12-04, user request): the training data in the observables the networks see, chirp mass and
mass ratio, one panel per channel. Thesis version of APS talk slide 32 (aps_dgrav_talk/scripts/talk_training_plane.py,
itself panels (e)-(f) of the PLANT ppt slide 18): same data and selection, thesis style.
Point: each formation channel has its own morphology in the training data (SMT heavier and near equal mass with a sharp
upper edge; CE lighter, reaching low mass ratios), which the emulator has to reproduce.

Data: data/v5_fiducial (fiducial physics, O4-detected events), training cells only: 1,007 cosmic histories per channel,
500 events drawn at random per cell (seed 0, as in the talk), every history counted equally.
Usage: sbatch slurm/thesis_ch4_train_plane.sh  (compute node)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

apply_style()
table = pd.read_csv("data/v5_fiducial/hyperparam_table_encoded.csv")
train = table.iloc[json.load(open("data/v5_fiducial/splits.json"))["train"]]

events = {"SMT": [], "CE": []}
rng = np.random.default_rng(0)
with pd.HDFStore("data/v5_fiducial/sspc_v5_fiducial.hdf5", mode="r") as store:
    for key, channel in zip(train.key, train.channel):
        cell = store.select(key, columns=["mchirp", "q"])
        rows = rng.choice(len(cell), 500, replace=False)
        events[channel].append(cell.iloc[rows])

fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
norm = LogNorm(1e-6, 1e-2)
for ax, channel in zip(axes, ["SMT", "CE"]):
    pooled = pd.concat(events[channel])
    share = np.full(len(pooled), 1 / len(pooled))
    image = ax.hexbin(pooled.mchirp, pooled.q, C=share, reduce_C_function=np.sum, gridsize=(60, 34), xscale="log",
                      norm=norm, cmap="viridis", mincnt=1, extent=(np.log10(2), np.log10(50), 0, 1), linewidths=0.1,
                      rasterized=True)
    inside = ((pooled.mchirp >= 2) & (pooled.mchirp <= 50)).mean()
    print(f"{channel}: {len(events[channel])} cells, {len(pooled):,} events, share inside the plot {inside:.5f}; "
          f"Mc 1/50/99%: {np.percentile(pooled.mchirp, [1, 50, 99]).round(1)}; q 1/50/99%: "
          f"{np.percentile(pooled.q, [1, 50, 99]).round(2)}; share q < 0.5: {(pooled.q < 0.5).mean():.3f}; "
          f"largest hexagon share {image.get_array().max():.2g}")
    ax.text(0.04, 0.05, channel, transform=ax.transAxes, fontsize=9)
    ax.set_xlim(2, 50)
    ax.set_ylim(0, 1)
    ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel(r"Chirp mass $\mathcal{M}$ [$M_\odot$]")
axes[0].set_ylabel(r"Mass ratio $q$")
bar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.02)
bar.set_label("Share of mergers per hexagon")
save_figure(fig, "ch4_train_plane")
