"""
Thesis appendix figures of where the emulator differs in the m1-m2 plane (2026-12-05).
User (2026-12-05): appendix figures broke the one-point-per-figure rule (the 3 x 4 and 3 x 2 grids of
scripts/pipeline_plots/step5c_m1_m2_cells_v4.py could not be read). This script redoes the same computation for SMT and CE
(the combined row is dropped), saves the per-region numbers, and draws two thesis-style figures, one point each:

  app_m1m2_map     where: mean percent difference per region over 25 splits, in the mass plane (SMT, CE)
  app_m1m2_regions how big against the noise floor: per region, emulator and floor mean +- sd over 25 splits (SMT, CE)

Method, unchanged from step5c_m1_m2_cells_v4.py (same seed; SMT and CE come first there, so their numbers are identical):
  events results/paper/v5_physics_cells_part*.parquet (every 6th fiducial test Lambda, 20,000 simulator and 20,000
  emulator events per cell); masses rebuilt from (mchirp, q); 60 k-means regions of 60,000 simulator events; per split,
  parent-disjoint halves A, B and a random half of the emulator events; percent difference 100 (share_x / share_B - 1).
Numbers: plots/thesis/app_m1m2_regions.npz and app_m1m2_summary.csv.

Usage (compute node, about 4 minutes):
  srun -A sdp153 -p debug -N1 -n1 -c8 --mem=32G -t 00:15:00 .venv311/bin/python -u scripts/paper_figures/thesis_app_m1m2.py
"""
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

N_CELLS = 60
N_SPLITS = 25
PIXELS = 500
EXTENT = (0, 50, 0, 50)
EMULATOR_COLOR = "#2a78d6"
FLOOR_COLOR = "#999999"
rng = np.random.default_rng(0)

part_files = sorted(glob.glob("results/paper/v5_physics_cells_part*.parquet"))
events = pd.concat([pd.read_parquet(f) for f in part_files], ignore_index=True)
events["m1"] = events["mchirp"] * (1 + events["q"]) ** 0.2 / events["q"] ** 0.6
events["m2"] = events["q"] * events["m1"]
events["lam"] = events["key"].str.split("/").str[-1]


def event_weights(sample):
    cells = sample.groupby(["lam", "channel"]).agg(rate=("rate", "first"), n_events=("rate", "size")).reset_index()
    cells["share"] = cells["rate"] / cells.groupby("lam")["rate"].transform("sum")
    cells["weight"] = cells["share"] / cells["n_events"]
    return sample.merge(cells[["lam", "channel", "weight"]], on=["lam", "channel"], how="left")["weight"].to_numpy()


def share_per_cell(sample, tree):
    _, cell = tree.query(np.column_stack([sample["m1"], sample["m2"]]))
    sums = np.bincount(cell, weights=event_weights(sample), minlength=N_CELLS)
    return sums / sums.sum()


def one_split(simulator, emulator):
    in_a = np.zeros(len(simulator), dtype=bool)
    for key, rows in simulator.groupby("key").indices.items():
        parents = simulator["parent_idx"].to_numpy()[rows]
        chosen = np.unique(parents)
        chosen = chosen[rng.random(len(chosen)) < 0.5]
        in_a[rows] = np.isin(parents, chosen)
    emulator_half = emulator[rng.random(len(emulator)) < 0.5]
    return simulator[in_a], simulator[~in_a], emulator_half


pixel_edges = np.linspace(0, 50, PIXELS + 1)
pixel_centres = 0.5 * (pixel_edges[:-1] + pixel_edges[1:])
pixel_m1, pixel_m2 = np.meshgrid(pixel_centres, pixel_centres)

results = {}
summary = []
for channel in ["SMT", "CE"]:
    part = events[events["channel"] == channel]
    simulator = part[part["source"] == "simulator"].reset_index(drop=True)
    emulator = part[part["source"] == "emulator"].reset_index(drop=True)

    weights = event_weights(simulator)
    pick = rng.choice(len(simulator), size=60000, replace=False)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=4, random_state=0)
    kmeans.fit(simulator[["m1", "m2"]].to_numpy()[pick], sample_weight=weights[pick])
    centres = kmeans.cluster_centers_
    tree = cKDTree(centres)
    share_simulator = share_per_cell(simulator, tree)

    errors = []
    floors = []
    for split in range(N_SPLITS):
        half_a, half_b, emulator_half = one_split(simulator, emulator)
        share_b = share_per_cell(half_b, tree)
        errors.append(100 * (share_per_cell(emulator_half, tree) / share_b - 1))
        floors.append(100 * (share_per_cell(half_a, tree) / share_b - 1))
    errors = np.array(errors)
    floors = np.array(floors)
    print(f"{channel}: {N_SPLITS} splits done", flush=True)

    # pixels of the plane: which region, and whether the simulator has events there
    _, pixel_cell = tree.query(np.column_stack([pixel_m1.ravel(), pixel_m2.ravel()]))
    pixel_cell = pixel_cell.reshape(PIXELS, PIXELS)
    occupied, _, _ = np.histogram2d(simulator["m2"], simulator["m1"], bins=[pixel_edges[::5], pixel_edges[::5]])
    occupied = np.kron(occupied > 0, np.ones((5, 5))).astype(bool)

    results[channel] = dict(centres=centres, share=share_simulator, errors=errors, floors=floors,
                            pixel_cell=pixel_cell, occupied=occupied)

    # summary numbers for the text: mean absolute error per region, share of events in regions within 5% and 10%
    for name, values in [("emulator", errors), ("floor", floors)]:
        mean_abs = np.mean(np.abs(values), axis=1)
        within5 = [share_simulator[np.abs(v) <= 5].sum() for v in values]
        within10 = [share_simulator[np.abs(v) <= 10].sum() for v in values]
        summary.append({"channel": channel, "comparison": name,
                        "mean_abs_percent": mean_abs.mean(), "within_5": np.mean(within5), "within_10": np.mean(within10),
                        "max_abs_mean_percent": np.max(np.abs(values.mean(axis=0)))})
    flagged = np.abs(errors.mean(axis=0)) > 2 * floors.std(axis=0)
    summary.append({"channel": channel, "comparison": "flagged regions (|mean| > 2 sd of floor)",
                    "mean_abs_percent": flagged.sum(), "within_5": share_simulator[flagged].sum(),
                    "within_10": np.nan, "max_abs_mean_percent": np.nan})

pd.DataFrame(summary).to_csv("plots/thesis/app_m1m2_summary.csv", index=False)
print(pd.DataFrame(summary).to_string(float_format=lambda v: f"{v:.3f}"))
np.savez("plots/thesis/app_m1m2_regions.npz",
         **{f"{c}_{k}": v for c, r in results.items() for k, v in r.items()})

apply_style()

# ---------------- figure 1: where in the mass plane ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), layout="constrained")
norm = Normalize(-15, 15)
for ax, channel in zip(axes, ["SMT", "CE"]):
    r = results[channel]
    mean_error = r["errors"].mean(axis=0)
    flagged = np.abs(mean_error) > 2 * r["floors"].std(axis=0)
    image = np.where(r["occupied"], mean_error[r["pixel_cell"]], np.nan)
    mesh = ax.imshow(image, origin="lower", extent=EXTENT, cmap="RdBu_r", norm=norm, interpolation="nearest")
    # region borders, and thick black borders around the flagged regions
    cell = r["pixel_cell"]
    border = np.zeros(cell.shape, dtype=bool)
    border[:, 1:] |= cell[:, 1:] != cell[:, :-1]
    border[1:, :] |= cell[1:, :] != cell[:-1, :]
    border_image = np.zeros(cell.shape + (4,))
    border_image[border & r["occupied"]] = [0.6, 0.6, 0.6, 1.0]
    ax.imshow(border_image, origin="lower", extent=EXTENT, interpolation="nearest")
    flagged_pixels = flagged[cell] & r["occupied"]
    ax.contour(pixel_centres, pixel_centres, flagged_pixels.astype(float), levels=[0.5], colors="black", linewidths=0.9)
    ax.plot([0, 50], [0, 50], color="0.4", ls="--", lw=0.8)
    limit = 50 if channel == "SMT" else 40
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal")
    ax.set_title(channel)
    ax.set_xlabel(r"Primary mass $m_1$ ($M_\odot$)")
axes[0].set_ylabel(r"Secondary mass $m_2$ ($M_\odot$)")
fig.colorbar(mesh, ax=axes, label="Emulator minus simulator share (%)", shrink=0.9, extend="both")
save_figure(fig, "app_m1m2_map")

# ---------------- figure 2: how big, against the noise floor ----------------
fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.4), layout="constrained")
for ax, channel in zip(axes, ["SMT", "CE"]):
    r = results[channel]
    order = np.argsort(r["centres"][:, 0])
    x = np.arange(N_CELLS)
    ax.errorbar(x + 0.2, r["floors"].mean(axis=0)[order], yerr=r["floors"].std(axis=0)[order], fmt="s", ms=2.5,
                color=FLOOR_COLOR, elinewidth=0.8, label="Noise floor (half A against half B)")
    ax.errorbar(x - 0.2, r["errors"].mean(axis=0)[order], yerr=r["errors"].std(axis=0)[order], fmt="o", ms=2.5,
                color=EMULATOR_COLOR, elinewidth=0.8, label="Emulator against half B")
    ax.axhline(0, color="0.3", lw=0.6)
    ticks = x[::6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{r['centres'][order][i, 0]:.0f}" for i in ticks])
    ax.set_xlim(-1, N_CELLS)
    ax.set_ylabel("Difference in share (%)")
    ax.set_title(channel)
axes[1].set_xlabel(r"Region, ordered by the primary mass of its center ($M_\odot$)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="outside upper center", ncol=2)
save_figure(fig, "app_m1m2_regions")
