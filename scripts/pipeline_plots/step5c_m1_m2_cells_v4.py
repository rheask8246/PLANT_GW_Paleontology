"""
Step 5c for the final emulator: m1 against m2 with 60 cells that follow the data (report figures 11.4b and 11.4c).
Same method and layout as scripts/pipeline_plots/step5c_m1_m2_cells.py (report figure 11.4, E5 on v3), applied to
the v4 test cells and repeated over many parent-disjoint splits so that every number gets an error bar.

Events: results/paper/<tag>_cells.parquet (from emulator_review_run.py): every 6th test Lambda, SMT and CE,
20,000 simulator events and 20,000 emulator events per cell. The stored m1, m2 columns are raw COMPAS parent masses,
so both masses are rebuilt from the smoothed (mchirp, q) for simulator and emulator alike.

Cells: 60 k-means centres of 60,000 simulator events (weighted for the combined row), fixed for all splits.
Each split: every cell's COMPAS parents are split at random into halves A and B (no shared binary), and a random half
of the emulator events is drawn so that both comparisons face the same counting noise:
    emulator:    emulator half against simulator half B
    noise floor: simulator half A against simulator half B
Percent difference per cell = 100 (share_x / share_B - 1). Rows: SMT, CE, and both (each Lambda counts equally;
within a Lambda each channel counts in proportion to its merger rate).

Figure 1 (11.4b), plots/pipeline/step5c_m1_m2_error_<tag>.png: columns as figure 11.4, from the first split.
  1. simulator density (hexagons) with the cell borders; 2. emulator against simulator per cell;
  3. noise floor; 4. share of events in cells within a given error.
Figure 2 (11.4c), plots/pipeline/step5c_m1_m2_errorbars_<tag>.png: over N_SPLITS splits.
  left: percent difference per cell, mean and standard deviation over splits, emulator (blue) and floor (orange),
        cells ordered by m1 of their centre; the cell's share of events is printed under the axis every 5 cells.
  right: share of events in cells within x%, mean and standard deviation over splits.
Numbers: plots/pipeline/step5c_m1_m2_cells_<tag>.csv.

Usage:  python scripts/pipeline_plots/step5c_m1_m2_cells_v4.py v4_PNC
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

tag = sys.argv[1]
N_CELLS = 60
N_SPLITS = 25
ERROR_LIMIT = 20                     # colour scale: -20% to +20%
PIXELS = 500                         # resolution of the drawn cells
EXTENT = (0, 50, 0, 50)
THRESHOLDS = np.linspace(0, 30, 301)
EMULATOR_COLOUR = "#2a78d6"
FLOOR_COLOUR = "#eb6834"
out = "plots/pipeline"
rng = np.random.default_rng(0)

# one file, or the parts written by parallel jobs (CELL_PART in emulator_review_run.py, 2026-11-23)
single_file = f"results/paper/{tag}_cells.parquet"
if os.path.exists(single_file):
    events = pd.read_parquet(single_file)
else:
    part_files = sorted(glob.glob(f"results/paper/{tag}_cells_part*.parquet"))
    print("reading", len(part_files), "parts")
    events = pd.concat([pd.read_parquet(f) for f in part_files], ignore_index=True)
events["m1"] = events["mchirp"] * (1 + events["q"]) ** 0.2 / events["q"] ** 0.6
events["m2"] = events["q"] * events["m1"]
events["lam"] = events["key"].str.split("/").str[-1]


def event_weights(sample):
    """Weight of each event: its channel's share of the rate at its Lambda, spread over that cell's events."""
    cells = sample.groupby(["lam", "channel"]).agg(rate=("rate", "first"), n_events=("rate", "size")).reset_index()
    cells["share"] = cells["rate"] / cells.groupby("lam")["rate"].transform("sum")
    cells["weight"] = cells["share"] / cells["n_events"]
    return sample.merge(cells[["lam", "channel", "weight"]], on=["lam", "channel"], how="left")["weight"].to_numpy()


def share_per_cell(sample, tree):
    """Share of the (weighted) events of a sample that falls in each cell."""
    _, cell = tree.query(np.column_stack([sample["m1"], sample["m2"]]))
    sums = np.bincount(cell, weights=event_weights(sample), minlength=N_CELLS)
    return sums / sums.sum()


def one_split(simulator, emulator):
    """Halves A and B of the simulator (no shared COMPAS parent within a cell) and a random half of the emulator."""
    in_a = np.zeros(len(simulator), dtype=bool)
    for key, rows in simulator.groupby("key").indices.items():
        parents = simulator["parent_idx"].to_numpy()[rows]
        chosen = np.unique(parents)
        chosen = chosen[rng.random(len(chosen)) < 0.5]
        in_a[rows] = np.isin(parents, chosen)
    emulator_half = emulator[rng.random(len(emulator)) < 0.5]
    return simulator[in_a], simulator[~in_a], emulator_half


def within(values, share):
    return np.array([share[np.abs(values) <= x].sum() for x in THRESHOLDS])


pixel_edges = np.linspace(0, 50, PIXELS + 1)
pixel_centres = 0.5 * (pixel_edges[:-1] + pixel_edges[1:])
pixel_m1, pixel_m2 = np.meshgrid(pixel_centres, pixel_centres)

ROWS = [("SMT", ["SMT"]), ("CE", ["CE"]), ("SMT + CE", ["SMT", "CE"])]
summary = []
fig1, axes1 = plt.subplots(3, 4, figsize=(25, 17.5), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
fig2, axes2 = plt.subplots(3, 2, figsize=(22, 14), gridspec_kw={"width_ratios": [2.6, 1]})
for row, (row_name, row_channels) in enumerate(ROWS):
    part = events[events["channel"].isin(row_channels)]
    simulator = part[part["source"] == "simulator"].reset_index(drop=True)
    emulator = part[part["source"] == "emulator"].reset_index(drop=True)

    # ---- the cells, fixed for every split ----
    weights = event_weights(simulator)
    pick = rng.choice(len(simulator), size=60000, replace=False)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=4, random_state=0)
    kmeans.fit(simulator[["m1", "m2"]].to_numpy()[pick], sample_weight=weights[pick])
    centres = kmeans.cluster_centers_
    tree = cKDTree(centres)
    share_simulator = share_per_cell(simulator, tree)

    # ---- repeated splits ----
    errors = []
    floors = []
    for split in range(N_SPLITS):
        half_a, half_b, emulator_half = one_split(simulator, emulator)
        share_b = share_per_cell(half_b, tree)
        errors.append(100 * (share_per_cell(emulator_half, tree) / share_b - 1))
        floors.append(100 * (share_per_cell(half_a, tree) / share_b - 1))
    errors = np.array(errors)
    floors = np.array(floors)
    print(f"{row_name}: {N_SPLITS} splits done", flush=True)

    # ================= figure 1 (11.4b): the first split, drawn as figure 11.4 =================
    error = errors[0]
    floor = floors[0]
    _, pixel_cell = tree.query(np.column_stack([pixel_m1.ravel(), pixel_m2.ravel()]))
    pixel_cell = pixel_cell.reshape(PIXELS, PIXELS)
    occupied, _, _ = np.histogram2d(simulator["m2"], simulator["m1"], bins=[pixel_edges[::5], pixel_edges[::5]])
    occupied = np.kron(occupied > 0, np.ones((5, 5))).astype(bool)
    border = np.zeros((PIXELS, PIXELS), dtype=bool)
    border[:, 1:] |= pixel_cell[:, 1:] != pixel_cell[:, :-1]
    border[1:, :] |= pixel_cell[1:, :] != pixel_cell[:-1, :]
    border_image = np.zeros((PIXELS, PIXELS, 4))
    border_image[border & occupied] = [1, 1, 1, 0.9]

    ax = axes1[row, 0]
    hexes = ax.hexbin(simulator["m1"], simulator["m2"], C=weights, reduce_C_function=np.sum, gridsize=60,
                      extent=EXTENT, mincnt=1, cmap="viridis", norm=LogNorm())
    fig1.colorbar(hexes, ax=ax, label="summed weight per hexagon")
    ax.imshow(border_image, origin="lower", extent=EXTENT, interpolation="nearest")
    ax.set_title(f"{row_name}: simulator, with the {N_CELLS} cells", fontsize=12)

    for ax, values, title in [(axes1[row, 1], error, "emulator against simulator"),
                              (axes1[row, 2], floor, "noise floor: simulator half A against half B")]:
        image = np.where(occupied, values[pixel_cell], np.nan)
        shown = ax.imshow(image, origin="lower", extent=EXTENT, cmap="RdBu_r",
                          norm=Normalize(-ERROR_LIMIT, ERROR_LIMIT), interpolation="nearest")
        ax.imshow(border_image, origin="lower", extent=EXTENT, interpolation="nearest")
        fig1.colorbar(shown, ax=ax, label="percent difference in share of events", extend="both")
        for centre, value in zip(centres, values):
            if 0 < centre[0] < 50 and 0 < centre[1] < 50:
                ax.text(centre[0], centre[1], f"{value:+.0f}", fontsize=6.5, ha="center", va="center", color="black")
        ax.set_title(f"{row_name}: {title}", fontsize=12)

    for ax in axes1[row, :3]:
        ax.plot([0, 50], [0, 50], color="grey", linewidth=1, linestyle="--")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 50)
        ax.set_aspect("equal")
        ax.set_xlabel("m1, more massive black hole [solar masses]")
        ax.set_ylabel("m2, less massive black hole [solar masses]")

    ax = axes1[row, 3]
    ax.plot(THRESHOLDS, within(error, share_simulator), "-", color="black", linewidth=2, label="emulator against simulator")
    ax.plot(THRESHOLDS, within(floor, share_simulator), "--", color="black", linewidth=2, label="noise floor (half A against B)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.set_xlabel("error of the cell, absolute percent difference")
    ax.set_ylabel("share of all events in cells within that error")
    ax.set_title(f"{row_name}: how much of the population is within x%", fontsize=12)
    ax.legend(loc="lower right")

    # ================= figure 2 (11.4c): every split, with error bars =================
    order = np.argsort(centres[:, 0])
    x = np.arange(N_CELLS)
    ax = axes2[row, 0]
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.errorbar(x - 0.15, errors.mean(axis=0)[order], yerr=errors.std(axis=0)[order], fmt="o", ms=4,
                color=EMULATOR_COLOUR, elinewidth=1, label="emulator against simulator half B")
    ax.errorbar(x + 0.15, floors.mean(axis=0)[order], yerr=floors.std(axis=0)[order], fmt="s", ms=3.5,
                color=FLOOR_COLOUR, elinewidth=1, label="noise floor: half A against half B")
    ax.set_xticks(x[::3])
    ax.set_xticklabels([f"{centres[k, 0]:.0f}\n{centres[k, 1]:.0f}" for k in order[::3]])
    ax.set_xlim(-1, N_CELLS)
    ax.set_xlabel("cells, ordered by m1 of their center; labels: m1 (top) and m2 (bottom) of the center [solar masses]")
    ax.set_ylabel("percent difference in share of events")
    limit = 1.1 * np.max(np.abs(np.concatenate([errors.mean(axis=0) + errors.std(axis=0),
                                                errors.mean(axis=0) - errors.std(axis=0)])))
    ax.set_ylim(-max(limit, 10), max(limit, 10))
    for i, k in enumerate(order):
        if i % 5 == 0:
            ax.text(i, -max(limit, 10) * 0.93, f"{100 * share_simulator[k]:.1f}%", ha="center", fontsize=7, color="grey")
    ax.grid(alpha=0.3)
    ax.set_title(f"{row_name}: each of the {N_CELLS} cells, mean and standard deviation over {N_SPLITS} splits "
                 "(gray: the cell's share of events)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)

    ax = axes2[row, 1]
    within_emulator = np.array([within(e, share_simulator) for e in errors])
    within_floor = np.array([within(f, share_simulator) for f in floors])
    marks = np.searchsorted(THRESHOLDS, [5, 10, 15, 20, 25, 30])
    for values, colour, style, label in [(within_emulator, EMULATOR_COLOUR, "-", "emulator against simulator"),
                                         (within_floor, FLOOR_COLOUR, "--", "noise floor (half A against B)")]:
        ax.plot(THRESHOLDS, values.mean(axis=0), style, color=colour, linewidth=2, label=label)
        ax.errorbar(THRESHOLDS[marks], values.mean(axis=0)[marks], yerr=values.std(axis=0)[marks], fmt="none",
                    ecolor=colour, elinewidth=1.5, capsize=3)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.set_xlabel("error of the cell, absolute percent difference")
    ax.set_ylabel("share of all events in cells within that error")
    ax.set_title(f"{row_name}: within x%, over {N_SPLITS} splits", fontsize=12)
    ax.legend(loc="lower right")

    # ---- numbers ----
    for limit_pc in [5, 10, 20]:
        k = np.searchsorted(THRESHOLDS, limit_pc)
        summary.append({"rows": row_name, "measure": f"share of events in cells within {limit_pc}%",
                        "emulator_first_split": within_emulator[0, k], "floor_first_split": within_floor[0, k],
                        "emulator_mean": within_emulator[:, k].mean(), "emulator_sd": within_emulator[:, k].std(),
                        "floor_mean": within_floor[:, k].mean(), "floor_sd": within_floor[:, k].std()})
    mae_emulator = np.array([np.sum(share_simulator * np.abs(e)) for e in errors])
    mae_floor = np.array([np.sum(share_simulator * np.abs(f)) for f in floors])
    summary.append({"rows": row_name, "measure": "event-weighted mean absolute error (%)",
                    "emulator_first_split": mae_emulator[0], "floor_first_split": mae_floor[0],
                    "emulator_mean": mae_emulator.mean(), "emulator_sd": mae_emulator.std(),
                    "floor_mean": mae_floor.mean(), "floor_sd": mae_floor.std()})
    # cells whose mean emulator difference is outside the floor's spread by more than 2 standard deviations
    significance = (errors.mean(axis=0) - floors.mean(axis=0)) / np.sqrt(errors.var(axis=0) + floors.var(axis=0))
    flagged = np.where(np.abs(significance) > 2)[0]
    summary.append({"rows": row_name, "measure": "cells with |emulator - floor| > 2 sd (share of events)",
                    "emulator_mean": len(flagged), "floor_mean": share_simulator[flagged].sum()})
    for k in flagged[np.argsort(-np.abs(significance[flagged]))][:6]:
        summary.append({"rows": row_name, "measure": f"flagged cell at m1 {centres[k, 0]:.1f}, m2 {centres[k, 1]:.1f}, "
                                                     f"share {share_simulator[k]:.4f}",
                        "emulator_mean": errors[:, k].mean(), "emulator_sd": errors[:, k].std(),
                        "floor_mean": floors[:, k].mean(), "floor_sd": floors[:, k].std()})

fig1.suptitle(f"Final emulator ({tag}) against the simulator in the m1 - m2 plane, {N_CELLS} cells that follow the data "
              "(one parent-disjoint split).  Numbers: percent difference in the share of events per cell.  "
              "Blue: too few emulator events.  Red: too many.", fontsize=13)
fig1.tight_layout(rect=[0, 0, 1, 0.97])
fig1.savefig(f"{out}/step5c_m1_m2_error_{tag}.png", dpi=110)
fig2.suptitle(f"Final emulator ({tag}): the same {N_CELLS} cells, repeated over {N_SPLITS} parent-disjoint splits.  "
              "Error bars: standard deviation over splits.", fontsize=13)
fig2.tight_layout(rect=[0, 0, 1, 0.97])
fig2.savefig(f"{out}/step5c_m1_m2_errorbars_{tag}.png", dpi=110)

summary = pd.DataFrame(summary)
summary.to_csv(f"{out}/step5c_m1_m2_cells_{tag}.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 70)
print(summary.round(4).to_string(index=False))
