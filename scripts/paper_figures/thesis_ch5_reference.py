"""
Thesis Chapter 5 (2026-11-30, user feedback: every number needs a figure or table): thesis-style versions of the paper
figures emulator_edges and emulator_lowmu0 (fig_emulator_where.py, fig_emulator_lowmu0.py) for the single-physics
reference emulator cfm_v4_PNC. Reads only saved evaluation CSVs.

  ch5_reference_edges   The reference emulator reproduces the population edges: emulator share / simulator share in
                        the edge mass ranges, pooled over the 42 test cells per channel, with counting errors.
                        Input: scratch_tests/results/edge_eval_v4_PNC_rep25_shares.csv.
  ch5_reference_lowmu0  Its only systematic error is at the lowest metallicities: C2ST AUC excess per test cell with
                        mu0 < 0.005 (17 per channel), mean of 25 parent-disjoint splits, bar = overlap-corrected
                        standard error. Input: scratch_tests/results/edge_eval_v4_PNC_lowmu0_rep25.csv, data/v4 table.

Usage:  .venv311/bin/python scripts/paper_figures/thesis_ch5_reference.py   (login node, seconds)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, COLORS

apply_style()

# ---- edges ----
shares = pd.read_csv("scratch_tests/results/edge_eval_v4_PNC_rep25_shares.csv")
shares = shares[shares["event_count"] > 0].reset_index(drop=True)
ratio = shares["emu_count"] / shares["emu_total"] / (shares["event_count"] / shares["event_total"])
error = ratio * np.sqrt(1 / shares["event_count"] + 1 / shares["emu_count"].clip(lower=1))
labels = []
for row in shares.itertuples():
    mass = "m_1" if row.mass == "m1" else "m_2"
    labels.append(f"{row.channel}, ${mass}$ = {row.range}")
fig, ax = plt.subplots(figsize=(4.8, 3.0))
colors = [COLORS[row.channel] for row in shares.itertuples()]
for i in range(len(shares)):
    ax.errorbar(i, ratio[i], yerr=error[i], fmt="o", ms=4, color=colors[i], elinewidth=0.9, capsize=0)
    ax.text(i, 0.42, f"{shares['event_count'][i]:,}", ha="center", fontsize=6, color="grey")
ax.axhline(1, color="black", lw=0.6)
ax.set_xticks(np.arange(len(shares)))
ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_ylim(0.35, 1.6)
ax.set_ylabel("Emulator share / simulator share")
print(shares[["channel", "mass", "range", "event_count"]].assign(ratio=ratio.round(3), error=error.round(3)).to_string(index=False))
save_figure(fig, "ch5_reference_edges")

# ---- lowest metallicities ----
cells = pd.read_csv("scratch_tests/results/edge_eval_v4_PNC_lowmu0_rep25.csv")
table = pd.read_csv("data/v4/hyperparam_table_encoded.csv")[["key", "mu0"]]
cells = cells.merge(table, on="key", how="left")
BREAK = 0.0023
fig, ax = plt.subplots(figsize=(4.8, 3.0))
for channel, offset in [("SMT", 0.985), ("CE", 1.015)]:
    group = cells[cells["channel"] == channel]
    ax.errorbar(group["mu0"] * offset, group["auc_excess"], yerr=group["auc_se_corrected"], fmt="o", ms=4,
                color=COLORS[channel], elinewidth=0.7, capsize=0, label=channel)
ax.axhline(0, color="black", lw=0.6)
ax.axvline(BREAK, color="grey", lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xticks([0.001, 0.002, 0.003, 0.005])
ax.set_xticklabels(["0.001", "0.002", "0.003", "0.005"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r"$\mu_0$ of the test cosmic history")
ax.set_ylabel("C2ST AUC excess over the noise floor")
ax.legend(loc="upper right")
below = cells.loc[cells["mu0"] < BREAK, "auc_excess"]
above = cells.loc[cells["mu0"] >= BREAK, "auc_excess"]
print(f"below {BREAK}: {len(below)} cells, {int((below > 0).sum())} positive, median {below.median():+.4f}")
print(f"above {BREAK}: {len(above)} cells, {int((above > 0).sum())} positive, median {above.median():+.4f}")
save_figure(fig, "ch5_reference_lowmu0")
