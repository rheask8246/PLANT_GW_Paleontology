"""
Explainer of the parent-disjoint split used to measure the noise floor (2026-12-05; user: "add a figure explaining the setup").

A toy cell, not data: 10 parent binaries at random positions in two observables, each with 6 kernel-smoothed events
around it (the training events are smoothed copies of COMPAS binaries, Chapter 4). Panel 1: the cell. Panel 2: the
parents are split at random into halves A and B, and every event follows its parent. Panel 3: an emulator sample E,
drawn independently. Text under the panels gives the two scores and the excess.

Usage:  python scripts/paper_figures/thesis_split_diagram.py   (login node, seconds)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure

A_COLOR = "#2a78d6"
B_COLOR = "#eb6834"
E_COLOR = "#555555"

apply_style()
rng = np.random.default_rng(3)

n_parents = 10
events_per_parent = 6
parents = rng.uniform(0.15, 0.85, size=(n_parents, 2))
events = []
owner = []
for i in range(n_parents):
    copies = parents[i] + rng.normal(0.0, 0.035, size=(events_per_parent, 2))
    events.append(copies)
    owner += [i] * events_per_parent
events = np.vstack(events)
owner = np.array(owner)

# random split of the parents, 5 to each half
order = rng.permutation(n_parents)
in_a = np.zeros(n_parents, dtype=bool)
in_a[order[:5]] = True

# emulator sample: drawn from a smooth density around the same parents
emulator = parents[rng.integers(0, n_parents, size=60)] + rng.normal(0.0, 0.06, size=(60, 2))

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.7))
titles = ["Simulator cell", "Parent-disjoint halves", "Emulator sample"]
for ax, title in zip(axes, titles):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title(title)

# 1: every parent with its smoothed copies
for i in range(n_parents):
    copies = events[owner == i]
    axes[0].scatter(copies[:, 0], copies[:, 1], s=7, color="0.35", zorder=2)
    circle = plt.Circle(parents[i], 0.085, fill=False, edgecolor="0.6", linewidth=0.7, linestyle="--")
    axes[0].add_patch(circle)
axes[0].scatter([], [], s=12, color="0.35", label="events")
axes[0].plot([], [], color="0.6", linewidth=0.7, linestyle="--", label="one parent")

# 2: events follow their parent into A or B
for i in range(n_parents):
    copies = events[owner == i]
    color = A_COLOR if in_a[i] else B_COLOR
    axes[1].scatter(copies[:, 0], copies[:, 1], s=7, color=color, zorder=2)
axes[1].scatter([], [], s=12, color=A_COLOR, label="half A")
axes[1].scatter([], [], s=12, color=B_COLOR, label="half B")


# 3: emulator sample next to half B
b_events = events[~in_a[owner]]
axes[2].scatter(b_events[:, 0], b_events[:, 1], s=7, color=B_COLOR, zorder=2)
axes[2].scatter(emulator[:, 0], emulator[:, 1], s=7, color=E_COLOR, marker="^", zorder=2)
axes[2].scatter([], [], s=12, color=B_COLOR, label="half B")
axes[2].scatter([], [], s=12, color=E_COLOR, marker="^", label="emulator E")


for ax in axes:
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, handletextpad=0.2,
              columnspacing=0.8)
fig.text(0.5, 0.08, r"noise floor $T(A, B)$,   emulator $T(E, B)$,   excess $d = T(E, B) - T(A, B)$,"
         r"   averaged over repeated random splits", ha="center", va="top", fontsize=9)
save_figure(fig, "ch5_split_setup")
