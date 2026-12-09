"""
Thesis Chapter 2, single-point figures (2026-11-22; replace the 4-panel fig_kde_illustration and fig_velocity_field).

  ch2_kernel_edge     The 1.0 Msun kernel follows the COMPAS parents everywhere except at the SMT edge at 43.8 Msun,
                      which it turns into a tail. Data: data/v4 test cells (fiducial, intrinsic); columns m1, m2 are
                      the parent masses, the event masses are rebuilt from mchirp and q.
  ch2_velocity_field  A velocity field carries samples from a Gaussian to a target distribution. Toy example, no
                      project data: the exact population-level flow-matching field for a three-component mixture
                      (same field as fig_velocity_field.py), shown at t = 0.5, with paths from t = 0 to t = 1.

Usage:  python scripts/paper_figures/thesis_ch2.py   (login node, about a minute)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, SINGLE

apply_style()

# ---- the kernel at the edge ----
table = pd.read_csv("data/v4/hyperparam_table_encoded.csv")
test = table.iloc[json.load(open("data/v4/splits.json"))["test"]]
store = pd.HDFStore("data/v4/sspc_v4.hdf5", mode="r")
parents = []
events = []
for key in test[test["channel"] == "SMT"]["key"]:
    cell = store.select(key, columns=["mchirp", "q", "m1", "m2"])
    parents.append(np.maximum(cell["m1"].to_numpy(), cell["m2"].to_numpy()))
    mchirp = cell["mchirp"].to_numpy(np.float64)
    q = cell["q"].to_numpy(np.float64)
    events.append(mchirp * q ** -0.6 * (1 + q) ** 0.2)
store.close()
parents = np.concatenate(parents)
events = np.concatenate(events)
bins = np.arange(0, 60.5, 0.5)
fig, ax = plt.subplots(figsize=SINGLE)
ax.stairs(np.histogram(parents, bins=bins)[0] / len(parents) / np.diff(bins), bins, color="#6b6a63",
          label="COMPAS parent binaries")
ax.stairs(np.histogram(events, bins=bins)[0] / len(events) / np.diff(bins), bins, color="#2a78d6",
          label=r"Events after the $1\,M_\odot$ kernel")
ax.axvline(43.8, color="grey", linewidth=0.8, linestyle=":")
ax.set_yscale("log")
ax.set_ylim(1e-6, 0.2)
ax.set_xlabel(r"Primary mass $m_1$ [$M_\odot$]")
ax.set_ylabel(r"Probability density [$M_\odot^{-1}$]")
ax.legend(loc="lower left")
save_figure(fig, "ch2_kernel_edge")
print(f"SMT test cells: {len(parents):,} events; share of events above 46 Msun: {np.mean(events > 46):.5f}, "
      f"largest event m1 {events.max():.1f}")

# ---- the velocity field ----
MEANS = np.array([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]])
SPREAD = 0.35
WEIGHTS = np.array([1 / 3, 1 / 3, 1 / 3])


def velocity(x, t):
    """Exact marginal velocity E[x1 - x0 | x_t = x] for a Gaussian base and a Gaussian-mixture target."""
    variance = (1 - t) ** 2 + (t * SPREAD) ** 2
    log_resp = []
    for mean, w in zip(MEANS, WEIGHTS):
        d = x - t * mean
        log_resp.append(np.log(w) - 0.5 * np.sum(d * d, axis=1) / variance)
    log_resp = np.array(log_resp)
    resp = np.exp(log_resp - log_resp.max(axis=0))
    resp = resp / resp.sum(axis=0)
    v = np.zeros_like(x)
    for k, mean in enumerate(MEANS):
        d = x - t * mean
        expected_x0 = (1 - t) * d / variance
        expected_x1 = mean + t * SPREAD ** 2 * d / variance
        v += resp[k][:, None] * (expected_x1 - expected_x0)
    return v


rng = np.random.default_rng(0)
start = rng.normal(size=(500, 2))
n_steps = 300
x = start.copy()
paths = [x[:14].copy()]
for step in range(n_steps):
    x = x + velocity(x, step / n_steps) / n_steps
    paths.append(x[:14].copy())
end = x
paths = np.array(paths)

grid = np.linspace(-4, 4, 15)
gx, gy = np.meshgrid(grid, grid)
grid_points = np.column_stack([gx.ravel(), gy.ravel()])
v = velocity(grid_points, 0.5)
fig, ax = plt.subplots(figsize=(4.2, 4.0))
ax.quiver(grid_points[:, 0], grid_points[:, 1], v[:, 0], v[:, 1], color="#c3c9d0", angles="xy",
          scale_units="xy", scale=4, width=0.004)
ax.scatter(start[:, 0], start[:, 1], s=3, color="#9e9e9e", label=r"Base samples, $t=0$")
ax.scatter(end[:, 0], end[:, 1], s=3, color="#2a78d6", label=r"Target samples, $t=1$")
for j in range(paths.shape[1]):
    ax.plot(paths[:, j, 0], paths[:, j, 1], color="#eb6834", linewidth=0.9)
ax.plot([], [], color="#eb6834", label="Paths")
ax.set_xlim(-4, 4)
ax.set_ylim(-4, 4)
ax.set_aspect("equal")
ax.set_xlabel(r"$x_1$")
ax.set_ylabel(r"$x_2$")
ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=0.8, markerscale=2.5)
save_figure(fig, "ch2_velocity_field")
