"""
Thesis Chapter 4, single-point figures of the COMPAS campaign (2026-11-22; replaces the 8-panel campaign figure,
scripts/paper_figures/fig_campaign.py, whose loaders this reuses). Every metallicity counts equally; no cosmic history.

  ch4_yield_metallicity  The merger yield falls with metallicity in both channels, for all seven training models and van Son's
                         (two panels, SMT | CE; ch4_yield_models merged in 2026-11-23).
  ch4_primary_mass       SMT primaries pile up and stop at 43.8 Msun; CE primaries stop lower; van Son's cut-off is higher.
  ch4_mass_ratio         Our mass ratios lack van Son's broad population at q = 0.2-0.5.

Usage:  python scripts/paper_figures/thesis_ch4_campaign.py   (login node, a few minutes)
"""
import sys
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/pipeline_plots")
sys.path.insert(0, "scripts/paper_figures")
from reference_data import load_van_son_bbh
from thesis_style import apply_style, save_figure, SINGLE, DOUBLE, COLORS

generator = import_module("00_sspc_data_generation")

Z_SUN = 0.0142
CHANNELS = ["SMT", "CE"]
TRAINING_MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
MODEL_LABELS = {
    "fiducial": r"Fiducial",
    "low_alpha": r"$\alpha_{\rm CE}=0.1$",
    "high_alpha": r"$\alpha_{\rm CE}=4$",
    "low_kick": r"Kick multiplier 50",
    "high_kick": r"Kick multiplier 400",
    "low_thermal": r"$C=3$",
    "high_thermal": r"$C=30$",
}


def load_ours(model):
    sim = generator.load_bps(Path(f"data/own_compas_v2/bps_output_{model}.h5"))
    sim = sim[sim["channel"].isin(CHANNELS)].copy()
    sim["m1"] = np.maximum(sim["dco_mass_1"], sim["dco_mass_2"])
    sim["m2"] = np.minimum(sim["dco_mass_1"], sim["dco_mass_2"])
    add_columns(sim)
    return sim


def add_columns(sim):
    sim["q"] = sim["m2"] / sim["m1"]
    sim["efficiency"] = sim["formation_efficiency_per_solar_mass"]


def efficiency_against_metallicity(sim, rows):
    # Efficiency of a metallicity bin = mergers formed there / star-forming mass in that bin.
    # Both simulations are flat in log metallicity, so a bin holding a fraction f of the log range holds f of the mass.
    log_z = np.log10(sim["metallicity"].to_numpy())
    edges = np.linspace(log_z.min(), log_z.max(), 21)
    fraction_of_range = np.diff(edges) / (edges[-1] - edges[0])
    centres = 0.5 * (edges[1:] + edges[:-1])
    summed = np.histogram(log_z[rows], bins=edges, weights=sim["efficiency"].to_numpy()[rows])[0]
    return centres - np.log10(Z_SUN), summed / fraction_of_range


apply_style()
ours = load_ours("fiducial")
van_son = load_van_son_bbh()
van_son = van_son[van_son["channel"].isin(CHANNELS)].copy()
add_columns(van_son)

# ---- the yield falls with metallicity: seven training models (band), fiducial, van Son; one panel per channel ----
# (2026-11-23: merges the former ch4_yield_metallicity and ch4_yield_models figures, user request)
models = {"fiducial": ours}
for model in TRAINING_MODELS[1:]:
    models[model] = load_ours(model)

fig, axes = plt.subplots(1, 2, figsize=DOUBLE, sharey=True)
for ax, channel in zip(axes, CHANNELS):
    curves = []
    for model in TRAINING_MODELS:
        sim = models[model]
        rows = (sim["channel"] == channel).to_numpy()
        x, y = efficiency_against_metallicity(sim, rows)
        curves.append(y)
    curves = np.array(curves)
    ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=COLORS["SMT"], alpha=0.3, linewidth=0,
                    label="Seven training models")
    ax.plot(x, curves[0], color="black", linewidth=1.4, label="Fiducial")
    rows = (van_son["channel"] == channel).to_numpy()
    x, y = efficiency_against_metallicity(van_son, rows)
    ax.plot(x, y, "--", color=COLORS["van Son"], linewidth=1.4, label="van Son et al. (2023)")
    ax.set_yscale("log")
    ax.set_title(channel)
    ax.set_xlabel(r"Birth metallicity $\log_{10}(Z/Z_\odot)$")
axes[0].set_ylabel(r"Merging BBHs per $M_\odot$ formed")
axes[0].legend(loc="lower left")
save_figure(fig, "ch4_yield_metallicity")

# ---- primary mass: the pile-up and cut-off ----
bins = np.arange(0, 60.5, 1.0)
total = ours["efficiency"].sum()
fig, ax = plt.subplots(figsize=SINGLE)
for channel in CHANNELS:
    part = ours[ours["channel"] == channel]
    density = np.histogram(part["m1"], bins=bins, weights=part["efficiency"])[0] / total / np.diff(bins)
    ax.stairs(density, bins, color=COLORS[channel], label=f"{channel}, this work")
density = np.histogram(van_son["m1"], bins=bins, weights=van_son["efficiency"])[0] / van_son["efficiency"].sum() / np.diff(bins)
ax.stairs(density, bins, color=COLORS["van Son"], linestyle="--", label="SMT + CE, van Son et al. (2023)")
ax.axvline(43.8, color="grey", linewidth=0.8, linestyle=":")
ax.text(43.3, 0.2, r"$43.8\,M_\odot$", rotation=90, ha="right", va="top", fontsize=8.5, color="grey")
ax.set_yscale("log")
ax.set_ylim(1e-5, 0.3)
ax.set_xlabel(r"Primary mass $m_1$ [$M_\odot$]")
ax.set_ylabel("Probability density")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02))
save_figure(fig, "ch4_primary_mass")

# ---- mass ratio: the missing unequal-mass population ----
bins = np.linspace(0, 1, 41)
fig, ax = plt.subplots(figsize=SINGLE)
ax.hist(ours["q"], bins=bins, weights=ours["efficiency"], density=True, histtype="step", color="black",
        linewidth=1.4, label="SMT + CE, this work")
ax.hist(van_son["q"], bins=bins, weights=van_son["efficiency"], density=True, histtype="step",
        color=COLORS["van Son"], linestyle="--", linewidth=1.4, label="SMT + CE, van Son et al. (2023)")
ax.axvspan(0.2, 0.5, color="grey", alpha=0.12, linewidth=0)
ax.set_xlabel(r"Mass ratio $q=m_2/m_1$")
ax.set_ylabel("Probability density")
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.72))
save_figure(fig, "ch4_mass_ratio")
