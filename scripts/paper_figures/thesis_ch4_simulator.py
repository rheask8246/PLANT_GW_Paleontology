"""
Thesis Chapter 4 (2026-11-30, user: "look more at the GROWL tutorials to see other plots to show for the simulator
data"; "Figure 4.6 looks strange, fix it"). The standard plots of GROWL tutorials 2 and 3 for our campaign, plus the
redrawn cosmic-history figure. One point per figure.

  ch4_yield_models      Formation efficiency against birth metallicity (GROWL tutorial 3, 1.4), seven training models,
                        SMT | CE. Point: the yield falls with metallicity; the physics changes mostly CE.
                        Input: data/own_compas_v2/bps_output_<model>.h5 (merging BBHs, formation efficiencies).
  ch4_delay_time        Delay-time distribution weighted by formation efficiency (GROWL tutorial 2, exercise 2),
                        seven training models, SMT | CE. Point: delay times span 10 Myr to the age of the Universe.
  ch4_rate_redshift     Merger rate density R(z) (GROWL tutorial 3 headline plot 1), intrinsic cells of the fiducial
                        model, one curve per test cosmic history coloured by the share of its mergers born below
                        0.1 Zsun, SMT | CE. R(z) = (cell rate per observer year) x p(z) x (1+z) / (dV_c/dz), with
                        p(z) the event redshift density of the cell (Planck18). Input: data/v4 (intrinsic cells).
  ch4_rate_m1           dR/dm1 averaged over z < 0.5 (GROWL tutorial 3 headline plot 2 uses z = 0.2; the intrinsic
                        cells hold only ~1% of events at z = 0.1-0.3, ~2-3% below 0.5), same cells and colouring.
  ch4_history_spread    (replaces the min-max band version of thesis_ch4_properties.py) normalized m1, q, z of the
                        detected cells of the fiducial model, one curve per test history, same colouring.

Usage:  sbatch slurm/thesis_ch4_simulator.sh   (compute node)
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from matplotlib import colors as mcolors
from matplotlib.collections import LineCollection
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, DOUBLE, COLORS

generator = import_module("00_sspc_data_generation")

Z_SUN = 0.0142
CHANNELS = ["SMT", "CE"]
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
MODEL_LABELS = {"fiducial": "Fiducial", "low_alpha": r"$\alpha_{\rm CE}=0.1$", "high_alpha": r"$\alpha_{\rm CE}=4$",
                "low_kick": "Kick multiplier 50", "high_kick": "Kick multiplier 400", "low_thermal": r"$C=3$",
                "high_thermal": r"$C=30$"}
# 2026-11-30b (user: "looks like a jupyter notebook, not a paper"): one colour per prescription, dashed = lower value,
# solid = higher value, fiducial thick black; legend in one column beside the panels; panel labels inside the axes;
# axis limits from the data so nothing is cut off.
MODEL_STYLE = {"fiducial": ("black", "-", 1.8),
               "low_alpha": ("#2a78d6", "--", 1.1), "high_alpha": ("#2a78d6", "-", 1.1),
               "low_kick": ("#1d7a4c", "--", 1.1), "high_kick": ("#1d7a4c", "-", 1.1),
               "low_thermal": ("#eb6834", "--", 1.1), "high_thermal": ("#eb6834", "-", 1.1)}
LOW_Z = np.log10(0.1 * Z_SUN)
CMAP = "viridis"
apply_style()


def draw_model(ax, x, y, model):
    color, style, width = MODEL_STYLE[model]
    ax.plot(x, y, color=color, ls=style, lw=width, label=MODEL_LABELS[model])


def model_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.80, 0.5), fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=0.1, right=0.79, wspace=0.06, bottom=0.16, top=0.95)


def channel_label(ax, channel):
    ax.text(0.04, 0.95, channel, transform=ax.transAxes, ha="left", va="top", fontsize=9)


def log_limits(values, pad=1.6):
    values = np.asarray(values)
    values = values[np.isfinite(values) & (values > 0)]
    return values.min() / pad, values.max() * pad


# ---------------------------------------------------------------- simulator-level plots (merging-BBH catalogs)
catalogs = {}
for model in MODELS:
    sim = generator.load_bps(Path(f"data/own_compas_v2/bps_output_{model}.h5"))
    sim = sim[sim["channel"].isin(CHANNELS)].copy()
    sim["m1"] = np.maximum(sim["dco_mass_1"], sim["dco_mass_2"])
    sim["m2"] = np.minimum(sim["dco_mass_1"], sim["dco_mass_2"])
    catalogs[model] = sim
    print(f"loaded {model}: {len(sim):,} merging BBHs", flush=True)

# formation efficiency against metallicity: mergers formed in a log-Z bin / star-forming mass in that bin.
# Metallicities are drawn log-uniformly, so a bin holding a fraction f of the log range holds f of the mass.
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
all_values = []
for ax, channel in zip(axes, CHANNELS):
    for model in MODELS:
        sim = catalogs[model]
        log_z = np.log10(sim["metallicity"].to_numpy())
        edges = np.linspace(-4, np.log10(0.03), 21)
        fraction_of_range = np.diff(edges) / (edges[-1] - edges[0])
        rows = (sim["channel"] == channel).to_numpy()
        summed = np.histogram(log_z[rows], bins=edges,
                              weights=sim["formation_efficiency_per_solar_mass"].to_numpy()[rows])[0]
        centres = 0.5 * (edges[1:] + edges[:-1]) - np.log10(Z_SUN)
        yields = summed / fraction_of_range
        all_values.extend(yields)
        draw_model(ax, centres, yields, model)
        if model == "fiducial":
            print(f"{channel} fiducial yield: lowest-Z bin {yields[0]:.2e}, highest-Z bin {yields[-1]:.2e}, "
                  f"ratio {yields[0] / yields[-1]:.0f}")
    ax.set_yscale("log")
    channel_label(ax, channel)
    ax.set_xlabel(r"Birth metallicity $\log_{10}(Z/Z_\odot)$")
axes[0].set_ylim(*log_limits(all_values))
axes[0].set_ylabel(r"Merging BBHs per $M_\odot$ formed")
model_legend(fig, axes[0])
save_figure(fig, "ch4_yield_models")

# delay times
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
edges = np.linspace(np.log10(3), np.log10(14000), 31)        # Myr
top = 0
for ax, channel in zip(axes, CHANNELS):
    for model in MODELS:
        sim = catalogs[model]
        rows = (sim["channel"] == channel).to_numpy()
        log_t = np.log10(sim["delay_time"].to_numpy()[rows])
        weights = sim["formation_efficiency_per_solar_mass"].to_numpy()[rows]
        density = np.histogram(log_t, bins=edges, weights=weights)[0]
        density = density / density.sum() / np.diff(edges)
        top = max(top, density.max())
        draw_model(ax, 10 ** (0.5 * (edges[1:] + edges[:-1])), density, model)
        if model == "fiducial":
            median = np.exp(np.interp(0.5, np.cumsum(weights[np.argsort(log_t)]) / weights.sum(),
                                      np.sort(log_t) * np.log(10)))
            short = weights[log_t < 3].sum() / weights.sum()
            print(f"{channel} fiducial delay time: weighted median {median:.0f} Myr, share below 1 Gyr {short:.2f}")
    ax.set_xscale("log")
    channel_label(ax, channel)
    ax.set_xlabel("Delay time [Myr]")
axes[0].set_ylim(0, top * 1.1)
axes[0].set_ylabel(r"Probability density per dex")
model_legend(fig, axes[0])
save_figure(fig, "ch4_delay_time")

# primary against secondary mass, and primary mass against metallicity: the merging-BBH catalog of the fiducial
# model (COMPAS masses, no kernel), weighted by formation efficiency, every metallicity counted equally.
# (2026-11-30b: replaces the kernel-smoothed detected-event version, whose 1 Msun kernel hid the sharp edges.)
fid = catalogs["fiducial"]
for name, xcol, ycol, extent, gridsize, xlabel, ylabel in [
        ("ch4_m1m2_smt_ce", "m1", "m2", (0, 50, 0, 50), 90, r"Primary mass $m_1$ [$M_\odot$]",
         r"Secondary mass $m_2$ [$M_\odot$]"),
        ("ch4_m1_metallicity", "logZ", "m1", (-2.2, 0.35, 0, 50), 70, r"Birth metallicity $\log_{10}(Z/Z_\odot)$",
         r"Primary mass $m_1$ [$M_\odot$]")]:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, channel in zip(axes, CHANNELS):
        part = fid[fid["channel"] == channel]
        weight = part["formation_efficiency_per_solar_mass"].to_numpy()
        share = weight / weight.sum()
        values = {"m1": part["m1"].to_numpy(), "m2": part["m2"].to_numpy(),
                  "logZ": np.log10(part["metallicity"].to_numpy()) - np.log10(Z_SUN)}
        image = ax.hexbin(values[xcol], values[ycol], C=share, reduce_C_function=np.sum, gridsize=gridsize,
                          extent=extent, mincnt=1, cmap="viridis", linewidths=0.1,
                          norm=mcolors.LogNorm(vmin=1e-6, vmax=3e-2), rasterized=True)
        outside = share[(values[xcol] < extent[0]) | (values[xcol] > extent[1]) | (values[ycol] > extent[3])].sum()
        print(f"{name} {channel}: weighted share outside the plotted range {outside:.4f}")
        if name == "ch4_m1m2_smt_ce":
            ax.plot([0, 50], [0, 50], color="grey", lw=0.8, ls="--")
            ax.set_aspect("equal")
            m1 = values["m1"]
            q = values["m2"] / m1
            order = np.argsort(q)
            print(f"{channel} catalog: weighted median q {q[order][np.searchsorted(np.cumsum(share[order]), 0.5)]:.2f}; "
                  f"share m1 40-44 {share[(m1 >= 40) & (m1 < 44)].sum():.3f}; max m1 below 50 {m1[m1 < 50].max():.1f}")
        else:
            m1 = values["m1"]
            log_z = values["logZ"]
            for low, high in [(-2.2, -1.0), (-1.0, -0.5), (-0.5, 0.35)]:
                rows = (log_z >= low) & (log_z < high)
                order = np.argsort(m1[rows])
                cum = np.cumsum(share[rows][order]) / share[rows].sum()
                print(f"{channel} log Z/Zsun {low:+.1f}..{high:+.1f}: weighted median m1 {m1[rows][order][np.searchsorted(cum, 0.5)]:.1f}, "
                      f"max m1 {m1[rows].max():.1f}")
        ax.set(xlim=extent[:2], ylim=extent[2:])
        channel_label(ax, channel)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    bar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.02)
    bar.set_label("Share of mergers per hexagon")
    save_figure(fig, name)


# ---------------------------------------------------------------- cosmic-integration plots (cells)
def test_cells(table_path, splits_path, hdf_path, channel, columns):
    table = pd.read_csv(table_path)
    test = table.iloc[json.load(open(splits_path))["test"]]
    test = test[test["channel"] == channel]
    store = pd.HDFStore(hdf_path, mode="r")
    cells = []
    for row in test.itertuples():
        cells.append((row, store.select(row.key, columns=columns)))
    store.close()
    return cells


def low_z_share(cell):
    return float(np.mean(cell["log_metallicity"].to_numpy() < LOW_Z))


def coloured_lines(ax, x, curves, values, norm, floor=None, alpha=0.6):
    segments = []
    order = np.argsort(values)          # metal-poor-rich histories drawn last
    for i in order:
        y = curves[i]
        if floor is not None:
            y = np.clip(y, floor, None)
        segments.append(np.column_stack([x, y]))
    lines = LineCollection(segments, cmap=CMAP, norm=norm, linewidths=0.5, alpha=alpha, rasterized=True)
    lines.set_array(np.asarray(values)[order])
    ax.add_collection(lines)
    return lines


norm = mcolors.Normalize(0, 1)
z_edges = np.linspace(0, 5, 26)
z_mid = 0.5 * (z_edges[1:] + z_edges[:-1])
dvdz = Planck18.differential_comoving_volume(z_mid).value * 4 * np.pi / 1e9     # Gpc^3 per unit z
m_edges = np.arange(2, 50.5, 0.5)
m_mid = 0.5 * (m_edges[1:] + m_edges[:-1])

rate_curves = {}
m1_curves = {}
shares = {}
for channel in CHANNELS:
    cells = test_cells("data/v4/hyperparam_table_encoded.csv", "data/v4/splits.json", "data/v4/sspc_v4.hdf5", channel,
                       ["mchirp", "q", "z", "log_metallicity"])
    rates = []
    m1s = []
    share = []
    n_near = []
    for row, cell in cells:
        z = cell["z"].to_numpy(np.float64)
        p_z = np.histogram(z, bins=z_edges)[0] / len(z) / np.diff(z_edges)
        rate_z = row.intrinsic_rate_yr * p_z * (1 + z_mid) / dvdz
        rates.append(rate_z)
        near = z < 0.5
        q = cell["q"].to_numpy(np.float64)[near]
        m1 = cell["mchirp"].to_numpy(np.float64)[near] * q ** -0.6 * (1 + q) ** 0.2
        # source-frame rate density averaged over z < 0.5: observer-frame count x (1+z) / volume (Mpc^3 -> Gpc^3)
        one_plus_z = np.mean(1 + z[near]) if near.any() else 1.0
        rate_window = row.intrinsic_rate_yr * near.mean() * one_plus_z / (Planck18.comoving_volume(0.5).value * 1e-9)
        # 0.5 Msun bins smoothed with a 1 Msun Gaussian: a cell has only ~400-600 events at z < 0.5, and plain
        # histograms of so few events take discrete count levels (the 'gridded' look of the first version)
        counts = gaussian_filter1d(np.histogram(m1, bins=m_edges)[0].astype(float), sigma=2.0, mode='constant')
        m1s.append(rate_window * counts / max(near.sum(), 1) / np.diff(m_edges))
        n_near.append(near.sum())
        share.append(low_z_share(cell))
    rate_curves[channel] = np.array(rates)
    m1_curves[channel] = np.array(m1s)
    shares[channel] = np.array(share)
    r02 = rate_curves[channel][:, np.argmin(np.abs(z_mid - 0.2))]
    peak = z_mid[rate_curves[channel].argmax(axis=1)]
    print(f"{channel} intrinsic: R(0.2) {np.min(r02):.0f}-{np.max(r02):.0f} (median {np.median(r02):.0f}); "
          f"rate peaks at z {peak.min():.1f}-{peak.max():.1f}; low-Z share {shares[channel].min():.2f}-"
          f"{shares[channel].max():.2f}; Spearman(share, R(0.2)) "
          f"{pd.Series(shares[channel]).corr(pd.Series(r02), method='spearman'):+.2f}; events at z<0.5 per cell "
          f"{np.min(n_near)}-{np.max(n_near)} (median {np.median(n_near):.0f}); max R {rate_curves[channel].max():.0f}", flush=True)

for name, curves, x, xlabel, ylabel in [
        ("ch4_rate_redshift", rate_curves, z_mid, r"Merger redshift $z$", r"$\mathcal{R}(z)$ [Gpc$^{-3}$ yr$^{-1}$]"),
        ("ch4_rate_m1", m1_curves, m_mid, r"Primary mass $m_1$ [$M_\odot$]",
         r"d$\mathcal{R}$/d$m_1$ [Gpc$^{-3}$ yr$^{-1}$ $M_\odot^{-1}$]")]:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    low, high = log_limits(np.concatenate([curves[c].ravel() for c in CHANNELS]))
    if name == "ch4_rate_m1":
        low = max(low, high * 1e-5)          # the smoothed tails would otherwise reach far below any real rate
    for ax, channel in zip(axes, CHANNELS):
        lines = coloured_lines(ax, x, curves[channel], shares[channel], norm, floor=low * 0.5)
        ax.set(yscale="log", xlim=(x[0], x[-1]), ylim=(low, high), xlabel=xlabel)
        channel_label(ax, channel)
    axes[0].set_ylabel(ylabel, fontsize=8)
    bar = fig.colorbar(lines, ax=axes, fraction=0.035, pad=0.02)
    bar.set_label(r"Share of mergers born below $0.1\,Z_\odot$")
    save_figure(fig, name)

# ---------------------------------------------------------------- detected cells of the fiducial model (Fig. 4.6)
fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.4))
columns = [("m1", np.arange(0, 50.5, 1.0), r"Primary mass $m_1$ [$M_\odot$]"),
           ("q", np.linspace(0, 1, 26), r"Mass ratio $q$"),
           ("logz", np.linspace(np.log10(0.005), np.log10(4), 31), r"Redshift $z$")]
for row_i, channel in enumerate(CHANNELS):
    cells = test_cells("data/v5_fiducial/hyperparam_table_encoded.csv", "data/v5_fiducial/splits.json",
                       "data/v5_fiducial/sspc_v5_fiducial.hdf5", channel, ["mchirp", "q", "z", "log_metallicity"])
    share = np.array([low_z_share(cell) for _, cell in cells])
    for col_i, (name, bins, label) in enumerate(columns):
        ax = axes[row_i, col_i]
        curves = []
        for _, cell in cells:
            q = cell["q"].to_numpy(np.float64)
            values = {"m1": cell["mchirp"].to_numpy(np.float64) * q ** -0.6 * (1 + q) ** 0.2, "q": q,
                      "logz": np.log10(cell["z"].to_numpy(np.float64))}[name]
            counts = np.histogram(values, bins=bins)[0]
            curves.append(counts / counts.sum() / np.diff(bins))
        curves = np.array(curves)
        x = 0.5 * (bins[1:] + bins[:-1])
        if name == "logz":
            x = 10 ** x
            ax.set_xscale("log")
        # 2026-12-09 (user: colour bar did not match the curves): opaque curves, so every curve has exactly its
        # colour-bar colour (translucent curves blended into colours the bar does not have)
        lines = coloured_lines(ax, x, curves, share, norm, alpha=1.0)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0, curves.max() * 1.05)
        ax.set_yticks([])
        if row_i == 1:
            ax.set_xlabel(label)
    axes[row_i, 0].set_ylabel(f"{channel}: probability density")
    print(f"detected {channel}: low-Z share over test histories {share.min():.2f}-{share.max():.2f}", flush=True)
fig.subplots_adjust(right=0.86, hspace=0.25, wspace=0.08)
bar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
bar = fig.colorbar(lines, cax=bar_ax)
bar.set_label(r"Share of mergers born below $0.1\,Z_\odot$")
save_figure(fig, "ch4_history_spread")
