"""
Paper figures for the results of 2026-11-17 that had numbers but no figure (report sections 11.6, 16.4, 18.1).
No training; reads saved outputs only. Run on a compute node (reads the 80-million-event v5 file and loads torch).

Figures (plots/paper/<name>.pdf and .png):
  pdet_o4          O4a + O4b detection probability from the LVK injections (data/lvk_sensitivity/pdet_o4ab_v2.npz,
                   scripts/selection/pdet_o4.py). (a) p_det against z for four primary masses at q = 0.7-0.8; solid
                   where the bin itself has >= 50 effective injections, dashed where the value comes from a larger
                   block of bins or from the non-increasing envelope. (b) map of p_det over (m1, z) at q = 0.7-0.8,
                   with the O4 BBHs.
  o4_measurement_errors
                   (a-c) 1-sigma errors in ln Mc, ln q, ln z of the 190 O4 BBHs (from the GWOSC 90% intervals,
                   data/o4_measurement_errors.csv) against each event's median value. (d-f) one fiducial test cell's
                   detected events before and after the noise model used in training
                   (05_posterior_network.add_measurement_noise), 4,000 events.
  emulator_vs_baselines
                   C2ST AUC excess and PQMass chi2 excess over the noise floor, one dot per v4 test cell (42 per
                   channel, mean of 5 parent-disjoint splits), for PNC and the three untrained baselines
                   (scratch_tests/results/edge_eval_v4_{PNC,baseline_*}.csv). Black tick = median over cells.
  v5_detected_population
                   The seven detected-population data sets (data/v5_physics). (a) expected O4 detections
                   (1.678 yr x detected rate, SMT + CE) per Lambda, all 1,408 Lambda, against the 190 observed;
                   (b) detected fraction (detected / intrinsic rate) per Lambda; (c) Kish ESS of COMPAS parents per
                   detected cell, by channel; (d-f) detected Mc, q, z, pooled over Lambda with each cell weighted
                   by its detected rate (the prior-averaged detected population), with the O4 BBHs for reference.
  rate_model_v5    Test-set error of the physics-conditioned rate model (checkpoints/rate_model_v5_physics.pt):
                   predicted minus true log10 detected rate per test cell, by physics model and channel.

Usage:  python scripts/paper_figures/fig_selection_v5.py [figure names...]   (default: all five)
"""
import json
import sys
from importlib import import_module

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/paper_figures")
from paper_style import EMULATOR, FLOOR, GREY, LIGHT, SIMULATOR, TWO_COLUMN, plt, save

T_YEARS = 1.6782903642862574
OBSERVED = 190
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
MODEL_LABELS = {"fiducial": "fiducial", "low_alpha": "low $\\alpha_{\\rm CE}$ (0.1)",
                "high_alpha": "high $\\alpha_{\\rm CE}$ (4)", "low_kick": "low kicks ($\\times$50)",
                "high_kick": "high kicks ($\\times$400)", "low_thermal": "low thermal ($C$ = 3)",
                "high_thermal": "high thermal ($C$ = 30)"}
# one hue per knob, dashed = low variant, solid = high variant; fiducial black
MODEL_COLOURS = {"fiducial": SIMULATOR, "low_alpha": "#1b9e77", "high_alpha": "#1b9e77", "low_kick": "#d95f02",
                 "high_kick": "#d95f02", "low_thermal": "#7570b3", "high_thermal": "#7570b3"}
MODEL_STYLES = {"fiducial": "-", "low_alpha": "--", "high_alpha": "-", "low_kick": "--", "high_kick": "-",
                "low_thermal": "--", "high_thermal": "-"}
FIGURES = ["pdet_o4", "o4_measurement_errors", "emulator_vs_baselines", "v5_detected_population", "rate_model_v5"]
MASS_TICKS = [5, 10, 20, 40]
rng = np.random.default_rng(0)


def plain_mass_ticks(ax):
    ax.set_xticks(MASS_TICKS)
    ax.set_xticklabels([str(t) for t in MASS_TICKS])
    ax.minorticks_off()


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=8, pad=3)


def o4_bbhs():
    catalog = pd.read_csv("data/gwtc50_cumulative_default_pe.csv")
    o4 = catalog[catalog["release"].isin(["GWTC-4.1", "GWTC-5.0"]) & (catalog["far"] < 1.0)]
    bbh = o4.dropna(subset=["mass_1_source", "mass_2_source", "redshift"])
    bbh = bbh[bbh["mass_2_source"] >= 3.0].copy()
    m1 = bbh["mass_1_source"].to_numpy()
    m2 = bbh["mass_2_source"].to_numpy()
    bbh["mchirp"] = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    bbh["q"] = m2 / m1
    bbh["z"] = bbh["redshift"]
    return bbh


def figure_pdet(observed):
    table = np.load("data/lvk_sensitivity/pdet_o4ab_v2.npz")
    m1_edges = np.exp(table["edges_log_m1"])
    z_edges = np.exp(table["edges_log_z"])
    m1_centres = np.exp(0.5 * (table["edges_log_m1"][1:] + table["edges_log_m1"][:-1]))
    z_centres = np.exp(0.5 * (table["edges_log_z"][1:] + table["edges_log_z"][:-1]))
    q_bin = 7                                    # q from 0.7 to 0.8
    pdet = table["pdet"][:, q_bin, :]
    own_bin = table["n_effective"][:, q_bin, :] >= 50

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    mass_colours = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    for colour, mass in zip(mass_colours, [10, 20, 35, 60]):
        i = np.searchsorted(m1_edges, mass) - 1
        values = pdet[i]
        axes[0].plot(z_centres, values, color=colour, lw=1.0, ls="--")
        axes[0].plot(z_centres, np.where(own_bin[i], values, np.nan), color=colour, lw=1.4,
                     label=f"$m_1$ = {mass} M$_\\odot$")
    axes[0].plot([], [], color=GREY, ls="--", label="block average or envelope")
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.01, 3)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_xlabel("redshift $z$")
    axes[0].set_ylabel("$p_{\\rm det}$ (O4a + O4b, FAR < 1/yr)")
    axes[0].legend(loc="lower left", fontsize=6.5)
    panel_title(axes[0], "(a)  $q$ = 0.7–0.8")

    image = axes[1].pcolormesh(z_edges, m1_edges, pdet, cmap="Blues", vmin=0, vmax=0.9, shading="flat")
    contours = axes[1].contour(z_centres, m1_centres, pdet, levels=[0.01, 0.1, 0.3, 0.5], colors=SIMULATOR,
                               linewidths=0.6)
    axes[1].clabel(contours, fontsize=6, fmt="%.2f")
    axes[1].scatter(observed["z"], observed["mass_1_source"], s=3, color=FLOOR, lw=0, label="O4 BBHs (median PE)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(0.01, 3)
    axes[1].set_ylim(3, 150)
    axes[1].set_xlabel("redshift $z$")
    axes[1].set_ylabel("primary mass $m_1$ [M$_\\odot$]")
    axes[1].legend(loc="lower right", fontsize=6.5, markerscale=2)
    colourbar = fig.colorbar(image, ax=axes[1], pad=0.02)
    colourbar.set_label("$p_{\\rm det}$ at $q$ = 0.7–0.8")
    panel_title(axes[1], "(b)")
    fig.tight_layout()
    save(fig, "pdet_o4")
    print("p_det v2 at q = 0.7-0.8: largest value", round(float(pdet.max()), 3),
          "| (m1, q) rows that are zero at every z:", int(np.sum(table["pdet"].max(axis=2) == 0)))


def figure_measurement_errors(observed):
    posterior_script = import_module("05_posterior_network")
    errors = pd.read_csv("data/o4_measurement_errors.csv").merge(observed[["event", "mchirp", "q", "z"]], on="event")
    print("measurement-error events matched:", len(errors))

    fig, axes = plt.subplots(2, 3, figsize=(TWO_COLUMN, 4.4))
    columns = [("mchirp", "sigma_ln_mchirp", "chirp mass $\\mathcal{M}$ [M$_\\odot$]", "\\mathcal{M}"),
               ("q", "sigma_ln_q", "mass ratio $q$", "q"),
               ("z", "sigma_ln_z", "redshift $z$", "z")]
    for k, (value, sigma, label, symbol) in enumerate(columns):
        ax = axes[0, k]
        ax.scatter(errors[value], errors[sigma], s=5, color=SIMULATOR, lw=0)
        median = errors[sigma].median()
        ax.axhline(median, color=GREY, ls="--", lw=0.7)
        ax.text(0.97, 0.95, f"median {median:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
        if value == "mchirp":
            ax.set_xscale("log")
            plain_mass_ticks(ax)
        if value == "z":
            ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel(label)
        ax.set_ylabel("1$\\sigma$ error in $\\ln " + symbol + "$")
        panel_title(ax, f"({'abc'[k]})")

    # one fiducial test cell (SMT, mu0 near 0.017), before and after the noise used in training
    posterior_script.load_noise_table("data/o4_measurement_errors.csv")
    fiducial = pd.read_csv("data/v5_fiducial/hyperparam_table_encoded.csv")
    test_rows = json.load(open("data/v5_fiducial/splits.json"))["test"]
    smt_test = fiducial.iloc[test_rows]
    smt_test = smt_test[smt_test["channel"] == "SMT"]
    cell = smt_test.iloc[np.argsort(np.abs(smt_test["sspc_mu0_mean"].to_numpy() - 0.017))[0]]
    store = pd.HDFStore("data/v5_fiducial/sspc_v5_fiducial.hdf5", mode="r")
    events = store.select(cell["key"], columns=["mchirp", "q", "z"]).sample(4000, random_state=0)
    store.close()
    true = [events[c].to_numpy(np.float64)[None, :] for c in ["mchirp", "q", "z"]]
    noisy = posterior_script.add_measurement_noise(true[0], true[1], true[2], rng)
    bin_sets = [np.geomspace(3, 60, 36), np.linspace(0, 1, 41), np.linspace(0, 1.6, 41)]
    for k in range(3):
        ax = axes[1, k]
        ax.hist(true[k][0], bins=bin_sets[k], density=True, histtype="step", color=SIMULATOR, lw=1.0, label="true")
        ax.hist(noisy[k][0], bins=bin_sets[k], density=True, histtype="step", color=EMULATOR, lw=1.0,
                label="with O4 errors")
        if k == 0:
            ax.set_xscale("log")
            plain_mass_ticks(ax)
        ax.set_yticks([])
        ax.set_xlabel(columns[k][2])
        panel_title(ax, f"({'def'[k]})")
    axes[1, 0].set_ylabel("density")
    axes[1, 2].legend(loc="upper right", fontsize=6.5)
    print("example cell", cell["key"], "mu0", round(float(cell["sspc_mu0_mean"]), 4))
    fig.tight_layout(h_pad=1.2)
    save(fig, "o4_measurement_errors")


def figure_baselines():
    kinds = [("PNC", "flow matching (PNC)"), ("baseline_kernel", "kernel mixture of 8 cells"),
             ("baseline_nearest", "nearest training cell"), ("baseline_gaussian", "interpolated Gaussian")]
    metrics = [("auc_emu", "auc_floor", "C2ST AUC excess over the floor", 0.01, [-0.01, 0, 0.01, 0.1]),
               ("chi2_emu", "chi2_floor", "PQMass $\\chi^2$ excess over the floor", 10, [-10, 0, 10, 100, 1000])]
    fig, axes = plt.subplots(2, 2, figsize=(TWO_COLUMN, 3.8), sharey=True)
    for col, channel in enumerate(["SMT", "CE"]):
        for row, (emu, floor, label, threshold, ticks) in enumerate(metrics):
            ax = axes[row, col]
            for y, (kind, name) in enumerate(kinds):
                cells = pd.read_csv(f"scratch_tests/results/edge_eval_v4_{kind}.csv")
                cells = cells[cells["channel"] == channel]
                excess = (cells[emu] - cells[floor]).to_numpy()
                jitter = rng.uniform(-0.18, 0.18, len(excess))
                colour = EMULATOR if kind == "PNC" else GREY
                ax.scatter(excess, y + jitter, s=5, color=colour, lw=0, alpha=0.8)
                ax.plot([np.median(excess)] * 2, [y - 0.32, y + 0.32], color=SIMULATOR, lw=1.4)
                print(f"{channel} {name}: median {emu} excess {np.median(excess):.4f} over {len(excess)} cells")
            ax.axvline(0, color=FLOOR, lw=0.8)
            ax.set_xscale("symlog", linthresh=threshold)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.set_xlabel(label)
            ax.set_yticks(range(len(kinds)))
            ax.set_yticklabels([name for _, name in kinds])
            ax.set_ylim(len(kinds) - 0.5, -0.5)
            panel_title(ax, f"({'abcd'[2 * row + col]})  {channel}")
    fig.tight_layout()
    save(fig, "emulator_vs_baselines")


def figure_detected_population(observed):
    cells = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
    cells["lam"] = cells["key"].str.split("/").str[-1]
    fig = plt.figure(figsize=(TWO_COLUMN, 5.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    ax_count = fig.add_subplot(grid[0, 0])
    ax_fraction = fig.add_subplot(grid[0, 1])
    ax_ess = fig.add_subplot(grid[0, 2])
    for y, model in enumerate(MODELS):
        part = cells[cells["physics_model"] == model]
        per_lambda = part.groupby("lam")[["detected_rate_yr", "intrinsic_rate_yr"]].sum()
        expected = T_YEARS * per_lambda["detected_rate_yr"].to_numpy()
        fraction = (per_lambda["detected_rate_yr"] / per_lambda["intrinsic_rate_yr"]).to_numpy()
        jitter = rng.uniform(-0.25, 0.25, len(expected))
        ax_count.scatter(expected, y + jitter, s=1.2, color=MODEL_COLOURS[model], lw=0, alpha=0.5)
        ax_count.plot([np.median(expected)] * 2, [y - 0.35, y + 0.35], color=SIMULATOR, lw=1.2)
        ax_fraction.scatter(fraction, y + jitter, s=1.2, color=MODEL_COLOURS[model], lw=0, alpha=0.5)
        ax_fraction.plot([np.median(fraction)] * 2, [y - 0.35, y + 0.35], color=SIMULATOR, lw=1.2)
        for offset, channel in [(-0.18, "SMT"), (0.18, "CE")]:
            ess = part.loc[part["channel"] == channel, "ess"].to_numpy()
            ax_ess.scatter(ess, y + offset + rng.uniform(-0.1, 0.1, len(ess)), s=1.2,
                           color=EMULATOR if channel == "SMT" else FLOOR, lw=0, alpha=0.5)
            print(f"{model:13s} {channel}: ESS median {np.median(ess):.0f}, min {ess.min():.0f}")
        print(f"{model:13s}: expected O4 detections median {np.median(expected):.3g} "
              f"(range {expected.min():.3g}-{expected.max():.3g}); detected fraction median {np.median(fraction):.2e}")
    ax_count.axvline(OBSERVED, color=FLOOR, lw=0.9)
    ax_count.text(OBSERVED / 1.3, 0.5, "observed 190", color=FLOOR, fontsize=6.5, ha="right", va="center")
    ax_count.set_xscale("log")
    ax_count.set_xlabel("expected O4 detections")
    ax_fraction.set_xscale("log")
    ax_fraction.set_xlabel("detected / intrinsic rate")
    ax_ess.set_xscale("log")
    ax_ess.set_xlabel("ESS per detected cell")
    ax_ess.scatter([], [], s=8, color=EMULATOR, label="SMT")
    ax_ess.scatter([], [], s=8, color=FLOOR, label="CE")
    ax_ess.legend(loc="lower left", fontsize=6.5, handletextpad=0.1)
    for ax, letter in [(ax_count, "a"), (ax_fraction, "b"), (ax_ess, "c")]:
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS] if ax is ax_count else [])
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        panel_title(ax, f"({letter})")

    # detected marginals, each cell weighted by its detected rate (prior-averaged detected population)
    events = pq.read_table("data/v5_physics/all_events.parquet",
                           columns=["mchirp", "q", "z", "grid_idx", "channel_id"]).to_pandas()
    rows = events["grid_idx"].to_numpy()
    check = (cells["channel_id"].to_numpy()[rows] == events["channel_id"].to_numpy()).mean()
    print(f"events {len(events)}; channel of the event matches its cell row: {check:.4f}")
    per_cell = events.groupby("grid_idx").size()
    weight_per_cell = cells["detected_rate_yr"].to_numpy()[per_cell.index] / per_cell.to_numpy()
    events["weight"] = weight_per_cell[np.searchsorted(per_cell.index.to_numpy(), rows)]
    events["model"] = cells["physics_model"].to_numpy()[rows]
    marginal_bins = [np.geomspace(3, 60, 36), np.linspace(0, 1, 26), np.linspace(0, 1.6, 33)]
    marginal_labels = ["chirp mass $\\mathcal{M}$ [M$_\\odot$]", "mass ratio $q$", "redshift $z$"]
    for k, column in enumerate(["mchirp", "q", "z"]):
        ax = fig.add_subplot(grid[1, k])
        ax.hist(observed[column], bins=marginal_bins[k], density=True, color=LIGHT, label="O4 BBHs (median PE)")
        for model in MODELS:
            chosen = events["model"] == model
            ax.hist(events.loc[chosen, column], bins=marginal_bins[k], weights=events.loc[chosen, "weight"],
                    density=True, histtype="step", color=MODEL_COLOURS[model], ls=MODEL_STYLES[model], lw=0.9,
                    label=MODEL_LABELS[model])
        if k == 0:
            ax.set_xscale("log")
            plain_mass_ticks(ax)
            ax.set_ylabel("density")
        ax.set_yticks([])
        ax.set_xlabel(marginal_labels[k])
        panel_title(ax, f"({'def'[k]})")
        light = events["mchirp"] < 10
        if k == 0:
            for model in MODELS:
                chosen = events["model"] == model
                share = events.loc[chosen & light, "weight"].sum() / events.loc[chosen, "weight"].sum()
                print(f"{model:13s}: detected share with Mc < 10 Msun {share:.3f}")
            print(f"O4 BBHs with Mc < 10 Msun: {np.mean(observed['mchirp'] < 10):.3f}")
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=6.5)
    fig.tight_layout(h_pad=1.0)
    save(fig, "v5_detected_population")


def figure_rate_model():
    from mixed_catalogs import RateFractions, THETA_NAMES

    cells = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
    rates = RateFractions("checkpoints/rate_model_v5_physics.pt")
    test = cells.iloc[json.load(open("data/v5_physics/splits.json"))["test"]]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN, 2.7), sharey=True)
    for ax, channel in zip(axes, ["SMT", "CE"]):
        for y, model in enumerate(MODELS):
            part = test[(test["physics_model"] == model) & (test["channel"] == channel)]
            theta = part[[f"sspc_{p}_mean" for p in THETA_NAMES]].to_numpy(np.float64)
            physics = part[rates.extra_columns].to_numpy(np.float64)
            predicted = rates.log_rate_over_sfr_a(theta, channel, physics) + np.log10(theta[:, 0])
            error = predicted - np.log10(part["sum_weight"].to_numpy())
            ax.scatter(error, y + rng.uniform(-0.25, 0.25, len(error)), s=2, color=MODEL_COLOURS[model], lw=0,
                       alpha=0.6)
            rms = np.sqrt(np.mean(error ** 2))
            ax.text(0.33, y, f"rms {rms:.3f}", fontsize=6, va="center", ha="right",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))
            print(f"rate model {channel} {model}: rms {rms:.3f} dex over {len(error)} test cells; "
                  f"outside +-0.35: {np.sum(np.abs(error) > 0.35)}")
        ax.axvline(0, color=GREY, lw=0.7)
        ax.set_xlim(-0.35, 0.35)
        ax.set_xlabel("predicted $-$ true $\\log_{10}$ detected rate [dex]")
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS])
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        panel_title(ax, f"({'ab'[channel == 'CE']})  {channel}")
    fig.tight_layout()
    save(fig, "rate_model_v5")


def figure_emulator_v5_test():
    """v5 emulator on fiducial detected cells: C2ST excess against v4, by feature, and the redshift steps (2026-11-18)."""
    import torch
    sys.path.insert(0, ".")
    from models.cfm_emulator import CFMEmulator, generate_catalog
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN, 2.6), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})

    # (a) C2ST excess per test cell: v4 emulator on intrinsic cells, v5 emulator on detected fiducial cells
    ax = axes[0]
    runs = [("edge_eval_v4_PNC", "v4, intrinsic"), ("edge_eval_v5_physics_on_fiducial", "v5, detected")]
    labels = []
    y = 0
    for file, name in runs:
        cells = pd.read_csv(f"scratch_tests/results/{file}.csv")
        for channel in ["SMT", "CE"]:
            part = cells[cells["channel"] == channel]
            excess = (part["auc_emu"] - part["auc_floor"]).to_numpy()
            colour = "#1f78d0" if channel == "SMT" else "#e8613c"
            ax.scatter(excess, y + rng.uniform(-0.18, 0.18, len(excess)), s=5, color=colour, lw=0, alpha=0.8)
            ax.plot([np.median(excess)] * 2, [y - 0.32, y + 0.32], color=SIMULATOR, lw=1.4)
            print(f"{name} {channel}: median C2ST excess {np.median(excess):.4f} over {len(excess)} cells")
            labels.append(f"{name}, {channel}")
            y += 1
    ax.axvline(0, color=FLOOR, lw=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("C2ST AUC excess over the floor")
    panel_title(ax, "(a)  emulator test")

    # (b) the same test with fewer observables (scratch_tests/c2st_by_feature_v5.py, 6 cells per channel)
    ax = axes[1]
    by_feature = pd.read_csv("scratch_tests/results/c2st_by_feature_v5_fiducial.csv")
    sets = [("excess_all", "$\\ln\\mathcal{M}$, $q$, $\\ln z$"), ("excess_mchirp_q", "$\\ln\\mathcal{M}$, $q$ only"), ("excess_z_only", "$\\ln z$ only")]
    for row, (column, name) in enumerate(sets):
        for channel, offset in [("SMT", -0.15), ("CE", 0.15)]:
            values = by_feature.loc[by_feature["channel"] == channel, column].to_numpy()
            colour = "#1f78d0" if channel == "SMT" else "#e8613c"
            ax.scatter(values, np.full(len(values), row + offset), s=7, color=colour, lw=0,
                       label=channel if row == 0 else None)
            ax.plot([np.median(values)] * 2, [row + offset - 0.12, row + offset + 0.12], color=SIMULATOR, lw=1.4)
            print(f"by feature {channel} {column}: median {np.median(values):.4f}")
    ax.axvline(0, color=FLOOR, lw=0.8)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([name for _, name in sets])
    ax.set_ylim(len(sets) - 0.5, -0.5)
    ax.set_xlabel("C2ST AUC excess over the floor")
    ax.legend(loc="lower left", frameon=False, handletextpad=0.2)
    panel_title(ax, "(b)  which observable")

    # (c) redshift of one fiducial CE cell, fine bins: simulator against emulator
    ax = axes[2]
    ck = torch.load("checkpoints/cfm_v5_physics.pt", map_location="cpu", weights_only=False)
    model = CFMEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck.get("context_dim", 128)),
                        hidden_dim=int(ck.get("hidden_dim", 256)), edge_net=bool(ck.get("edge_options", {}).get("edge_net", False)))
    model.load_state_dict(ck["model_state"])
    model.eval()
    table = pd.read_csv("data/v5_fiducial/hyperparam_table_encoded.csv")
    row = table[table["key"] == by_feature.loc[by_feature["channel"] == "CE", "key"].iloc[0]].iloc[0]
    store = pd.HDFStore("data/v5_fiducial/sspc_v5_fiducial.hdf5", mode="r")
    z_data = store.select(row["key"], columns=["z"])["z"].to_numpy()
    store.close()
    z_emulator = generate_catalog(row[ck["lambda_cols"]].values.astype(np.float32), 100000, model, ck["normalizer"])["z"].to_numpy()
    print(f"share with z < 0.02: simulator {np.mean(z_data < 0.02):.4f}, emulator {np.mean(z_emulator < 0.02):.4f}")
    bins = np.arange(0, 1.0001, 0.02)
    ax.hist(z_data, bins=bins, density=True, histtype="stepfilled", color=LIGHT, label=f"simulator ({len(z_data):,})")
    ax.hist(z_emulator, bins=bins, density=True, histtype="step", color=EMULATOR, lw=1.1, label="emulator")
    for edge in np.arange(0.1, 1.0, 0.1):
        ax.axvline(edge, color=GREY, lw=0.4, ls=":")
    ax.set_xlabel("redshift $z$ (bins 0.02; dotted: 0.1 shells)")
    ax.set_ylabel("density")
    ax.set_yticks([])
    ax.legend(loc="upper right", frameon=False)
    panel_title(ax, f"(c)  CE cell {row['key'].split('/')[-1]}")
    fig.tight_layout()
    save(fig, "emulator_v5_test")


wanted = sys.argv[1:] or FIGURES
observed = o4_bbhs()
print("O4 BBHs:", len(observed))
if "pdet_o4" in wanted:
    figure_pdet(observed)
if "o4_measurement_errors" in wanted:
    figure_measurement_errors(observed)
if "emulator_vs_baselines" in wanted:
    figure_baselines()
if "v5_detected_population" in wanted:
    figure_detected_population(observed)
if "rate_model_v5" in wanted:
    figure_rate_model()
if "emulator_v5_test" in wanted:
    figure_emulator_v5_test()
print("done")
