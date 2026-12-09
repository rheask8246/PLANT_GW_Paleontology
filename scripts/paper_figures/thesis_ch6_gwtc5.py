"""
Thesis Chapter 6, worked example and preliminary GWTC-5.0 result of the multi-physics posterior (2026-11-23,
user request: a figure like report fig 15.23, and preliminary GWTC-5.0 comparisons marked as future work).
Single-point figures. No network runs; reads saved outputs in RESULTS.

  ch6_posterior_example   One test cosmic history, fiducial physics: the posterior narrows around the truth as the
                          catalog grows. 1-d posteriors of all nine parameters at N = 64, 190, 512; the x range of
                          each panel is the prior range. The catalogs at different N are independent draws.
                          Input: eval_v5_posterior_v5_post_N{n}_samples.npz (scratch_tests/eval_v5_posterior.py).
                          Test case: typical width at N = 512 (median over the test cases of the mean 90% width of mu0, muz, sigma0).
  ch6_gwtc5_posterior     Posterior from the 190 O4 BBHs of GWTC-5.0, with the detection count, against the prior.
                          Input: gwtc5_o4_posterior_v5_post.npz (scripts/selection/infer_gwtc5.py).
  ch6_gwtc5_ppc           Posterior predictive check: the models do not reproduce the observed masses. Chirp mass and
                          mass ratio, observed histogram against the full range of 400 replicated catalogs.
                          Input: ppc_gwtc5_v5_post_catalogs.npz (scratch_tests/ppc_gwtc5_v5.py, saved from 2026-11-23
                          on; skipped if missing).

RESULTS (environment): folder of the outputs; scratch_tests/results/v5_zbug holds those of the networks trained
before the redshift fix (2026-11-22).
Usage:  python scripts/paper_figures/thesis_ch6_gwtc5.py   (login node, seconds)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts/paper_figures")
from thesis_style import apply_style, save_figure, SINGLE, DOUBLE

# 2026-12-06: NETWORK (environment) picks the posterior network; v5_post_peq is the thesis network from 2026-12-06
# (measurement model v3). Large-catalog results stay those of v5_post / v5_post_largeN.
NETWORK = os.environ.get("NETWORK", "v5_post")
SUFFIX = "" if NETWORK == "v5_post" else f"_{NETWORK}"


RESULTS = os.environ.get("RESULTS", "scratch_tests/results")
SIZES = [64, 190, 512]
SIZE_COLORS = {64: "#9db8e8", 190: "#4f7fd0", 512: "#17386e"}
PARAM_LABELS = [r"$a$", r"$b$", r"$c$", r"$d$", r"$\mu_0$", r"$\mu_z$", r"$\sigma_0$", r"$\sigma_z$", r"$\alpha$"]

apply_style()
summary = json.load(open(f"{RESULTS}/summary_v5_posterior{SUFFIX}.json"))
prior_low = np.array(summary["prior_low"])
prior_high = np.array(summary["prior_high"])

# ---- worked example on one test cosmic history ----
samples = {}
truths = {}
for n in SIZES:
    data = np.load(f"{RESULTS}/eval_v5_posterior_{NETWORK}_N{n}_samples.npz")
    samples[n] = data["samples_fiducial"]
    truths[n] = data["truth_fiducial"]
for n in SIZES:
    assert np.allclose(truths[n], truths[SIZES[0]]), "test cosmic histories differ between catalog sizes"
truth_all = truths[SIZES[0]]
# typical case: its 90% width at N = 512, averaged over the three best-constrained parameters (mu0, muz, sigma0),
# is the median over the test cases
largest = samples[SIZES[-1]]
widths = np.percentile(largest, 95, axis=1) - np.percentile(largest, 5, axis=1)
mean_width = np.mean(widths[:, [4, 5, 6]] / (prior_high - prior_low)[[4, 5, 6]], axis=1)
case = int(np.argmin(np.abs(mean_width - np.median(mean_width))))
truth = truth_all[case]
print(f"example: test case {case}, truth {np.round(truth, 4)}")

fig, axes = plt.subplots(3, 3, figsize=(6.3, 5.2))
for j, ax in enumerate(axes.flat):
    bins = np.linspace(prior_low[j], prior_high[j], 21)     # 1,000 samples per posterior: 20 bins
    for n in SIZES:
        ax.hist(samples[n][case, :, j], bins=bins, density=True, histtype="step", color=SIZE_COLORS[n],
                linewidth=1.3, label=f"N = {n}")
    ax.axhline(1.0 / (prior_high[j] - prior_low[j]), color="grey", linestyle="--", linewidth=0.8)
    ax.axvline(truth[j], color="black", linewidth=1.0)
    ax.set_xlim(prior_low[j], prior_high[j])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)        # 2026-11-30: headroom so no histogram touches the frame
    ax.set_yticks([])
    ax.set_xlabel(PARAM_LABELS[j])
    ax.locator_params(axis="x", nbins=3)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save_figure(fig, "ch6_posterior_example")
for n in SIZES:
    width = np.percentile(samples[n][case], 95, axis=0) - np.percentile(samples[n][case], 5, axis=0)
    print(f"  N = {n}: 90% width / prior width {np.round(width / (prior_high - prior_low), 2)}")

# ---- GWTC-5.0: posterior with the count ----
gwtc = np.load(f"{RESULTS}/gwtc5_o4_posterior_{NETWORK}.npz", allow_pickle=True)
VAN_SON_BEST_FIT = [0.02, 1.48, 4.44, 5.90, 0.025, -0.049, 1.122, 0.049, -1.778]   # Table tab:intro-lambda
final = gwtc["with_count"]
fig, axes = plt.subplots(3, 3, figsize=(6.3, 5.2))
for j, ax in enumerate(axes.flat):
    if j == 0:
        # a spans five decades and the count pins it far below the prior bulk: log axis
        bins = np.geomspace(prior_low[0], prior_high[0], 41)
        ax.set_xscale("log")
        ax.hist(final[:, j], bins=bins, histtype="step", color="black", linewidth=1.3,
                weights=np.full(len(final), 1.0 / len(final)))
        widths = np.diff(bins)
        ax.stairs(widths / (prior_high[0] - prior_low[0]), bins, color="grey", linestyle="--", linewidth=0.8)
    else:
        bins = np.linspace(prior_low[j], prior_high[j], 41)
        ax.hist(final[:, j], bins=bins, histtype="step", color="black", linewidth=1.3,
                weights=np.full(len(final), 1.0 / len(final)))
        ax.axhline(1.0 / 40, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xlim(prior_low[j], prior_high[j])
        ax.locator_params(axis="x", nbins=3)
    # 2026-12-09 (user: compare with van Son): her best fit (thesis Table tab:intro-lambda) as a dotted orange line
    ax.axvline(VAN_SON_BEST_FIT[j], color="#d95f02", linestyle=":", linewidth=1.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)        # 2026-11-30: headroom so no histogram touches the frame
    ax.set_yticks([])
    ax.set_xlabel(PARAM_LABELS[j])
handles = [plt.Line2D([], [], color="black", linewidth=1.3, label="GWTC-5.0 posterior"),
           plt.Line2D([], [], color="grey", linestyle="--", linewidth=0.8, label="Prior"),
           plt.Line2D([], [], color="#d95f02", linestyle=":", linewidth=1.4, label="Best fit of van Son et al. (2023)")]
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False)
save_figure(fig, "ch6_gwtc5_posterior")
for j, label in enumerate(PARAM_LABELS):
    print(f"  van Son best fit {label}: quantile in the GWTC-5.0 posterior {np.mean(final[:, j] < VAN_SON_BEST_FIT[j]):.3f}")
for j, label in enumerate(PARAM_LABELS):
    low, mid, high = np.percentile(final[:, j], [5, 50, 95])
    print(f"  GWTC-5.0 {label:12s} median {mid:.4g}  (5-95%: {low:.4g} - {high:.4g})")

# ---- GWTC-5.0: posterior predictive check ----
path = f"{RESULTS}/ppc_gwtc5_{NETWORK}_catalogs.npz"
if not os.path.exists(path):
    print(f"no {path}: PPC figure skipped (rerun scratch_tests/ppc_gwtc5_v5.py)")
else:
    ppc = np.load(path)
    results = json.load(open(f"{RESULTS}/ppc_gwtc5_{NETWORK}.json"))
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE)
    settings = [("mchirp", np.geomspace(3, 100, 26), r"Chirp mass $\mathcal{M}$ [$M_\odot$]"),
                ("q", np.linspace(0, 1, 21), r"Mass ratio $q$")]
    for ax, (key, bins, label) in zip(axes, settings):
        counts = np.array([np.histogram(r, bins)[0] for r in ppc[f"rep_{key}"]])
        ax.fill_between(bins[:-1], counts.min(axis=0), counts.max(axis=0), step="post", color="#4f7fd0", alpha=0.35,
                        linewidth=0, label=f"Replicated, full range ({len(counts)})")
        ax.stairs(np.histogram(ppc[f"obs_{key}"], bins)[0], bins, color="black", linewidth=1.3,
                  label=f"GWTC-5.0 O4 ({len(ppc[f'obs_{key}'])})")
        if key == "mchirp":
            ax.set_xscale("log")
        ax.set_xlabel(label)
        print(f"  PPC {key}: p_KS = {results['observables'][key]['p_ks']:.3f}")
    axes[0].set_ylabel("Events per bin")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, "ch6_gwtc5_ppc")
