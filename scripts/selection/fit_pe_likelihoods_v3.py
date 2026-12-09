"""Per-event likelihood fits in ln q and ln z from the GWTC-4.0 / GWTC-5.0 posterior samples (2026-12-05, v3 table).
Changes from fit_pe_q_likelihood.py (v2):
  - each event's own PE prior limits (data/gwtc5_pe/priors.csv, scripts/selection/extract_gwtc5_pe_priors.py):
    the q prior's lower limit is 0.05 for most events but larger for some; the distance prior's upper limit varies;
  - a redshift likelihood: the z samples divided by the PE distance prior (bilby UniformSourceFrame: uniform in
    comoving volume and source-frame time, Planck15; read from the PE files), as a density in ln z:
    p(ln z) ~ z dVc/dz / (1 + z). A Gaussian in ln z is fitted to the weighted samples (peak mu_ln_z_like, width
    sigma_ln_z_like). The table's old sigma_ln_z is the posterior width (median 0.27); the likelihood is wider (0.37).
Steps per event, q as in v2: weight each sample by 1 / (prior density in ln q), fit a Gaussian in ln q cut to
[ln q_min, 0] (weighted maximum likelihood).
Output: data/o4_measurement_errors_v3.csv = v1 columns + ln_mchirp, q_median_pe, z_median_pe, q_min, z_max_prior,
mu/sigma_ln_q_like, mu/sigma_ln_z_like, and the self-check medians q_median_model, z_median_model.
Usage (compute node): .venv311/bin/python -u scripts/selection/fit_pe_likelihoods_v3.py"""
import sys
import numpy as np
import pandas as pd
from astropy.cosmology import Planck15
from scipy.optimize import minimize
from scipy.special import ndtr

sys.path.insert(0, "scripts")
from importlib import import_module
post = import_module("05_posterior_network")


def fit_truncated_gaussian(x, w, low, high):
    w = w / w.sum()

    def neg_log_like(params):
        mu, log_s = params
        s = np.exp(log_s)
        norm = np.log(np.maximum(ndtr((high - mu) / s) - ndtr((low - mu) / s), 1e-300))
        return -np.sum(w * (-0.5 * ((x - mu) / s) ** 2 - log_s - norm))

    mean = np.sum(w * x)
    start = [mean, np.log(np.sqrt(np.sum(w * (x - mean) ** 2)) + 1e-3)]
    best = minimize(neg_log_like, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 4000})
    return best.x[0], np.exp(best.x[1])


z_fine = np.geomspace(1e-3, 5.0, 4000)
log_prior_ln_z = np.log(z_fine * Planck15.differential_comoving_volume(z_fine).value / (1 + z_fine))
dl_fine = Planck15.luminosity_distance(z_fine).value

errors = pd.read_csv("data/o4_measurement_errors.csv")
priors = pd.read_csv("data/gwtc5_pe/priors.csv").set_index("event")
rows = []
for _, r in errors.iterrows():
    if r.event not in priors.index:
        print(f"{r.event}: no PE samples / priors, dropped")
        continue
    d = np.load(f"data/gwtc5_pe/{r.event}.npz")
    q_min = float(priors.loc[r.event, "q_min"])
    z_max = float(np.interp(priors.loc[r.event, "dl_max"], dl_fine, z_fine))
    row = dict(r) | {"ln_mchirp": np.log(np.median(d["chirp_mass_source"])), "q_median_pe": np.median(d["mass_ratio"]),
                     "z_median_pe": np.median(d["redshift"]), "q_min": q_min, "z_max_prior": z_max}
    # mass ratio
    q = np.clip(d["mass_ratio"], q_min, 1.0)
    weight = (1.0 / q) * np.exp(-post.pe_prior_q(q))
    mu, sigma = fit_truncated_gaussian(np.log(q), weight, np.log(q_min), 0.0)
    row["mu_ln_q_like"] = mu
    row["sigma_ln_q_like"] = sigma
    grid = np.linspace(np.log(q_min), 0.0, 800)
    lp = -0.5 * ((grid - mu) / sigma) ** 2 + post.pe_prior_q(np.exp(grid)) + grid
    cdf = np.cumsum(np.exp(lp - lp.max()))
    row["q_median_model"] = np.exp(grid[np.searchsorted(cdf, 0.5 * cdf[-1])])
    # redshift
    zs = d["redshift"]
    weight = np.exp(-np.interp(np.log(zs), np.log(z_fine), log_prior_ln_z))
    mu, sigma = fit_truncated_gaussian(np.log(zs), weight, np.log(z_fine[0]), np.log(z_max))
    row["mu_ln_z_like"] = mu
    row["sigma_ln_z_like"] = sigma
    lp = -0.5 * ((np.log(z_fine) - mu) / sigma) ** 2 + log_prior_ln_z
    lp[z_fine > z_max] = -np.inf
    cdf = np.cumsum(np.exp(lp - lp.max()))
    row["z_median_model"] = z_fine[np.searchsorted(cdf, 0.5 * cdf[-1])]
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("data/o4_measurement_errors_v3.csv", index=False)
print(f"{len(out)} events written to data/o4_measurement_errors_v3.csv")
for v, pe, model in [("ln_q", "q_median_pe", "q_median_model"), ("ln_z", "z_median_pe", "z_median_model")]:
    diff = np.log(out[model] / out[pe])
    print(f"{v}: likelihood width 10/50/90% {np.round(np.quantile(out[f'sigma_{v}_like'], [0.1, 0.5, 0.9]), 3)}; "
          f"self-check ln(model / PE median): median {diff.median():+.3f}, 5/95% {np.quantile(diff, 0.05):+.3f}/{np.quantile(diff, 0.95):+.3f}")
print(f"q_min values: {out.q_min.value_counts().head(8).to_dict()}")
