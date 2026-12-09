"""Finish data/gwtc5_pe/priors.csv for events the first pass did not reach (2026-12-05).
Same reading as extract_gwtc5_pe_priors.py, but it looks for analytic priors in every run of the file
(not only C00 runs) and records NaN limits, with a note, when no run has them, instead of retrying.
Usage (login node, network): .venv311/bin/python -u scripts/selection/extract_gwtc5_pe_priors_rest.py"""
import re
import fsspec
import h5py
import numpy as np
import pandas as pd


def number(text, key):
    match = re.search(key + r"=([0-9.eE+-]+)", text)
    return float(match.group(1)) if match else np.nan


index = pd.read_csv("data/gwtc5_pe/file_index.csv")
done = pd.read_csv("data/gwtc5_pe/priors.csv")
rows = done.to_dict("records")
for i, r in index.iterrows():
    if r.event in set(done.event):
        continue
    run = str(np.load(f"data/gwtc5_pe/{r.event}.npz")["run"])
    url = f"https://zenodo.org/records/{r.record}/files/{r.key}"
    f = fsspec.open(url, "rb", block_size=2 ** 22, cache_type="blockcache").open()
    h = h5py.File(f, "r")
    runs = [k for k in h.keys() if isinstance(h[k], h5py.Group)]
    with_analytic = [k for k in runs if "priors" in h[k] and "analytic" in h[k]["priors"]]
    print(f"{r.event}: runs {runs}; with analytic priors {with_analytic}; priors groups "
          f"{ {k: list(h[k]['priors'].keys()) for k in runs if 'priors' in h[k]} }", flush=True)
    row = dict(event=r.event, run=run, prior_run="", q_min=np.nan, q_max=np.nan, mchirp_min=np.nan, mchirp_max=np.nan,
               dl_min=np.nan, dl_max=np.nan, dl_prior="", q_prior="")
    if with_analytic:
        prior_run = run if run in with_analytic else with_analytic[0]
        analytic = h[prior_run]["priors"]["analytic"]
        q_text = analytic["mass_ratio"][()][0].decode()
        mc_text = analytic["chirp_mass"][()][0].decode()
        dl_text = analytic["luminosity_distance"][()][0].decode()
        row.update(prior_run=prior_run, q_min=number(q_text, "minimum"), q_max=number(q_text, "maximum"),
                   mchirp_min=number(mc_text, "minimum"), mchirp_max=number(mc_text, "maximum"),
                   dl_min=number(dl_text, "minimum"), dl_max=number(dl_text, "maximum"),
                   dl_prior=dl_text.split("(")[0], q_prior=q_text.split("(")[0])
    rows.append(row)
    print(f"{i + 1}/{len(index)} {r.event} q_min {row['q_min']} dl {row['dl_prior']} max {row['dl_max']}", flush=True)
    pd.DataFrame(rows).to_csv("data/gwtc5_pe/priors.csv", index=False)
print("done")
