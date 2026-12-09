"""Read the analytic PE priors (mass ratio, chirp mass, luminosity distance) of the run we took samples from (2026-12-05).
The q prior's lower limit differs between events (0.05 for most O4a events, larger for some O4b events), and the fits
in fit_pe_q_likelihood.py need the event's own limits.
Input: data/gwtc5_pe/file_index.csv and the run name stored in each data/gwtc5_pe/<event>.npz.
Output: data/gwtc5_pe/priors.csv (event, run, q_min, q_max, mchirp_min, mchirp_max, dl_min, dl_max, dl_prior).
Usage (login node, network): .venv311/bin/python -u scripts/selection/extract_gwtc5_pe_priors.py"""
import re
import time
import fsspec
import h5py
import numpy as np
import pandas as pd


def number(text, key):
    match = re.search(key + r"=([0-9.eE+-]+)", text)
    return float(match.group(1)) if match else np.nan


index = pd.read_csv("data/gwtc5_pe/file_index.csv")
rows = []
for i, r in index.iterrows():
    run = str(np.load(f"data/gwtc5_pe/{r.event}.npz")["run"])
    url = f"https://zenodo.org/records/{r.record}/files/{r.key}"
    for attempt in range(8):
        try:
            f = fsspec.open(url, "rb", block_size=2 ** 22, cache_type="blockcache").open()
            h = h5py.File(f, "r")
            # C00:Mixed has no priors group, and some SEOBNRv5PHM runs have no analytic priors; the other runs share them
            with_priors = [k for k in h.keys() if k.startswith("C00") and "priors" in h[k] and "analytic" in h[k]["priors"]]
            prior_run = run if run in with_priors else with_priors[0]
            analytic = h[prior_run]["priors"]["analytic"]
            q_text = analytic["mass_ratio"][()][0].decode()
            mc_text = analytic["chirp_mass"][()][0].decode()
            dl_text = analytic["luminosity_distance"][()][0].decode()
            break
        except Exception as error:
            print(f"  {r.event} attempt {attempt}: {error}", flush=True)
            time.sleep(60 * (attempt + 1))
    else:
        raise RuntimeError(f"{r.event}: priors not read after 8 attempts (see extract_gwtc5_pe_priors_rest.py)")
    rows.append(dict(event=r.event, run=run, prior_run=prior_run,
                     q_min=number(q_text, "minimum"), q_max=number(q_text, "maximum"),
                     mchirp_min=number(mc_text, "minimum"), mchirp_max=number(mc_text, "maximum"),
                     dl_min=number(dl_text, "minimum"), dl_max=number(dl_text, "maximum"),
                     dl_prior=dl_text.split("(")[0], q_prior=q_text.split("(")[0]))
    print(f"{i + 1}/{len(index)} {r.event} q_min {rows[-1]['q_min']} dl {rows[-1]['dl_prior']} max {rows[-1]['dl_max']}", flush=True)
    pd.DataFrame(rows).to_csv("data/gwtc5_pe/priors.csv", index=False)
print("done")
