"""Extract mass-ratio, chirp-mass and redshift posterior samples of the 190 O4 BBHs of GWTC-5.0 (2026-12-05).
Purpose: build the measurement model for the posterior network from real posteriors (the reported point estimates
are posterior medians; for poorly measured q they fall back toward the middle of the PE prior).
Reads only the posterior_samples table of one run per event, remotely (fsspec byte ranges), from the Zenodo PE
releases: GWTC-4.0 v3 (record 17602505, O4a) and GWTC-5.0 parts 1 and 2 (records 20348005, 20348006, O4b).
File list: data/gwtc5_pe/file_index.csv. Run choice: C00:Mixed when present, else the run whose median m1 and m2
are closest to the catalog values in data/gwtc50_cumulative_default_pe.csv.
Output: data/gwtc5_pe/<event>.npz (mass_ratio, chirp_mass, chirp_mass_source, redshift, mass_1_source,
mass_2_source) and data/gwtc5_pe/runs.csv.
Usage: .venv311/bin/python scripts/selection/extract_gwtc5_pe_q.py [shard n_shards]"""
import os
import sys
import time
import fsspec
import h5py
import numpy as np
import pandas as pd

OUT = "data/gwtc5_pe"
FIELDS = ["mass_ratio", "chirp_mass", "chirp_mass_source", "redshift", "mass_1_source", "mass_2_source"]
index = pd.read_csv(f"{OUT}/file_index.csv")
cat = pd.read_csv("data/gwtc50_cumulative_default_pe.csv").set_index("event")
RUN_CHOICE = {}
if os.path.exists(f"{OUT}/run_choice_o4b_part1.csv"):
    RUN_CHOICE = dict(pd.read_csv(f"{OUT}/run_choice_o4b_part1.csv").values)
SHARD, N_SHARDS = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
for i, r in index.iterrows():
    if i % N_SHARDS != SHARD:
        continue
    path = f"{OUT}/{r.event}.npz"
    if os.path.exists(path):
        continue
    t = time.time()
    url = f"https://zenodo.org/records/{r.record}/files/{r.key}"
    for attempt in range(8):
        try:
            f = fsspec.open(url, "rb", block_size=2 ** 24, cache_type="blockcache").open()
            h = h5py.File(f, "r")
            runs = [k for k in h.keys() if k.startswith("C0")]
            # pick the run
            if r.event in RUN_CHOICE:
                # run picked from the release's PESummary table (medians closest to the catalog), no sample reads
                run = RUN_CHOICE[r.event]
            elif any(k.endswith(":Mixed") for k in runs):
                run = [k for k in runs if k.endswith(":Mixed")][0]
            else:
                best = None
                for k in runs:
                    d = h[k]["posterior_samples"]
                    if "mass_1_source" not in d.dtype.names:
                        continue
                    m1 = np.median(d["mass_1_source"]); m2 = np.median(d["mass_2_source"])
                    dist = abs(m1 - cat.loc[r.event, "mass_1_source"]) + abs(m2 - cat.loc[r.event, "mass_2_source"])
                    if best is None or dist < best[0]:
                        best = (dist, k)
                run = best[1]
            d = h[run]["posterior_samples"][:]
            np.savez(path, **{k: d[k] for k in FIELDS}, run=run)
            break
        except Exception as e:
            print(f"{r.event}: attempt {attempt} failed: {e}", flush=True)
            time.sleep(60 * (attempt + 1))
    else:
        continue
    print(f"{i + 1}/{len(index)} {r.event} {run} n={len(d)} q med {np.median(d['mass_ratio']):.3f} "
          f"m1 med {np.median(d['mass_1_source']):.2f} (cat {cat.loc[r.event, 'mass_1_source']}) {time.time() - t:.0f}s", flush=True)
