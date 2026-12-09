"""
Collect what the results-review figures of the final emulator need (2026-11-11).

Part "cells": the same test cells as scratch_tests/eval_edge.py (every 6th test Lambda per channel, 42 each).
  For every cell: the simulator's events (with parent index, m1, m2) and 20,000 emulator events.
  Writes results/paper/<tag>_cells.parquet

Part "train", "val" or "test": catalog-scale test on catalogs that mix SMT and CE by rate, as real catalogs do.
  40 Lambda of that split (seed 0). At each Lambda:
    - each channel's share comes from the two cells' merger rates;
    - the emulator makes 10,000 events per channel once; each trial subsamples them;
    - K = 10 trials, each with a new parent-disjoint split of both simulator cells into halves A and B,
      new subsamples, and a new classifier seed (docs/emulator_test_procedure_2026-11-11.md):
        mixed half A (3,000 events), mixed half B (3,000), mixed emulator sample (3,000)
        C2ST AUC and PQMass chi-squared for emulator vs B and for A vs B (the floor)
  Writes results/paper/<tag>_mixed_<split>.csv (one row per Lambda and trial)
     and results/paper/<tag>_mixed_<split>_events.parquet (the first trial's B and emulator samples, for overlays)

Usage:  python scripts/paper_figures/emulator_review_run.py <checkpoint> <data> <tag> <part>
        e.g. checkpoints/cfm_v4_PNC.pt v4 v4_PNC cells
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from pqm import pqm_chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, ".")
from models.cfm_emulator import CFMEmulator, generate_catalog, m1_from_mchirp_q

checkpoint_path, data, tag, part = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
OUT = "results/paper"
os.makedirs(OUT, exist_ok=True)
OBS = ["mchirp", "q", "z"]
CHANNELS = ["SMT", "CE"]
EVERY_NTH = 6
N_EMULATOR_CELL = 20000
N_EMULATOR_MIXED = 10000
N_MIXED = 3000
LAMBDAS_PER_SPLIT = 40
K_TRIALS = 10
SMOKE = os.environ.get("SMOKE") == "1"     # tiny run to check the script
if SMOKE:
    LAMBDAS_PER_SPLIT = 1
    K_TRIALS = 2
    N_EMULATOR_CELL = 2000
    N_EMULATOR_MIXED = 2000
    tag = tag + "_smoke"
torch.manual_seed(0)

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
model = CFMEmulator(lambda_dim=len(checkpoint["lambda_cols"]),
                    context_dim=int(checkpoint.get("context_dim", 128)),
                    hidden_dim=int(checkpoint.get("hidden_dim", 256)),
                    edge_net=bool(checkpoint.get("edge_options", {}).get("edge_net", False)))
model.load_state_dict(checkpoint["model_state"])
model.eval()

table = pd.read_csv(f"data/{data}/hyperparam_table_encoded.csv")
splits = json.load(open(f"data/{data}/splits.json"))
# 2026-11-23 (v5): STORE gives the store path when the file name differs from the folder (data/v5zbug_fiducial keeps
# sspc_v5_fiducial.hdf5). RATE_COLUMN picks the rate stored with each cell (it sets the SMT/CE mix in the plots):
# the default is the intrinsic rate (v4); the detected population (v5) uses detected_rate_yr.
store_path = os.environ.get("STORE", f"data/{data}/sspc_{data}.hdf5")
store = pd.HDFStore(store_path, mode="r")
RATE_COLUMN = os.environ.get("RATE_COLUMN", "rate_per_gpc3_yr")


def emulate(row, n):
    lambda_vector = row[checkpoint["lambda_cols"]].values.astype(np.float32)
    events = generate_catalog(lambda_vector, n, model, checkpoint["normalizer"])[OBS].copy()
    q = np.clip(events["q"].to_numpy(), 1e-4, 1 - 1e-4)
    events["m1"] = m1_from_mchirp_q(events["mchirp"].to_numpy(), q)
    events["m2"] = q * events["m1"]
    return events


def features(x):
    return np.column_stack([np.log(x[:, 0]), x[:, 1], np.log(x[:, 2])])


def auc(a, b, seed):
    X = np.vstack([features(a), features(b)])
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    classifier = HistGradientBoostingClassifier(max_depth=4, random_state=seed)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(classifier, X, y, cv=folds, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def pqmass(a, b):
    return float(np.mean(pqm_chi2(a, b, num_refs=100, re_tessellation=30, z_score_norm=True)))


# =====================================================================
# Part "cells": per-cell simulator and emulator samples
# =====================================================================
if part == "cells":
    # 2026-11-23: CELL_PART=k/n makes only cells k, k+n, k+2n, ... of each channel, so n jobs can run side by side.
    # Each writes <tag>_cells_part<k>of<n>.parquet; the plot script reads the parts when the single file is absent.
    cell_part = os.environ.get("CELL_PART")
    out_file = f"{OUT}/{tag}_cells.parquet"
    if cell_part is not None:
        part_k, part_n = [int(v) for v in cell_part.split("/")]
        out_file = f"{OUT}/{tag}_cells_part{part_k}of{part_n}.parquet"
    test = table.iloc[splits["test"]]
    collected = []
    for channel in CHANNELS:
        cells = test[test["channel"] == channel].iloc[::EVERY_NTH]
        if SMOKE:
            cells = cells.iloc[:1]
        for i, (_, row) in enumerate(cells.iterrows()):
            if cell_part is not None and i % part_n != part_k:
                continue
            simulator = store.select(row["key"], columns=OBS + ["m1", "m2", "parent_idx"]).reset_index(drop=True)
            simulator = simulator.assign(source="simulator", key=row["key"], channel=channel, cell=i,
                                         mu0=float(row["mu0"]), rate=float(row[RATE_COLUMN]))
            emulator = emulate(row, N_EMULATOR_CELL)
            emulator = emulator.assign(source="emulator", parent_idx=-1, key=row["key"], channel=channel, cell=i,
                                       mu0=float(row["mu0"]), rate=float(row[RATE_COLUMN]))
            collected.append(simulator)
            collected.append(emulator)
            print(channel, i, "of", len(cells), row["key"], flush=True)
    events = pd.concat(collected, ignore_index=True)
    events.to_parquet(out_file, index=False)
    print("wrote", out_file, len(events), "rows")

# =====================================================================
# Part "train" / "val" / "test": catalog-scale test on mixed catalogs
# =====================================================================
else:
    rng = np.random.default_rng({"train": 0, "val": 1, "test": 2}[part])
    rows = table.iloc[splits[part]].copy()
    rows["lam"] = rows["key"].str.split("/").str[-1]
    counts = rows.groupby("lam")["channel"].nunique()
    lambdas = counts[counts == len(CHANNELS)].index.to_numpy()
    picked = rng.choice(lambdas, size=min(LAMBDAS_PER_SPLIT, len(lambdas)), replace=False)

    results = []
    overlay = []
    for number, lam in enumerate(picked):
        cells = rows[rows["lam"] == lam].set_index("channel")
        rates = cells.loc[CHANNELS, "rate_per_gpc3_yr"].to_numpy()
        share_smt = rates[0] / rates.sum()
        simulator = {}
        emulator = {}
        for channel in CHANNELS:
            simulator[channel] = store.select(cells.loc[channel, "key"], columns=OBS + ["parent_idx"]).reset_index(drop=True)
            emulator[channel] = emulate(cells.loc[channel], N_EMULATOR_MIXED)
        for trial in range(K_TRIALS):
            n_smt = rng.binomial(N_MIXED, share_smt)
            n_by_channel = {"SMT": n_smt, "CE": N_MIXED - n_smt}
            a_parts, b_parts, e_parts = [], [], []
            for channel in CHANNELS:
                n = n_by_channel[channel]
                if n == 0:
                    continue
                events = simulator[channel]
                parents = events["parent_idx"].unique()
                in_a = np.isin(events["parent_idx"], parents[rng.random(len(parents)) < 0.5])
                a = events.loc[in_a, OBS].to_numpy()
                b = events.loc[~in_a, OBS].to_numpy()
                a_parts.append(a[rng.choice(len(a), n, replace=len(a) < n)])
                b_parts.append(b[rng.choice(len(b), n, replace=len(b) < n)])
                e = emulator[channel][OBS].to_numpy()
                e_parts.append(e[rng.choice(len(e), n, replace=False)])
            A = np.vstack(a_parts)
            B = np.vstack(b_parts)
            E = np.vstack(e_parts)
            seed = 1000 * number + trial
            results.append({"split": part, "lam": lam, "trial": trial, "mu0": float(cells["mu0"].iloc[0]), "share_smt": share_smt,
                            "auc_emu": auc(E, B, seed), "auc_floor": auc(A, B, seed),
                            "chi2_emu": pqmass(E, B), "chi2_floor": pqmass(A, B)})
            if trial == 0:
                overlay.append(pd.DataFrame(B, columns=OBS).assign(source="simulator", lam=lam))
                overlay.append(pd.DataFrame(E, columns=OBS).assign(source="emulator", lam=lam))
        last = pd.DataFrame(results[-K_TRIALS:])
        print(f"{part} {number + 1}/{len(picked)} {lam}: AUC emu {last['auc_emu'].mean():.4f} floor {last['auc_floor'].mean():.4f}; "
              f"chi2 emu {last['chi2_emu'].mean():.1f} floor {last['chi2_floor'].mean():.1f}", flush=True)
    pd.DataFrame(results).to_csv(f"{OUT}/{tag}_mixed_{part}.csv", index=False)
    pd.concat(overlay, ignore_index=True).to_parquet(f"{OUT}/{tag}_mixed_{part}_events.parquet", index=False)
    print("wrote", f"{OUT}/{tag}_mixed_{part}.csv")
store.close()
