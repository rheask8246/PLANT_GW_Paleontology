"""
Compare an emulator with the simulator on held-out test cells: the standard two-sample tests against the
noise floor, plus event shares at the sharp edges of the population. Every 6th test Lambda, SMT and CE.

Each cell's parents are split into halves A and B that share no COMPAS binary. Since 2026-11-10 the split is
repeated N_SPLITS = 5 times per cell (new split, new subsamples each time) and the scores are averaged, so the floor
is not one random split's luck; the spread between splits is stored too. Earlier results used one split per cell.
  classifier AUC, 8192 events per side (fewer if a half is smaller): emulator vs B, and A vs B
  PQMass chi-squared, 5000 events per side: emulator vs B, and A vs B

Repeated-trial version (2026-11-11, docs/emulator_test_procedure_2026-11-11.md):
  N_SPLITS (environment variable, default 5) sets the number of random parent-disjoint splits per cell.
  Every split uses a new split, new subsamples, a new classifier seed and new cross-validation folds, and every
  split's scores are saved to edge_eval_<tag>_splits.csv, so the floor runs can serve as each test's empirical null.
  PQMass p-values (chi-squared with 99 degrees of freedom, Lemos et al. 2024) are saved for emulator and floor.
  MU0_MAX=x tests every test cell with mu0 < x instead of every 6th (for the low-metallicity corner).
  CELL_PART=k/n runs only cells k, k+n, k+2n, ... of each channel, so a run can be spread over several jobs;
  the outputs then carry the suffix _part<k>of<n> and scratch_tests/summarize_edge_repeated.py combines them.

Usage:  python scratch_tests/eval_edge.py <checkpoint | baseline:kind | diffusion:checkpoint> <tag> [data]
Writes: scratch_tests/results/edge_eval_<tag>.csv, edge_eval_<tag>_shares.csv and edge_eval_<tag>_splits.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from pqm import pqm_chi2
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, ".")
from models.cfm_emulator import CFMEmulator, generate_catalog, m1_from_mchirp_q

checkpoint_path, tag = sys.argv[1], sys.argv[2]
DATA = sys.argv[3] if len(sys.argv) > 3 else "v3"  # data set to test against (v4 = 1 solar-mass kernel, 2026-11-09)
EVERY_NTH = 6
N_SPLITS = int(os.environ.get("N_SPLITS", 5))
PART = os.environ.get("CELL_PART")   # "k/n" or None
N_EMULATOR = 20000
N_C2ST = 8192
N_PQM = 5000
OBS = ["mchirp", "q", "z"]
EDGES = [("SMT", "m1", 41, 44), ("SMT", "m1", 44, 46), ("SMT", "m1", 46, 48), ("SMT", "m1", 48, 60), ("CE", "m1", 25, 30), ("CE", "m1", 30, 35), ("CE", "m2", 16, 20), ("CE", "m2", 20, 25)]
torch.manual_seed(0)

# A simple untrained baseline instead of an emulator checkpoint: "baseline:nearest", "baseline:kernel" or
# "baseline:gaussian" (models/simple_baselines.py, 2026-11-16). Everything else in this script is unchanged.
baseline = None
if checkpoint_path.startswith("baseline:"):
    from models.simple_baselines import SimpleBaseline
    baseline = SimpleBaseline(checkpoint_path.split(":")[1], DATA)
# "diffusion:<checkpoint>" loads a diffusion emulator from scripts/04b_diffusion_emulator.py (2026-12-05).
# Its generate_catalog has the same interface as the CFM's, so everything below is unchanged.
diffusion = checkpoint_path.startswith("diffusion:")
if diffusion:
    from models.diffusion_emulator import DiffusionEmulator
    from models.diffusion_emulator import generate_catalog
    checkpoint_path = checkpoint_path.split(":", 1)[1]
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DiffusionEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck["context_dim"]),
                              hidden_dim=int(ck["hidden_dim"]), n_timesteps=int(ck["n_timesteps"]))
    model.load_state_dict(ck["model_state"])
    model.eval()
if baseline is None and not diffusion:
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CFMEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck.get("context_dim", 128)), hidden_dim=int(ck.get("hidden_dim", 256)), edge_net=bool(ck.get("edge_options", {}).get("edge_net", False)))
    model.load_state_dict(ck["model_state"])
    model.eval()

table = pd.read_csv(f"data/{DATA}/hyperparam_table_encoded.csv")
# 2026-11-22: held-out physics models have no physics-input columns. PHYSICS="alpha,kick,thermal" (environment)
# gives the emulator's three inputs for such a model (log10 alpha_CE, log2(k/200)/2, log10(C/10)/log10(10/3)).
if os.environ.get("PHYSICS"):
    for column, value in zip(["lambda_12", "lambda_13", "lambda_14"], os.environ["PHYSICS"].split(",")):
        table[column] = float(value)
test = table.iloc[json.load(open(f"data/{DATA}/splits.json"))["test"]]


def features(x):
    return np.column_stack([np.log(x[:, 0]), x[:, 1], np.log(x[:, 2])])


def auc(a, b, seed=0):
    X = np.vstack([features(a), features(b)])
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    classifier = HistGradientBoostingClassifier(max_depth=4, random_state=seed)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(classifier, X, y, cv=folds, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def masses(x):
    q = np.clip(x[:, 1], 1e-4, 1 - 1e-4)
    m1 = m1_from_mchirp_q(x[:, 0], q)
    return m1, q * m1


rows = []
split_rows = []
pools = {"SMT": {"event": [], "emu": []}, "CE": {"event": [], "emu": []}}
store = pd.HDFStore(f"data/{DATA}/sspc_{DATA}.hdf5", mode="r")
for channel in ["SMT", "CE"]:
    cells = test[test["channel"] == channel].iloc[::EVERY_NTH]
    if os.environ.get("MU0_MAX"):        # targeted run: every test cell below this mu0, not every 6th (2026-11-11)
        cells = test[(test["channel"] == channel) & (test["mu0"] < float(os.environ["MU0_MAX"]))]
    cells = cells.iloc[:int(os.environ.get("EVAL_MAX_CELLS", len(cells)))]   # for smoke tests only
    for i, (_, row) in enumerate(cells.iterrows()):
        if PART is not None:
            k, n_parts = [int(v) for v in PART.split("/")]
            if i % n_parts != k:
                continue
        cell = store.select(row["key"], columns=OBS + ["parent_idx"])
        X = cell[OBS].to_numpy(np.float64)
        parents = cell["parent_idx"].to_numpy()
        r = np.random.default_rng(i)
        unique_parents = np.unique(parents)
        if baseline is None:
            emulated = generate_catalog(row[ck["lambda_cols"]].values.astype(np.float32), N_EMULATOR, model, ck["normalizer"])[OBS].to_numpy(np.float64)
        else:
            emulated = baseline(row, N_EMULATOR, np.random.default_rng(10_000 + i))
        if os.environ.get("Z_SHELL_JITTER"):
            # 2026-11-22: redraw every event's redshift uniformly inside its 0.1-wide shell, for the simulator events and
            # the emulated ones alike. This removes the within-shell structure of the detected cells (their sawtooth,
            # a data artefact) from every sample, so the test compares everything else on equal terms.
            jitter = np.random.default_rng(20_000 + i)
            X = X.copy()
            emulated = emulated.copy()
            for sample in (X, emulated):
                shell = np.floor(sample[:, 2] / 0.1)
                sample[:, 2] = (shell + jitter.random(len(sample))) * 0.1
        scores = {"auc_emu": [], "auc_floor": [], "chi2_emu": [], "chi2_floor": []}
        for split in range(N_SPLITS):
            in_a = np.isin(parents, unique_parents[r.random(len(unique_parents)) < 0.5])
            A, B = X[in_a], X[~in_a]
            n = min(N_C2ST, len(A), len(B))
            a = A[r.choice(len(A), n, replace=False)]
            b = B[r.choice(len(B), n, replace=False)]
            e = emulated[r.choice(len(emulated), n, replace=False)]
            n_pqm = min(N_PQM, n)
            seed = 1000 * i + split
            auc_emu = auc(e, b, seed)
            auc_floor = auc(a, b, seed)
            chi2_emu = float(np.mean(pqm_chi2(e[:n_pqm], b[:n_pqm], num_refs=100, re_tessellation=30, z_score_norm=True)))
            chi2_floor = float(np.mean(pqm_chi2(a[:n_pqm], b[:n_pqm], num_refs=100, re_tessellation=30, z_score_norm=True)))
            scores["auc_emu"].append(auc_emu)
            scores["auc_floor"].append(auc_floor)
            scores["chi2_emu"].append(chi2_emu)
            scores["chi2_floor"].append(chi2_floor)
            split_rows.append({"key": row["key"], "channel": channel, "cell": i, "split": split, "n": n, "n_pqm": n_pqm,
                               "auc_emu": auc_emu, "auc_floor": auc_floor, "chi2_emu": chi2_emu, "chi2_floor": chi2_floor,
                               "p_pqm_emu": float(stats.chi2.sf(chi2_emu, 99)), "p_pqm_floor": float(stats.chi2.sf(chi2_floor, 99))})
        record = {"key": row["key"], "channel": channel, "mu0": float(row["mu0"]), "n": n, "n_splits": N_SPLITS}
        for name, values in scores.items():
            record[name] = float(np.mean(values))           # average over splits (same column names as before)
            record[name + "_sd"] = float(np.std(values))     # spread between splits
        record["auc_excess_sd"] = float(np.std(np.array(scores["auc_emu"]) - np.array(scores["auc_floor"])))
        record["chi2_excess_sd"] = float(np.std(np.array(scores["chi2_emu"]) - np.array(scores["chi2_floor"])))
        rows.append(record)
        pools[channel]["event"].append(X)
        pools[channel]["emu"].append(emulated)
        print(channel, i, "of", len(cells), {k: round(record[k], 4) for k in ["auc_emu", "auc_floor", "chi2_emu", "chi2_floor"]}, flush=True)
store.close()

suffix = "" if PART is None else "_part%sof%s" % tuple(PART.split("/"))
result = pd.DataFrame(rows)
result.to_csv(f"scratch_tests/results/edge_eval_{tag}{suffix}.csv", index=False)
pd.DataFrame(split_rows).to_csv(f"scratch_tests/results/edge_eval_{tag}{suffix}_splits.csv", index=False)
rng = np.random.default_rng(0)
for channel in ["SMT", "CE"]:
    g = result[result["channel"] == channel]
    excess = (g["auc_emu"] - g["auc_floor"]).to_numpy()
    boot = [np.median(rng.choice(excess, len(excess))) for _ in range(2000)]
    print(f"{tag} {channel}: median excess AUC {np.median(excess):.4f} ({np.percentile(boot, 2.5):.4f} to {np.percentile(boot, 97.5):.4f}), within 0.02 {np.mean(excess <= 0.02):.2f}; median chi2 emulator {g['chi2_emu'].median():.1f}, floor {g['chi2_floor'].median():.1f}", flush=True)

shares = []
for channel, mass, lo, hi in EDGES:
    index = 0 if mass == "m1" else 1
    event = masses(np.vstack(pools[channel]["event"]))[index]
    emu = masses(np.vstack(pools[channel]["emu"]))[index]
    s_event, s_emu = np.mean((event >= lo) & (event < hi)), np.mean((emu >= lo) & (emu < hi))
    shares.append({"channel": channel, "mass": mass, "range": f"{lo}-{hi}", "event": s_event, "emulator": s_emu, "emulator_over_event": s_emu / max(s_event, 1e-12),
                   "event_count": int(np.sum((event >= lo) & (event < hi))), "event_total": len(event),
                   "emu_count": int(np.sum((emu >= lo) & (emu < hi))), "emu_total": len(emu)})
shares = pd.DataFrame(shares)
shares.to_csv(f"scratch_tests/results/edge_eval_{tag}{suffix}_shares.csv", index=False)
print(shares.to_string(float_format=lambda v: f"{v:.5f}"), flush=True)
print("largest m1, 99.9th pct: SMT emulator %.1f, events %.1f" % (np.percentile(masses(np.vstack(pools["SMT"]["emu"]))[0], 99.9), np.percentile(masses(np.vstack(pools["SMT"]["event"]))[0], 99.9)), flush=True)
