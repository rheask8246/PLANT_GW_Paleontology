"""
Other distributional distances between emulator and simulator, against the same noise floor as eval_edge.py.
Thesis Chapter 5 table (requested 2026-11-21): nearest-neighbour KL divergence (Wang, Kulkarni & Verdu 2009),
sliced Wasserstein distance and maximum mean discrepancy (Gretton et al. 2007), next to C2ST and PQMass.

Same cells and splits as eval_edge.py: every 6th test Lambda of the data set, SMT and CE (42 cells each for v4).
For each cell, N_SPLITS parent-disjoint splits into halves A and B; each distance T is computed for the
emulator against B, T(E, B), and for A against B, T(A, B) (the noise floor). Excess = T(E, B) - T(A, B).
Features: log chirp mass, mass ratio, log redshift, standardized by the pooled A and B of the cell.
  KL:  1-nearest-neighbour estimator of D(E || B) (and D(A || B)), 8192 events per side.
  SW:  sliced 1-Wasserstein distance, 100 random directions, 8192 events per side.
  MMD: unbiased MMD^2 with a Gaussian kernel, bandwidth = median pairwise distance of the floor pair, 2000 per side.
The emulator can be a checkpoint or an untrained baseline ("baseline:nearest" or "baseline:kernel"),
so the table shows that each distance does detect a poor model.

Usage:  python scratch_tests/eval_distances.py <checkpoint or baseline:kind> <tag> [data, default v4]
Writes: scratch_tests/results/distances_<tag>.csv (one row per cell and split)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

sys.path.insert(0, ".")
from models.cfm_emulator import CFMEmulator, generate_catalog

checkpoint_path, tag = sys.argv[1], sys.argv[2]
DATA = sys.argv[3] if len(sys.argv) > 3 else "v4"
EVERY_NTH = 6
N_SPLITS = int(os.environ.get("N_SPLITS", 5))
N_EMULATOR = 20000
N_KNN = 8192
N_MMD = 2000
N_DIRECTIONS = 100
OBS = ["mchirp", "q", "z"]
torch.manual_seed(0)

baseline = None
if checkpoint_path.startswith("baseline:"):
    from models.simple_baselines import SimpleBaseline
    baseline = SimpleBaseline(checkpoint_path.split(":")[1], DATA)
elif checkpoint_path.startswith("diffusion:"):
    # diffusion emulator from scripts/04b_diffusion_emulator.py (2026-12-05); same generate_catalog interface
    from models.diffusion_emulator import DiffusionEmulator
    from models.diffusion_emulator import generate_catalog
    ck = torch.load(checkpoint_path.split(":", 1)[1], map_location="cpu", weights_only=False)
    model = DiffusionEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck["context_dim"]),
                              hidden_dim=int(ck["hidden_dim"]), n_timesteps=int(ck["n_timesteps"]))
    model.load_state_dict(ck["model_state"])
    model.eval()
else:
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CFMEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck.get("context_dim", 128)),
                        hidden_dim=int(ck.get("hidden_dim", 256)),
                        edge_net=bool(ck.get("edge_options", {}).get("edge_net", False)))
    model.load_state_dict(ck["model_state"])
    model.eval()

table = pd.read_csv(f"data/{DATA}/hyperparam_table_encoded.csv")
test = table.iloc[json.load(open(f"data/{DATA}/splits.json"))["test"]]


def features(x):
    return np.column_stack([np.log(x[:, 0]), x[:, 1], np.log(x[:, 2])])


def knn_kl(p, q):
    """1-nearest-neighbour estimate of D(p || q) in d dimensions (Wang, Kulkarni & Verdu 2009)."""
    n, d = p.shape
    m = len(q)
    rho = cKDTree(p).query(p, k=2)[0][:, 1]      # distance to the nearest other point of p
    nu = cKDTree(q).query(p, k=1)[0]             # distance to the nearest point of q
    rho = np.maximum(rho, 1e-12)
    nu = np.maximum(nu, 1e-12)
    return d * np.mean(np.log(nu / rho)) + np.log(m / (n - 1))


def sliced_wasserstein(p, q, directions):
    return float(np.mean([wasserstein_distance(p @ u, q @ u) for u in directions]))


def mmd2(p, q, bandwidth):
    """Unbiased MMD^2 with a Gaussian kernel."""
    def kernel(a, b):
        d2 = np.sum(a * a, 1)[:, None] + np.sum(b * b, 1)[None, :] - 2 * a @ b.T
        return np.exp(-np.maximum(d2, 0) / (2 * bandwidth ** 2))
    kpp = kernel(p, p)
    kqq = kernel(q, q)
    kpq = kernel(p, q)
    n, m = len(p), len(q)
    np.fill_diagonal(kpp, 0)
    np.fill_diagonal(kqq, 0)
    return kpp.sum() / (n * (n - 1)) + kqq.sum() / (m * (m - 1)) - 2 * kpq.mean()


rows = []
store = pd.HDFStore(f"data/{DATA}/sspc_{DATA}.hdf5", mode="r")
for channel in ["SMT", "CE"]:
    cells = test[test["channel"] == channel].iloc[::EVERY_NTH]
    cells = cells.iloc[:int(os.environ.get("EVAL_MAX_CELLS", len(cells)))]   # for smoke tests only
    for i, (_, row) in enumerate(cells.iterrows()):
        cell = store.select(row["key"], columns=OBS + ["parent_idx"])
        X = features(cell[OBS].to_numpy(np.float64))
        parents = cell["parent_idx"].to_numpy()
        unique_parents = np.unique(parents)
        if baseline is None:
            lam = row[ck["lambda_cols"]].values.astype(np.float32)
            emulated = generate_catalog(lam, N_EMULATOR, model, ck["normalizer"])[OBS].to_numpy(np.float64)
        else:
            emulated = baseline(row, N_EMULATOR, np.random.default_rng(10_000 + i))
        E_all = features(emulated)
        r = np.random.default_rng(i)
        for split in range(N_SPLITS):
            in_a = np.isin(parents, unique_parents[r.random(len(unique_parents)) < 0.5])
            A, B = X[in_a], X[~in_a]
            n = min(N_KNN, len(A), len(B))
            a = A[r.choice(len(A), n, replace=False)]
            b = B[r.choice(len(B), n, replace=False)]
            e = E_all[r.choice(len(E_all), n, replace=False)]
            centre = np.vstack([a, b]).mean(0)
            scale = np.vstack([a, b]).std(0)
            a, b, e = (a - centre) / scale, (b - centre) / scale, (e - centre) / scale
            directions = r.normal(size=(N_DIRECTIONS, 3))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            m = min(N_MMD, n)
            sub_a, sub_b, sub_e = a[:m], b[:m], e[:m]
            d_ab = np.sqrt(np.maximum(np.sum((sub_a[:500, None, :] - sub_b[None, :500, :]) ** 2, -1), 0))
            bandwidth = float(np.median(d_ab))
            record = {"key": row["key"], "channel": channel, "cell": i, "split": split, "mu0": float(row["mu0"]), "n": n,
                      "kl_emu": knn_kl(e, b), "kl_floor": knn_kl(a, b),
                      "sw_emu": sliced_wasserstein(e, b, directions), "sw_floor": sliced_wasserstein(a, b, directions),
                      "mmd_emu": mmd2(sub_e, sub_b, bandwidth), "mmd_floor": mmd2(sub_a, sub_b, bandwidth)}
            rows.append(record)
        last = pd.DataFrame(rows[-N_SPLITS:])
        print(channel, i, "of", len(cells),
              {k: round(float(last[k].mean()), 5) for k in ["kl_emu", "kl_floor", "sw_emu", "sw_floor", "mmd_emu", "mmd_floor"]},
              flush=True)
store.close()

out = pd.DataFrame(rows)
out.to_csv(f"scratch_tests/results/distances_{tag}.csv", index=False)
print("saved", f"scratch_tests/results/distances_{tag}.csv")
