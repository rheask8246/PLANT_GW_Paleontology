"""
2026-12-05 copy for the final multi-physics emulator (user: rerun the solver check on cfm_v5_physics.pt).
Only changes: data set v5_physics (test cells of all 7 physics models, every 43rd per channel) and output file names.
Original: scratch_tests/solver_check.py (2026-11-09, v3 PNC).

Is a fixed-step ODE solver good enough for the PNC emulator? (2026-11-09)

Posterior training with PNC took about 11 minutes per epoch against 69 s with E5, because the adaptive dopri5
solver takes many steps on PNC's sharp velocity field. This compares, for 12 test Lambda (6 SMT, 6 CE, v3 cells):
  - time per batch of 16 catalogs x 1024 events on the GPU, for dopri5 and for fixed-step RK4 with 8, 16, 32 steps;
  - classifier AUC (the C2ST of eval_edge.py) of each solver's events against dopri5 events made with a different seed.
    The floor is dopri5 against dopri5 with two seeds; a solver at the floor cannot be told apart from dopri5;
  - shares in the edge mass ranges of eval_edge.py, solver / dopri5.

Usage:  python scratch_tests/solver_check.py <emulator checkpoint>
Writes: scratch_tests/results/solver_check_v5_physics.csv, solver_check_v5_physics_shares.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, ".")
from models.cfm_emulator import CFMEmulator, denormalize_obs, m1_from_mchirp_q

N_EVENTS = 8192
SOLVERS = [("dopri5", None), ("rk4", 8), ("rk4", 16), ("rk4", 32)]
EDGES = [("SMT", "m1", 41, 44), ("SMT", "m1", 44, 46), ("SMT", "m1", 46, 48), ("SMT", "m1", 48, 60),
         ("CE", "m1", 25, 30), ("CE", "m1", 30, 35), ("CE", "m2", 16, 20), ("CE", "m2", 20, 25)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = CFMEmulator(lambda_dim=len(ck["lambda_cols"]), context_dim=int(ck.get("context_dim", 128)), hidden_dim=int(ck.get("hidden_dim", 256)),
                    edge_net=bool((ck.get("edge_options") or {}).get("edge_net", False)))
model.load_state_dict(ck["model_state"])
model.eval().to(device)
normalizer = ck["normalizer"]


def physical(x):
    return denormalize_obs(x.reshape(-1, 3), normalizer)


def features(x):
    return np.column_stack([np.log(x[:, 0]), x[:, 1], np.log(np.maximum(x[:, 2], 1e-6))])


def auc(a, b):
    X = np.vstack([features(a), features(b)])
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_depth=4, random_state=0), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def masses(x):
    q = np.clip(x[:, 1], 1e-4, 1 - 1e-4)
    m1 = m1_from_mchirp_q(x[:, 0], q)
    return m1, q * m1


@torch.inference_mode()
def draw(lam, method, steps, seed):
    lam_t = torch.from_numpy(lam).view(1, -1).to(device)
    x = model.sample(lam_t, N_EVENTS, device=device, seeds=[seed], method=method, n_euler_steps=steps)
    return physical(x.cpu().numpy())


# ---- timing on a posterior-sized batch: 16 catalogs of 1024 events ----
table = pd.read_csv("data/v5_physics/hyperparam_table_encoded.csv")
test = table.iloc[json.load(open("data/v5_physics/splits.json"))["test"]]
batch = torch.from_numpy(test[ck["lambda_cols"]].to_numpy(np.float32)[:16]).to(device)
timing = {}
for method, steps in SOLVERS:
    with torch.inference_mode():
        model.sample(batch, 1024, device=device, seeds=list(range(16)), method=method, n_euler_steps=steps)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for repeat in range(3):
            model.sample(batch, 1024, device=device, seeds=list(range(16 * repeat, 16 * repeat + 16)), method=method, n_euler_steps=steps)
        if device.type == "cuda":
            torch.cuda.synchronize()
    timing[(method, steps)] = (time.time() - t0) / 3
    print(f"{method} {steps}: {timing[(method, steps)]:.2f} s per batch of 16 x 1024", flush=True)

# ---- accuracy ----
rows = []
pools = {}
for channel in ["SMT", "CE"]:
    cells = test[test["channel"] == channel].iloc[::43][:6]
    for i, (_, row) in enumerate(cells.iterrows()):
        lam = row[ck["lambda_cols"]].to_numpy(np.float32)
        reference = draw(lam, "dopri5", None, 1000 + i)
        for method, steps in SOLVERS:
            x = draw(lam, method, steps, 2000 + i)
            name = f"{method}_{steps}" if steps else method
            rows.append({"channel": channel, "key": row["key"], "physics": "/".join(f"{row[c]:.3f}" for c in ["lambda_12", "lambda_13", "lambda_14"]), "solver": name, "auc_vs_dopri5": auc(x, reference),
                         "seconds_per_batch": timing[(method, steps)]})
            pools.setdefault((channel, name), []).append(x)
        pools.setdefault((channel, "reference"), []).append(reference)
        print(channel, i, {r["solver"]: round(r["auc_vs_dopri5"], 4) for r in rows[-len(SOLVERS):]}, flush=True)

result = pd.DataFrame(rows)
result.to_csv("scratch_tests/results/solver_check_v5_physics.csv", index=False)
print("\nMedian AUC against dopri5 with another seed (the dopri5 row is the floor), and time per batch:")
print(result.groupby(["channel", "solver"])[["auc_vs_dopri5", "seconds_per_batch"]].median().to_string(float_format=lambda v: f"{v:.4f}"))

share_rows = []
for channel, mass, lo, hi in EDGES:
    index = 0 if mass == "m1" else 1
    ref = masses(np.vstack(pools[(channel, "reference")]))[index]
    ref_share = np.mean((ref >= lo) & (ref < hi))
    row = {"channel": channel, "range": f"{mass} {lo}-{hi}", "reference_share": ref_share}
    for method, steps in SOLVERS:
        name = f"{method}_{steps}" if steps else method
        x = masses(np.vstack(pools[(channel, name)]))[index]
        row[name] = np.mean((x >= lo) & (x < hi)) / max(ref_share, 1e-12)
    share_rows.append(row)
shares = pd.DataFrame(share_rows)
shares.to_csv("scratch_tests/results/solver_check_v5_physics_shares.csv", index=False)
print("\nEdge shares, solver / dopri5 reference (dopri5 column = seed-to-seed scatter):")
print(shares.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
