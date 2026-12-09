"""
Calibration of the detected-catalog posterior (checkpoints/v5_post) on SIMULATOR catalogs, per binary-physics model,
2026-11-17. No training.

For each of the seven COMPAS models and each of the 252 test Lambda: one catalog of N detected events, SMT and CE
mixed by the cell's detected rates (sum_weight of data/v5_<model>), drawn without replacement from the cell's
simulator events, with the same O4-like measurement noise as in training (data/o4_measurement_errors.csv).
The truth's credibility (highest-density, physical units) and its place in each 90% central interval, as in
scripts/pipeline_plots/step7b_coverage_by_channel.py.

2026-11-22: SOURCE=emulator (environment) draws the SMT and CE events from the emulator checkpoints/cfm_v5_physics.pt
at each test cell's inputs instead of from the simulator cell; the SMT/CE share and the noise are unchanged. Compares
calibration on the distribution the network was trained on (emulator) with the full pipeline (simulator).

Usage:  python scratch_tests/eval_v5_posterior.py <N> [posterior name, default v5_post]
Writes: scratch_tests/results/eval_v5_posterior_<name>_N<N>.json, and _summaries.npz with the network's catalog summary
        vector per catalog and model (2026-11-18; input to scratch_tests/misspecification_v5.py)
"""
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from models.ensemble_posterior import load_posterior_member, posterior_setup

posterior_script = import_module("05_posterior_network")

N_EVENTS = int(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else "v5_post"
MODELS = ["fiducial", "low_alpha", "high_alpha", "low_kick", "high_kick", "low_thermal", "high_thermal"]
# MODELS="a b" (environment) tests other data sets, e.g. the held-out physics variants (2026-11-17)
MODELS = os.environ.get("MODELS", " ".join(MODELS)).split()
TAG = os.environ.get("TAG", "")
PARAMS = ["sfr_a", "sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]
THETA_COLUMNS = [f"sspc_{p}_mean" for p in PARAMS]
N_SAMPLES = 1000
torch.manual_seed(0)

posterior = load_posterior_member(Path(f"checkpoints/{name}"), "lite", torch.device("cpu"))
posterior.eval()
normalizer, _ = posterior_setup(f"checkpoints/{name}")
posterior_script.load_noise_table(posterior_script.noise_table_of(f"checkpoints/{name}"))  # 2026-12-05: table of the network

SOURCE = os.environ.get("SOURCE", "simulator")
if SOURCE == "emulator":
    TAG = TAG + "_emulator"
    emulator, emulator_lambda_cols, emulator_normalizer = posterior_script.load_frozen_emulator(
        Path("checkpoints/cfm_v5_physics.pt"), torch.device("cpu"), "cfm")


def emulator_events(row, n_events, seed):
    """n_events emulator events (mchirp, q, z) at one test cell's inputs (cosmic history, channel, physics)."""
    if n_events == 0:
        return pd.DataFrame({"mchirp": [], "q": [], "z": []})
    lams = torch.tensor(row[emulator_lambda_cols].to_numpy(np.float32)).view(1, -1)
    with torch.no_grad():
        x = emulator.sample(lams, n_events, device=torch.device("cpu"), seeds=[seed], log_rate=torch.zeros(1, 1))
    if x.dim() == 2:
        x = x.unsqueeze(0)
    m, q, z = posterior_script._physical_from_normalized_batch(x.numpy(), emulator_normalizer)
    return pd.DataFrame({"mchirp": m[0], "q": q[0], "z": z[0]})


def credibility_and_inside(catalog, truth):
    events = posterior_script.build_events_6d(catalog[0], catalog[1], catalog[2], normalizer)
    events = torch.from_numpy(events).float().view(1, -1, 6)
    mask = torch.ones(1, events.shape[1])
    with torch.no_grad():
        samples = posterior.sample(events, mask, num_samples=N_SAMPLES)[0]
        summary = posterior.encode_catalog(events, mask)
        points = torch.cat([samples, torch.tensor(truth, dtype=torch.float32).view(1, -1)])
        base, log_det = posterior.flow.forward_to_base(posterior._zscore(points), summary.expand(len(points), -1))
        log_prob = posterior._base_log_prob(base) + log_det + posterior._theta_log_det(points)
    credibility = float((log_prob[:-1] > log_prob[-1]).float().mean())
    s = samples.numpy()
    inside = (truth >= np.percentile(s, 5, axis=0)) & (truth <= np.percentile(s, 95, axis=0))
    return credibility, inside, summary[0].numpy(), s


results = {}
all_summaries = {}
all_samples = {}   # 2026-11-22: posterior samples and truths per model, for SBC, TARP, shrinkage and bias offline
all_truths = {}
for model in MODELS:
    data_dir = f"data/v5_{model}"
    table = pd.read_csv(f"{data_dir}/hyperparam_table_encoded.csv")
    test = table.iloc[json.load(open(f"{data_dir}/splits.json"))["test"]].copy()
    test["lam"] = test["key"].str.split("/").str[-1]
    smt = test[test["channel"] == "SMT"].set_index("lam")
    ce = test[test["channel"] == "CE"].set_index("lam")
    lambdas = sorted(set(smt.index) & set(ce.index))
    lambdas = lambdas[:int(os.environ.get("MAX_LAMBDAS", len(lambdas)))]
    rng = np.random.default_rng(0)
    store = pd.HDFStore(f"{data_dir}/sspc_v5_{model}.hdf5", mode="r")
    credibility = []
    inside = []
    summaries = []
    samples_list = []
    truths = []
    for i, lam in enumerate(lambdas):
        truth = smt.loc[lam, THETA_COLUMNS].to_numpy(dtype=np.float64)
        share = smt.loc[lam, "sum_weight"] / (smt.loc[lam, "sum_weight"] + ce.loc[lam, "sum_weight"])
        n_smt = rng.binomial(N_EVENTS, share)
        if SOURCE == "emulator":
            events_smt = emulator_events(smt.loc[lam], n_smt, 1000 + i)
            events_ce = emulator_events(ce.loc[lam], N_EVENTS - n_smt, 5000000 + i)
        else:
            events_smt = store.select(smt.loc[lam, "key"], columns=["mchirp", "q", "z"]).sample(n_smt, random_state=i)
            events_ce = store.select(ce.loc[lam, "key"], columns=["mchirp", "q", "z"]).sample(N_EVENTS - n_smt, random_state=i)
        catalog = pd.concat([events_smt, events_ce]).sample(frac=1, random_state=i)
        m, q, z = [catalog[c].to_numpy(np.float64)[None, :] for c in ["mchirp", "q", "z"]]
        # NOISE=0 (environment, 2026-12-05): no measurement noise, for the networks trained without it (ablations)
        if os.environ.get("NOISE", "1") != "0":
            m, q, z = posterior_script.add_measurement_noise(m, q, z, rng)
        c, ins, summary_vector, posterior_samples = credibility_and_inside((m[0], q[0], z[0]), truth)
        samples_list.append(posterior_samples.astype(np.float32))
        truths.append(truth)
        credibility.append(c)
        summaries.append(summary_vector)
        inside.append(ins)
    store.close()
    all_summaries[model] = np.array(summaries)
    all_samples[model] = np.array(samples_list)
    all_truths[model] = np.array(truths)
    credibility = np.array(credibility)
    results[model] = {"n_lambda": len(credibility), "joint_coverage_at_0.9": float(np.mean(credibility <= 0.9)),
                      "expected_coverage": {f"{level:.1f}": float(np.mean(credibility <= level)) for level in np.arange(0.1, 1.0, 0.1)},
                      "marginal_coverage_90": dict(zip(PARAMS, np.mean(inside, axis=0).tolist()))}
    print(f"{model:13s} N = {N_EVENTS}: joint coverage {results[model]['joint_coverage_at_0.9']:.3f}", flush=True)
json.dump({"posterior": name, "n_events": N_EVENTS, "models": results},
          open(f"scratch_tests/results/eval_v5_posterior_{name}{TAG}_N{N_EVENTS}.json", "w"), indent=1)
np.savez(f"scratch_tests/results/eval_v5_posterior_{name}{TAG}_N{N_EVENTS}_summaries.npz", **all_summaries)
np.savez_compressed(f"scratch_tests/results/eval_v5_posterior_{name}{TAG}_N{N_EVENTS}_samples.npz",
                    **{f"samples_{k}": v for k, v in all_samples.items()}, **{f"truth_{k}": v for k, v in all_truths.items()})
