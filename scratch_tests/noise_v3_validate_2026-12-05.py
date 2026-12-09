"""End-to-end check of the trainer's measurement-noise code, v1 / v2 / v3 tables (2026-12-05).
Population: LVK GWTC-5.0 Default BBH model, 500 posterior draws (same construction as noise_remaining_2026-12-05.py),
applied to the O4 found injections; 60,000 detected events drawn from the predictive mixture.
Noise: scripts/05_posterior_network.add_measurement_noise with each table loaded by load_noise_table (the code the
posterior network trains with). Observed: the 190 O4 BBHs; for comparison with v3 also their PE-sample medians.
Output: plots/thesis_checks/noise_v3_validate.png, scratch_tests/results/noise_v3_validate_2026-12-05.csv, printed
shares, KS distances, and the time per 16 x 512 batch.
Usage (compute node, imports torch): .venv311/bin/python -u scratch_tests/noise_v3_validate_2026-12-05.py"""
import sys
import time
import h5py
import numpy as np
import pandas as pd
from astropy.cosmology import Planck15
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/selection")
from importlib import import_module
from pdet_o4 import INJECTIONS
post = import_module("05_posterior_network")

LVK = "/expanse/lustre/scratch/rsenthilkumar/temp_project/GROWL-catalog-public/lvk_observations/GWTC-5_extract/gwtc5_bbh_rate_and_mass.h5"
BETA_Q = 1.0
M_MIN2 = 3.0
N_SIM = 60_000
rng = np.random.default_rng(11)


def chirp(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


# ---- observed
cat = pd.read_csv("data/gwtc50_cumulative_default_pe.csv")
o4 = cat[cat["release"].isin(["GWTC-4.1", "GWTC-5.0"]) & (cat["far"] < 1.0)].dropna(subset=["mass_1_source", "mass_2_source", "redshift"])
o4 = o4[o4["mass_2_source"] >= 3.0]
events = o4["event"].to_numpy()
observed_catalog = {"mchirp": chirp(o4.mass_1_source.values, o4.mass_2_source.values),
                    "q": o4.mass_2_source.values / o4.mass_1_source.values, "z": o4.redshift.values}
v3_table = "data/o4_measurement_errors_v3.csv"
observed_pe = {"mchirp": post.observed_mchirp(events, observed_catalog["mchirp"], v3_table),
               "q": post.observed_q(events, observed_catalog["q"], v3_table),
               "z": post.observed_z(events, observed_catalog["z"], v3_table)}
print(f"observed O4 BBHs: {len(o4)}")

# ---- population (as in noise_remaining_2026-12-05.py, predictive mixture over 500 draws)
with h5py.File(INJECTIONS, "r") as f:
    ev = f["events"]
    searches = [s.decode() if isinstance(s, bytes) else s for s in f.attrs["searches"]]
    far = np.min([ev[f"{s}_far"][:] for s in searches], axis=0)
    found = far < 1.0
    m1 = ev["mass1_source"][:][found]
    m2 = ev["mass2_source"][:][found]
    z = ev["z"][:][found]
    w_inj = ev["weights"][:][found]
    lnp = (ev["lnpdraw_mass1_source"][:] + ev["lnpdraw_mass2_source_GIVEN_mass1_source"][:] + ev["lnpdraw_z"][:])[found]
with h5py.File(LVK) as f:
    m_grid = f["default_bbh/dR_dm1_z0.2/positions"][:]
    dRdm1_draws = f["default_bbh/dR_dm1_z0.2/draws"][:].astype(np.float64)
    z_grid = f["default_bbh/rate_vs_redshift/positions"][:]
    rz_draws = f["default_bbh/rate_vs_redshift/draws"][:].astype(np.float64)
rate_at_02 = np.array([np.interp(0.2, z_grid, r) for r in rz_draws])
q_inj = m2 / m1
dvdz = 4 * np.pi * Planck15.differential_comoving_volume(z).value / 1e9
norm_q = (1 - (M_MIN2 / m1) ** (BETA_Q + 1)) / (BETA_Q + 1)
p_m2 = np.where(m2 >= M_MIN2, q_inj ** BETA_Q / np.maximum(norm_q, 1e-12) / m1, 0)
base = w_inj * p_m2 * dvdz / (1 + z) / np.exp(lnp)
weight = np.zeros_like(base)
for i in range(len(dRdm1_draws)):
    wi = base * np.interp(m1, m_grid, dRdm1_draws[i], left=0, right=0) * np.interp(z, z_grid, rz_draws[i]) / rate_at_02[i]
    weight += wi / wi.sum()
pick = rng.choice(len(weight), N_SIM, p=weight / weight.sum())
truth = {"mchirp": chirp(m1, m2)[pick], "q": q_inj[pick], "z": z[pick]}

# ---- noise, each table version, through the trainer's own function
simulated = {"no noise": truth}
for label, path in [("v1 (old)", "data/o4_measurement_errors.csv"), ("v2 (q from PE)", "data/o4_measurement_errors_v2.csv"),
                    ("v3 (q, z from PE)", v3_table)]:
    post.load_noise_table(path)
    mc_n, q_n, z_n = post.add_measurement_noise(truth["mchirp"][None, :], truth["q"][None, :], truth["z"][None, :], rng)
    simulated[label] = {"mchirp": mc_n.ravel(), "q": q_n.ravel(), "z": z_n.ravel()}
    print(f"{label}: table version {post.NOISE.get('version')}")

# ---- time per training batch (16 catalogs x 512 events), v3
batch = rng.choice(N_SIM, 16 * 512)
start = time.perf_counter()
for _ in range(5):
    post.add_measurement_noise(truth["mchirp"][batch].reshape(16, 512), truth["q"][batch].reshape(16, 512),
                               truth["z"][batch].reshape(16, 512), rng)
print(f"v3 noise: {(time.perf_counter() - start) / 5:.3f} s per 16 x 512 batch")

# ---- numbers
rows = []
for label, sim in simulated.items():
    reference = observed_pe if label.startswith("v3") else observed_catalog
    row = {"model": label,
           "Mc 7.5-10": np.mean((sim["mchirp"] >= 7.5) & (sim["mchirp"] < 10)),
           "median q": np.median(sim["q"]), "q>0.8": np.mean(sim["q"] > 0.8), "q<0.5": np.mean(sim["q"] < 0.5),
           "median z": np.median(sim["z"]), "z>0.8": np.mean(sim["z"] > 0.8)}
    for v in ["mchirp", "q", "z"]:
        row[f"KS {v}"] = ks_2samp(sim[v], reference[v]).statistic
    rows.append(row)
for label, obs in [("observed (catalog)", observed_catalog), ("observed (PE medians)", observed_pe)]:
    rows.append({"model": label, "Mc 7.5-10": np.mean((obs["mchirp"] >= 7.5) & (obs["mchirp"] < 10)),
                 "median q": np.median(obs["q"]), "q>0.8": np.mean(obs["q"] > 0.8), "q<0.5": np.mean(obs["q"] < 0.5),
                 "median z": np.median(obs["z"]), "z>0.8": np.mean(obs["z"] > 0.8)})
results = pd.DataFrame(rows)
results.to_csv("scratch_tests/results/noise_v3_validate_2026-12-05.csv", index=False)
print("KS: v3 against PE medians, others against catalog values (what each was meant to imitate)")
print(results.round(3).to_string(index=False))

# ---- figure: cumulative distributions, observed vs simulated
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
xlabel = {"mchirp": r"source chirp mass $\mathcal{M}$ [$M_\odot$]", "q": r"mass ratio $q$", "z": r"redshift $z$"}
style = {"no noise": ("0.6", ":"), "v1 (old)": ("tab:red", "--"), "v2 (q from PE)": ("tab:orange", "-."),
         "v3 (q, z from PE)": ("tab:blue", "-")}
for ax, v in zip(axes, ["mchirp", "q", "z"]):
    for label, sim in simulated.items():
        x = np.sort(sim[v])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=style[label][0], ls=style[label][1], lw=1.6, label=label)
    x = np.sort(observed_pe[v])
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color="k", lw=2, label="O4 observed (190, PE medians)")
    ax.set_xlabel(xlabel[v])
    ax.set_ylabel("cumulative fraction")
    if v == "mchirp":
        ax.set_xscale("log")
        ax.set_xlim(5, 100)
    if v == "z":
        ax.set_xlim(0, 2)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Simulated O4 detections (LVK GWTC-5.0 population) with each measurement-noise model vs the 190 O4 BBHs", fontsize=10)
fig.tight_layout()
fig.savefig("plots/thesis_checks/noise_v3_validate.png", dpi=150)
print("wrote plots/thesis_checks/noise_v3_validate.png")
