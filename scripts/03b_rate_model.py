"""
Rate model: predict each cell's total merger rate from Lambda and the channel.

The rate is exactly proportional to sfr_a (the star-formation normalization
multiplies every term of the rate equation), so the network only learns

    y = log10(rate / sfr_a)

from the other 8 parameters and the channel. The rate is then
rate = sfr_a * 10**y.

Usage:  python scripts/03b_rate_model.py data/v3 [output name, default rate_model_v3]
Writes: checkpoints/<output name>.pt, plots/03b_rate_model/<output name>.png
2026-11-17: if the table has physics columns (phys_alpha, phys_kick, phys_thermal; scripts/build_v5_physics.py),
they are extra inputs, so one model predicts the rate of every binary-physics model. For detected-population data
(data/v5_*) the rate is the detected rate (sum_weight), in detections per year.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

data_dir = Path(sys.argv[1])
output_name = sys.argv[2] if len(sys.argv) > 2 else "rate_model_v3"
torch.manual_seed(0)

PARAMS = ["sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]
CHANNELS = ["CE", "CHE", "SMT"]

# ---- data ----
table = pd.read_csv(data_dir / "hyperparam_table_encoded.csv")
splits = json.load(open(data_dir / "splits.json"))

params = table[[f"sspc_{p}_mean" for p in PARAMS]].to_numpy(dtype=np.float64)
sfr_a = table["sspc_sfr_a_mean"].to_numpy(dtype=np.float64)
rate = table["sum_weight"].to_numpy(dtype=np.float64)   # total merger rate per year

channel_onehot = np.zeros((len(table), len(CHANNELS)))
for k, name in enumerate(CHANNELS):
    channel_onehot[table["channel"] == name, k] = 1.0

y = np.log10(rate / sfr_a)

# The rate depends on mu0 (mean metallicity today) through its logarithm, and the
# prior reaches down to mu0 = 0, where the rate collapses by many orders of magnitude.
# Feeding log10(mu0) lets the network follow that collapse.
mu0_column = PARAMS.index("mu0")
params[:, mu0_column] = np.log10(params[:, mu0_column])

train = np.array(splits["train"])
val = np.array(splits["val"])
test = np.array(splits["test"])

# standardize the 8 parameters with training statistics
mean = params[train].mean(axis=0)
std = params[train].std(axis=0)
EXTRA = [c for c in ["phys_alpha", "phys_kick", "phys_thermal"] if c in table.columns]
extra = table[EXTRA].to_numpy(dtype=np.float64) if EXTRA else np.zeros((len(table), 0))
x = np.hstack([(params - mean) / std, channel_onehot, extra])

x_t = torch.tensor(x, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

# ---- model ----
model = nn.Sequential(
    nn.Linear(x.shape[1], 128), nn.GELU(),
    nn.Linear(128, 128), nn.GELU(),
    nn.Linear(128, 128), nn.GELU(),
    nn.Linear(128, 1),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
n_epochs = 4000
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

# ---- training: full batch, keep the weights with the best validation error ----
best_val = float("inf")
best_state = None
for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    loss = ((model(x_t[train]) - y_t[train]) ** 2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()

    model.eval()
    with torch.no_grad():
        val_loss = ((model(x_t[val]) - y_t[val]) ** 2).mean().item()
    if val_loss < best_val:
        best_val = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if (epoch + 1) % 500 == 0:
        print(f"epoch {epoch + 1}: train rms {loss.item() ** 0.5:.4f} dex, val rms {val_loss ** 0.5:.4f} dex")

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    pred = model(x_t).squeeze(1).numpy()

# ---- test error, per channel ----
# A test cell with mu0 below every training value is an extrapolation, and the rate
# drops steeply there, so those cells are counted and reported separately.
log_mu0 = params[:, mu0_column]
inside = log_mu0[test] >= log_mu0[train].min()
outside = test[~inside]
print(f"\n{len(outside)} of {len(test)} test cells have mu0 below the training range "
      f"(mu0 < {10 ** log_mu0[train].min():.1e})")
if len(outside) > 0:
    print(f"worst error there: {np.abs(pred[outside] - y[outside]).max():.2f} dex")
test = test[inside]

print("Test-set error in log10(rate), by channel, inside the training range:")
errors = {}
for name in CHANNELS:
    rows = test[table["channel"].to_numpy()[test] == name]
    if len(rows) == 0:
        continue   # channel not in this data set (CHE was dropped on 2026-11-02)
    err = pred[rows] - y[rows]
    errors[name] = {
        "rms_dex": float(np.sqrt(np.mean(err ** 2))),
        "p95_abs_dex": float(np.percentile(np.abs(err), 95)),
        "n_cells": int(len(rows)),
    }
    print(f"  {name}: rms {errors[name]['rms_dex']:.3f} dex, "
          f"95% of cells within {errors[name]['p95_abs_dex']:.3f} dex ({len(rows)} cells)")

# ---- save ----
out = Path(f"checkpoints/{output_name}.pt")
torch.save(
    {"state_dict": model.state_dict(), "params": PARAMS, "channels": CHANNELS,
     "mean": mean, "std": std, "test_errors": errors, "data_dir": str(data_dir), "extra_columns": EXTRA},
    out,
)
print("saved", out)

# ---- plot: predicted vs true on the test set ----
plot_dir = Path("plots/03b_rate_model")
plot_dir.mkdir(parents=True, exist_ok=True)
colors = {"SMT": "#2a78d6", "CE": "#eb6834", "CHE": "#1baf7a"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name in CHANNELS:
    rows = test[table["channel"].to_numpy()[test] == name]
    axes[0].scatter(y[rows], pred[rows], s=8, color=colors[name], label=name)
    axes[1].hist(pred[rows] - y[rows], bins=40, histtype="step", color=colors[name], linewidth=2, label=name)
lo, hi = y[test].min(), y[test].max()
axes[0].plot([lo, hi], [lo, hi], color="black", linewidth=1)
axes[0].set_xlabel("true log10(rate / sfr_a)")
axes[0].set_ylabel("predicted")
axes[0].set_title("Rate model on held-out test cells")
axes[0].legend()
axes[1].set_xlabel("predicted - true [dex]")
axes[1].set_ylabel("test cells")
axes[1].set_title("Error distribution")
axes[1].legend()
fig.tight_layout()
fig.savefig(plot_dir / f"{output_name}.png", dpi=150)
print("saved", plot_dir / f"{output_name}.png")
