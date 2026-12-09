"""
Combine the seven detected-population data sets (data/v5_<model>, slurm/v5_detected_data.sh) into one training set
for an emulator conditioned on the binary-physics model as well as on Lambda (report section 18.1 items 2 and 4),
2026-11-17.

Physics columns. Each COMPAS model is a point in three knobs, scaled so that the fiducial is 0 and the variants are
about +-1 (values from each run's COMPAS Run_Details):
    phys_alpha   = log10(alpha_CE / 1)               low 0.1 -> -1.00, high 4.0 -> +0.60
    phys_kick    = log2(BH kick multiplier / 200) / 2  low 50 -> -1.00, high 400 -> +0.50
    phys_thermal = log10(thermal limit C / 10) / 0.523  low 3 -> -1.00, high 30 -> +0.91
They are appended to the emulator's conditioning as lambda_12, lambda_13, lambda_14.

Events: 4,000 per cell (uniform without replacement from the 20,000), with the columns the emulator reads, so the
combined file fits in a GPU node's memory (about 80 million rows); training uses 256 events per cell per step. Cell keys get the model as a prefix (/<model>/SMT/lam00000); grid_idx and the splits
are offset per model. Every model keeps the v4 split (same Lambda in train, validation and test).

Usage:  python scripts/build_v5_physics.py [model to leave out]   (compute node: reads seven 56-million-event files)
        With a model to leave out (leave-one-model-out test, 2026-11-17), writes data/v5_physics_no_<model> and does
        not touch the per-model tables.
Writes: data/v5_physics/{hyperparam_table_encoded.csv, all_events.parquet, splits.json}; adds the physics columns to
        each data/v5_<model>/hyperparam_table_encoded.csv
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MODELS = {"fiducial": (1.0, 200.0, 10.0), "low_alpha": (0.1, 200.0, 10.0), "high_alpha": (4.0, 200.0, 10.0),
          "low_kick": (1.0, 50.0, 10.0), "high_kick": (1.0, 400.0, 10.0), "low_thermal": (1.0, 200.0, 3.0),
          "high_thermal": (1.0, 200.0, 30.0)}
EVENTS_PER_CELL = 4000
LEAVE_OUT = sys.argv[1] if len(sys.argv) > 1 else None
OUT = "data/v5_physics" if LEAVE_OUT is None else f"data/v5_physics_no_{LEAVE_OUT}"
if LEAVE_OUT is not None:
    assert LEAVE_OUT in MODELS, LEAVE_OUT
    del MODELS[LEAVE_OUT]
KEEP = ["mchirp", "q", "z", "grid_idx", "channel_id", "parent_idx", "log_metallicity"] + [f"lambda_{k}" for k in range(12)]


def physics_columns(alpha, kick, thermal):
    return {"phys_alpha": math.log10(alpha), "phys_kick": math.log2(kick / 200.0) / 2.0,
            "phys_thermal": math.log10(thermal / 10.0) / math.log10(10.0 / 3.0)}


os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
tables = []
splits = {"train": [], "val": [], "test": []}
writer = None
offset = 0
for model, knobs in MODELS.items():
    folder = f"data/v5_{model}"
    table = pd.read_csv(f"{folder}/hyperparam_table_encoded.csv")
    physics = physics_columns(*knobs)
    for k, (name, value) in enumerate(physics.items()):
        table[name] = value
        table[f"lambda_{12 + k}"] = value
    table["physics_model"] = model
    # the model's own table gets the physics columns too, so scratch_tests/eval_edge.py can test a physics-conditioned
    # emulator on one model's cells (data/v5_<model>)
    if LEAVE_OUT is None:
        table.to_csv(f"{folder}/hyperparam_table_encoded.csv", index=False)
    table["key"] = f"/{model}" + table["key"].astype(str)
    tables.append(table)
    model_splits = json.load(open(f"{folder}/splits.json"))
    for name in splits:
        splits[name] += [offset + row for row in model_splits[name]]
    # events, one row group at a time, 6,000 per cell
    source = pq.ParquetFile(f"{folder}/all_events.parquet")
    kept = []
    for group in range(source.num_row_groups):
        part = source.read_row_group(group, columns=KEEP).to_pandas()
        kept.append(part)
    events = pd.concat(kept, ignore_index=True)
    events = events.groupby("grid_idx", group_keys=False).apply(
        lambda cell: cell.iloc[rng.choice(len(cell), min(EVENTS_PER_CELL, len(cell)), replace=False)])
    events["grid_idx"] = events["grid_idx"] + offset
    for k, (name, value) in enumerate(physics.items()):
        events[f"lambda_{12 + k}"] = value
    arrow = pa.Table.from_pandas(events.reset_index(drop=True), preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(f"{OUT}/all_events.parquet", arrow.schema)
    writer.write_table(arrow)
    print(f"{model}: {len(table)} cells, {len(events)} events, physics {physics}", flush=True)
    offset += len(table)
    del events, kept
writer.close()
pd.concat(tables, ignore_index=True).to_csv(f"{OUT}/hyperparam_table_encoded.csv", index=False)
json.dump(splits, open(f"{OUT}/splits.json", "w"))
# the emulator trainer must find a normalizer in this folder, or it falls back to the project-wide one from an old data
# set; the detected fiducial model's is used (the trainer recomputes the edge coordinate's statistics itself)
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)
shutil.copy("data/v5_fiducial/checkpoints/obs_normalizer.json", f"{OUT}/checkpoints/obs_normalizer.json")
print({name: len(rows) for name, rows in splits.items()}, "cells; wrote", OUT)
