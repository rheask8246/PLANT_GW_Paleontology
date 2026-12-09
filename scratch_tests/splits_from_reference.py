"""
Copy the train / validation / test split of a reference data set to a new one by cell key (2026-11-17).
Both data sets must contain the same cells (same Lambda, SMT and CE), e.g. data/v4 and its detected version.
Usage:  python scratch_tests/splits_from_reference.py <reference dir, e.g. data/v4> <new dir>
Writes: <new dir>/splits.json
"""
import json
import sys

import pandas as pd

reference_dir, new_dir = sys.argv[1], sys.argv[2]
reference = pd.read_csv(f"{reference_dir}/hyperparam_table_encoded.csv", usecols=["key"])
new = pd.read_csv(f"{new_dir}/hyperparam_table_encoded.csv", usecols=["key"])
reference_splits = json.load(open(f"{reference_dir}/splits.json"))
row_in_new = {key: row for row, key in enumerate(new["key"])}
splits = {}
for name, rows in reference_splits.items():
    if not isinstance(rows, list):
        splits[name] = rows
        continue
    keys = reference.iloc[rows]["key"]
    missing = [key for key in keys if key not in row_in_new]
    assert not missing, f"{name}: {len(missing)} cells missing in {new_dir}, e.g. {missing[:3]}"
    splits[name] = [row_in_new[key] for key in keys]
    print(f"{name}: {len(splits[name])} cells")
json.dump(splits, open(f"{new_dir}/splits.json", "w"))
print(f"wrote {new_dir}/splits.json")
