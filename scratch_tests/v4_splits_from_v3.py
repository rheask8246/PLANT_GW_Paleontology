"""
Splits for data v4, taken from data/v3/splits.json by cell key (2026-11-10).
The v3 table still has CHE rows, so its row numbers do not apply to the v4 table (SMT and CE only).
Each v3 split keeps its SMT and CE cells, mapped to their row in the v4 table; CHE cells are dropped.
Usage:  python scratch_tests/v4_splits_from_v3.py
Writes: data/v4/splits.json
"""
import json

import pandas as pd

v3 = pd.read_csv("data/v3/hyperparam_table_encoded.csv", usecols=["key", "channel"])
v4 = pd.read_csv("data/v4/hyperparam_table_encoded.csv", usecols=["key", "channel"])
v3_splits = json.load(open("data/v3/splits.json"))
row_in_v4 = {key: row for row, key in enumerate(v4["key"])}

v4_splits = {}
for name, rows in v3_splits.items():
    if not isinstance(rows, list):
        v4_splits[name] = rows
        continue
    keys = v3.iloc[rows]
    keys = keys[keys["channel"] != "CHE"]["key"]
    v4_splits[name] = [row_in_v4[key] for key in keys]
    counts = v4.iloc[v4_splits[name]]["channel"].value_counts().to_dict()
    print(f"{name}: {len(rows)} v3 cells -> {len(v4_splits[name])} v4 cells {counts}")

assert set(v4.iloc[v4_splits["test"]]["key"]) == set(v3.iloc[v3_splits["test"]].query("channel != 'CHE'")["key"])
json.dump(v4_splits, open("data/v4/splits.json", "w"))
print("wrote data/v4/splits.json")
