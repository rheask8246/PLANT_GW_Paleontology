"""
Overwrite splits.json by Λ id ranges (2026-10-08, data v3): lam_id < 10000 -> train,
10000-19999 -> val, >= 20000 -> test. Train uses ALL 1024 design points; val/test are
separately generated Sobol sets, so no simulated Λ is wasted on evaluation.
Usage: python scripts/02c_set_splits_by_lam_range.py <data_dir>
"""
import sys, json
from pathlib import Path
import pandas as pd
d = Path(sys.argv[1])
hp = pd.read_csv(d / "hyperparam_table_encoded.csv")
lam = hp["key"].str.extract(r"/lam(\d+)$")[0].astype(int)
sp = {"train": [int(i) for i in hp.index[lam < 10000]],
      "val": [int(i) for i in hp.index[(lam >= 10000) & (lam < 20000)]],
      "test": [int(i) for i in hp.index[lam >= 20000]]}
json.dump(sp, open(d / "splits.json", "w"))
print({k: len(v) for k, v in sp.items()})
