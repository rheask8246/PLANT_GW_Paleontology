"""
Merge several 00_sspc_data_generation.py output HDF5 files (e.g. Λ-table chunks
run as parallel jobs) into one store. Keys must be disjoint.
Usage: python scripts/00f_merge_sspc_chunks.py <out.hdf5> <in1.hdf5> [in2.hdf5 ...]
"""
import sys
import pandas as pd

out, ins = sys.argv[1], sys.argv[2:]
seen = set()
with pd.HDFStore(out, mode="w") as dst:
    for p in ins:
        with pd.HDFStore(p, mode="r") as src:
            for k in src.keys():
                if k in seen:
                    raise KeyError(f"duplicate key {k} in {p}")
                dst.put(k, src[k], format="table", data_columns=True)
                seen.add(k)
        print(f"merged {p}: running total {len(seen)} keys", flush=True)
print(f"Done: {len(seen)} keys -> {out}")
