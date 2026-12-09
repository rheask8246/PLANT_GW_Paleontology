"""
Take the converted bps_output_zenodo_K.h5 (K is a strict superset of A --
verified 2026-09-14, do not use A) and subsample each formation channel down
to --cap rows, for Step-00 cosmic-integration tractability (compute_merger_
weights is O(n_channel_rows x n_z_bins) per SSPC grid cell -- at K's full
scale that's an estimated 29-38+ wall-hours for the standard 50x50 grid).

Correctness: subsampling without correction silently biases the total merger
rate down by the thinning factor. Each kept row's
formation_efficiency_per_solar_mass is rescaled by (n_original/n_kept) per
channel so the summed rate is unbiased (standard Monte Carlo thinning
correction) -- this is NOT the same as just taking a random slice.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/bps_output_zenodo_K.h5")
    ap.add_argument("--output", default="data/bps_output_zenodo.h5")
    ap.add_argument("--cap", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_hdf(args.input, key="input_data")
    print(f"Loaded {len(df):,} rows from {args.input}")
    rng = np.random.default_rng(args.seed)

    frames = []
    for ch, sub in df.groupby("formation_channel"):
        n_orig = len(sub)
        if n_orig > args.cap:
            idx = rng.choice(n_orig, size=args.cap, replace=False)
            sub = sub.iloc[idx].copy()
            correction = n_orig / args.cap
            sub["formation_efficiency_per_solar_mass"] *= correction
            print(f"  channel {ch}: {n_orig:,} -> {args.cap:,} "
                  f"(rate-correction factor {correction:.3f}x applied)")
        else:
            print(f"  channel {ch}: {n_orig:,} kept as-is (below cap)")
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows after subsampling: {len(out):,}")
    print("Channel counts:", out["formation_channel"].value_counts().to_dict())

    # Sanity check: total rate per channel should match pre/post subsampling
    for ch, sub in df.groupby("formation_channel"):
        pre_rate = sub["formation_efficiency_per_solar_mass"].sum()
        post_rate = out.loc[out["formation_channel"] == ch, "formation_efficiency_per_solar_mass"].sum()
        rel_diff = abs(post_rate - pre_rate) / pre_rate if pre_rate > 0 else float("nan")
        print(f"  channel {ch}: pre-subsample total rate={pre_rate:.6g}, "
              f"post-subsample total rate={post_rate:.6g}, rel_diff={rel_diff:.4f}")

    out.to_hdf(args.output, key="input_data", mode="w", format="table")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
