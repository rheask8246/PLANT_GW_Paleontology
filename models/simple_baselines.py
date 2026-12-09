"""
Simple baselines for the emulator comparison (2026-11-16). None of them is trained; each one builds the events at a
test Lambda from the simulator events of nearby TRAINING cells of the same channel (data v4), so they answer
"what would you get without a learned emulator?".

  nearest   all events from the single nearest training cell ("reuse the closest simulation")
  kernel    events from the 8 nearest training cells, each cell chosen with weight exp(-d^2 / 2 h^2), where h is the
            distance to the 8th neighbour ("interpolate the simulation by mixing neighbours")
  gaussian  a 3-d normal in (ln mchirp, logit q, ln z) whose mean and covariance are the same kernel-weighted average
            of the 8 nearest cells' means and covariances ("a simple parametric model")

Distance: Euclidean in the 8 shape parameters (sfr_b ... alpha), each scaled by its range in the table. sfr_a is left
out because it only scales the rate and does not change the event distribution.

Usage (from scratch_tests/eval_edge.py):  draw = SimpleBaseline("kernel", "v4"); draw(row, n_events, rng)
"""
import json

import numpy as np
import pandas as pd

SHAPE_PARAMETERS = ["sspc_sfr_b_mean", "sspc_sfr_c_mean", "sspc_sfr_d_mean", "sspc_mu0_mean", "sspc_muz_mean",
                    "sspc_sigma0_mean", "sspc_sigmaz_mean", "sspc_alpha_skew_mean"]
N_NEIGHBOURS = 8
OBS = ["mchirp", "q", "z"]


def to_unbounded(x):
    q = np.clip(x[:, 1], 1e-6, 1 - 1e-6)
    return np.column_stack([np.log(x[:, 0]), np.log(q / (1 - q)), np.log(x[:, 2])])


def from_unbounded(y):
    return np.column_stack([np.exp(y[:, 0]), 1 / (1 + np.exp(-y[:, 1])), np.exp(y[:, 2])])


class SimpleBaseline:
    def __init__(self, kind, data="v4"):
        self.kind = kind
        table = pd.read_csv(f"data/{data}/hyperparam_table_encoded.csv")
        train = table.iloc[json.load(open(f"data/{data}/splits.json"))["train"]].reset_index(drop=True)
        self.train = train
        self.low = table[SHAPE_PARAMETERS].min().to_numpy()
        self.span = table[SHAPE_PARAMETERS].max().to_numpy() - self.low
        self.store = pd.HDFStore(f"data/{data}/sspc_{data}.hdf5", mode="r")
        self.cache = {}

    def scaled(self, values):
        return (np.asarray(values, dtype=np.float64) - self.low) / self.span

    def events(self, key):
        """Simulator events of one training cell (cached), as an array of (mchirp, q, z)."""
        if key not in self.cache:
            self.cache[key] = self.store.select(key, columns=OBS).to_numpy(np.float64)
        return self.cache[key]

    def neighbours(self, row):
        same_channel = self.train[self.train["channel"] == row["channel"]]
        distance = np.linalg.norm(self.scaled(same_channel[SHAPE_PARAMETERS].to_numpy()) -
                                  self.scaled(row[SHAPE_PARAMETERS].to_numpy()), axis=1)
        order = np.argsort(distance)[:N_NEIGHBOURS]
        h = distance[order[-1]]
        weights = np.exp(-distance[order] ** 2 / (2 * h ** 2))
        return same_channel["key"].to_numpy()[order], weights / weights.sum()

    def __call__(self, row, n, rng):
        keys, weights = self.neighbours(row)
        if self.kind == "nearest":
            pool = self.events(keys[0])
            return pool[rng.choice(len(pool), n, replace=n > len(pool))]
        if self.kind == "kernel":
            counts = rng.multinomial(n, weights)
            parts = []
            for key, count in zip(keys, counts):
                pool = self.events(key)
                parts.append(pool[rng.choice(len(pool), count, replace=count > len(pool))])
            return np.vstack(parts)
        if self.kind == "gaussian":
            mean = np.zeros(3)
            covariance = np.zeros((3, 3))
            for key, weight in zip(keys, weights):
                y = to_unbounded(self.events(key))
                mean += weight * y.mean(axis=0)
                covariance += weight * np.cov(y.T)
            return from_unbounded(rng.multivariate_normal(mean, covariance, size=n))
        raise ValueError(self.kind)
