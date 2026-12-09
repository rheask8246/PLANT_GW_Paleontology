"""
Mixed-channel catalogs for the posterior network.

A real catalog is an unlabelled mixture of channels, in proportion to each channel's merger
rate. So for one Lambda:

    f_SMT = R_SMT(Lambda) / (R_SMT(Lambda) + R_CE(Lambda))        (rate model, 03b_rate_model.py)
    n_SMT ~ Binomial(N, f_SMT),  n_CE = N - n_SMT
    catalog = shuffled union of n_SMT SMT events and n_CE CE events

The events are shuffled because training later keeps only the first n events of a catalog,
and that subset must have the same mix as the whole.

CHE is left out on purpose: it is about 0.01% of the rate and too thinly sampled to learn from.
"""
import numpy as np
import torch
from torch import nn

CHANNELS = ["SMT", "CE"]
THETA_NAMES = ["sfr_a", "sfr_b", "sfr_c", "sfr_d", "mu0", "muz", "sigma0", "sigmaz", "alpha_skew"]


class RateFractions:
    """Share of each Lambda's merger rate that is SMT, from the trained rate model."""

    def __init__(self, checkpoint_path):
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.params = saved["params"]
        self.model_channels = saved["channels"]
        self.mean = saved["mean"]
        self.std = saved["std"]
        self.extra_columns = saved.get("extra_columns", [])   # physics inputs (2026-11-17), empty for older models
        n_inputs = len(self.params) + len(self.model_channels) + len(self.extra_columns)
        self.model = nn.Sequential(
            nn.Linear(n_inputs, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, 1),
        )
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()

    def log_rate_over_sfr_a(self, theta, channel, physics=None):
        """theta: array (n, 9) of physical values, in the order of THETA_NAMES.
        physics: array (n, len(extra_columns)) of the physics columns, needed when the model has them."""
        columns = [THETA_NAMES.index(name) for name in self.params]
        x = np.array(theta[:, columns], dtype=np.float64)
        mu0_column = self.params.index("mu0")
        x[:, mu0_column] = np.log10(x[:, mu0_column])
        x = (x - self.mean) / self.std
        onehot = np.zeros((len(x), len(self.model_channels)))
        onehot[:, self.model_channels.index(channel)] = 1.0
        parts = [x, onehot]
        if self.extra_columns:
            parts.append(np.asarray(physics, dtype=np.float64).reshape(len(x), len(self.extra_columns)))
        inputs = torch.tensor(np.hstack(parts), dtype=torch.float32)
        with torch.no_grad():
            return self.model(inputs).numpy()[:, 0]

    def smt_fraction(self, theta, physics=None):
        # sfr_a multiplies both rates, so it cancels in the fraction
        rate_smt = 10.0 ** self.log_rate_over_sfr_a(theta, "SMT", physics)
        rate_ce = 10.0 ** self.log_rate_over_sfr_a(theta, "CE", physics)
        return rate_smt / (rate_smt + rate_ce)

    def total_rate(self, theta, physics=None):
        """SMT + CE rate per year (detections per year for a detected-population model), 2026-11-17."""
        sfr_a = np.asarray(theta)[:, THETA_NAMES.index("sfr_a")]
        rate_smt = 10.0 ** self.log_rate_over_sfr_a(theta, "SMT", physics)
        rate_ce = 10.0 ** self.log_rate_over_sfr_a(theta, "CE", physics)
        return sfr_a * (rate_smt + rate_ce)


def mix_two_channels(events_smt, events_ce, smt_fraction, rng):
    """
    events_smt, events_ce: tensors (catalogs, events, features) of the same shape.
    Returns a tensor of the same shape, each catalog mixed and shuffled, and n_SMT per catalog.
    """
    n_catalogs, n_events = events_smt.shape[0], events_smt.shape[1]
    mixed = events_smt.clone()
    n_smt = rng.binomial(n_events, smt_fraction)
    for b in range(n_catalogs):
        from_smt = events_smt[b, : n_smt[b]]
        from_ce = events_ce[b, : n_events - n_smt[b]]
        catalog = torch.cat([from_smt, from_ce], dim=0)
        order = torch.from_numpy(rng.permutation(n_events))
        mixed[b] = catalog[order]
    return mixed, n_smt


def channel_columns(table, lambda_cols):
    """The columns of the emulator's input that encode the channel, and their values per channel."""
    values = table[lambda_cols].to_numpy(dtype=np.float64)
    columns = []
    for k in range(values.shape[1]):
        constant_inside_channels = all(
            np.ptp(values[(table["channel"] == c).to_numpy(), k]) == 0 for c in table["channel"].unique()
        )
        differs_between_channels = np.ptp(values[:, k]) > 0
        if constant_inside_channels and differs_between_channels:
            columns.append(k)
    per_channel = {}
    for c in CHANNELS:
        row = values[(table["channel"] == c).to_numpy()][0]
        per_channel[c] = torch.tensor(row[columns], dtype=torch.float32)
    return columns, per_channel


def lambda_for_channel(lams, columns, per_channel, channel):
    """Copy of the emulator inputs, with the channel code set to one channel."""
    out = lams.clone()
    out[:, columns] = per_channel[channel]
    return out
