"""
Reference data that the pipeline plots are compared against.

1. The van Son et al. COMPAS simulation used in the GROWL onboarding tutorials. It is the
   simulation behind van Son et al. (2022) and (2023); the file is the 2023 data release
   (Zenodo 10.5281/zenodo.7612755, file COMPAS_Output_wWeights.h5).
2. The LVK GWTC-5.0 population results, as extracted in the GROWL public repository
   (lvk_observations/GWTC-5_extract).

The recipes follow GROWL tutorial 3 (cosmic integration) line by line.
"""
import h5py
import numpy as np
import pandas as pd

VAN_SON_FILE = "/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/Parameter_Exploration/data/vanson2023/COMPAS_Output_wWeights.h5"
LVK_FILE = "/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/GROWL-catalog-public/lvk_observations/GWTC-5_extract/gwtc5_bbh_rate_and_mass.h5"

# cosmic-history parameters of the van Son fiducial model (the name of their rates group)
VAN_SON_LAMBDA = {
    "sfr_a": 0.02, "sfr_b": 1.48, "sfr_c": 4.45, "sfr_d": 5.9,
    "mu0": 0.025, "muz": -0.05, "sigma0": 1.125, "sigmaz": 0.05, "alpha_skew": -1.77,
}
VAN_SON_RATES_GROUP = "Rates_mu00.025_muz-0.05_alpha-1.77_sigma01.125_sigmaz0.05_a0.02_b1.48_c4.45_d5.9_zBinned"

BLACK_HOLE = 14   # COMPAS stellar type code


def star_forming_mass_per_binary(m1_min, m1_max, m2_min, binary_fraction):
    """
    Mass of stars formed for every binary that COMPAS simulates, for a Kroupa IMF.
    Closed form by Ilya Mandel, copied from the COMPAS cosmic-integration code.
    """
    b1, b2, b3, b4 = 0.01, 0.08, 0.5, 200.0
    alpha = (-(b4**(-1.3) - b3**(-1.3)) / 1.3
             - (b3**(-0.3) - b2**(-0.3)) / (b3 * 0.3)
             + (b2**0.7 - b1**0.7) / (b2 * b3 * 0.7))**(-1)
    mean_mass = alpha * (-(b4**(-0.3) - b3**(-0.3)) / 0.3
                         + (b3**0.7 - b2**0.7) / (b3 * 0.7)
                         + (b2**1.7 - b1**1.7) / (b2 * b3 * 1.7))
    fraction_simulated = (-alpha / 1.3 * (m1_max**(-1.3) - m1_min**(-1.3))
                          + alpha * m2_min / 2.3 * (m1_max**(-2.3) - m1_min**(-2.3)))
    return mean_mass / fraction_simulated * (1.5 + (1 - binary_fraction) / binary_fraction)


def load_van_son_bbh():
    """
    Merging binary black holes of the van Son simulation, one row per system.

    Columns: seed, m1, m2 (m1 >= m2), metallicity, delay_time [Myr], channel (SMT or CE),
    formation_efficiency_per_solar_mass, row_in_dco_table.

    The efficiency is weight / (total star-forming mass the simulation stands for),
    which is the convention scripts/00_sspc_data_generation.py expects for a simulation
    that is flat in log metallicity.
    """
    columns = ["SEED", "Mass(1)", "Mass(2)", "Stellar_Type(1)", "Stellar_Type(2)", "Merges_Hubble_Time",
               "Coalescence_Time", "Time", "Metallicity@ZAMS(1)", "CE_Event_Counter", "mixture_weight"]
    with h5py.File(VAN_SON_FILE, "r") as f:
        dco = pd.DataFrame({c: f["BSE_Double_Compact_Objects"][c][()] for c in columns})
        n_simulated = len(f["BSE_System_Parameters"]["Metallicity@ZAMS(1)"])

    is_bbh = (dco["Stellar_Type(1)"] == BLACK_HOLE) & (dco["Stellar_Type(2)"] == BLACK_HOLE)
    merges = dco["Merges_Hubble_Time"] == 1
    keep = (is_bbh & merges).to_numpy()
    rows = np.flatnonzero(keep)
    dco = dco[keep]

    # van Son simulated primaries of 5 to 150 solar masses, companions above 0.1, binary fraction 0.7
    total_mass = n_simulated * star_forming_mass_per_binary(5.0, 150.0, 0.1, 0.7)

    bbh = pd.DataFrame({
        "seed": dco["SEED"].to_numpy(),
        "m1": np.maximum(dco["Mass(1)"], dco["Mass(2)"]).to_numpy(),
        "m2": np.minimum(dco["Mass(1)"], dco["Mass(2)"]).to_numpy(),
        "metallicity": dco["Metallicity@ZAMS(1)"].to_numpy(),
        "delay_time": (dco["Time"] + dco["Coalescence_Time"]).to_numpy(),
        "channel": np.where(dco["CE_Event_Counter"].to_numpy() == 0, "SMT", "CE"),
        "formation_efficiency_per_solar_mass": dco["mixture_weight"].to_numpy() / total_mass,
        "row_in_dco_table": rows,
    })
    print(f"van Son simulation: {n_simulated:,} binaries simulated, {len(bbh):,} merging binary black holes")
    return bbh


def load_van_son_answer_key(bbh):
    """
    The authors' own cosmic integration of their simulation.

    Returns the centres of their redshift bins, the total merger rate density in each bin
    [Gpc^-3 yr^-1], and each system's rate in their 0.20 < z < 0.25 bin.
    """
    with h5py.File(VAN_SON_FILE, "r") as f:
        group = f[VAN_SON_RATES_GROUP]
        edges = group["redshifts"][()]
        centres = 0.5 * (edges[1:] + edges[:-1])
        dco_mask = group["DCOmask"][()]

        # rows of the rate table that are our merging binary black holes
        is_ours = np.zeros(len(dco_mask), dtype=bool)
        is_ours[bbh["row_in_dco_table"].to_numpy()] = True
        is_ours = is_ours[dco_mask]

        rate_density = np.zeros(len(centres))
        rate_at_z02 = []
        n_rows = group["merger_rate"].shape[0]
        for start in range(0, n_rows, 100_000):
            block = group["merger_rate"][start:start + 100_000, :]
            block = block[is_ours[start:start + 100_000]]
            rate_density += block.sum(axis=0)
            rate_at_z02.append(block[:, 4])
    return centres, rate_density, np.concatenate(rate_at_z02)


def load_lvk():
    """
    LVK GWTC-5.0 results: a dictionary with, for each of the two population models
    ("default_bbh", "pixelpop") and each quantity ("rate_vs_redshift", "dR_dm1_z0.2"),
    the grid x and the 5%, 50% and 95% posterior quantiles.
    Also the redshift and primary-mass ranges where there are events.
    """
    lvk = {}
    with h5py.File(LVK_FILE, "r") as f:
        for model in ["default_bbh", "pixelpop"]:
            for quantity in ["rate_vs_redshift", "dR_dm1_z0.2"]:
                group = f[f"{model}/{quantity}"]
                lvk[(model, quantity)] = {
                    "x": group["positions"][()],
                    "q05": group["quantiles"][0],
                    "q50": group["quantiles"][1],
                    "q95": group["quantiles"][2],
                }
        lvk["z_range"] = f.attrs["pe_redshift_1st_99th_percentile"]
        lvk["m1_range"] = f.attrs["pe_mass_1_source_1st_99th_percentile"]
    return lvk


def plot_lvk_band(ax, lvk, quantity):
    """Draw both LVK models (median line and 90% band) on an axis."""
    pixelpop = lvk[("pixelpop", quantity)]
    ax.fill_between(pixelpop["x"], pixelpop["q05"], pixelpop["q95"], step="pre", color="#2C5AA0", alpha=0.18, linewidth=0)
    ax.step(pixelpop["x"], pixelpop["q50"], color="#2C5AA0", linewidth=1.5, label="LVK GWTC-5.0, PixelPop (median, 90% band)")
    default = lvk[("default_bbh", quantity)]
    ax.fill_between(default["x"], default["q05"], default["q95"], color="grey", alpha=0.35, linewidth=0)
    ax.plot(default["x"], default["q50"], color="dimgrey", linewidth=2, label="LVK GWTC-5.0, Default BBH (median, 90% band)")
