"""
Convert our own COMPAS campaign output (see slurm/00e_compas_campaign.sh) into
this project's standard bps_output.h5 schema:
    float columns: dco_mass_1, dco_mass_2, delay_time,
                   formation_efficiency_per_solar_mass, metallicity
    int column:    formation_channel   (1=SMT, 2=CE, 3=CHE -- see CHANNEL_MAP
                   in 00_sspc_data_generation.py, same convention)

Unlike the Zenodo public release (see 00b_convert_zenodo_compas.py's
docstring: confirmed by exhaustive column search against Broekgaarden's own
20 physics-variant list, none of which is a CHE run), OUR OWN COMPAS campaign
DOES produce chemically-homogeneous-evolution (CHE) systems: COMPAS's
`--chemically-homogeneous-evolution-mode` defaults to PESSIMISTIC (i.e. CHE
physics is switched ON in every run unless explicitly disabled), and our
campaign scripts never touch that flag. COMPAS's `BSE_System_Parameters`
output already carries two boolean columns for this, `CH_on_MS(1)` /
`CH_on_MS(2)` (LogTypedefs.h: STAR_PROPERTY::CHEMICALLY_HOMOGENEOUS_MAIN_SEQUENCE),
so no CHE-specific rerun is needed -- just read the columns that were already
there. Verified directly against one campaign task file: 13/11408 (~0.11%) of
BBH mergers were CHE-origin, with zero overlap against CE-history systems
(consistent with the literature picture that CHE systems avoid a common-
envelope phase entirely -- Mandel & de Mink 2016, de Mink & Mandel 2016,
Marchant et al. 2016). This was previously collapsed into a 2-channel
SMT/CE-only classification here by mistake -- the project's own channel
taxonomy (SSPC_CHANNEL_ORDER in models/posterior_network_lite.py, and
CHANNEL_MAP in 00_sspc_data_generation.py) was always 3-way (CE, CHE, SMT).

Unlike the Zenodo/STROOPWAFEL converter (00b_convert_zenodo_compas.py), there
is no opaque adaptive importance weight to inherit. We drew every binary
ourselves from a known, explicit two-component "defensive mixture" (see
scripts/defensive_mixture.py) -- a "baseline" component (the real Kroupa IMF /
log-uniform metallicity prior over our simulated mass range) and a
"tail-boost" component (a higher-mass / lower-metallicity sub-range, to get
more raw examples of the rare, astrophysically important heavy-BH tail).

Because we know both components' densities in closed form, every system's
importance weight is just w_i = p_true(x_i) / p_mixture(x_i) -- and because
self-normalized importance sampling guarantees E[w_i] = 1 over the mixture,
we get to use ONE global "how much star-forming mass does our whole campaign
represent" constant instead of Broekgaarden's per-metallicity-bin bookkeeping
(the exact thing that broke for the Zenodo data, since that release's
`systems` group turned out to be pre-filtered -- see CLAUDE.md's "rate
normalization bug" entry). See derivation in the docstring of
total_star_forming_mass_represented() below.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from defensive_mixture import LogUniformRange, PowerLawRange, importance_weight

# Same IMF/binary-fraction convention as 00b_convert_zenodo_compas.py's
# create_sample_universe, just reused here directly (same underlying physics
# question: "what fraction of all star-formation mass, across the full IMF,
# lies in the primary-mass range we actually chose to simulate?").
from importlib import import_module

_zenodo_converter = import_module("00b_convert_zenodo_compas")
create_sample_universe = _zenodo_converter.create_sample_universe


def total_star_forming_mass_represented(
    n_total_systems: int,
    mass_floor: float,
    binary_fraction: float = 0.7,
    sample_size: int = 5_000_000,
) -> float:
    """
    How much total star-forming mass (across the FULL Kroupa IMF, including
    all the low-mass stars we didn't bother simulating) does our whole
    campaign -- n_total_systems binaries, all with primary mass >= mass_floor
    -- represent?

    Derivation: self-normalized importance sampling guarantees the *average*
    importance weight over our mixture-drawn sample is 1 (in expectation).
    So Sum(w_i) over all n_total_systems draws is an unbiased estimator of
    "how many systems we'd have if we had instead drawn n_total_systems from
    the TRUE prior directly" -- i.e. n_total_systems itself is already the
    right count to use here, we just need to convert "one true-prior binary
    with M1 >= mass_floor" into "how much total star-forming mass does that
    represent", via the same IMF-integral correction 00b's converter uses.
    """
    m1_universe, m2_universe = create_sample_universe(
        binary_fraction=binary_fraction, sample_size=sample_size
    )
    total_mass_universe = m1_universe.sum() + m2_universe.sum()
    in_range = (m1_universe >= mass_floor) & (m2_universe != 0)
    total_mass_in_range = m1_universe[in_range].sum() + m2_universe[in_range].sum()
    avg_mass_per_binary = total_mass_in_range / in_range.sum()
    fraction_of_universe = total_mass_in_range / total_mass_universe
    return n_total_systems * avg_mass_per_binary / fraction_of_universe


def _latest_valid_h5(task_dir: str) -> Path | None:
    """
    Pick one COMPAS_Output.h5 for this task.

    Timed-out array tasks were resubmitted in place, writing a new
    "compas_output_N" directory (N=1, 2, ...) alongside the original
    "compas_output" rather than overwriting it -- so a task dir can hold
    several candidate output files. The original (no-suffix) directory from
    a timed-out run is truncated mid-write and fails to open; try newest
    (highest N) first and fall back to older ones if a file is corrupt.
    """
    candidates = sorted(
        Path(task_dir).glob("compas_output*/COMPAS_Output.h5"),
        key=lambda p: int(p.parent.name.rsplit("_", 1)[-1]) if p.parent.name.rsplit("_", 1)[-1].isdigit() else -1,
        reverse=True,
    )
    for h5_path in candidates:
        try:
            with h5py.File(h5_path, "r"):
                pass
        except OSError:
            print(f"    skipping corrupt/truncated file: {h5_path}")
            continue
        return h5_path
    return None


def load_regime(task_dirs: list[str]) -> tuple[pd.DataFrame, int]:
    """Concatenate every array-task's raw COMPAS output into one DataFrame.

    Returns (DCO dataframe, number of binaries SIMULATED). FIXED 2026-10-08: the
    simulated count (rows of BSE_System_Parameters, one per evolved binary) was
    previously never read, and callers used len(DCO table) as "number of systems
    in the campaign" -- underestimating the star-forming mass represented by
    (N_simulated / N_DCO) and inflating every rate (~400x vs Zenodo at the same Λ).
    """
    frames = []
    n_simulated = 0
    for task_dir in task_dirs:
        h5_path = _latest_valid_h5(task_dir)
        if h5_path is None:
            continue
        with h5py.File(h5_path, "r") as f:
            dco = f["BSE_Double_Compact_Objects"]
            seed = dco["SEED"][:]
            df = pd.DataFrame(
                {
                    "seed": seed,
                    "dco_mass_1": dco["Mass(1)"][:],
                    "dco_mass_2": dco["Mass(2)"][:],
                    "delay_time": dco["Time"][:] + dco["Coalescence_Time"][:],
                    "merges_in_hubble_time": dco["Merges_Hubble_Time"][:].astype(bool),
                    "stellar_type_1": dco["Stellar_Type(1)"][:],
                    "stellar_type_2": dco["Stellar_Type(2)"][:],
                }
            )
            # Join in ZAMS mass/metallicity (needed for the importance weight),
            # CE-event history, and CHE history (needed for channel
            # classification -- see module docstring).
            sysp = f["BSE_System_Parameters"]
            n_simulated += int(sysp["SEED"].shape[0])
            sysp_df = pd.DataFrame(
                {
                    "seed": sysp["SEED"][:],
                    "mass_zams_1": sysp["Mass@ZAMS(1)"][:],
                    "metallicity": sysp["Metallicity@ZAMS(1)"][:],
                    "was_che": sysp["CH_on_MS(1)"][:].astype(bool)
                    | sysp["CH_on_MS(2)"][:].astype(bool),
                }
            )
            df = df.merge(sysp_df, on="seed", how="left")

            ce_seeds = set(np.unique(f["BSE_Common_Envelopes"]["SEED"][:]))
            df["had_ce_event"] = df["seed"].isin(ce_seeds)
        frames.append(df)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), n_simulated


# BH stellar type code in COMPAS's output convention.
STELLAR_TYPE_BH = 14


def convert_variant(
    campaign_dir: Path,
    variant_name: str,
    baseline_mass: PowerLawRange,
    baseline_metallicity: LogUniformRange,
    tailboost_mass: PowerLawRange,
    tailboost_metallicity: LogUniformRange,
) -> pd.DataFrame:
    """Build one variant's bps_output.h5-schema DataFrame from its raw
    baseline + tailboost COMPAS output."""
    baseline_dirs = sorted(glob.glob(str(campaign_dir / variant_name / "baseline" / "task_*")))
    tailboost_dirs = sorted(glob.glob(str(campaign_dir / variant_name / "tailboost" / "task_*")))

    baseline_df, n_sim_base = load_regime(baseline_dirs)
    tailboost_df, n_sim_tail = load_regime(tailboost_dirs)
    print(
        f"  {variant_name}: baseline {n_sim_base:,} simulated -> {len(baseline_df):,} DCOs "
        f"({len(baseline_dirs)} tasks); tailboost {n_sim_tail:,} simulated -> "
        f"{len(tailboost_df):,} DCOs ({len(tailboost_dirs)} tasks)"
    )

    # FIXED 2026-10-08: both the campaign size and the mixture fraction must count
    # SIMULATED draws (the mixture is over initial conditions, before evolution),
    # not DCO outcomes. Using DCO counts mis-set the defensive-mixture density
    # (the tail-boost regime yields more DCOs per draw) and the total mass.
    n_total = n_sim_base + n_sim_tail
    tailboost_fraction = n_sim_tail / n_total if n_total else 0.0

    all_df = pd.concat([baseline_df, tailboost_df], ignore_index=True)

    # Keep only BH-BH DCOs that merge within a Hubble time -- everything else
    # (NS-NS, NS-BH, wide non-merging systems) isn't a BBH merger and isn't
    # what this project models.
    is_bbh_merger = (
        (all_df["stellar_type_1"] == STELLAR_TYPE_BH)
        & (all_df["stellar_type_2"] == STELLAR_TYPE_BH)
        & all_df["merges_in_hubble_time"]
    )
    bbh = all_df[is_bbh_merger].reset_index(drop=True)

    # 3=CHE, 2=CE, 1=SMT -- CHE checked first: it's defined by never going
    # through a common-envelope phase (confirmed zero CHE/CE overlap above),
    # but checking it first makes that a robustness guarantee, not an
    # assumption.
    bbh["formation_channel"] = np.where(
        bbh["was_che"], 3, np.where(bbh["had_ce_event"], 2, 1)
    )

    weight = importance_weight(
        m1=bbh["mass_zams_1"].to_numpy(),
        metallicity=bbh["metallicity"].to_numpy(),
        baseline_mass=baseline_mass,
        baseline_metallicity=baseline_metallicity,
        tailboost_mass=tailboost_mass,
        tailboost_metallicity=tailboost_metallicity,
        tailboost_fraction=tailboost_fraction,
    )

    total_mass = total_star_forming_mass_represented(
        n_total_systems=n_total, mass_floor=baseline_mass.low
    )
    bbh["formation_efficiency_per_solar_mass"] = weight / total_mass

    print(
        f"    -> {len(bbh):,} BBH mergers in Hubble time "
        f"(SMT={int((bbh['formation_channel'] == 1).sum()):,}, "
        f"CE={int((bbh['formation_channel'] == 2).sum()):,}, "
        f"CHE={int((bbh['formation_channel'] == 3).sum()):,}); "
        f"tailboost_fraction={tailboost_fraction:.3f}"
    )

    return bbh[
        [
            "dco_mass_1",
            "dco_mass_2",
            "delay_time",
            "formation_efficiency_per_solar_mass",
            "metallicity",
            "formation_channel",
        ]
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--campaign-dir",
        type=Path,
        default=Path("/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/compas_runs/campaign"),
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[
            "fiducial",
            "low_alpha",
            "high_alpha",
            "low_kick",
            "high_kick",
            "low_thermal",
            "high_thermal",
        ],
    )
    ap.add_argument("--output-dir", type=Path, default=Path("data/own_compas"))
    args = ap.parse_args()

    # Same sampling ranges used in slurm/00e_compas_campaign.sh / launch_*.sh.
    baseline_mass = PowerLawRange(low=20.0, high=150.0)
    baseline_metallicity = LogUniformRange(low=0.0001, high=0.03)
    tailboost_mass = PowerLawRange(low=60.0, high=150.0)
    tailboost_metallicity = LogUniformRange(low=0.0001, high=0.006)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        df = convert_variant(
            args.campaign_dir,
            variant,
            baseline_mass,
            baseline_metallicity,
            tailboost_mass,
            tailboost_metallicity,
        )
        out_path = args.output_dir / f"bps_output_{variant}.h5"
        df.to_hdf(out_path, key="input_data", mode="w")
        print(f"    saved {out_path}")


if __name__ == "__main__":
    main()
