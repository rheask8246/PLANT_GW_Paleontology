#!/bin/bash
#SBATCH --job-name=compas_campaign
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --account=sdp153
#SBATCH --export=ALL
#SBATCH --output=/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/compas_runs/campaign/logs/%x.%A_%a.out
#SBATCH --error=/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/compas_runs/campaign/logs/%x.%A_%a.err

# One array task = one chunk of N_PER_TASK systems, all with the same physics
# variant and the same sampling regime (baseline or tailboost). Submit once
# per (variant, regime) combination -- see launch_compas_campaign.sh.
#
# Required env vars (set by the launcher):
#   VARIANT_NAME        e.g. fiducial, low_alpha, high_alpha, low_kick, ...
#   REGIME              baseline | tailboost
#   MASS_MIN            primary-mass lower bound for this regime (Msun)
#   METALLICITY_MAX     metallicity upper bound for this regime
#   N_PER_TASK          systems per array task
#   CE_ALPHA            common-envelope efficiency (default 1.0 unless varied)
#   KICK_MULTIPLIER_BH  Muller-Mandel BH kick scaling prefactor (default 200)
#   MT_THERMAL_LIMIT_C  mass-transfer thermal rate factor (default 10)
#   EXTRA_COMPAS_ARGS   further COMPAS options, e.g. a different kick or accretion prescription (default none;
#                       added 2026-11-17 for the held-out physics variants, slurm/heldout_physics.sh)

set -euo pipefail

source /etc/profile.d/modules.sh
module purge
module load cpu gcc/10.2.0 gsl/2.7/wtlsmyy boost/1.77.0/lvxlknh hdf5/1.10.7/xexa2gl

COMPAS_ROOT=/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/COMPAS
OUT_DIR=/expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/compas_runs/campaign/${VARIANT_NAME}/${REGIME}/task_${SLURM_ARRAY_TASK_ID}
mkdir -p "${OUT_DIR}"
cd "${OUT_DIR}"

# Each array task needs its own random seed so tasks don't duplicate the same
# binaries. SLURM_ARRAY_TASK_ID makes this reproducible and unique per task.
SEED=$(( 1000000 * SLURM_ARRAY_TASK_ID + 1 ))

"${COMPAS_ROOT}/src/bin/COMPAS" \
    --random-seed "${SEED}" \
    --number-of-systems "${N_PER_TASK}" \
    --initial-mass-function KROUPA \
    --initial-mass-function-min "${MASS_MIN}" \
    --initial-mass-function-max 150 \
    --mass-ratio-distribution SANA2012 \
    --mass-ratio-min 0.01 --mass-ratio-max 1.0 \
    --semi-major-axis-distribution SANA2012 \
    --metallicity-distribution LOGUNIFORM \
    --metallicity-min 0.0001 --metallicity-max "${METALLICITY_MAX}" \
    --common-envelope-alpha "${CE_ALPHA:-1.0}" \
    --muller-mandel-kick-multiplier-BH "${KICK_MULTIPLIER_BH:-200}" \
    --mass-transfer-thermal-limit-C "${MT_THERMAL_LIMIT_C:-10}" \
    ${EXTRA_COMPAS_ARGS:-} \
    --output-path . \
    --output-container compas_output \
    > run.log 2>&1

echo "Task ${SLURM_ARRAY_TASK_ID} (${VARIANT_NAME}/${REGIME}) done."
