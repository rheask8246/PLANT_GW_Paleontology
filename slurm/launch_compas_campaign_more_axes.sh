#!/bin/bash
# Second wave of the COMPAS campaign: adds the two physics axes that were
# missing from the first wave (which only varied CE efficiency -- a knob
# that does nothing for SMT-channel systems, since they never undergo a
# common envelope). This wave adds:
#
#   - Natal kick strength (Muller-Mandel BH kick multiplier, default 200):
#     affects post-supernova survival for BOTH SMT and CE channels.
#   - Mass-transfer thermal efficiency (thermal-limit-C, default 10):
#     directly governs SMT-channel accretion physics, and also shifts the
#     SMT/CE stability boundary itself (a star that can't thermally
#     re-adjust fast enough is more likely to go unstable into a CE).
#
# The existing "fiducial" run (CE-alpha=1.0, all other defaults) is reused
# as the shared anchor point -- not rerun here.
#
# Usage: bash slurm/launch_compas_campaign_more_axes.sh

set -euo pipefail
cd "$(dirname "$0")/.."

N_PER_TASK=200000
BASELINE_TASKS=11
TAILBOOST_TASKS=5

# variant name : extra COMPAS flag env vars for that variant
declare -A KICK_MULT=( [low_kick]=50 [high_kick]=400 )
declare -A THERMAL_C=( [low_thermal]=3 [high_thermal]=30 )

for variant in "${!KICK_MULT[@]}"; do
  mult="${KICK_MULT[$variant]}"
  sbatch --array=1-${BASELINE_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",REGIME=baseline,MASS_MIN=20,METALLICITY_MAX=0.03,N_PER_TASK=${N_PER_TASK},KICK_MULTIPLIER_BH="${mult}" \
    slurm/00e_compas_campaign.sh
  sbatch --array=1-${TAILBOOST_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",REGIME=tailboost,MASS_MIN=60,METALLICITY_MAX=0.006,N_PER_TASK=${N_PER_TASK},KICK_MULTIPLIER_BH="${mult}" \
    slurm/00e_compas_campaign.sh
  echo "Submitted ${variant} (kick_multiplier_BH=${mult})."
done

for variant in "${!THERMAL_C[@]}"; do
  c="${THERMAL_C[$variant]}"
  sbatch --array=1-${BASELINE_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",REGIME=baseline,MASS_MIN=20,METALLICITY_MAX=0.03,N_PER_TASK=${N_PER_TASK},MT_THERMAL_LIMIT_C="${c}" \
    slurm/00e_compas_campaign.sh
  sbatch --array=1-${TAILBOOST_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",REGIME=tailboost,MASS_MIN=60,METALLICITY_MAX=0.006,N_PER_TASK=${N_PER_TASK},MT_THERMAL_LIMIT_C="${c}" \
    slurm/00e_compas_campaign.sh
  echo "Submitted ${variant} (mass_transfer_thermal_limit_C=${c})."
done
