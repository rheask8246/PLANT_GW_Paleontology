#!/bin/bash
# Launch our own COMPAS campaign: 3 physics variants x 2 sampling regimes
# (baseline + tail-boost, see scripts/defensive_mixture.py for why).
#
# Sizing: bigger than our earlier Zenodo-derived data on purpose -- the
# whole point of this campaign is better tail coverage, and the raw
# per-system compute cost is cheap (~0.036s/system measured), so there's no
# reason to be stingy. 3M systems/variant (2.1M baseline + 0.9M tailboost,
# a 70/30 split) in chunks of 200k systems/array-task (~2h/task at measured
# throughput, comfortably under the 4h time limit).
#
# Usage: bash slurm/launch_compas_campaign.sh

set -euo pipefail
cd "$(dirname "$0")/.."

N_PER_TASK=200000
BASELINE_TASKS=11   # 11 * 200k = 2.2M systems
TAILBOOST_TASKS=5   #  5 * 200k = 1.0M systems

# variant name : CE efficiency alpha
declare -A CE_ALPHA=(
  [fiducial]=1.0
  [low_alpha]=0.1
  [high_alpha]=4.0
)

for variant in "${!CE_ALPHA[@]}"; do
  alpha="${CE_ALPHA[$variant]}"

  # Baseline regime: the real prior over our full simulated range.
  sbatch --array=1-${BASELINE_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",CE_ALPHA="${alpha}",REGIME=baseline,MASS_MIN=20,METALLICITY_MAX=0.03,N_PER_TASK=${N_PER_TASK} \
    slurm/00e_compas_campaign.sh

  # Tail-boost regime: higher mass floor + lower metallicity ceiling, both
  # known to produce the most massive BHs -- gives more raw examples of the
  # rare tail without needing an opaque adaptive sampler.
  sbatch --array=1-${TAILBOOST_TASKS} \
    --export=ALL,VARIANT_NAME="${variant}",CE_ALPHA="${alpha}",REGIME=tailboost,MASS_MIN=60,METALLICITY_MAX=0.006,N_PER_TASK=${N_PER_TASK} \
    slurm/00e_compas_campaign.sh

  echo "Submitted ${variant} (CE_alpha=${alpha}): ${BASELINE_TASKS} baseline + ${TAILBOOST_TASKS} tailboost tasks."
done
