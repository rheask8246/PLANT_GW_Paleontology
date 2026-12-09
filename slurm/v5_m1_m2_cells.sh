#!/bin/bash
# Report figures 11.4e / 11.4f (11.4b / 11.4c redone) for a v5 emulator (2026-11-23): m1-m2 cells, emulator vs simulator
# vs noise floor. Same method as the v4 version (docs/emulator_v4_eval_2026-11-10.md, "m1-m2 cells"):
#   1. emulator_review_run.py ... cells -> results/paper/<tag>_cells_part<k>of4.parquet, as 4 array tasks side by side
#      (CELL_PART=k/4; every 6th fiducial test Lambda per channel, 42 SMT + 42 CE in all, 20,000 simulator +
#       20,000 emulator events each; the SMT/CE mix uses the DETECTED rate, RATE_COLUMN=detected_rate_yr)
#   2. step5c_m1_m2_cells_v4.py <tag> -> plots/pipeline/step5c_m1_m2_error_<tag>.png, _errorbars_, .csv
# Timing: the whole job in one piece took 2 h 12 min (job 55985430), so one quarter takes about 35 min; 45 min asked.
# The plot step took about 5 min for v4; 20 min asked.
# Usage: bash slurm/v5_m1_m2_cells.sh <checkpoint> <data folder> <tag> <store path> [afterok job ids]
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
CHECKPOINT=$1
DATA=$2
TAG=$3
STORE=$4
DEPS=""
if [ -n "${5:-}" ]; then DEPS="--dependency=afterok:$5"; fi
COMMON="--account=sdp153 --nodes=1 --ntasks-per-node=1 -p preempt --requeue --constraint=lustre"
CPU_ENV='module purge; module load cpu; export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16'
PARTS=$(sbatch --parsable $COMMON -c 16 --mem=32G -t 00:45:00 --array=0-3 -J m1m2_$TAG -o logs/m1m2_${TAG}_part%a.%A.out $DEPS \
  --wrap="$CPU_ENV; export STORE=$STORE RATE_COLUMN=detected_rate_yr CELL_PART=\$SLURM_ARRAY_TASK_ID/4; \
$PY -u scripts/paper_figures/emulator_review_run.py $CHECKPOINT $DATA $TAG cells")
PLOT=$(sbatch --parsable $COMMON -c 8 --mem=32G -t 00:20:00 -J m1m2_plot_$TAG -o logs/m1m2_plot_$TAG.%j.out \
  --dependency=afterok:$PARTS --wrap="module purge; module load cpu; export OMP_NUM_THREADS=8; \
$PY -u scripts/pipeline_plots/step5c_m1_m2_cells_v4.py $TAG")
echo "parts $PARTS  plot $PLOT"
