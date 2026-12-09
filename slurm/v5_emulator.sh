#!/bin/bash
# Physics-conditioned emulator on the detected population (2026-11-17; report section 18.1 items 2 and 4):
# PNC recipe of slurm/v4_emulator.sh, trained on data/v5_physics (seven COMPAS models, detected cells, conditioning =
# channel + 9 Lambda + 3 physics knobs). Chain: combine the seven data sets (CPU) -> GPU smoke test (2,000 steps,
# measures speed) -> full run (400,000 steps; at the PNC speed measured for v4, 500 steps/min, that is 13.3 h, so
# 17 h is requested) -> emulator test on the fiducial test cells (CPU).
# Usage: bash slurm/v5_emulator.sh <colon-separated build job ids>
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
DEPS=$1
COMMON="--account=sdp153 --nodes=1 --ntasks-per-node=1"
BASE="--workers 10 --preset baseline --seed 42 --rate-floor-frac 1e9 --hidden-dim 512 --context-dim 256 --cells-per-step 8 --ema-decay 0.999 --no-ablation-density-cond --channels SMT,CE --edge-net --edge-m1-cap 50"
J1=$(sbatch --parsable $COMMON -p shared -c 8 --mem=96G -t 01:00:00 -J v5_physics_build -o logs/v5_physics_build.%j.out \
    --dependency=afterok:$DEPS --wrap="module purge; module load cpu; $PY -u scripts/build_v5_physics.py")
J2=$(sbatch --parsable $COMMON -p gpu-debug -c 10 --gpus=1 --mem=90G -t 00:30:00 -J v5_emu_smoke -o logs/v5_emu_smoke.%j.out \
    --dependency=afterok:$J1 --export=ALL,PLANT_ML_DATA_DIR=data/v5_physics \
    --wrap="module purge; module load gpu; nvidia-smi -L; $PY -u scripts/04_cfm_emulator.py --device cuda $BASE --steps 2000 --output-checkpoint checkpoints/cfm_v5_physics_smoke.pt")
J3=$(sbatch --parsable $COMMON -p gpu-shared -c 10 --gpus=1 --mem=90G -t 17:00:00 -J cfm_v5_physics -o logs/cfm_v5_physics.%j.out \
    --dependency=afterok:$J2 --export=ALL,PLANT_ML_DATA_DIR=data/v5_physics \
    --wrap="module purge; module load gpu; nvidia-smi -L; $PY -u scripts/04_cfm_emulator.py --device cuda $BASE --steps 400000 --output-checkpoint checkpoints/cfm_v5_physics.pt")
J4=$(sbatch --parsable $COMMON -p shared -c 16 --mem=32G -t 03:00:00 -J ev_v5_physics -o logs/edge_eval_cfm_v5_physics.%j.out \
    --dependency=afterok:$J3 --wrap="module purge; module load cpu; export OMP_NUM_THREADS=16; $PY -u scratch_tests/eval_edge.py checkpoints/cfm_v5_physics.pt v5_physics_on_fiducial v5_fiducial")
echo "combine $J1  smoke $J2  train $J3  eval $J4"
