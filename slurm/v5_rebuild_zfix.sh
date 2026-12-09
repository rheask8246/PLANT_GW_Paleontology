#!/bin/bash
# Rebuild of the multi-physics (v5) chain after the within-shell redshift fix (2026-11-22; user decision the same day:
# "fix data and retrain"). Old versions are kept as data/v5zbug_*, checkpoints/zbug_*, scratch_tests/results/v5_zbug/.
# Fix: scripts/00_sspc_data_generation.py weights the within-shell redshift candidates by
#      p_det x dV_c/dz / (1+z) x the binary's rate per volume (smoke: roughness 1.13-1.14 x Poisson, was 1.40-1.49).
# Chain:
#   1. detected cells for the 7 training and 5 held-out models (slurm/v5_detected_data.sh, CPU)
#   2. combine -> emulator smoke (gpu-debug) -> emulator 400k steps on `gpu` (user: gpu-shared queues too long)
#   3. rate model -> posterior smoke -> posterior on `gpu`
#   4. leave-one-out (high_alpha) on gpu-shared (not on the critical path; GPU budget)
# The tests on the new networks are submitted afterwards with slurm/v5_main_results.sh and the held-out/misspecification/
# GWTC scripts; the held large-catalog job 55959802 is released once the new posterior exists.
# Usage: bash slurm/v5_rebuild_zfix.sh
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
COMMON="--account=sdp153 --nodes=1 --ntasks-per-node=1"

# 1. data
TRAIN_BUILDS=""
for model in fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal; do
    line=$(bash slurm/v5_detected_data.sh $model | tail -1)
    echo "$line"
    TRAIN_BUILDS="$TRAIN_BUILDS:${line##* }"
done
TRAIN_BUILDS=${TRAIN_BUILDS#:}
HELDOUT_BUILDS=""
for model in mid_alpha alpha_thermal no_bh_kick fixed_beta zenodo_A; do
    line=$(bash slurm/v5_detected_data.sh $model | tail -1)
    echo "$line"
    HELDOUT_BUILDS="$HELDOUT_BUILDS:${line##* }"
done
HELDOUT_BUILDS=${HELDOUT_BUILDS#:}

# 2. emulator
BASE="--workers 10 --preset baseline --seed 42 --rate-floor-frac 1e9 --hidden-dim 512 --context-dim 256 --cells-per-step 8 --ema-decay 0.999 --no-ablation-density-cond --channels SMT,CE --edge-net --edge-m1-cap 50"
COMBINE=$(sbatch --parsable $COMMON -p preempt --requeue -c 8 --mem=96G -t 01:00:00 -J v5_physics_build -o logs/v5_physics_build.%j.out \
    --dependency=afterok:$TRAIN_BUILDS --wrap="module purge; module load cpu; $PY -u scripts/build_v5_physics.py")
EMU_SMOKE=$(sbatch --parsable $COMMON -p gpu-debug -c 10 --gpus=1 --mem=90G -t 00:30:00 -J v5_emu_smoke -o logs/v5_emu_smoke.%j.out \
    --dependency=afterok:$COMBINE --export=ALL,PLANT_ML_DATA_DIR=data/v5_physics \
    --wrap="module purge; module load gpu; nvidia-smi -L; $PY -u scripts/04_cfm_emulator.py --device cuda $BASE --steps 2000 --output-checkpoint checkpoints/cfm_v5_physics_smoke.pt")
EMU=$(sbatch --parsable $COMMON --no-requeue -p gpu -c 10 --gpus=1 --mem=90G -t 16:00:00 -J cfm_v5_physics -o logs/cfm_v5_physics.%j.out \
    --dependency=afterok:$EMU_SMOKE --export=ALL,PLANT_ML_DATA_DIR=data/v5_physics \
    --wrap="module purge; module load gpu; nvidia-smi -L; $PY -u scripts/04_cfm_emulator.py --device cuda $BASE --steps 400000 --output-checkpoint checkpoints/cfm_v5_physics.pt")

# 3. rate model and posterior
D=$PWD/data/v5_physics
ARGS="--hyperparam-csv $D/hyperparam_table_encoded.csv --splits-json $D/splits.json --model lite --patience 30 --batch-size 16 --lr 1e-4 --max-grad-norm 0 --device cuda --seed 42 --n-min-events 16 --n-max-events 512 --count-aware --channels SMT,CE --mixed-rate-model checkpoints/rate_model_v5_physics.pt --bound-to-prior --logistic-base --drop-constant-inputs --ode-method rk4 --ode-steps 16 --log-uniform-n --measurement-errors data/o4_measurement_errors.csv"
RATE=$(sbatch --parsable $COMMON -p preempt --requeue -c 4 --mem=16G -t 00:30:00 -J rate_v5 -o logs/rate_model_v5_physics.%j.out \
    --dependency=afterok:$COMBINE --wrap="module purge; module load cpu; $PY -u scripts/03b_rate_model.py data/v5_physics rate_model_v5_physics")
POST_SMOKE=$(sbatch --parsable $COMMON -p gpu-debug -c 10 --gpus=1 --mem=64G -t 00:30:00 -J v5_post_smoke -o logs/v5_post_smoke.%j.out \
    --dependency=afterok:$RATE:$EMU_SMOKE --wrap="module purge; module load gpu; $PY -u scripts/05_posterior_network.py --emulator cfm --emulator-checkpoint checkpoints/cfm_v5_physics_smoke.pt $ARGS --epochs 2 --continuous-prior 64 --val-sizes 64,190 --checkpoint-dir checkpoints/v5_post_smoke")
POST=$(sbatch --parsable $COMMON --no-requeue -p gpu -c 10 --gpus=1 --mem=64G -t 18:00:00 -J v5_post -o logs/v5_post.%j.out \
    --dependency=afterok:$POST_SMOKE:$EMU --wrap="module purge; module load gpu; $PY -u scripts/05_posterior_network.py --emulator cfm --emulator-checkpoint checkpoints/cfm_v5_physics.pt $ARGS --epochs 300 --continuous-prior 3072 --val-sizes 64,190,512 --checkpoint-dir checkpoints/v5_post")

echo "training builds $TRAIN_BUILDS"
echo "held-out builds $HELDOUT_BUILDS"
echo "combine $COMBINE  emulator smoke $EMU_SMOKE  emulator $EMU  rate $RATE  posterior smoke $POST_SMOKE  posterior $POST"

# 4. leave-one-out (gpu-shared, as before)
bash slurm/v5_leave_one_out.sh high_alpha $TRAIN_BUILDS
