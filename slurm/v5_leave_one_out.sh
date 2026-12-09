#!/bin/bash
# Leave-one-model-out test of the v5 chain (2026-11-17; approved by the user the same day).
# Emulator and posterior are retrained WITHOUT one COMPAS model, then the posterior is tested on catalogs from the left-out
# model (and on the fiducial, as the in-training reference). Same recipes as slurm/v5_emulator.sh and v5_posterior.sh
# (no smoke tests: the code is the same; the combine step with a left-out model runs on CPU before any GPU job).
# The left-out model is chosen as high_alpha: wrong alpha_CE broke network 5's coverage the most.
# GPU cost: about 14 h (emulator) + about 17-22 h (posterior).
# Usage: bash slurm/v5_leave_one_out.sh <model> <colon-separated build job ids of the seven v5 data sets>
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
OUT_MODEL=$1
DEPS=$2
PY=.venv311/bin/python
COMMON="--account=sdp153 --nodes=1 --ntasks-per-node=1"
NAME=no_$OUT_MODEL
D=$PWD/data/v5_physics_$NAME
BASE="--workers 10 --preset baseline --seed 42 --rate-floor-frac 1e9 --hidden-dim 512 --context-dim 256 --cells-per-step 8 --ema-decay 0.999 --no-ablation-density-cond --channels SMT,CE --edge-net --edge-m1-cap 50"
ARGS="--hyperparam-csv $D/hyperparam_table_encoded.csv --splits-json $D/splits.json --model lite --patience 30 --batch-size 16 --lr 1e-4 --max-grad-norm 0 --device cuda --seed 42 --n-min-events 16 --n-max-events 512 --count-aware --channels SMT,CE --mixed-rate-model checkpoints/rate_model_v5_$NAME.pt --bound-to-prior --logistic-base --drop-constant-inputs --ode-method rk4 --ode-steps 16 --log-uniform-n --measurement-errors data/o4_measurement_errors.csv"

C=$(sbatch --parsable $COMMON -p preempt --requeue -c 8 --mem=96G -t 01:00:00 -J v5_build_$NAME -o logs/v5_physics_build_$NAME.%j.out \
  --dependency=afterok:$DEPS --wrap="module purge; module load cpu; $PY -u scripts/build_v5_physics.py $OUT_MODEL")
R=$(sbatch --parsable $COMMON -p preempt --requeue -c 4 --mem=16G -t 00:30:00 -J rate_$NAME -o logs/rate_model_v5_$NAME.%j.out \
  --dependency=afterok:$C --wrap="module purge; module load cpu; $PY -u scripts/03b_rate_model.py data/v5_physics_$NAME rate_model_v5_$NAME")
E=$(sbatch --parsable $COMMON -p gpu-shared -c 10 --gpus=1 --mem=90G -t 17:00:00 -J cfm_v5_$NAME -o logs/cfm_v5_$NAME.%j.out \
  --dependency=afterok:$C --export=ALL,PLANT_ML_DATA_DIR=data/v5_physics_$NAME \
  --wrap="module purge; module load gpu; nvidia-smi -L; $PY -u scripts/04_cfm_emulator.py --device cuda $BASE --steps 400000 --output-checkpoint checkpoints/cfm_v5_$NAME.pt")
P=$(sbatch --parsable $COMMON -p gpu-shared -c 10 --gpus=1 --mem=64G -t 22:00:00 -J v5_post_$NAME -o logs/v5_post_$NAME.%j.out \
  --dependency=afterok:$E:$R --wrap="module purge; module load gpu; $PY -u scripts/05_posterior_network.py --emulator cfm --emulator-checkpoint checkpoints/cfm_v5_$NAME.pt $ARGS --epochs 300 --continuous-prior 3072 --val-sizes 64,190,512 --checkpoint-dir checkpoints/v5_post_$NAME")
EVALS=""
for n in 64 190 512; do
  J=$(sbatch --parsable $COMMON -p shared -c 8 --mem=32G -t 01:30:00 -J ev_${NAME}_$n -o logs/eval_v5_post_${NAME}_N$n.%j.out \
    --dependency=afterok:$P --export=ALL,MODELS="$OUT_MODEL fiducial" \
    --wrap="module purge; module load cpu; export OMP_NUM_THREADS=8; $PY -u scratch_tests/eval_v5_posterior.py $n v5_post_$NAME")
  EVALS="$EVALS $J"
done
echo "combine $C  rate $R  emulator $E  posterior $P  evaluations$EVALS"
