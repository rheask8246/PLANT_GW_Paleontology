#!/bin/bash
# Large-catalog posterior on the multi-physics network (2026-11-22; replaces the v4 version, cancelled when the user made
# the multi-physics campaign the main data set). Fine-tunes checkpoints/v5_post (16-512 detected events) on catalogs
# of 16-16,384 detected events. Same recipe as slurm/v5_posterior.sh plus:
#   --count-ref 16384   catalog-size input log(N)/log(16384)
#   --size-per-batch    one log-uniform size per batch, only that many events generated (v4 smoke: 2 s/step at 16,384)
#   --init-checkpoint   start from v5_post
# Caveat: catalogs keep the O4 detection probability and O4 measurement errors, so this tests how the method scales
# with catalog size, not a forecast for next-generation detectors (different selection and errors).
# Partition `gpu` (whole node), not gpu-shared: user, 2026-11-22.
# Chain: smoke (gpu-debug, 1 short epoch) -> training (gpu, 24 h, early stopping) -> coverage on simulator catalogs at
# 1,024 / 4,096 / 16,384 events for the new network, and v5_post itself at 1,024 / 4,096 / 16,384 (before/after).
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
NAME=v5_post_largeN
D=$PWD/data/v5_physics
ARGS="--emulator cfm --emulator-checkpoint checkpoints/cfm_v5_physics.pt --hyperparam-csv $D/hyperparam_table_encoded.csv --splits-json $D/splits.json --model lite --patience 30 --batch-size 16 --lr 1e-4 --max-grad-norm 0 --device cuda --seed 42 --n-min-events 16 --n-max-events 16384 --count-ref 16384 --size-per-batch --init-checkpoint checkpoints/v5_post --count-aware --channels SMT,CE --mixed-rate-model checkpoints/rate_model_v5_physics.pt --bound-to-prior --logistic-base --drop-constant-inputs --ode-method rk4 --ode-steps 16 --log-uniform-n --measurement-errors data/o4_measurement_errors.csv --val-sizes 190,16384"
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1"

SMOKE=$(sbatch --parsable --account=sdp153 -p gpu-debug -N1 -n1 -c 10 --gpus=1 --mem=90G -t 00:30:00 -J ${NAME}_smoke \
    -o logs/${NAME}_smoke.%j.out --wrap="module purge; module load gpu
$PY -u scripts/05_posterior_network.py $ARGS --epochs 1 --continuous-prior 64 --checkpoint-dir scratch_tests/smoke_$NAME")
TRAIN=$(sbatch --parsable --account=sdp153 --no-requeue -p gpu -N1 -n1 -c 10 --gpus=1 --mem=90G -t 24:00:00 -J $NAME \
    --dependency=afterok:$SMOKE -o logs/$NAME.%j.out --wrap="module purge; module load gpu
$PY -u scripts/05_posterior_network.py $ARGS --epochs 150 --continuous-prior 3072 --checkpoint-dir checkpoints/$NAME")
echo "smoke $SMOKE  training $TRAIN"
for n in 1024 4096 16384; do
    sbatch $CPU -c 8 --mem=64G -t 04:00:00 --dependency=afterany:$TRAIN -J cov_v5L_$n -o logs/eval_${NAME}_N$n.%j.out \
        --wrap="OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n $NAME"
    sbatch $CPU -c 8 --mem=64G -t 04:00:00 -J cov_v5_$n -o logs/eval_v5_post_N$n.%j.out \
        --wrap="OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n v5_post"
done
