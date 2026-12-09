#!/bin/bash
# Capacity test of the posterior network (2026-12-06, user: "we can try it" / "run everything").
# Same recipe, data, emulator and v3 noise as slurm/v5_post_peq.sh (the lite baseline v5_post_peq); only the size changes:
#   v5_post_med : hidden 256, ffn 1024, 4 encoder layers, 8 heads, 8 couplings, flow hidden 128
#   v5_post_big : hidden 512, ffn 2048, 6 encoder layers, 8 heads, 10 couplings, flow hidden 256
# Why: the Fisher bound (docs/posterior_diagnosis_2026-12-05.md) shows the lite network up to 1.4x wider than the
# information bound at N ~ 190 and up to 2x at N = 4096 for mu_z, b, c, sigma_0.
# Walltimes from the timing smoke test (slurm/posterior_size_smoke.sh): set by the arguments.
# Usage: bash slurm/posterior_size.sh <name> '<sizes json>' <stage-1 limit> <stage-2 limit>
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
test -f data/o4_measurement_errors_v3.csv
name=$1; sizes=$2; t1=$3; t2=$4
PY=.venv311/bin/python
GPU="--account=sdp153 --nodes=1 --ntasks-per-node=1 -c 4 --gpus=1 --constraint=lustre"
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1 --constraint=lustre"
D=$PWD/data/v5_physics
ARGS="--emulator cfm --emulator-checkpoint checkpoints/cfm_v5_physics.pt --model lite --patience 1000 --batch-size 16 --lr 1e-4 --max-grad-norm 0 --device cuda --seed 42 --n-min-events 16 --n-max-events 512 --count-aware --channels SMT,CE --mixed-rate-model checkpoints/rate_model_v5_physics.pt --bound-to-prior --logistic-base --drop-constant-inputs --ode-method rk4 --ode-steps 16 --log-uniform-n --size-per-batch --continuous-prior 3072 --val-sizes 64,190,512 --measurement-errors data/o4_measurement_errors_v3.csv --hyperparam-csv $D/hyperparam_table_encoded.csv --splits-json $D/splits.json"
CPU_ENV="module purge; module load cpu"
# 2026-12-06: both stages in one job (one queue wait instead of two). Limit given as the third argument; fourth unused.
S2=$(sbatch --parsable $GPU -p gpu-shared --mem=16G -t $t1 -J ${name} -o logs/${name}.%j.out \
  --wrap="module purge; module load gpu; $PY -u scripts/05_posterior_network.py $ARGS --lite-sizes '$sizes' --epochs 256 --checkpoint-dir checkpoints/${name}_constlr && $PY -u scripts/05_posterior_network.py $ARGS --lite-sizes '$sizes' --lr-schedule cosine --lr-min 1e-6 --epochs 120 --init-checkpoint checkpoints/${name}_constlr --checkpoint-dir checkpoints/${name}")
S1=$S2
for n in 64 190 512; do
  sbatch --parsable $CPU -c 8 --mem=32G -t 00:25:00 --dependency=afterok:$S2 -J ev_${name}_$n -o logs/eval_${name}_N$n.%j.out \
    --export=ALL,MODELS="fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal",NOISE=1 \
    --wrap="$CPU_ENV; OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n $name" > /dev/null
done
J=$(sbatch --parsable $CPU -c 4 --mem=16G -t 00:15:00 --dependency=afterok:$S2 -J infer_gwtc5_$name -o logs/infer_gwtc5_$name.%j.out \
  --wrap="$CPU_ENV; $PY -u scripts/selection/infer_gwtc5.py $name")
sbatch $CPU -c 16 --mem=32G -t 00:15:00 --dependency=afterok:$J -J ppc_$name -o logs/ppc_gwtc5_$name.%j.out \
  --wrap="$CPU_ENV; OMP_NUM_THREADS=16 $PY -u scratch_tests/ppc_gwtc5_v5.py $name" > /dev/null
echo "$name stage1 $S1 stage2 $S2"
