#!/bin/bash
# Posterior network with the mass-ratio measurement model from the GWTC-5.0 posterior samples (2026-12-05, user: "do it").
# Why: the old noise model (data/o4_measurement_errors.csv) left 37% of detected events above q = 0.8 vs 6% in the
# catalog, so real catalogs looked unlike anything in training (docs/posterior_diagnosis_2026-12-05.md). New table
# data/o4_measurement_errors_v2.csv (scripts/selection/fit_pe_q_likelihood.py); checked with
# scratch_tests/noise_q_pe_check_2026-12-05.py before this was submitted.
# Networks (same recipe as slurm/post_ablation.sh: 256 epochs constant lr 1e-4, then 120 cosine epochs from it):
#   v5_post_peq   : seven physics models + noise v2 (replaces v5_post)
#   v5_ab_fid_peq : fiducial physics only + noise v2 (the noise ablation, redone with the new model)
# Measured ~57 s per epoch (v5_post_final) + ~2 s for the new q median -> ~4.2 h + ~2 h; limits 5 h and 2 h 30.
# Evaluations on preempt: calibration N = 64, 190, 512; GWTC-5.0 inference + predictive check for v5_post_peq.
# 2026-12-05 late: switched to the v3 table (q and z as GWTC medians, per-event prior limits; NOISE_V3 in 05;
# validated by scratch_tests/noise_v3_validate_2026-12-05.py: q<0.5 0.080 vs 0.063 observed, median z 0.425 vs 0.441).
# The v2 submission (jobs 56276341-52) was held and cancelled. Backup of the v2 script: scratch_tests/v5_post_peq.backup_2026-12-05_before_v3.sh.
# Usage: bash slurm/v5_post_peq.sh
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
test -f data/o4_measurement_errors_v3.csv
PY=.venv311/bin/python
GPU="--account=sdp153 --nodes=1 --ntasks-per-node=1 -c 4 --gpus=1 --constraint=lustre"
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1 --constraint=lustre"
COMMON="--emulator cfm --emulator-checkpoint checkpoints/cfm_v5_physics.pt --model lite --patience 1000 --batch-size 16 --lr 1e-4 --max-grad-norm 0 --device cuda --seed 42 --n-min-events 16 --n-max-events 512 --count-aware --channels SMT,CE --mixed-rate-model checkpoints/rate_model_v5_physics.pt --bound-to-prior --logistic-base --drop-constant-inputs --ode-method rk4 --ode-steps 16 --log-uniform-n --size-per-batch --continuous-prior 3072 --val-sizes 64,190,512 --measurement-errors data/o4_measurement_errors_v3.csv"
declare -A DATA=( [v5_post_peq]=v5_physics [v5_ab_fid_peq]=v5_fiducial )
declare -A EVAL_MODELS=( [v5_post_peq]="fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal" [v5_ab_fid_peq]=fiducial )
CPU_ENV="module purge; module load cpu"

for name in v5_post_peq v5_ab_fid_peq; do
  D=$PWD/data/${DATA[$name]}
  ARGS="$COMMON --hyperparam-csv $D/hyperparam_table_encoded.csv --splits-json $D/splits.json"
    # 2026-12-06: both stages in one job (one queue wait instead of two; gpu-shared waits ~12 h). Limit = 376 epochs x ~70 s (gpu smoke 2026-12-06) + 10%.
  S2=$(sbatch --parsable $GPU -p gpu-shared --mem=16G -t 08:15:00 -J ${name} -o logs/${name}.%j.out \
    --wrap="module purge; module load gpu; $PY -u scripts/05_posterior_network.py $ARGS --epochs 256 --checkpoint-dir checkpoints/${name}_constlr && $PY -u scripts/05_posterior_network.py $ARGS --lr-schedule cosine --lr-min 1e-6 --epochs 120 --init-checkpoint checkpoints/${name}_constlr --checkpoint-dir checkpoints/${name}")
  S1=$S2
for n in 64 190 512; do
    sbatch --parsable $CPU -c 8 --mem=32G -t 00:15:00 --dependency=afterok:$S2 -J ev_${name}_$n -o logs/eval_${name}_N$n.%j.out \
      --export=ALL,MODELS="${EVAL_MODELS[$name]}",NOISE=1 \
      --wrap="$CPU_ENV; OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n $name" > /dev/null
  done
  if [ $name = v5_post_peq ]; then
    J=$(sbatch --parsable $CPU -c 4 --mem=16G -t 00:15:00 --dependency=afterok:$S2 -J infer_gwtc5_peq -o logs/infer_gwtc5_peq.%j.out \
      --wrap="$CPU_ENV; $PY -u scripts/selection/infer_gwtc5.py $name")
    sbatch $CPU -c 16 --mem=32G -t 00:15:00 --dependency=afterok:$J -J ppc_gwtc5_peq -o logs/ppc_gwtc5_peq.%j.out \
      --wrap="$CPU_ENV; OMP_NUM_THREADS=16 $PY -u scratch_tests/ppc_gwtc5_v5.py $name" > /dev/null
  fi
  echo "$name stage1 $S1 stage2 $S2"
done
