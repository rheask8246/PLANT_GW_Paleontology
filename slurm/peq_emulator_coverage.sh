#!/bin/bash
# 2026-12-06: emulator-catalog coverage of v5_post_peq (the network with measurement model v3), per training physics
# model, for Chapter 6 (ch6_coverage figure). Same command as slurm/v5_post_final.sh. Measured for v5_post: 6 min (N=64)
# to 13 min (N=512) on 8 cores; preempt nodes vary up to 2.5x, hence the limits.
# Usage: bash slurm/peq_emulator_coverage.sh
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1 --constraint=lustre"
declare -A LIMIT=( [64]=00:15:00 [190]=00:20:00 [512]=00:30:00 )
for n in 64 190 512; do
  for m in fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal; do
    sbatch --parsable $CPU -c 8 --mem=32G -t ${LIMIT[$n]} -J cov_peq_emu_${m}_$n -o logs/eval_v5_post_peq_emu_${m}_N$n.%j.out \
      --wrap="module purge; module load cpu; MODELS=$m TAG=_$m SOURCE=emulator NOISE=1 OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n v5_post_peq"
  done
done
