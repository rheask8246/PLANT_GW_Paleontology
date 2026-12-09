#!/bin/bash
# 2026-12-06: rerun every test of the v3-noise networks after the noise_table_of fix (05_posterior_network.py).
# Before the fix the tests, GWTC-5.0 posteriors and PPCs of these networks used the v1 noise table (joint coverage
# 0.16 at N = 190 instead of 0.91, see scratch_tests/debug_peq_calibration_2026-12-06.py). Same commands as
# slurm/v5_post_peq.sh and slurm/posterior_size.sh; limits = measured runtimes (sacct, 2026-12-06) + margin.
# Usage: bash slurm/rerun_v3_tests.sh
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1 --constraint=lustre"
CPU_ENV="module purge; module load cpu"
ALL="fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal"

declare -A MODELS=( [v5_post_peq]="$ALL" [v5_ab_fid_peq]=fiducial [v5_post_med]="$ALL" [v5_post_big]="$ALL" )
# eval limits per network (measured 3-7 min / 3 min / 8-19 min / 10-25+ min)
declare -A LIMIT=( [v5_post_peq]=00:15:00 [v5_ab_fid_peq]=00:10:00 [v5_post_med]=00:25:00 [v5_post_big]=00:25:00 )

for name in v5_post_peq v5_ab_fid_peq v5_post_med v5_post_big; do
  for n in 64 190 512; do
    cores=8; limit=${LIMIT[$name]}
    if [ $name = v5_post_big ] && [ $n = 512 ]; then cores=16; limit=00:35:00; fi   # timed out at 25 min on 8 cores
    sbatch --parsable $CPU -c $cores --mem=32G -t $limit -J ev_${name}_$n -o logs/eval_${name}_N$n.%j.out \
      --export=ALL,MODELS="${MODELS[$name]}",NOISE=1 \
      --wrap="$CPU_ENV; OMP_NUM_THREADS=$cores $PY -u scratch_tests/eval_v5_posterior.py $n $name"
  done
  if [ $name != v5_ab_fid_peq ]; then
    J=$(sbatch --parsable $CPU -c 4 --mem=16G -t 00:10:00 -J infer_gwtc5_$name -o logs/infer_gwtc5_$name.%j.out \
      --wrap="$CPU_ENV; $PY -u scripts/selection/infer_gwtc5.py $name")
    echo $J
    sbatch --parsable $CPU -c 16 --mem=32G -t 00:12:00 --dependency=afterok:$J -J ppc_$name -o logs/ppc_gwtc5_$name.%j.out \
      --wrap="$CPU_ENV; OMP_NUM_THREADS=16 $PY -u scratch_tests/ppc_gwtc5_v5.py $name"
  fi
done
