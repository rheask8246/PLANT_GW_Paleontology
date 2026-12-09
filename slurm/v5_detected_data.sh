#!/bin/bash
# Data v5 (2026-11-17): the v4 cells (same COMPAS runs, Lambda tables, 1 Msun kernel, 20k events per cell) drawn from
# the DETECTED population of the O4a+O4b searches (00_sspc_data_generation.py --pdet-table, p_det from
# scripts/selection/pdet_o4.py), for the fiducial model and the six physics variants (report section 18.1 items 2-5).
# Each model gets its own folder data/v5_<model>; splits are copied from data/v4 by cell key.
# Usage: bash slurm/v5_detected_data.sh [models...]   (default: all seven)
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
PDET=data/lvk_sensitivity/pdet_o4ab_v2.npz   # v2 (2026-11-17): block fallback; v1 had all-zero rows that dropped light and unequal-mass BBHs
MODELS=${@:-fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal}
COMMON="--account=sdp153 --nodes=1 --ntasks-per-node=1"
# optional: AFTER=<colon-separated job ids> makes the chunk jobs wait for them (2026-11-17, held-out physics)
if [ -n "${AFTER:-}" ]; then COMMON="$COMMON --dependency=afterok:$AFTER"; fi
CPU_ENV='module purge; module load cpu; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK'
for model in $MODELS; do
  D=data/v5_$model
  BPS=data/own_compas_v2/bps_output_$model.h5
  if [ "$model" = "zenodo_A" ]; then BPS=data/bps_output_zenodo_A_v3_cap500k.h5; fi   # repaired public run A (Broekgaarden), thinned to 500k rows per channel with rate-preserving reweighting (scripts/00c_subsample_bps_zenodo.py); full file needs ~2.5 h per chunk
  mkdir -p $D
  cp data/v4/lam_chunk*.csv $D/
  DEPS=""
  CHUNKS=""
  for i in $(seq 0 10); do
    J=$(sbatch --parsable $COMMON -p preempt --requeue -c 16 --mem=32G -t 00:30:00 -J v5_${model}_$i -o logs/v5_${model}_$i.%j.out \
      --wrap="$CPU_ENV; $PY -u scripts/00_sspc_data_generation.py --bps-hdf5 $BPS --lambda-table $D/lam_chunk$i.csv --n-events 20000 --seed $((500+i)) --workers 16 --kernel fixed --kernel-width 1.0 --kernel-min 1.0 --kernel-max 2.0 --pdet-table $PDET --output-hdf5 $D/sspc_chunk$i.hdf5")
    DEPS="$DEPS:$J"
    CHUNKS="$CHUNKS $D/sspc_chunk$i.hdf5"
  done
  J2=$(sbatch --parsable $COMMON -p preempt --requeue -c 16 --mem=128G -t 01:00:00 -J v5_build_$model -o logs/v5_build_$model.%j.out --dependency=afterok$DEPS \
    --wrap="module purge; module load cpu; export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1; \
      $PY scripts/00f_merge_sspc_chunks.py $D/sspc_v5_$model.hdf5 $CHUNKS && \
      $PY scripts/02_build_dataset.py --hdf5 $D/sspc_v5_$model.hdf5 --data-source sspc --out-dir $D --workers 16 --n-sample 20000 --n-det 0 --skip-detected --seed 42 && \
      $PY scratch_tests/splits_from_reference.py data/v4 $D")
  echo "$model: chunks$DEPS build $J2"
done
