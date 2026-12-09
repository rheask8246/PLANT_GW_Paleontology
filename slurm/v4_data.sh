#!/bin/bash
# Data v4 (2026-11-09): the v3 cells remade with the new mass-plane smoothing kernel
# (Gaussian in m1, m2 with a width of 1-2 solar masses; advisor request of 2026-11-04;
# choice in docs/kernel_choice_2026-11-09.md). Everything else is as v3: the same
# COMPAS fiducial campaign, the same Lambda tables (copied from data/v3), the same seeds,
# 20k events per cell. The splits are v3's (with the mu0 cut), mapped by cell key without the CHE cells
# (scratch_tests/v4_splits_from_v3.py; 2026-11-10: a copy by row number failed, v3's table still has CHE rows).
# Usage: bash slurm/v4_data.sh <kernel: fixed|adaptive> <width> [dependency_jobid_or_none]
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
KERNEL=$1
WIDTH=$2
DEP=${3:-none}
TAG=v4
D=data/$TAG
mkdir -p $D logs
PY=.venv311/bin/python
BPS=data/own_compas_v2/bps_output_fiducial.h5
DEPARG=""
[ "$DEP" != none ] && DEPARG="--dependency=afterok:$DEP"
COMMON="--account=sdp153 --no-requeue --nodes=1 --ntasks-per-node=1"
CPU_ENV='module purge; module load cpu; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK'

cp data/v3/lam_train.csv data/v3/lam_val.csv data/v3/lam_test.csv data/v3/lam_chunk*.csv $D/
echo "kernel=$KERNEL width=$WIDTH min=1.0 max=2.0" > $D/kernel.txt

DEPS=""
CHUNKS=""
for i in $(seq 0 10); do
  J=$(sbatch --parsable $COMMON -p shared -c 16 --mem=16G -t 00:30:00 -J ${TAG}_sspc$i -o logs/${TAG}_sspc$i.%j.out $DEPARG \
    --wrap="$CPU_ENV; $PY -u scripts/00_sspc_data_generation.py --bps-hdf5 $BPS --lambda-table $D/lam_chunk$i.csv --n-events 20000 --seed $((300+i)) --workers 16 --kernel $KERNEL --kernel-width $WIDTH --kernel-min 1.0 --kernel-max 2.0 --output-hdf5 $D/sspc_chunk$i.hdf5")
  DEPS="$DEPS:$J"
  CHUNKS="$CHUNKS $D/sspc_chunk$i.hdf5"
done
J2=$(sbatch --parsable $COMMON -p shared -c 16 --mem=128G -t 01:30:00 -J ${TAG}_build -o logs/${TAG}_build.%j.out --dependency=afterok$DEPS \
  --wrap="module purge; module load cpu; export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1; \
    $PY scripts/00f_merge_sspc_chunks.py $D/sspc_v4.hdf5 $CHUNKS && \
    $PY scripts/02_build_dataset.py --hdf5 $D/sspc_v4.hdf5 --data-source sspc --out-dir $D --workers 16 --n-sample 20000 --n-det 0 --skip-detected --seed 42 && \
    $PY scripts/02c_set_splits_by_lam_range.py $D && \
    mv $D/splits.json $D/splits_v4_recomputed.json && \
    $PY scratch_tests/v4_splits_from_v3.py")
echo "v4 data: sspc$DEPS build $J2"
echo $J2 > $D/build_jobid
