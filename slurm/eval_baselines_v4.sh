#!/bin/bash
# Untrained baselines (models/simple_baselines.py) through the same emulator test as the final emulator PNC
# (scratch_tests/eval_edge.py: 84 v4 test cells, 5 parent-disjoint splits, C2ST and PQMass against the floor).
# Smoke test first: bash slurm/eval_baselines_v4.sh smoke   (2 cells, 1 split, debug partition)
# Full:             bash slurm/eval_baselines_v4.sh
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
if [ "${1:-}" = smoke ]; then
    sbatch --account=sdp153 --partition=debug --nodes=1 --ntasks-per-node=1 -c 8 --mem=32G -t 00:20:00 -J bl_smoke \
        -o logs/eval_baselines_smoke.%j.out --wrap="module purge; module load cpu; export OMP_NUM_THREADS=8 EVAL_MAX_CELLS=2 N_SPLITS=1
for kind in nearest kernel gaussian; do $PY -u scratch_tests/eval_edge.py baseline:\$kind smoke_\$kind v4; done"
    exit 0
fi
for kind in nearest kernel gaussian; do
    sbatch --account=sdp153 --partition=shared --nodes=1 --ntasks-per-node=1 -c 16 --mem=32G -t ${WALLTIME:-02:30:00} -J bl_$kind \
        -o logs/eval_baseline_$kind.%j.out --wrap="module purge; module load cpu; export OMP_NUM_THREADS=16
$PY -u scratch_tests/eval_edge.py baseline:$kind v4_baseline_$kind v4"
done
