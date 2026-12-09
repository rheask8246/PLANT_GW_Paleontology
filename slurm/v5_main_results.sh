#!/bin/bash
# Main thesis results on the multi-physics networks (2026-11-22, user: the multi-physics campaign is the main data set).
# CPU tests only; no training. Emulator checkpoints/cfm_v5_physics.pt, posterior checkpoints/v5_post.
#   A. Emulator two-sample test (C2ST, PQMass vs the parent-disjoint noise floor, 5 splits) on the test cells of every
#      other physics model (fiducial was done: job 55798060).
#   B. Untrained baselines (nearest cell, kernel mixture, interpolated Gaussian) with the same test, on v5_fiducial.
#   C. KL / sliced Wasserstein / MMD excess for the emulator and two baselines, on v5_fiducial.
#   D. Posterior calibration per training model on simulator AND emulator catalogs, N = 64, 190, 512; saves samples
#      for SBC, TARP, shrinkage and bias.
# Partition preempt with --requeue (shared queues long; memory note "preempt partition for short CPU jobs").
# Times from earlier runs: A 2 h 40 (16 cores), C 1 h 50, D simulator 8 min for all models, D emulator ~5-8 s per Lambda.
set -euo pipefail
cd /expanse/lustre/projects/sdp153/rsenthilkumar/temp_project/PLANT_GW_Paleontology
PY=.venv311/bin/python
CPU="--account=sdp153 --partition=preempt --requeue --nodes=1 --ntasks-per-node=1"
EMU=checkpoints/cfm_v5_physics.pt

# A. emulator test on the other physics models
for m in low_alpha high_alpha low_kick high_kick low_thermal high_thermal mid_alpha alpha_thermal no_bh_kick fixed_beta zenodo_A; do
    sbatch $CPU -c 16 --mem=48G -t 04:00:00 -J edge_v5_$m -o logs/edge_eval_v5_physics_on_$m.%j.out \
        --wrap="OMP_NUM_THREADS=16 $PY -u scratch_tests/eval_edge.py $EMU v5_physics_on_$m v5_$m"
done

# B. baselines with the same test
for kind in nearest kernel gaussian; do
    sbatch $CPU -c 16 --mem=48G -t 04:00:00 -J edge_v5_$kind -o logs/edge_eval_v5_baseline_$kind.%j.out \
        --wrap="OMP_NUM_THREADS=16 $PY -u scratch_tests/eval_edge.py baseline:$kind v5_baseline_$kind v5_fiducial"
done

# C. distances
sbatch $CPU -c 16 --mem=32G -t 03:00:00 -J dist_v5 -o logs/distances_v5_physics.%j.out \
    --wrap="OMP_NUM_THREADS=16 $PY -u scratch_tests/eval_distances.py $EMU v5_physics v5_fiducial"
for kind in nearest kernel; do
    sbatch $CPU -c 16 --mem=32G -t 01:00:00 -J dist_v5_$kind -o logs/distances_v5_$kind.%j.out \
        --wrap="OMP_NUM_THREADS=16 $PY -u scratch_tests/eval_distances.py baseline:$kind v5_baseline_$kind v5_fiducial"
done

# D. posterior calibration, simulator (all models in one job) and emulator (one job per model)
for n in 64 190 512; do
    sbatch $CPU -c 8 --mem=32G -t 00:40:00 -J cov_v5_sim_$n -o logs/eval_v5_post_sim_N$n.%j.out \
        --wrap="OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n v5_post"
    for m in fiducial low_alpha high_alpha low_kick high_kick low_thermal high_thermal; do
        sbatch $CPU -c 8 --mem=32G -t 03:00:00 -J cov_v5_emu_${m}_$n -o logs/eval_v5_post_emu_${m}_N$n.%j.out \
            --wrap="MODELS=$m TAG=_$m SOURCE=emulator OMP_NUM_THREADS=8 $PY -u scratch_tests/eval_v5_posterior.py $n v5_post"
    done
done
