#!/bin/bash
#SBATCH --job-name=ch4_sim
#SBATCH --output=logs/thesis_ch4_simulator.%j.out
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --account=sdp153
# Thesis Chapter 4 GROWL-style simulator figures (scripts/paper_figures/thesis_ch4_simulator.py), 2026-11-30.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
.venv311/bin/python scripts/paper_figures/thesis_ch4_simulator.py
