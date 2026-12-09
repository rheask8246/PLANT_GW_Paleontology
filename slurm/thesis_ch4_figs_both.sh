#!/bin/bash
#SBATCH --job-name=ch4_figs
#SBATCH --output=logs/thesis_ch4_figs_both.%j.out
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --account=sdp153
# Thesis Chapter 4 figures, 2026-11-30b (paper-ready restyle): properties then simulator script.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
.venv311/bin/python scripts/paper_figures/thesis_ch4_properties.py
.venv311/bin/python scripts/paper_figures/thesis_ch4_simulator.py
