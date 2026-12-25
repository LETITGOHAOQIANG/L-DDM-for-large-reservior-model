#!/bin/bash
# =============================================================================
#  Paper figures, step 1: collect the data (one GPU for the parts local and conv).
#      sbatch scripts/paper_export.slurm
#      sbatch scripts/paper_export.slurm --parts collect fields        (only some parts)
#  Then, on any node:  python scripts/paper_figures.py
# =============================================================================
#SBATCH --job-name=LDDM_paper
#SBATCH --partition=serc,gpu
#SBATCH --output=runs/logs/paper_%j.out
#SBATCH --error=runs/logs/paper_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1

set -u
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/paper_export.py "$@"
