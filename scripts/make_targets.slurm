#!/bin/bash
# =============================================================================
#  Step 2a - write the large target cases (CPU, memory for the 1e8-cell GRF).
#  Run from the L-DDM root:
#      sbatch --export=ALL,WD=s1 scripts/make_targets.slurm                       # all cases of targets.yaml
#      sbatch --export=ALL,WD=s1,CASES="TARGET_10000" scripts/make_targets.slurm  # a subset
# =============================================================================
#SBATCH --job-name=LDDM_mktgt
#SBATCH --partition=serc,normal
#SBATCH --output=runs/logs/make_targets_%j.out
#SBATCH --error=runs/logs/make_targets_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -u
WD=${WD:-s1}
export PYTHONNOUSERSITE=1
if [[ -n "${CASES:-}" ]]; then
    python -m src.simulation.make_targets --working_dir "$WD" --cases ${CASES}
else
    python -m src.simulation.make_targets --working_dir "$WD"
fi
