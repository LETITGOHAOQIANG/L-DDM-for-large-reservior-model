#!/bin/bash
# =============================================================================
#  Step 3a + 3b - train and evaluate the local solver (one A100).
#  Run from the L-DDM root, after src.dataset.make_patches:
#      sbatch scripts/train_local.slurm                                  # local.yaml as it is
#      sbatch --export=ALL,WD=s1,RUN=unet_w64,EPOCHS=200 scripts/train_local.slurm
#  (or on a GPU node: python -m src.local.train --working_dir s1, then src.local.evaluate)
# =============================================================================
#SBATCH --job-name=LDDM_local
#SBATCH --partition=serc,gpu
#SBATCH --output=runs/logs/local_%j.out
#SBATCH --error=runs/logs/local_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH --constraint=GPU_MEM:80GB

set -u
WD=${WD:-s1}
ARGS=""
[[ -n "${RUN:-}" ]]    && ARGS="$ARGS --run_name $RUN"
[[ -n "${EPOCHS:-}" ]] && ARGS="$ARGS --epochs $EPOCHS"
EVAL=""; [[ -n "${RUN:-}" ]] && EVAL="--run_name $RUN"
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m src.local.train    --working_dir "$WD" $ARGS
python -m src.local.evaluate --working_dir "$WD" $EVAL
