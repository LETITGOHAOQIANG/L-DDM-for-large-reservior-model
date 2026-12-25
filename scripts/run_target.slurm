#!/bin/bash
# =============================================================================
#  Step 2b - tNavigator run of ONE target case, CPU or GPU mode (reference + timing).
#
#  Run from the L-DDM root, after src.simulation.make_targets:
#  CPU (fixed node class, so repeated timings are comparable):
#      sbatch --constraint="CLASS:SH3_CBASE" --cpus-per-task=32 --mem=250G --export=ALL,WD=s1,CASE=TARGET_1000,MODE=cpu scripts/run_target.slurm
#  GPU (one A100 80 GB; tNavigator --use-gpu --gpu-num=1):
#      sbatch --partition=serc,gpu --gpus=1 --constraint="GPU_MEM:80GB" --cpus-per-task=16 --mem=250G --export=ALL,WD=s1,CASE=TARGET_1000,MODE=gpu scripts/run_target.slurm
#  TARGET_10000: add --time=5-00:00 (and check that 250G is enough on the CPU run first).
#
#  GPU_FLAGS overrides the GPU options, e.g. GPU_FLAGS="--use-gpu --gpu-num=2" with --gpus=2.
#  CPU and GPU runs use separate folders (targets/<CASE>/cpu, targets/<CASE>/gpu), so
#  both can run at the same time. Wall time (s) is the last line of the DONE marker.
#  For a fair timing use the same node type for repeated runs and restart: last in
#  targets.yaml (no per-step restart I/O).
# =============================================================================
#SBATCH --job-name=LDDM_tgt
#SBATCH --partition=serc
#SBATCH --output=runs/logs/target_%j.out
#SBATCH --error=runs/logs/target_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250G

set -u
WD=${WD:-s1}
CASE=${CASE:?set CASE, e.g. CASE=TARGET_1000}
MODE=${MODE:-cpu}
THREADS=${SLURM_CPUS_PER_TASK:-16}
CASE_DIR=runs/${WD}/targets/${CASE}/${MODE}
MODEL=${CASE_DIR}/${CASE}.DATA
LOG=${CASE_DIR}/tnav.log

module use /home/groups/sh_s-dss/share/sdss/modules/modulefiles
module load tnavigator/26.1
ECL_OUT="--ecl-smspec --ecl-unsmry --ecl-egrid --ecl-init --ecl-unrst"

EXTRA=""
if [[ "$MODE" == "gpu" ]]; then
    EXTRA=${GPU_FLAGS:-"--use-gpu --gpu-num=1"}
    nvidia-smi --query-gpu=name,memory.total --format=csv
fi

[[ -f "$MODEL" ]] || { echo "missing $MODEL: run src.simulation.make_targets first"; exit 1; }
find "$CASE_DIR" -name "*.lock" -delete 2>/dev/null
rm -f "${CASE_DIR}/DONE" "${CASE_DIR}/FAILED"

echo "[$WD/$CASE/$MODE] start $(date '+%F %T') on $(hostname), ${THREADS} threads ${EXTRA}"
T0=$(date +%s)
tNavigator-con \
    --license-settings="${TNAVIGATOR_LICENSE_PATH}" \
    -n${THREADS} ${EXTRA} \
    --ecl-root "$MODEL" \
    ${ECL_OUT} \
    > "$LOG" 2>&1
RC=$?
DT=$(( $(date +%s) - T0 ))

SMSPEC=$(find "$CASE_DIR" -iname "*.SMSPEC" | head -1)
UNSMRY=$(find "$CASE_DIR" -iname "*.UNSMRY" | head -1)
UNRST=$(find "$CASE_DIR" -iname "*.UNRST" | head -1)
if [[ $RC -eq 0 && -n "$SMSPEC" && -n "$UNSMRY" && -n "$UNRST" ]]; then
    printf "%s\n%s\n%s\n%s\n%s\n" "$MODE ${EXTRA} threads=${THREADS} node=$(hostname)" "$SMSPEC" "$UNSMRY" "$UNRST" "${DT}s" > "${CASE_DIR}/DONE"
    echo "[$WD/$CASE/$MODE] done in ${DT}s"
else
    echo "rc=${RC} smspec=${SMSPEC:-missing} unsmry=${UNSMRY:-missing} unrst=${UNRST:-missing}" > "${CASE_DIR}/FAILED"
    echo "[$WD/$CASE/$MODE] FAILED (rc=$RC, ${DT}s) -- see $LOG"
fi
