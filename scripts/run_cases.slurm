#!/bin/bash
# =============================================================================
#  Step 1b - tNavigator runs of the source cases (CPU only), JOB ARRAY:
#  NTASKS array tasks x 8 cores, each running ONE case at a time.
#  Task k runs cases k, k+NTASKS, k+2 NTASKS, ... (disjoint sets).
#
#  Run from the L-DDM root, after src.simulation.make_source:
#      sbatch --export=ALL,WD=s1 scripts/run_cases.slurm
#
#  Finished cases get a DONE marker (paths + run time) and are skipped: if tasks hit
#  the time limit, submit the same command again.
#  Failed cases only (see src.simulation.collect_source, it prints the command):
#      sbatch --array=1-N --export=ALL,WD=s1,LIST=runs/s1/source/rerun.txt,NTASKS=N scripts/run_cases.slurm
# =============================================================================
#SBATCH --job-name=LDDM_src
#SBATCH --partition=serc,normal
#SBATCH --output=runs/logs/source_%A_%a.out
#SBATCH --error=runs/logs/source_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=1-20

set -u
WD=${WD:-s1}
SIM_DIR=${SIM_DIR:-runs/${WD}/source/cases}
LIST=${LIST:-runs/${WD}/source/case_list.txt}
NTASKS=${NTASKS:-20}                            # MUST equal the array size
TASK=${SLURM_ARRAY_TASK_ID:-1}
THREADS=${SLURM_CPUS_PER_TASK:-8}

module use /home/groups/sh_s-dss/share/sdss/modules/modulefiles
module load tnavigator/26.1
ECL_OUT="--ecl-smspec --ecl-unsmry --ecl-egrid --ecl-init --ecl-unrst"

echo "Task ${TASK}/${NTASKS} on $(hostname) | CPU only | 1 case at a time x ${THREADS} threads"

run_case() {
    local CASE=$1
    local CASE_DIR="${SIM_DIR}/${CASE}"
    local MODEL="${CASE_DIR}/${CASE}.DATA"
    local LOG="${CASE_DIR}/tnav.log"
    find "${CASE_DIR}" -name "*.lock" -delete 2>/dev/null
    local T0=$(date +%s)
    tNavigator-con --license-settings="${TNAVIGATOR_LICENSE_PATH}" -n${THREADS} \
        --ecl-root "$MODEL" ${ECL_OUT} > "$LOG" 2>&1
    local RC=$?
    local DT=$(( $(date +%s) - T0 ))
    local SMSPEC=$(find "$CASE_DIR" -iname "*.SMSPEC" | head -1)
    local UNSMRY=$(find "$CASE_DIR" -iname "*.UNSMRY" | head -1)
    local UNRST=$(find "$CASE_DIR" -iname "*.UNRST" | head -1)
    if [[ $RC -eq 0 && -n "$SMSPEC" && -n "$UNSMRY" && -n "$UNRST" ]]; then
        printf "%s\n%s\n%s\n%s\n" "$SMSPEC" "$UNSMRY" "$UNRST" "${DT}s" > "${CASE_DIR}/DONE"
        rm -f "${CASE_DIR}/FAILED"
        echo "[$CASE] done in ${DT}s"
    else
        echo "rc=${RC} smspec=${SMSPEC:-missing} unsmry=${UNSMRY:-missing} unrst=${UNRST:-missing}" > "${CASE_DIR}/FAILED"
        echo "[$CASE] FAILED (rc=$RC, ${DT}s) -- see $LOG"
    fi
}

mapfile -t ALL < <(grep -v '^\s*$' "$LIST")
N=${#ALL[@]}
T_START=$(date +%s); n_run=0
for (( i = TASK - 1; i < N; i += NTASKS )); do
    CASE=${ALL[$i]}
    [[ -f "${SIM_DIR}/${CASE}/${CASE}.DATA" ]] || { echo "[$CASE] skip: DATA not found"; continue; }
    [[ -f "${SIM_DIR}/${CASE}/DONE" ]] && continue
    run_case "$CASE"; n_run=$(( n_run + 1 ))
done
echo "Task ${TASK}: ${n_run} cases in $(( $(date +%s) - T_START ))s"
