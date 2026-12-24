#!/usr/bin/env bash
# Only executes inside a user's explicit sbatch. Never submits a successor job.
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "E73 launcher exit=$rc"' EXIT
: "${SLURM_JOB_ID:?Use sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean Core}"
: "${E73_REV:?Full accepted Core revision}"
: "${E7_REFERENCE:?Clean detached 7f1d938 reference}"
: "${E73_PHASE:?Internal phase}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$E73_REV"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(realpath -e "$E7_REFERENCE")" = "$E7_REFERENCE"
test "$(git -C "$E7_REFERENCE" rev-parse HEAD)" = 7f1d938bac8140ab028ac540ecf9c8d1157efa20
test -z "$(git -C "$E7_REFERENCE" branch --show-current)"
test -z "$(git -C "$E7_REFERENCE" status --porcelain --untracked-files=all)"
test "$(realpath -e "$runtime")" = "$runtime"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
ulimit -c 0
unset POSIXLY_CORRECT
ulimit -f 62500
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
set -C
exec >"$runtime/e7-launch-e73-${SLURM_JOB_ID}.log" 2>&1
set +C
test ! -L "$runtime/e7-phase.lock"
if [[ -e "$runtime/e7-phase.lock" ]]; then
    test -f "$runtime/e7-phase.lock"
    test "$(stat -c '%u' "$runtime/e7-phase.lock")" = "$(id -u)"
fi
exec 9>>"$runtime/e7-phase.lock"
flock -n 9 || { echo 'STOP: another E7 phase/worker active'; exit 1; }
export E7_LOCK_FD=9
if [[ "$E73_PHASE" = infer ]]; then
    test "${SLURM_CPUS_PER_TASK:-}" = 1
    : "${SLURM_JOB_GPUS:?Need GPU allocation}"
    : "${CUDA_VISIBLE_DEVICES:?Keep Slurm visibility}"
    [[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
    [[ "$SLURM_JOB_GPUS" != *,* ]]
else
    test -z "${SLURM_JOB_GPUS:-}"
    for value in "${SLURM_GPUS:-}" "${SLURM_GPUS_ON_NODE:-}"; do [[ -z "$value" || "$value" = 0 ]]; done
    [[ "${SLURM_CPUS_PER_TASK:-}" = 32 || "${SLURM_CPUS_PER_TASK:-}" = 64 ]]
    export CUDA_VISIBLE_DEVICES=""
    : "${E73_RUN:?Exact accepted GPU RUN_DIR}"
fi
if [[ "$E73_PHASE" != verify ]]; then
    : "${E73_OTHER_NEW_UPPER_BYTES:?Audited OTHER new data, excluding E6 and e7-*}"
    : "${E73_AUDIT_OK:?Set yes only after current concurrency/prior tmpfs audit}"
    test "$E73_AUDIT_OK" = yes
    [[ "$E73_OTHER_NEW_UPPER_BYTES" =~ ^[0-9]+$ ]]
    quota="$(lfs quota -u pr0201 /scratch)"
    printf '%s\n' "$quota"
    free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
    [[ "$free_kib" =~ ^[0-9]+$ ]]
    (( free_kib >= 31250000 )) || { echo 'STOP: soft quota below 32 GB phase reserve'; exit 1; }
fi
if [[ "$E73_PHASE" = infer && -z "${E73_RUN:-}" ]]; then
    E73_RUN="$(mktemp -d "$runtime/e7-bulk-XXXXXXXX")"
fi
: "${E73_RUN:?Exact run directory}"
test "$(realpath -e "$E73_RUN")" = "$E73_RUN"
[[ "$(dirname "$E73_RUN")" = "$runtime" && "$(basename "$E73_RUN")" = e7-bulk-* ]]
echo "RUN_DIR=$E73_RUN"
echo "CORE_REV=$E73_REV REFERENCE_REV=7f1d938bac8140ab028ac540ecf9c8d1157efa20"
export E73_RUN E73_REV E7_REFERENCE
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
"$python" -Bu scripts/drivememdyn/e73/run.py "$E73_PHASE" "$E73_RUN"
if [[ "$E73_PHASE" != verify ]]; then lfs quota -u pr0201 /scratch; fi
