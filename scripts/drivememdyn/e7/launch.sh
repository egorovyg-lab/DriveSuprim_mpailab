#!/usr/bin/env bash
# Sourced entry, never submits, downloads, deletes, or writes shared inputs.
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "E7 launcher exit=$rc"' EXIT
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean Core checkout}"
: "${E7_REV:?Set full accepted Core revision}"
: "${E7_REFERENCE:?Set clean detached 7f1d938 checkout}"
: "${E7_LEDGER:?Absolute audited budget ledger path}"
: "${E7_LEDGER_SHA256:?Expected ledger SHA256}"
: "${E7_TMPFS:?Existing node tmpfs required}"
: "${E7_RUN:?Explicit existing private run directory, no implicit latest/fresh selection}"
: "${E7_PHASE:?Missing internal phase}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$E7_REV"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(realpath -e "$E7_REFERENCE")" = "$E7_REFERENCE"
test "$(git -C "$E7_REFERENCE" rev-parse HEAD)" = 7f1d938bac8140ab028ac540ecf9c8d1157efa20
test -z "$(git -C "$E7_REFERENCE" branch --show-current)"
test -z "$(git -C "$E7_REFERENCE" status --porcelain --untracked-files=all)"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
ulimit -c 0
unset POSIXLY_CORRECT
ulimit -f 62500
# Reserve one bounded diagnostic log in the setup ledger, including failed admission.
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
set -C
exec >"$runtime/e7-launch-${SLURM_JOB_ID}.log" 2>&1
set +C
export E7_LEDGER E7_LEDGER_SHA256 E7_TMPFS
"$python" -B scripts/drivememdyn/e7/budget.py "$runtime"
test "$(realpath -e "$E7_RUN")" = "$E7_RUN"
[[ "$(dirname "$E7_RUN")" = "$runtime" && "$(basename "$E7_RUN")" = e7-* ]]
test ! -L "$runtime/e7-phase.lock"
if [[ -e "$runtime/e7-phase.lock" ]]; then
    test -f "$runtime/e7-phase.lock"
    test "$(stat -c '%u' "$runtime/e7-phase.lock")" = "$(id -u)"
fi
# Inherited by children: orphan workers also prevent another E7 phase.
exec 9>>"$runtime/e7-phase.lock"
flock -n 9 || { echo 'STOP: another E7 phase/worker is active'; exit 1; }
export E7_LOCK_FD=9
if [[ "$E7_PHASE" = infer ]]; then
    test "${SLURM_CPUS_PER_TASK:-}" = 1
    : "${SLURM_JOB_GPUS:?Need Slurm GPU allocation}"
    : "${CUDA_VISIBLE_DEVICES:?Do not override Slurm GPU visibility}"
    [[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
    [[ "$SLURM_JOB_GPUS" != *,* ]]
else
    test -z "${SLURM_JOB_GPUS:-}"
    for value in "${SLURM_GPUS:-}" "${SLURM_GPUS_ON_NODE:-}"; do [[ -z "$value" || "$value" = 0 ]]; done
    export CUDA_VISIBLE_DEVICES=""
    if [[ "$E7_PHASE" = prepare ]]; then
        test "${SLURM_CPUS_PER_TASK:-}" = 1
    else
        test "${SLURM_CPUS_PER_TASK:-}" = 4
    fi
fi
: "${E7_RUN:?Use exact prepared RUN_DIR, never select latest}"
test "$(realpath -e "$E7_RUN")" = "$E7_RUN"
[[ "$(dirname "$E7_RUN")" = "$runtime" && "$(basename "$E7_RUN")" = e7-* ]]
echo "RUN_DIR=$E7_RUN"
echo "CORE_REV=$E7_REV REFERENCE_REV=7f1d938bac8140ab028ac540ecf9c8d1157efa20"
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
need_kib="$("$python" -B scripts/drivememdyn/e7/budget.py --persistent-kib)"
(( free_kib >= need_kib )) || { echo 'STOP: soft quota below persistent phase reserve'; exit 1; }
export E7_RUN E7_REV E7_REFERENCE
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
"$python" -Bu scripts/drivememdyn/e7/pilot.py "$E7_PHASE" "$E7_RUN"
lfs quota -u pr0201 /scratch
