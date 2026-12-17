#!/usr/bin/env bash
# Sourced by the two A9.6 jobs. Never submits work or selects a latest directory.
set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean source root}"
: "${A9_BULK_PHASE:?Internal phase missing}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test -z "$(git status --porcelain --untracked-files=all)"
test ! -L "$runtime/a9-bulk.lock"
if [[ -e "$runtime/a9-bulk.lock" ]]; then
    test -f "$runtime/a9-bulk.lock"
    test "$(stat -c '%u' "$runtime/a9-bulk.lock")" = "$(id -u)"
fi
exec 9>>"$runtime/a9-bulk.lock"
flock -n 9 || { echo 'STOP: another A9.6 launcher is active'; exit 1; }
if [[ "$A9_BULK_PHASE" = infer ]]; then
    test "${SLURM_CPUS_PER_TASK:-}" = 1
    : "${SLURM_JOB_GPUS:?Need Slurm GPU allocation}"
    : "${CUDA_VISIBLE_DEVICES:?Do not override Slurm visibility}"
    [[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
    [[ "$SLURM_JOB_GPUS" != *,* ]]
    if [[ -z "${A9_BULK_RUN:-}" ]]; then
        : "${A9_BULK_CONTROL:?Prepare explicit ID control first}"
        test -f "$A9_BULK_CONTROL"
        test ! -L "$A9_BULK_CONTROL"
        A9_BULK_RUN="$(mktemp -d "$runtime/a9-bulk-${SLURM_JOB_ID}.XXXXXXXX")"
        cp --no-clobber -- "$A9_BULK_CONTROL" "$A9_BULK_RUN/control.json"
    fi
else
    [[ "${SLURM_CPUS_PER_TASK:-}" = 64 || "${SLURM_CPUS_PER_TASK:-}" = 32 ]]
    test -z "${SLURM_JOB_GPUS:-}"
    for value in "${SLURM_GPUS:-}" "${SLURM_GPUS_ON_NODE:-}"; do
        [[ -z "$value" || "$value" = 0 ]]
    done
    : "${A9_BULK_RUN:?Set exact existing GPU RUN_DIR}"
    export CUDA_VISIBLE_DEVICES=""
fi
test "$(realpath -e "$A9_BULK_RUN")" = "$A9_BULK_RUN"
[[ "$(dirname "$A9_BULK_RUN")" = "$runtime" && "$(basename "$A9_BULK_RUN")" = a9-bulk-* ]]
echo "RUN_DIR=$A9_BULK_RUN"
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
# A floor, NOT a measured upper bound/reservation; keep partial attempts.
(( free_kib >= 16*1024*1024 )) || { echo 'STOP: less than 16 GiB before soft quota'; exit 1; }
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
if [[ "$A9_BULK_PHASE" = infer ]]; then
    "$python" -Bu scripts/drivememdyn/data_astra/a9_bulk_gpu.py "$A9_BULK_RUN"
else
    "$python" -Bu scripts/drivememdyn/data_astra/a9_bulk_cpu.py "$A9_BULK_PHASE" "$A9_BULK_RUN"
fi
lfs quota -u pr0201 /scratch
