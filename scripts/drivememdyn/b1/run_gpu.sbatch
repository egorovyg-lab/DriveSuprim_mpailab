#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-b1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn18
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-b1-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
ulimit -c 0
trap 'rc=$?; echo "CORE B1 launcher exit=$rc"' EXIT
test "${B1_AUDIT_OK:?Check jobs, locks, shared windows, quota and peak first}" = yes
[[ "${B1_OTHER_NEW_UPPER_BYTES:?Audited allocated upper bound}" =~ ^[1-9][0-9]{10,11}$ ]]
(( B1_OTHER_NEW_UPPER_BYTES >= 36000000000 && B1_OTHER_NEW_UPPER_BYTES + 4000000000 <= 300000000000 ))
[[ "${SLURM_JOB_ID:?Use sbatch}" =~ ^[0-9]+$ && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
test "$(id -un)" = pr0201
host="$(hostname -s)"
[[ "$host" != slurm-master01 && "$host" != cn18 ]]
[[ "${SLURM_NNODES:?}" == 1 && "${SLURM_NTASKS:?}" == 1 && "${SLURM_CPUS_PER_TASK:?}" == 1 ]]
[[ "${SLURM_JOB_GPUS:?}" != *,* && "${CUDA_VISIBLE_DEVICES:?}" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
cd -- "${SLURM_SUBMIT_DIR:?Submit from pinned detached checkout}"
[[ "${B1_REV:?Full accepted commit}" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$B1_REV"
test -z "$(git branch --show-current)"
test -z "$(git status --porcelain --untracked-files=all)"
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
echo "CORE_REV=$B1_REV JOB=$SLURM_JOB_ID HOST=$host OTHER_UPPER_BYTES=$B1_OTHER_NEW_UPPER_BYTES"
for lock in core-b1.lock h1-spatial.lock e7-phase.lock e9-cross.lock; do
    test ! -L "$runtime/$lock"
    if [[ -e "$runtime/$lock" ]]; then
        [[ -f "$runtime/$lock" && -O "$runtime/$lock" ]]
    fi
done
exec 9>>"$runtime/core-b1.lock"
flock -n 9 || { echo 'STOP: B1 active'; exit 1; }
# Respect existing writers without creating or changing their lock files.
for lock in h1-spatial.lock e7-phase.lock e9-cross.lock; do
    if [[ -e "$runtime/$lock" ]]; then
        exec {fd}<"$runtime/$lock"
        flock -sn "$fd" || { echo "STOP: busy $lock"; exit 1; }
    fi
done
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
free_bytes="$(df -B1 --output=avail "$runtime" | tail -1 | tr -d ' ')"
[[ "$free_kib" =~ ^[0-9]+$ && "$free_bytes" =~ ^[0-9]+$ ]]
(( free_kib >= 4000000 && free_bytes >= 4000000000 )) || { echo 'STOP: scratch reserve'; exit 1; }
B1_RUN="$(mktemp -d "$runtime/core-b1-${SLURM_JOB_ID}.XXXXXXXX")"
cache="$(mktemp -d "$runtime/core-b1-cache-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$B1_RUN"
echo "CACHE_DIR=$cache"
export B1_RUN TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib" TORCH_HOME="$cache/torch"
export CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/extensions"
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
unset PYTHONHOME PYTHONPATH ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
"$python" -Bu -m scripts.drivememdyn.b1.pilot
usage="$(du -B1 -s -- "$B1_RUN" "$cache" "$runtime/core-b1-${SLURM_JOB_ID}.log")"
printf 'ALLOCATED_BYTES\n%s\n' "$usage"
(( $(awk '{s+=$1} END {printf "%.0f",s}' <<< "$usage") <= 4000000000 ))
lfs quota -u pr0201 /scratch
