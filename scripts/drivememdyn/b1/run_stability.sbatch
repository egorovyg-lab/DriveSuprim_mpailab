#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-b1-stability
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn18
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-b1-stability-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
ulimit -c 0
trap 'rc=$?; echo "CORE B1 STABILITY launcher exit=$rc"' EXIT
test "${B1_STABILITY_AUDIT_OK:?Check jobs, locks, shared windows, quota and peak first}" = yes
[[ "${B1_STABILITY_OTHER_NEW_UPPER_BYTES:?Audited allocated upper bound}" =~ ^[1-9][0-9]{10,11}$ ]]
(( B1_STABILITY_OTHER_NEW_UPPER_BYTES >= 36000000000 && B1_STABILITY_OTHER_NEW_UPPER_BYTES + 4000000000 <= 300000000000 ))
[[ "${SLURM_JOB_ID:?Use sbatch}" =~ ^[0-9]+$ && "${SLURM_RESTART_COUNT:-0}" == 0 ]]
test "$(id -un)" = pr0201
uid=$(id -u)
[[ "$uid" =~ ^[1-9][0-9]*$ && "$uid" == "$(id -ru)" ]]
host="$(hostname -s)"
[[ "$host" != slurm-master01 && "$host" != cn18 ]]
[[ "${SLURM_NNODES:?}" == 1 && "${SLURM_NTASKS:?}" == 1 && "${SLURM_CPUS_PER_TASK:?}" == 1 ]]
[[ "${SLURM_JOB_GPUS:?}" != *,* && "$SLURM_JOB_GPUS" != -1 && "${CUDA_VISIBLE_DEVICES:?}" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
cd -- "${SLURM_SUBMIT_DIR:?Submit from pinned detached checkout}"
[[ "${B1_STABILITY_REV:?Full accepted commit}" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$B1_STABILITY_REV"
branch=$(git branch --show-current)
dirty=$(git status --porcelain --untracked-files=all)
[[ -z $branch && -z $dirty ]]
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
for lock in core-b1.lock h1-spatial.lock e7-phase.lock e9-cross.lock; do
    [[ -f "$runtime/$lock" && -O "$runtime/$lock" && ! -L "$runtime/$lock" ]] || {
        echo "STOP: missing or unsafe $lock"; exit 1;
    }
done
exec 9>>"$runtime/core-b1.lock"
flock -n 9 || { echo 'STOP: B1 active'; exit 1; }
for lock in h1-spatial.lock e7-phase.lock e9-cross.lock; do
    exec {fd}<"$runtime/$lock"
    flock -sn "$fd" || { echo "STOP: busy $lock"; exit 1; }
done
log="$runtime/core-b1-stability-${SLURM_JOB_ID}.log"
prior=("$runtime"/core-b1-stability-*)
[[ ${#prior[@]} == 1 && ${prior[0]} == "$log" && -f $log && ! -L $log && -O $log && ! -s $log ]]
echo "CORE_REV=$B1_STABILITY_REV JOB=$SLURM_JOB_ID HOST=$host OTHER_UPPER_BYTES=$B1_STABILITY_OTHER_NEW_UPPER_BYTES"
quota="$(lfs quota -u "$uid" /scratch)"
printf '%s\n' "$quota"
awk '$1=="/scratch" && $2~/^[0-9]+$/ && $3~/^[0-9]+$/ && $3-$2>=4000000 {ok=1} END{exit !ok}' <<< "$quota"
df -B1 --output=avail "$runtime" | awk '$1~/^[0-9]+$/ && $1>=4000000000 {ok=1} END{exit !ok}'
B1_STABILITY_RUN="$(mktemp -d "$runtime/core-b1-stability-${SLURM_JOB_ID}.XXXXXXXX")"
cache="$(mktemp -d "$runtime/core-b1-stability-cache-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$B1_STABILITY_RUN"
echo "CACHE_DIR=$cache"
export B1_STABILITY_RUN NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
unset PYTHONHOME PYTHONPATH ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1

process() {
    local dir="$cache/$1"
    mkdir -- "$dir"
    export TMPDIR="$dir" XDG_CACHE_HOME="$dir" MPLCONFIGDIR="$dir/matplotlib" TORCH_HOME="$dir/torch"
    export CUDA_CACHE_PATH="$dir/cuda" TORCH_EXTENSIONS_DIR="$dir/extensions"
    echo "PROCESS=$1"
    "$python" -Bu -m scripts.drivememdyn.b1.run_stability "$@" 2>&1 | tee "$cache/$1.log"
}
process P1
pin=$(sed -n 's/^P1_SHA256=//p' "$cache/P1.log")
[[ $pin =~ ^[0-9a-f]{64}$ ]]
process P2 "$pin"
sha256sum "$cache/P1.log" "$cache/P2.log" "$B1_STABILITY_RUN/stability.json"
usage="$(du -B1 -s -- "$B1_STABILITY_RUN" "$cache" "$log")"
printf 'ALLOCATED_BYTES\n%s\n' "$usage"
(( $(awk '{s+=$1} END {printf "%.0f",s}' <<< "$usage") <= 4000000000 ))
lfs quota -u "$uid" /scratch
