#!/usr/bin/env bash
# Submit from a clean pinned DataAstra checkout; no inference or GPU request.
#SBATCH --partition=batch
#SBATCH --job-name=a9-cpu-replay
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-replay-%j.log
#SBATCH --open-mode=append

set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean source root}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
test "${SLURM_CPUS_PER_TASK:-}" = 1
test -z "${SLURM_JOB_GPUS:-}"
for value in "${SLURM_GPUS:-}" "${SLURM_GPUS_ON_NODE:-}"; do
    [[ -z "$value" || "$value" = 0 ]]
done
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
exec 9>"$runtime/a9-replay.lock"
flock -n 9 || { echo 'STOP: A9 replay already running'; exit 1; }
run="$(mktemp -d "$runtime/a9-replay-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$run"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/exit-code"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test -z "$(git status --porcelain --untracked-files=all)"
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
(( free_kib >= 1024*1024 )) || { echo 'STOP: less than 1 GiB before soft quota'; exit 1; }
export CUDA_VISIBLE_DEVICES=""
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
"$python" -Bu scripts/drivememdyn/data_astra/a9_replay.py "$run"
printf '%s\n' "$quota" > "$run/quota-before.txt"
lfs quota -u pr0201 /scratch > "$run/quota-after.txt"
