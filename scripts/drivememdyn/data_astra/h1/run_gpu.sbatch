#!/usr/bin/env bash
# Single A100 as provided by Slurm; no node/GPU index binding, scorer or transfer.
#SBATCH --partition=batch
#SBATCH --job-name=h1-spatial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/h1-spatial-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from accepted clean checkout}"
: "${SLURM_JOB_GPUS:?Expected Slurm GPU allocation}"
: "${CUDA_VISIBLE_DEVICES:?Do not override Slurm visibility}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
(( SLURM_CPUS_PER_TASK >= 1 && SLURM_CPUS_PER_TASK <= 64 ))
[[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
[[ "$SLURM_JOB_GPUS" != *,* ]]
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
exec 9>"$runtime/h1-spatial.lock"
flock -n 9 || { echo 'STOP: another H1 spatial stage owns the lock'; exit 1; }
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test -z "$(git status --porcelain --untracked-files=all)"
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
(( free_kib >= 24*1024*1024 )) || { echo 'STOP: less than 24 GiB before soft quota'; exit 1; }
run="$(mktemp -d "$runtime/h1-spatial-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$run"
trap 'rc=$?; printf "%s\n" "$rc" > "$run.exit-code"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
# Cache/tmp outside the artifact directory, private and separate for each job.
cache="$(mktemp -d "$runtime/h1-cache-${SLURM_JOB_ID}.XXXXXXXX")"
echo "CACHE_DIR=$cache"
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib"
"$python" -Bu scripts/drivememdyn/data_astra/h1/gpu_stage.py extract "$run" --block-size 256
printf '%s\n' "$quota" > "$cache/quota-before.txt"
lfs quota -u pr0201 /scratch > "$cache/quota-after.txt"
