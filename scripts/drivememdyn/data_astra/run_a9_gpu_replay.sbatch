#!/usr/bin/env bash
# Four fixed A8 inputs. No node binding, GPU index override, scoring or transfer.
#SBATCH --partition=batch
#SBATCH --job-name=a9-gpu-replay
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-gpu-%j.log
#SBATCH --open-mode=append

set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean source root}"
: "${SLURM_JOB_GPUS:?Expected Slurm GPU allocation}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must set GPU visibility; do not override it}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
test "${SLURM_CPUS_PER_TASK:-}" = 1
[[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
[[ "$SLURM_JOB_GPUS" != *,* ]]
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
test "$(realpath -e "$runtime")" = "$runtime"
exec 9>"$runtime/a9-gpu-replay.lock"
flock -n 9 || { echo 'STOP: A9 GPU replay already running'; exit 1; }
run="$(mktemp -d "$runtime/a9-gpu-${SLURM_JOB_ID}.XXXXXXXX")"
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
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
"$python" -Bu scripts/drivememdyn/data_astra/a9_gpu_replay.py infer "$run"
# The GPU model process has exited; comparison may now read only saved exports.
CUDA_VISIBLE_DEVICES="" "$python" -Bu scripts/drivememdyn/data_astra/a9_gpu_replay.py compare "$run"
printf '%s\n' "$quota" > "$run/quota-before.txt"
lfs quota -u pr0201 /scratch > "$run/quota-after.txt"
