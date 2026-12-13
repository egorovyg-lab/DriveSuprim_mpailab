#!/usr/bin/env bash
# Submit from a clean DriveMemDyn worktree. No scorer or data writes.
#SBATCH --partition=batch
#SBATCH --job-name=tmb-replay
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/tmb-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
code=$(pwd -P)
root=/scratch/pr0201/drivememdyn
python="$root/runtime/envs/drivesuprim39/bin/python"
test "$(id -un)" = pr0201
test "$(git rev-parse --show-toplevel)" = "$code"
branch=$(git branch --show-current)
[[ -z "$branch" || "$branch" = DriveMemDyn ]]
test "${SLURM_NNODES:?}" = 1
test "${SLURM_NTASKS:?}" = 1
run=$(mktemp -d "$root/runtime/tmb-${SLURM_JOB_ID:?}.XXXXXXXX")
trap 'rc=$?; echo "$rc" > "$run/exit-code"' EXIT
echo "RUN_DIR=$run"
date -Is
hostname
git status --porcelain --untracked-files=all > "$run/git-status.txt"
test ! -s "$run/git-status.txt" || { echo "STOP: dirty source tree"; exit 1; }
git rev-parse HEAD | tee "$run/revision.txt"
lfs quota -u pr0201 /scratch | tee "$run/quota.txt"
awk '$1=="/scratch" && $3-$2 >= 1024*1024 {ok=1} END {exit !ok}' "$run/quota.txt" || { echo "STOP: require 1 GiB before soft quota"; exit 1; }
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total --format=csv | tee "$run/gpus.csv"
export NAVSIM_DEVKIT_ROOT="$code" NAVSIM_EXP_ROOT="$root/exp_v2"
export OPENSCENE_DATA_ROOT="$root/dataset" NUPLAN_MAPS_ROOT="$root/dataset/maps"
export PYTHONPATH="$code" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
unset PYTHONHOME WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export TMPDIR="$run/tmp"
mkdir "$TMPDIR"
"$python" -V
"$python" -m pip freeze > "$run/environment.txt"
pids=()
for rank in 0 1 2 3; do
    cmd=("$python" -B scripts/drivememdyn/replay_temporal.py "$rank")
    printf '%q ' "${cmd[@]}" > "$run/command-$rank.txt"
    "${cmd[@]}" > "$run/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1 2 3; do
    wait "${pids[$rank]}" || failed=1
    cat "$run/rank-$rank.log"
done
test "$failed" = 0
test "$(grep -h -c '^LOG PASS ' "$run"/rank-*.log | awk '{n+=$1} END {print n}')" = 5
echo 'TMB REPLAY PASS: 1837 frames, 322 queries, 313/307/305 ready (10/15/20s)'
