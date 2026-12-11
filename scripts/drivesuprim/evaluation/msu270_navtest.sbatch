#!/usr/bin/env bash
# Submit ONLY after cd to a clean, pinned DriveMemDyn source worktree root:
# sbatch scripts/drivesuprim/evaluation/msu270_navtest.sbatch
# Runtime/data already exist. No installs, downloads, cache generation or cleanup.
# "interactive" is intentional: PL 2.2.1 must launch its own DDP subprocesses
# inside this single Slurm task. This is NOT the historical 2GPU execution.
#SBATCH --partition=batch
#SBATCH --job-name=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/msu270-navtest-%j.log
#SBATCH --open-mode=append

set -Eeuo pipefail
umask 077
root=/scratch/pr0201/drivememdyn
runtime="$root/runtime"
# Do not use BASH_SOURCE: sbatch executes a copy from its spool directory.
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from the clean repository root}"
export MSU270_NAVTEST_RUN
MSU270_NAVTEST_RUN="$(mktemp -d "$runtime/r34-navtest-${SLURM_JOB_ID}.XXXXXXXX")"
trap 'rc=$?; printf "%s\n" "$rc" > "$MSU270_NAVTEST_RUN/exit-code"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
echo "RUN_DIR=$MSU270_NAVTEST_RUN"
exec > >(tee "$MSU270_NAVTEST_RUN/run.log") 2>&1
echo "RUN_DIR=$MSU270_NAVTEST_RUN"
date -Is
printf 'job=%s host=%s submit_dir=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_SUBMIT_DIR"
test "$(id -un)" = pr0201
test "${SLURM_JOB_NAME:-}" = interactive
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
test "${SLURM_CPUS_PER_TASK:-}" = 20
exec 9>"$runtime/r34-navtest-full.lock"
flock -n 9 || { echo 'STOP: another full navtest holds the lock'; exit 1; }

cd -- "$SLURM_SUBMIT_DIR"
code="$(pwd -P)"
test "$(git rev-parse --show-toplevel)" = "$code"
branch="$(git branch --show-current)"
[[ -z "$branch" || "$branch" = DriveMemDyn ]]
git status --porcelain --untracked-files=all > "$MSU270_NAVTEST_RUN/git-status.txt"
test ! -s "$MSU270_NAVTEST_RUN/git-status.txt"
export MSU270_NAVTEST_REVISION
MSU270_NAVTEST_REVISION="$(git rev-parse HEAD)"
printf '%s\n' "$MSU270_NAVTEST_REVISION" > "$MSU270_NAVTEST_RUN/revision.txt"
git show -s --format=fuller HEAD > "$MSU270_NAVTEST_RUN/revision-details.txt"
script="$code/scripts/drivesuprim/evaluation/msu270_navtest.py"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
test -f "$script"

lfs quota -u pr0201 /scratch | tee "$MSU270_NAVTEST_RUN/quota-before.txt"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' "$MSU270_NAVTEST_RUN/quota-before.txt")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
(( free_kib >= 10*1024*1024 )) || { echo 'STOP: less than 10 GiB before soft quota'; exit 1; }
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total --format=csv | tee "$MSU270_NAVTEST_RUN/gpus.csv"

export NAVSIM_DEVKIT_ROOT="$code" NAVSIM_EXP_ROOT="$root/exp_v2"
export OPENSCENE_DATA_ROOT="$root/dataset" NUPLAN_MAPS_ROOT="$root/dataset/maps"
export PYTHONPATH="$code" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HYDRA_FULL_ERROR=1 NCCL_DEBUG=WARN NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export TMPDIR="$MSU270_NAVTEST_RUN/tmp"
mkdir "$TMPDIR"
unset PYTHONHOME WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT PL_TORCH_DISTRIBUTED_BACKEND
"$python" -B -m pip freeze > "$MSU270_NAVTEST_RUN/environment.txt"
printf '%q ' "$python" -B "$script" run > "$MSU270_NAVTEST_RUN/command.txt"
printf '\n' >> "$MSU270_NAVTEST_RUN/command.txt"
"$python" -B "$script" prepare
"$python" -B "$script" run
"$python" -B "$script" verify
lfs quota -u pr0201 /scratch > "$MSU270_NAVTEST_RUN/quota-after.txt"
echo "FULL NAVTEST READY: $MSU270_NAVTEST_RUN"
