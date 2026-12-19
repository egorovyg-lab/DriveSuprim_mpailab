#!/usr/bin/env bash
# H1.1 CPU ONLY. No binding, GPU allocation, environment install or raw data.
#SBATCH --partition=batch
#SBATCH --job-name=h1-rank-audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/h1-rank-audit-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from accepted clean checkout}"
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
[[ ${SLURM_NNODES:-} = 1 && ${SLURM_NTASKS:-} = 1 && ${SLURM_CPUS_PER_TASK:-} = 4 ]]
[[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
[[ ${SLURM_GPUS:-0} = 0 && ${SLURM_GPUS_ON_NODE:-0} = 0 ]]
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
unset PYTHONPATH PYTHONHOME WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
base=/scratch/pr0201/drivememdyn/runtime
test "$(realpath -e "$base")" = "$base"
# Share the pilot's lock: do not run both audits concurrently.
exec 9>"$base/h1-cpu.lock"
flock -n 9 || { echo 'STOP: another H1 CPU job owns the lock'; exit 1; }
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test -z "$(git status --porcelain --untracked-files=all)"
python="$base/envs/drivesuprim39/bin/python"
test -x "$python"
run="$(mktemp -d "$base/h1-rank-audit-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$run"
trap 'rc=$?; echo "H1.1 launcher exit=$rc RUN_DIR=$run"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"$python" -Bu scripts/drivememdyn/data_astra/h1/rank_audit.py "$run"
