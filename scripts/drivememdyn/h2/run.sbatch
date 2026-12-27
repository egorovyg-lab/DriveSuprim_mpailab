#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-h2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-h2-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "CORE H2 launcher exit=$rc"' EXIT
cd -- "${SLURM_SUBMIT_DIR:?}"
test "$(id -un)" = pr0201
test "$(git rev-parse HEAD)" = "${H2_REV:?}"
test -z "$(git branch --show-current)"
test -z "$(git status --porcelain --untracked-files=all)"
test -z "${SLURM_JOB_GPUS:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
echo "CORE_REV=$H2_REV MODE=${H2_MODE:?} JOB=$SLURM_JOB_ID"
grep -m1 '^model name' /proc/cpuinfo
/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -IBu scripts/drivememdyn/h2/run.py
