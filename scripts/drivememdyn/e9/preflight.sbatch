#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=e9-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/e9-preflight-%j.log
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "E9.1 launcher exit=$rc"' EXIT
cd "$SLURM_SUBMIT_DIR"
test "$(id -un)" = pr0201
test "$(git rev-parse HEAD)" = "${E9_REV:?}"
test -z "$(git status --porcelain --untracked-files=all)"
test -z "${SLURM_JOB_GPUS:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
echo "CORE_REV=$E9_REV REF=${E7_REFERENCE:?} JOB=$SLURM_JOB_ID"
/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -Bu scripts/drivememdyn/e9/preflight.py
