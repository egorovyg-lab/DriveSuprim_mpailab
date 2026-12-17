#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=a9-7-offline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-7-%j.log
set -Eeuo pipefail
umask 077
[[ ${SLURM_NNODES:?} = 1 && ${SLURM_NTASKS:?} = 1 && ${SLURM_CPUS_PER_TASK:?} = 1 ]]
[[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
[[ ${SLURM_GPUS:-0} = 0 && ${SLURM_GPUS_ON_NODE:-0} = 0 ]]
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
cd "${SLURM_SUBMIT_DIR:?}"
OUT=$(mktemp -d /scratch/pr0201/drivememdyn/runtime/a9-consolidated-XXXXXXXX)
echo "RUN_DIR=$OUT"
trap 'rc=$?; echo "A9.7 launcher exit=$rc RUN_DIR=$OUT"' EXIT
/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -Bu scripts/drivememdyn/data_astra/a9_7/consolidate.py "$OUT"
