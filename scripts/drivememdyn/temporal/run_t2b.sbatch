#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=temporal-t2b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/temporal-t2b-%j.log
#SBATCH --open-mode=append
set -euo pipefail
umask 077
test "$(id -un)" = pr0201
cd -- "${SLURM_SUBMIT_DIR:?}"
[[ $# = 1 && ${1:-} =~ ^[0-9a-f]{40}$ ]]
export TEMPORAL_REVISION="$1"
test "$(git rev-parse HEAD)" = "$TEMPORAL_REVISION"
cmp -s "$0" scripts/drivememdyn/temporal/run_t2b.sbatch
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
base=/scratch/pr0201/drivememdyn/runtime
exec 9>>"$base/h1-cpu.lock"
flock -n 9 || { echo 'STOP: another H1 CPU job owns the lock'; exit 1; }
trap 'rc=$?; echo "T2b launcher exit=$rc"' EXIT
"$base/envs/drivesuprim39/bin/python" -Bu scripts/drivememdyn/temporal/t2b_s5.py
