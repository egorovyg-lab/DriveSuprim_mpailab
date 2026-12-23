#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-s1-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "CORE S1 launcher exit=$rc"' EXIT
cd -- "${SLURM_SUBMIT_DIR:?}"
test "$(id -un)" = pr0201
test "$(git rev-parse HEAD)" = "${S1_REV:?}"
test -z "$(git status --porcelain --untracked-files=all)"
python=/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python
"$python" -I -B scripts/drivememdyn/solution_space.py
