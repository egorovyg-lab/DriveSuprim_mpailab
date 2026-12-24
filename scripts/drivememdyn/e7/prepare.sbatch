#!/usr/bin/env bash
# CPU-only ID control; no inference/cache/scoring.
#SBATCH --partition=batch
#SBATCH --job-name=e7-control
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --open-mode=append
set -Eeuo pipefail
export E7_PHASE=prepare
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/e7/launch.sh"
