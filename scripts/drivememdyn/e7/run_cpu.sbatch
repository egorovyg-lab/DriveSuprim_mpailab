#!/usr/bin/env bash
# CPU only; four independent single-thread OS workers, no automatic GPU chain.
#SBATCH --partition=batch
#SBATCH --job-name=e7-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --open-mode=append
set -Eeuo pipefail
export E7_PHASE="${E7_PHASE:-score}"
[[ "$E7_PHASE" = score || "$E7_PHASE" = verify ]]
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/e7/launch.sh"
