#!/usr/bin/env bash
# Matches accepted A9 bulk: 64 single-thread processes, 4 cache builders.
#SBATCH --partition=batch
#SBATCH --job-name=e73-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -Eeuo pipefail
export E73_PHASE="${E73_PHASE:-score}"
[[ "$E73_PHASE" = score || "$E73_PHASE" = verify ]]
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/e73/launch.sh"
