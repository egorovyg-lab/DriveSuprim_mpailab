#!/usr/bin/env bash
# No GPU, node-name constraint or array; override to 32 CPUs if needed.
#SBATCH --partition=batch
#SBATCH --job-name=a9-bulk-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-bulk-cpu-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
export A9_BULK_PHASE="${A9_BULK_PHASE:-score}"
[[ "$A9_BULK_PHASE" = score || "$A9_BULK_PHASE" = verify ]]
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/data_astra/a9_bulk_launch.sh"
