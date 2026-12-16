#!/usr/bin/env bash
# CPU allocation only, four independent processes, one thread each.
#SBATCH --partition=batch
#SBATCH --job-name=a9-pilot-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-pilot-cpu-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
export A9_PILOT_PHASE="${A9_PILOT_PHASE:-score}"
[[ "$A9_PILOT_PHASE" = score || "$A9_PILOT_PHASE" = verify ]]
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/data_astra/a9_pilot_launch.sh"
