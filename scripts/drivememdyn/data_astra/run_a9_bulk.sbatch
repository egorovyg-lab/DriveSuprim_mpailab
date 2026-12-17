#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=a9-bulk-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-bulk-gpu-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
export A9_BULK_PHASE=infer
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/data_astra/a9_bulk_launch.sh"
