#!/usr/bin/env bash
# Only twelve pending cells; no A8 recomputation, bulk mode or automatic chain.
#SBATCH --partition=batch
#SBATCH --job-name=a9-pilot-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/a9-pilot-gpu-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
export A9_PILOT_PHASE=infer
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/data_astra/a9_pilot_launch.sh"
