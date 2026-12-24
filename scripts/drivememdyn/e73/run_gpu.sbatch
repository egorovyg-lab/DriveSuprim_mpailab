#!/usr/bin/env bash
# All eligible compute nodes have A100; E7's runtime gate rejects other GPUs.
#SBATCH --partition=batch
#SBATCH --job-name=e73-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -Eeuo pipefail
export E73_PHASE=infer
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/e73/launch.sh"
