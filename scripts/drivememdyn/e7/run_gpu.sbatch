#!/usr/bin/env bash
# All eligible compute nodes have A100; runtime gate rejects any other GPU.
#SBATCH --partition=batch
#SBATCH --job-name=e7-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --open-mode=append
set -Eeuo pipefail
export E7_PHASE=infer
source "$SLURM_SUBMIT_DIR/scripts/drivememdyn/e7/launch.sh"
