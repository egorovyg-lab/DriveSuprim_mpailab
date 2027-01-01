#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-m5-id-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn18
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-m5-id-gpu-%j.log
#SBATCH --open-mode=append
exec bash scripts/drivememdyn/m5/launch.sh gpu
