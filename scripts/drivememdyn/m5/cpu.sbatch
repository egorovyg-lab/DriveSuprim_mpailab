#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-m5-id-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-m5-id-cpu-%j.log
#SBATCH --open-mode=append
exec bash scripts/drivememdyn/m5/launch.sh cpu
