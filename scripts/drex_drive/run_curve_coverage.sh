#!/usr/bin/env bash
# Run inside the existing Astra scorer container. No SSH, GPU, or output writes.
set -euo pipefail
[[ $# == 1 && $1 =~ ^[1-9][0-9]*$ ]] || { echo "Usage: bash $0 CPU_BUDGET_SECONDS" >&2; exit 2; }
repo=/workspace/DriveSuprim
source=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
package=/workspace/exp_v2/drex_transfer/navsim_train_v1
python=/opt/conda/envs/drivesuprim/bin/python
cd "$repo"
export PYTHONPATH="$source/tools:$repo" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec "$python" -B -m scripts.drex_drive.curve_coverage \
  --repo "$repo" --source "$source" --package "$package" --budget-seconds "$1"
