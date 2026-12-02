#!/usr/bin/env bash
# Existing Astra container only; no SSH, jobs, data discovery or output writes.
set -euo pipefail
if [[ $# == 1 && $1 == --help ]]; then
  printf '%s\n' \
    "Usage: bash $0 {map-preflight|coverage|snapshot-coverage} WALL_BUDGET_SECONDS --map-root ROOT --map-version VERSION" \
    '  --map-manifest JSON --map-manifest-sha256 SHA256' \
    '  Both coverage modes require --inventory JSON --cache-root ROOT --revision PUBLISHED_SHA' \
    '  Run inside the existing Astra container. See scripts/drex_drive/MAP_AXIS_COVERAGE.md.'
  exit 0
fi
[[ $# -ge 2 && ( $1 == map-preflight || $1 == coverage || $1 == snapshot-coverage ) && $2 =~ ^[1-9][0-9]{0,6}$ ]] || {
  echo 'Invalid mode or wall budget; see --help.' >&2
  exit 2
}
mode=$1 budget=$2
shift 2
repo=/workspace/DriveSuprim
source=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
python=/opt/conda/envs/drivesuprim/bin/python
cd "$repo"
export PYTHONPATH="$source/tools:$repo" CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
exec timeout --kill-after=5s "${budget}s" "$python" -B -m scripts.drex_drive.map_axis_coverage \
  "$mode" "$@" --budget-seconds "$budget"
