#!/usr/bin/env bash
# Manual worker; no allocation/submission, network or transfer.
set -euo pipefail
umask 077
checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$checkout"
: "${DREX_PYTHON:?set DREX_PYTHON to the pinned existing interpreter}"
[[ "$DREX_PYTHON" == /* && -x "$DREX_PYTHON" ]] || { echo 'DREX_PYTHON must be absolute and executable' >&2; exit 2; }
export PYTHONHASHSEED=20261124 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-}" in
  inventory|admit|score)
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    ;;
  predict)
    if [[ "${2:-}" != --help && "${2:-}" != -h ]]; then
      : "${SLURM_JOB_ID:?predict must run inside the approved Slurm GPU allocation}"
    fi
    ;;
esac
exec "$DREX_PYTHON" -B -m scripts.drex_drive.route_ac_worker "$@"
