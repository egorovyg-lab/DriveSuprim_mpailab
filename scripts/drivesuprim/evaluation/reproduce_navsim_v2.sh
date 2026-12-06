#!/usr/bin/env bash
# Historical R34 NAVSIM v2 only. Never generates caches or downloads weights.
set -euo pipefail

if [[ $# != 3 || ( "$1" != check && "$1" != run ) ]]; then
    echo "Usage: $0 {check|run} DIR FILE   (checkpoint: NAVSIM_EXP_ROOT/DIR/FILE.ckpt)" >&2
    echo "check composes Hydra only; run explicitly starts full two-GPU DDP evaluation." >&2
    exit 2
fi
mode=$1
dir=$2
file=$3
: "${NAVSIM_DEVKIT_ROOT:?Set NAVSIM_DEVKIT_ROOT}"
: "${NAVSIM_EXP_ROOT:?Set NAVSIM_EXP_ROOT}"
: "${OPENSCENE_DATA_ROOT:?Set OPENSCENE_DATA_ROOT}"
: "${NUPLAN_MAPS_ROOT:?Set NUPLAN_MAPS_ROOT}"
[[ "${GPUS_PER_NODE:-2}" == 2 ]] || { echo "Two-GPU DDP required (GPUS_PER_NODE=2)." >&2; exit 1; }
export GPUS_PER_NODE=2

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$NAVSIM_DEVKIT_ROOT"
if revision=$(git rev-parse HEAD 2>/dev/null); then
    echo "code_revision=$revision"
    echo "--- git status --porcelain (empty means clean) ---"
    git status --porcelain
else
    echo "code_revision=unavailable (no readable Git metadata)"
fi
for path in \
    "$NAVSIM_EXP_ROOT" \
    "$NAVSIM_EXP_ROOT/metric_cache/test/ori" \
    "$OPENSCENE_DATA_ROOT/navsim_logs/test" \
    "$OPENSCENE_DATA_ROOT/sensor_blobs/test" \
    "$NUPLAN_MAPS_ROOT"; do
    [[ -d "$path" ]] || { echo "Missing directory: $path" >&2; exit 1; }
done
for path in \
    "$NAVSIM_EXP_ROOT/$dir/$file.ckpt" \
    "$NAVSIM_DEVKIT_ROOT/traj_final/test_8192_kmeans.npy" \
    "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage_gpu_ssl.py"; do
    [[ -r "$path" && -f "$path" ]] || { echo "Missing readable file: $path" >&2; exit 1; }
done

python3 - "$NAVSIM_EXP_ROOT/$dir/$file.ckpt" <<'PY'
import hashlib
import sys

expected = "73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21"
h = hashlib.sha256()
with open(sys.argv[1], "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
print("checkpoint_sha256=" + h.hexdigest(), flush=True)
if h.hexdigest() != expected:
    sys.exit("Checkpoint SHA256 mismatch; refusing historical reproduction.")
import torch

count = torch.cuda.device_count()
print(f"torch={torch.__version__} visible_cuda_devices={count}", flush=True)
if not torch.cuda.is_available() or count < 2:
    sys.exit("At least two visible CUDA devices required; DDP strategy is unchanged.")
PY

# Reuse the normal launcher verbatim, including scorer weights and DDP strategy.
# Only check-mode appends Hydra's no-run flag to the launcher's env invocation.
launch() (
    if [[ "$mode" == check ]]; then
        echo "Hydra check only: appending --cfg job (no predict)."
        env() { command env "$@" --cfg job; }
    fi
    # Sourcing keeps the temporary check-mode function local to this subshell.
    set -- "$dir" "$file" 1 3 256 drivesuprim_agent_r34 teacher
    source "$here/eval_file_epdms.sh"
)
launch
if [[ "$mode" == check ]]; then
    echo "CHECK OK: preflight and Hydra composition only; no prediction/scoring performed."
    echo "Cache contents/scene coverage are not proven by this check. Use summarize_navsim_v2.py on the result CSV."
fi
