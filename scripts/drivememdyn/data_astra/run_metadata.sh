#!/usr/bin/env bash
# Run from the Astra host. Keep code, provenance and output off the shared data mount.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra" >&2; exit 1; }
src=scripts/drivememdyn/data_astra/audit_metadata.py
cfg=navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml
out=$(mktemp -d "$HOME/dataastra-a2.XXXXXXXX")
echo "RUN_DIR=$out"
git rev-parse HEAD > "$out/revision"
git status --short > "$out/status"
sha256sum "$src" "$cfg" scripts/drivememdyn/data_astra/run_metadata.sh > "$out/inputs.sha256"
python=/opt/conda/envs/drivesuprim/bin/python
docker exec -i -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= egorov_drivesuprim "$python" -Bu -c "$(cat "$src")" < "$cfg" > "$out/metadata.json.partial"
mv "$out/metadata.json.partial" "$out/metadata.json"
sha256sum "$out/metadata.json"
echo "A2 SCAN FINISHED (metadata only)"
