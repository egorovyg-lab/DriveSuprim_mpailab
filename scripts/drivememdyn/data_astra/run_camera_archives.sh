#!/usr/bin/env bash
# Host launcher: transport both local modules as arguments; never write into Docker.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra" >&2; exit 1; }
src=scripts/drivememdyn/data_astra
cfg=navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml
out=$(mktemp -d "$HOME/dataastra-a3.XXXXXXXX")
echo "RUN_DIR=$out"
git rev-parse HEAD > "$out/revision"
git status --short > "$out/status"
sha256sum "$src/audit_metadata.py" "$src/audit_camera_archives.py" "$cfg" "$src/run_camera_archives.sh" > "$out/inputs.sha256"
python=/opt/conda/envs/drivesuprim/bin/python
loader='
import sys, types
module = types.ModuleType("audit_metadata")
sys.modules[module.__name__] = module
exec(compile(sys.argv[1], "audit_metadata.py", "exec"), vars(module))
exec(compile(sys.argv[2], "audit_camera_archives.py", "exec"))
'
docker exec -i -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= egorov_drivesuprim "$python" -Bu -c "$loader" "$(cat "$src/audit_metadata.py")" "$(cat "$src/audit_camera_archives.py")" < "$cfg" > "$out/archives.json.partial" 2> >(tee "$out/progress.log" >&2)
mv "$out/archives.json.partial" "$out/archives.json"
sha256sum "$out/archives.json"
echo "A3 SCAN FINISHED (archive paths, not JPEG decoding)"
