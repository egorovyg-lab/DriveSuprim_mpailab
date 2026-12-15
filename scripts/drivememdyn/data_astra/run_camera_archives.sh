#!/usr/bin/env bash
# Host launcher: transport both local modules as arguments; never write into Docker.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra" >&2; exit 1; }
src=scripts/drivememdyn/data_astra
cfg=navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml
args=()
stage=a3
report=archives
if [[ $# == 1 && "$1" == --decode ]]; then
  branch=$(git branch --show-current) || exit 1
  status=$(git status --porcelain) || exit 1
  [[ "$branch" == DriveMemDyn-DataAstra && -z "$status" ]] || { echo "Expected clean DataAstra checkout" >&2; exit 1; }
  args=(--decode)
  stage=a54
  report=decode
elif [[ $# != 0 ]]; then
  echo "Expected no arguments or --decode" >&2
  exit 1
fi
out=$(mktemp -d "$HOME/dataastra-$stage.XXXXXXXX")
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
docker exec -i -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= egorov_drivesuprim "$python" -Bu -c "$loader" "$(cat "$src/audit_metadata.py")" "$(cat "$src/audit_camera_archives.py")" "${args[@]}" < "$cfg" > "$out/$report.json.partial" 2> >(tee "$out/progress.log" >&2)
mv "$out/$report.json.partial" "$out/$report.json"
sha256sum "$out/$report.json"
if [[ "$stage" == a54 ]]; then
  echo "A5.4 CAMERA DECODE PASS"
  exit 0
fi
echo "A3 SCAN FINISHED (archive paths, not JPEG decoding)"
