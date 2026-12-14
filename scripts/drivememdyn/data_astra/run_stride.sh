#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra" >&2; exit 1; }
[[ $# == 0 || ( $# == 1 && $1 == --rescan ) ]] || exit 2
src=scripts/drivememdyn/data_astra
cfg=navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml
report="$HOME/dataastra-a3.IbqeN1J2/archives.json"
out=$(mktemp -d "$HOME/dataastra-a4.XXXXXXXX")
echo "RUN_DIR=$out"
git rev-parse HEAD > "$out/revision"
git status --short > "$out/status"
sha256sum "$report" "$src/audit_metadata.py" "$src/audit_camera_archives.py" "$src/audit_stride.py" "$cfg" "$src/run_stride.sh" > "$out/inputs.sha256"
python=/opt/conda/envs/drivesuprim/bin/python
loader='
import sys, types
for name in ("audit_metadata", "audit_camera_archives"):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(sys.argv.pop(1), name + ".py", "exec"), vars(module))
exec(compile(sys.argv.pop(1), "audit_stride.py", "exec"))
'
inputs() {
    cat "$report" || return 1
    echo
    cat "$cfg"
}
inputs | docker exec -i -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= egorov_drivesuprim "$python" -Bu -c "$loader" "$(cat "$src/audit_metadata.py")" "$(cat "$src/audit_camera_archives.py")" "$(cat "$src/audit_stride.py")" "$@" > "$out/stride.json.partial"
mv "$out/stride.json.partial" "$out/stride.json"
sha256sum "$out/stride.json"
echo "A4 STRIDE FINISHED (inventory only)"
