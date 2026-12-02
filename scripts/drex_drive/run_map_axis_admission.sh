#!/usr/bin/env bash
# Manually on the Astra host, from the already synchronized checkout.
set -euo pipefail
umask 077
stop() { printf 'incomplete: %s\n' "$1" >&2; exit 2; }
[[ $# == 2 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^[1-9][0-9]{0,3}$ ]] ||
  stop 'usage: run_map_axis_admission.sh PUBLISHED_SHA APPROVED_WALL_SECONDS (max 1800)'
rev=$1 budget=$2
(( budget <= 1800 )) || stop 'budget exceeds 1800 seconds'
repo=/workspace/DriveSuprim
c=egorov_drivesuprim
ws=/auto/ws/drivesuprim_workspace
manifest="$ws/drex-map-manifest.p4nrQ9/map-manifest.draft.json"
inventory="$ws/drex-route-ac-inventory/inventory.json"
prior="$ws/drex-map-snapshot-report.vFdwwI/report.json"
manifest_pin=7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16
inventory_pin=1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0
check_tree='
  set -e
  branch=$(git branch --show-current)
  head=$(git rev-parse HEAD)
  dirty=$(git status --porcelain --untracked-files=all -- scripts/drex_drive navsim)
  [[ $branch == codex/drex-drive && $head == "$1" && -z $dirty ]]
'
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
bash -c "$check_tree" _ "$rev" >/dev/null 2>&1 || stop 'host checkout revision or scoped status'
docker exec -w "$repo" "$c" bash -c "$check_tree" _ "$rev" >/dev/null 2>&1 ||
  stop 'container checkout revision or scoped status'
host_sha() {
  local result
  result=$(sha256sum -- "$1" 2>/dev/null) || return
  printf '%s\n' "${result%% *}"
}
[[ $(host_sha "$manifest") == "$manifest_pin" ]] || stop 'host map manifest SHA'
[[ $(host_sha "$inventory") == "$inventory_pin" ]] || stop 'host inventory SHA'
prior_pin=$(host_sha "$prior") || stop 'host prior report SHA'
[[ $prior_pin =~ ^[0-9a-f]{64}$ ]] || stop 'host prior report SHA'
out=$(mktemp -d "$ws/drex-map-admission-report.XXXXXX" 2>/dev/null) || stop 'private host attempt directory'
printf 'Private attempt: %s\n' "$out" >&2
tmp=$(docker exec "$c" mktemp -d /tmp/drex-map-admission.XXXXXX 2>/dev/null) || stop 'private container staging'
[[ $tmp =~ ^/tmp/drex-map-admission\.[a-zA-Z0-9]+$ ]] || stop 'unexpected container staging location'
printf '%s\n' "$tmp" > "$out/staging.txt"
docker cp "$manifest" "$c:$tmp/map-manifest.json" >/dev/null 2>&1 || stop 'stage map manifest'
docker cp "$inventory" "$c:$tmp/inventory.json" >/dev/null 2>&1 || stop 'stage inventory'
docker cp "$prior" "$c:$tmp/prior.json" >/dev/null 2>&1 || stop 'stage prior report'

rc=0
docker exec -w "$repo" "$c" bash -ec '
  budget=$1 rev=$2 tmp=$3 prior_pin=$4
  repo=/workspace/DriveSuprim
  source=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
  python=/opt/conda/envs/drivesuprim/bin/python
  export PYTHONPATH="$source/tools:$repo" CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
  [[ $("$python" --version 2>/dev/null) == "Python 3.9.23" ]] || exit 2
  exec timeout --kill-after=5s "${budget}s" "$python" -B -m scripts.drex_drive.map_axis_admission \
    --budget-seconds "$budget" --revision "$rev" \
    --map-manifest "$tmp/map-manifest.json" --inventory "$tmp/inventory.json" \
    --coverage-report "$tmp/prior.json" --coverage-report-sha256 "$prior_pin" --out "$tmp/result"
' _ "$budget" "$rev" "$tmp" "$prior_pin" >/dev/null 2>"$out/runtime.stderr" || rc=$?
printf '%s\n' "$rc" > "$out/runtime.exit"

copy_output() {
  local file=$1 remote_sha
  remote_sha=$(docker exec "$c" sha256sum -- "$tmp/result/$file" 2>/dev/null) || return
  docker cp "$c:$tmp/result/$file" "$out/$file" >/dev/null 2>&1 || return
  [[ $(host_sha "$out/$file") == "${remote_sha%% *}" ]]
}
if (( rc != 0 )); then
  for file in cohort.json eligibility.json report.json; do
    copy_output "$file" || :
  done
  printf 'incomplete: container exit %d; private attempt retained\n' "$rc" >&2
  exit "$rc"
fi
# Completion is exposed only after all three receipts have been copied and checked.
for file in cohort.json eligibility.json report.json; do
  copy_output "$file" || stop 'durable output copy/SHA mismatch'
done
cat -- "$out/report.json"
