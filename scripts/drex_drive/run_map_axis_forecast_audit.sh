#!/usr/bin/env bash
# Manually on the Astra host, from the already synchronized checkout.
set -euo pipefail
umask 077
stop() { printf 'incomplete: %s\n' "$1" >&2; exit 2; }
[[ $# == 2 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^[1-9][0-9]{0,3}$ ]] ||
  stop 'usage: run_map_axis_forecast_audit.sh PUBLISHED_SHA APPROVED_WALL_SECONDS (max 1800)'
rev=$1 budget=$2
(( budget <= 1800 )) || stop 'budget exceeds 1800 seconds'
ws=/auto/ws/drivesuprim_workspace
host_repo="$ws/DriveSuprim"
repo=/workspace/DriveSuprim
c=egorov_drivesuprim
manifest="$ws/drex-map-manifest.p4nrQ9/map-manifest.draft.json"
inventory="$ws/drex-route-ac-inventory/inventory.json"
prior="$ws/drex-map-snapshot-report.vFdwwI/report.json"
manifest_pin=7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16
inventory_pin=1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0
prior_pin=5d33796fd14d6a44cc280ae4f84e5b11c1c89231956985d351b80b4b066f0157

check_tree='
  set -e
  export GIT_OPTIONAL_LOCKS=0
  [[ $(pwd -P) == "$2" ]]
  branch=$(git branch --show-current)
  head=$(git rev-parse HEAD)
  dirty=$(git status --porcelain --untracked-files=all -- scripts/drex_drive navsim)
  [[ $branch == codex/drex-drive && $head == "$1" && -z $dirty ]]
'
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." 2>/dev/null || stop 'host checkout location'
bash -c "$check_tree" _ "$rev" "$host_repo" >/dev/null 2>&1 || stop 'host checkout revision or scoped status'
mounts=$(docker inspect --type container --format \
  '{{range .Mounts}}{{printf "%s|%s|%s\n" .Type .Source .Destination}}{{end}}' "$c" 2>/dev/null) ||
  stop 'inspect Astra checkout mount'
best='' mapped=''
while IFS='|' read -r type source dest; do
  [[ -n $dest ]] || continue
  if [[ $dest == "$repo" || $repo == "${dest%/}/"* ]]; then
    if (( ${#dest} > ${#best} )); then
      best=$dest mapped=''
      [[ $type != bind ]] || mapped="${source%/}${repo#"${dest%/}"}"
    fi
  elif [[ $dest == "$repo/"* ]]; then
    for path in "$repo/scripts" "$repo/navsim" "$repo/.git"; do
      [[ $dest != "$path" && $dest != "$path/"* ]] || stop 'checkout mount is shadowed'
    done
  fi
done <<< "$mounts"
[[ $mapped == "$host_repo" ]] || stop 'container checkout is not the pinned host bind mount'
docker exec -w "$repo" "$c" bash -c "$check_tree" _ "$rev" "$repo" >/dev/null 2>&1 ||
  stop 'container checkout revision or scoped status'

host_sha() {
  local result
  result=$(sha256sum -- "$1" 2>/dev/null) || return
  printf '%s\n' "${result%% *}"
}
[[ $(host_sha "$manifest") == "$manifest_pin" ]] || stop 'host map manifest SHA'
[[ $(host_sha "$inventory") == "$inventory_pin" ]] || stop 'host inventory SHA'
[[ $(host_sha "$prior") == "$prior_pin" ]] || stop 'host prior snapshot report SHA'
out=$(mktemp -d "$ws/drex-map-forecast55-report.XXXXXX" 2>/dev/null) || stop 'private host attempt directory'
printf 'Private attempt: %s\n' "$out" >&2
tmp=$(docker exec "$c" mktemp -d /tmp/drex-map-forecast55.XXXXXX 2>/dev/null) || stop 'private container staging'
[[ $tmp =~ ^/tmp/drex-map-forecast55\.[a-zA-Z0-9]+$ ]] || stop 'unexpected container staging location'
printf '%s\n' "$tmp" > "$out/staging.txt"
docker cp "$manifest" "$c:$tmp/map-manifest.json" >/dev/null 2>&1 || stop 'stage map manifest'
docker cp "$inventory" "$c:$tmp/inventory.json" >/dev/null 2>&1 || stop 'stage inventory'
docker cp "$prior" "$c:$tmp/prior.json" >/dev/null 2>&1 || stop 'stage prior snapshot report'

rc=0
docker exec -w "$repo" "$c" bash -ec '
  budget=$1 rev=$2 tmp=$3
  repo=/workspace/DriveSuprim
  source=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
  python=/opt/conda/envs/drivesuprim/bin/python
  export PYTHONPATH="$source/tools:$repo" CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
  [[ $("$python" --version 2>/dev/null) == "Python 3.9.23" ]] ||
    { echo "incomplete: Astra Python version"; exit 2; }
  exec timeout --signal=KILL "${budget}s" "$python" -B -m scripts.drex_drive.map_axis_forecast_audit \
    --budget-seconds "$budget" --revision "$rev" --staging "$tmp"
' _ "$budget" "$rev" "$tmp" >"$out/runtime.stdout" 2>"$out/runtime.stderr" || rc=$?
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
cat -- "$out/report.json" 2>/dev/null || stop 'read aggregate report'
