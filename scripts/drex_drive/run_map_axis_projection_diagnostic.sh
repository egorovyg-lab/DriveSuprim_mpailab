#!/usr/bin/env bash
# On the Astra host only, after synchronizing the published diagnostic revision.
set -euo pipefail
umask 077
stop() { printf 'incomplete: %s\n' "$1" >&2; exit 2; }
[[ $# == 2 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^[1-9][0-9]{0,2}$ ]] ||
  stop 'usage: run_map_axis_projection_diagnostic.sh PUBLISHED_SHA APPROVED_WALL_SECONDS (max 600)'
rev=$1 budget=$2
(( budget <= 600 )) || stop 'budget exceeds 600 seconds'
ws=/auto/ws/drivesuprim_workspace
host_repo="$ws/DriveSuprim"
repo=/workspace/DriveSuprim
c=egorov_drivesuprim
prior="$ws/drex-map-forecast55-report.Ll1Oev"
manifest="$ws/drex-map-manifest.p4nrQ9/map-manifest.draft.json"
inventory="$ws/drex-route-ac-inventory/inventory.json"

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
[[ $(host_sha "$manifest") == 7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16 ]] ||
  stop 'host map manifest SHA'
[[ $(host_sha "$inventory") == 1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0 ]] ||
  stop 'host inventory SHA'
[[ $(host_sha "$prior/cohort.json") == 99d980a0e5ca00eafb4992d20a25fc3ef8d9e9b9608bef746e237fa8b42b6e43 ]] ||
  stop 'host frozen cohort SHA'
[[ $(host_sha "$prior/eligibility.json") == 55bccebc11785474589fc84765b976df91ecd6e882aa802133a2b7b29c60e4bf ]] ||
  stop 'host frozen eligibility SHA'
prior_pin=$(host_sha "$prior/report.json") || stop 'host reference report SHA'
[[ $prior_pin =~ ^[0-9a-f]{64}$ ]] || stop 'host reference report SHA'

out=$(mktemp -d "$ws/drex-map-projection-report.XXXXXX" 2>/dev/null) || stop 'private host attempt directory'
printf 'Private attempt: %s\n' "$out" >&2
tmp=$(docker exec "$c" mktemp -d /tmp/drex-map-projection.XXXXXX 2>/dev/null) || stop 'private container staging'
[[ $tmp =~ ^/tmp/drex-map-projection\.[A-Za-z0-9]+$ ]] || stop 'unexpected container staging location'
printf '%s\n' "$tmp" > "$out/staging.txt"
stage() { docker cp "$1" "$c:$tmp/$2" >/dev/null 2>&1 || stop 'stage pinned JSON'; }
stage "$manifest" map-manifest.json
stage "$inventory" inventory.json
stage "$prior/report.json" prior.json
stage "$prior/cohort.json" cohort.json
stage "$prior/eligibility.json" eligibility.json

rc=0
docker exec -w "$repo" "$c" bash -ec '
  budget=$1 rev=$2 tmp=$3 prior_pin=$4
  export PYTHONPATH=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1/tools:/workspace/DriveSuprim
  export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
  python=/opt/conda/envs/drivesuprim/bin/python
  [[ $("$python" --version 2>/dev/null) == "Python 3.9.23" ]] ||
    { echo "incomplete: Astra Python version" >&2; exit 2; }
  exec timeout --signal=KILL "${budget}s" "$python" -B -m scripts.drex_drive.map_axis_projection_diagnostic \
    --revision "$rev" --budget-seconds "$budget" --staging "$tmp" --prior-report-sha256 "$prior_pin"
' _ "$budget" "$rev" "$tmp" "$prior_pin" >"$out/runtime.stdout" 2>"$out/runtime.stderr" || rc=$?
printf '%s\n' "$rc" > "$out/runtime.exit"

copy_report() {
  local remote_sha
  remote_sha=$(docker exec "$c" sha256sum -- "$tmp/result/report.json" 2>/dev/null) || return
  docker cp "$c:$tmp/result/report.json" "$out/report.json" >/dev/null 2>&1 || return
  [[ $(host_sha "$out/report.json") == "${remote_sha%% *}" ]]
}
if (( rc != 0 )); then
  copy_report || :
  printf 'incomplete: container exit %d; private attempt retained\n' "$rc" >&2
  exit "$rc"
fi
copy_report || stop 'durable aggregate report copy/SHA mismatch'
cat -- "$out/report.json" 2>/dev/null || stop 'read aggregate report'
