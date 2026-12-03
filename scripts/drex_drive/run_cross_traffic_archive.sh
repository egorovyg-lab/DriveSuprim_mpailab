#!/usr/bin/env bash
# On the Astra host only. No Git synchronization is performed here.
set -euo pipefail
umask 077

stop() {
  printf 'incomplete: %s\n' "$1" >&2
  if [[ ${in_attempt:-0} == 1 ]]; then
    printf '{"audit_id":"drexdrive-cross-traffic/archive-readiness-v0","status":"incomplete","pilot_ready":false,"first_failure":"%s"}\n' "$1"
  fi
  exit 2
}
[[ $# == 2 && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^[1-9][0-9]{0,2}$ ]] ||
  stop 'usage: run_cross_traffic_archive.sh PUBLISHED_SHA APPROVED_WALL_SECONDS (max 120)'
rev=$1 budget=$2
(( budget <= 120 )) || stop 'budget exceeds 120 seconds'
ws=/auto/ws/drivesuprim_workspace
host_repo="$ws/DriveSuprim"
repo=/workspace/DriveSuprim
c=egorov_drivesuprim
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

run_attempt() {
  local mounts best='' mapped='' type source dest path tmp
  local in_attempt=1
  cd -- "$host_repo" || stop 'host checkout location'
  bash -c "$check_tree" _ "$rev" "$host_repo" >/dev/null 2>&1 || stop 'host checkout revision or scoped status'
  mounts=$(docker inspect --type container --format \
    '{{range .Mounts}}{{printf "%s|%s|%s\n" .Type .Source .Destination}}{{end}}' "$c") ||
    stop 'inspect Astra checkout mount'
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
  [[ -f $inventory && $(realpath -e -- "$inventory") == "$inventory" ]] ||
    stop 'host inventory is not a canonical regular file'

  tmp=$(docker exec "$c" mktemp -d /tmp/drex-cross-traffic-archive.XXXXXX) || stop 'private container staging'
  [[ $tmp =~ ^/tmp/drex-cross-traffic-archive\.[A-Za-z0-9]+$ ]] || stop 'unexpected container staging location'
  printf '%s\n' "$tmp" > "$out/staging.txt"
  docker cp "$inventory" "$c:$tmp/inventory.json" >/dev/null || stop 'stage inventory JSON'
  docker exec -w "$repo" "$c" bash -ec '
    now=$(date +%s)
    remaining=$(( $4 - now - 1 ))
    (( remaining > 0 && remaining <= $2 )) || { echo "incomplete: wall budget reached" >&2; exit 124; }
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec timeout --signal=KILL "${remaining}s" /opt/conda/envs/drivesuprim/bin/python -IBS \
      /workspace/DriveSuprim/scripts/drex_drive/cross_traffic_archive.py \
      --revision "$1" --budget-seconds "$2" --runtime-seconds "$remaining" --staging "$3"
  ' _ "$rev" "$budget" "$tmp" "$deadline"
}

out=$(mktemp -d "$ws/drex-cross-traffic-archive-report.XXXXXX" 2>/dev/null) || stop 'private host attempt directory'
printf 'Attempt: %s\n' "${out##*/}" >&2
now=$(date +%s)
deadline=$(( now + budget ))
export rev budget deadline host_repo repo c inventory check_tree out
export -f stop run_attempt
rc=0
{ timeout --signal=KILL "${budget}s" bash -c 'set -euo pipefail; run_attempt' \
    > "$out/runtime.stdout" 2> "$out/runtime.stderr" || rc=$?; } 2> "$out/launcher.stderr"
printf '%s\n' "$rc" > "$out/runtime.exit"
if (( rc == 0 || rc == 2 )) && [[ -s "$out/runtime.stdout" ]]; then
  ln -- "$out/runtime.stdout" "$out/report.json"
else
  reason='Astra preflight or runtime failed'
  if (( rc == 124 || rc == 137 )); then reason='wall budget reached or process killed'; fi
  if (( rc == 0 )); then rc=2; fi
  printf '{"audit_id":"drexdrive-cross-traffic/archive-readiness-v0","status":"incomplete","pilot_ready":false,"first_failure":"%s","exit":%d}\n' \
    "$reason" "$rc" > "$out/report.json"
fi
cat -- "$out/report.json"
exit "$rc"
