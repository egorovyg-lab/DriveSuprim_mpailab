#!/usr/bin/env bash
# On the Astra host only. No Git synchronization or automatic retry.
set -euo pipefail
umask 077

stop() {
  printf 'incomplete: %s\n' "$1" >&2
  if [[ -n ${out-} ]]; then printf '%s\n' "$1" > "$out/launcher.failure"; fi
  exit 2
}
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[0-9a-f]{40}$ ]] ||
  stop 'usage: run_cross_traffic_binding_smoke.sh PUBLISHED_SHA [archive-reader-contract-reviewed]'
rev=$1 review=${2-}
[[ -z $review || $review == archive-reader-contract-reviewed ]] || stop 'invalid reader review flag'
ws=/auto/ws/drivesuprim_workspace
host_repo="$ws/DriveSuprim"
repo=/workspace/DriveSuprim
c=egorov_drivesuprim
inventory="$ws/drex-route-ac-inventory/inventory.json"
prior="$ws/drex-cross-traffic-archive-report.QsKJGS/report.json"
tools=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1/tools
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
  local mounts best='' mapped='' type source dest path tmp rc=0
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
  for path in "$inventory" "$prior"; do
    [[ -f $path && $(realpath -e -- "$path") == "$path" ]] || stop 'noncanonical pinned host metadata'
  done
  tmp=$(docker exec "$c" mktemp -d /tmp/drex-cross-traffic-binding.XXXXXX) || stop 'private container staging'
  [[ $tmp =~ ^/tmp/drex-cross-traffic-binding\.[A-Za-z0-9]+$ ]] || stop 'unexpected container staging location'
  printf '%s\n' "$tmp" > "$out/staging.txt"
  docker cp "$inventory" "$c:$tmp/inventory.json" >/dev/null || stop 'stage inventory JSON'
  docker cp "$prior" "$c:$tmp/prior.json" >/dev/null || stop 'stage QsKJGS JSON'
  docker exec -w "$repo" "$c" bash -ec '
    umask 077
    remaining=$(( $4 - $(date +%s) - 2 ))
    (( remaining > 0 && remaining <= 120 )) || exit 124
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONPATH="$5:$PWD" PYTHONHASHSEED=0
    exec timeout --signal=KILL "${remaining}s" /opt/conda/envs/drivesuprim/bin/python -Bs \
      -m scripts.drex_drive.cross_traffic_binding_smoke \
      --revision "$1" --budget 120 --remaining "$remaining" --staging "$2" --review "$3" \
      >/dev/null 2>&1
  ' _ "$rev" "$tmp" "$review" "$deadline" "$tools" || rc=$?
  (( rc == 0 || rc == 2 )) || return "$rc"
  docker exec "$c" cat -- "$tmp/report.json" > "$out/runtime.report" ||
    stop 'runtime did not produce a receipt'
  [[ -s "$out/runtime.report" ]] || stop 'runtime produced an empty receipt'
  return "$rc"
}

out=$(mktemp -d "$ws/drex-cross-traffic-binding-report.XXXXXX" 2>/dev/null) ||
  stop 'private host attempt directory'
printf 'Attempt: %s\n' "${out##*/}" >&2
deadline=$(( $(date +%s) + 120 ))
export rev review deadline host_repo repo c inventory prior check_tree out tools
export -f stop run_attempt
rc=0
{ timeout --signal=KILL 120s bash -c 'set -euo pipefail; run_attempt' \
    > "$out/runtime.stdout" 2> "$out/runtime.stderr" || rc=$?; } 2> "$out/launcher.stderr"
printf '%s\n' "$rc" > "$out/runtime.exit"
if (( rc == 0 || rc == 2 )) && [[ -s "$out/runtime.report" && ! -e "$out/launcher.failure" ]]; then
  ln -- "$out/runtime.report" "$out/report.json"
else
  reason='Astra launcher or runtime failed before a verified receipt'
  if [[ -s "$out/launcher.failure" ]]; then read -r reason < "$out/launcher.failure"; fi
  case "$rc" in 124|137) reason='wall budget reached or process killed';; 0) rc=2;; esac
  printf '{"audit_id":"drexdrive-cross-traffic/binding-smoke-v0","status":"incomplete","pilot_ready":false,"first_failure":"%s","exit":%d}\n' \
    "$reason" "$rc" > "$out/report.json"
fi
cat -- "$out/report.json"
exit "$rc"
