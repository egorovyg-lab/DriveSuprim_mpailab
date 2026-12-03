#!/usr/bin/env bash
# On the Astra host only, after independently verified publication and synchronization.
set -euo pipefail
umask 077

stop() {
  printf 'incomplete: %s\n' "$1" >&2
  if [[ -n ${out-} ]]; then printf '%s\n' "$1" > "$out/launcher.failure"; fi
  exit 2
}
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] ||
  stop 'usage: run_cross_traffic_narrow_reader.sh PUBLISHED_SHA'
rev=$1
ws=/auto/ws/drivesuprim_workspace
host_repo="$ws/DriveSuprim"
repo=/workspace/DriveSuprim
container=egorov_drivesuprim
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

# Run only after the container-side watchdog is armed. Keep every child in its
# process group (no --foreground or background jobs).
container_work='
  set -euo pipefail
  umask 077
  bash -c "$4" _ "$1" "$2" </dev/null || exit 20
  tmp=$(mktemp -d /tmp/drex-cross-traffic-narrow.XXXXXX) || exit 21
  [[ $tmp =~ ^/tmp/drex-cross-traffic-narrow\.[A-Za-z0-9]+$ ]] || exit 21
  cat > "$tmp/inventory.json" || exit 21
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  exec /opt/conda/envs/drivesuprim/bin/python -IBS \
    /workspace/DriveSuprim/scripts/drex_drive/cross_traffic_narrow_reader.py \
    --revision "$1" --staging "$tmp" --remaining "$3"
'

run_attempt() {
  local mounts best='' mapped='' type source dest path result=0
  cd -- "$host_repo" || stop 'host checkout location'
  bash -c "$check_tree" _ "$rev" "$host_repo" >/dev/null 2>&1 || stop 'host checkout revision or scoped status'
  mounts=$(docker inspect --type container --format \
    '{{range .Mounts}}{{printf "%s|%s|%s\n" .Type .Source .Destination}}{{end}}' "$container") ||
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
  [[ -f $inventory && $(realpath -e -- "$inventory") == "$inventory" ]] ||
    stop 'host inventory is not a canonical regular file'

  docker exec -i -w "$repo" "$container" bash -ec '
    printf -v now "%(%s)T" -1
    remaining=$(( $3 - now - 2 ))
    (( remaining > 0 && remaining <= 60 )) || exit 124
    exec timeout --signal=KILL "${remaining}s" bash -c "$4" _ "$1" "$2" "$remaining" "$5"
  ' _ "$rev" "$repo" "$deadline" "$container_work" "$check_tree" \
    < "$inventory" || result=$?
  case "$result" in
    20) stop 'container checkout revision or scoped status';;
    21) stop 'private container inventory staging';;
  esac
  return "$result"
}

deadline=$(( $(date +%s) + 60 ))
out=$(mktemp -d "$ws/drex-cross-traffic-narrow-report.XXXXXX" 2>/dev/null) ||
  stop 'private host attempt directory'
export rev deadline host_repo repo container inventory check_tree container_work out
export -f stop run_attempt
rc=0
remaining=$(( deadline - $(date +%s) ))
if (( remaining <= 0 || remaining > 60 )); then
  rc=124
else
  { timeout --signal=KILL "${remaining}s" bash -c 'set -euo pipefail; run_attempt' \
      > "$out/runtime.stdout" 2> "$out/runtime.stderr" || rc=$?; } 2> "$out/launcher.stderr"
fi
printf '%s\n' "$rc" > "$out/runtime.exit"
if (( rc == 0 || rc == 2 )) && [[ -s "$out/runtime.stdout" && ! -e "$out/launcher.failure" ]]; then
  ln -- "$out/runtime.stdout" "$out/report.json"
else
  reason='Astra launcher or runtime failed before a verified receipt'
  if [[ -s "$out/launcher.failure" ]]; then read -r reason < "$out/launcher.failure"; fi
  case "$rc" in 124|137) reason='wall budget reached or process killed';; 0) rc=2;; esac
  printf '{"audit_id":"drexdrive-cross-traffic/narrow-reader-v0","status":"incomplete","pilot_ready":false,"first_failure":"%s","exit":%d,"open_gates":["original_stock_baseline_id","exact_scored_pose_bytes_vocab_frame_and_timestamps","causal_observation_producer_origin_and_time","causal_scene_family_frozen_before_score_deltas"]}\n' \
    "$reason" "$rc" > "$out/report.json"
fi
printf 'Attempt: %s\n' "${out##*/}" >&2
cat -- "$out/report.json"
exit "$rc"
