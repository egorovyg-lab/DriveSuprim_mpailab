#!/usr/bin/env bash
# Run on the MSU270 login host. No source deletion, downloads, or cache rebuilds.
set -euo pipefail
umask 077

usage() {
    echo "Usage: $0 {plan|dry-run|copy|verify} [DEST]"
    echo "Default DEST: /scratch/pr0201/drivememdyn"
    echo "plan prints commands only; dry-run/copy claim a NEW destination or resume an exact marker."
    echo "verify requires SOURCE_QUIESCENT=1 (user attestation, NOT a snapshot or job stop)."
}
die() { echo "ERROR: $*" >&2; exit 1; }
[[ $# -ge 1 && $# -le 2 ]] || { usage >&2; exit 2; }
mode=$1
case "$mode" in plan|dry-run|copy|verify) ;; *) usage >&2; exit 2 ;; esac
dest=${2:-/scratch/pr0201/drivememdyn}
[[ "$dest" == /* && "$dest" != *$'\n'* ]] || die "DEST must be an absolute single-line path."
# Check before canonicalizing: do not silently follow any existing destination symlink.
probe=$dest
while [[ "$probe" != / ]]; do
    [[ ! -L "$probe" ]] || die "Destination path contains a symlink: $probe"
    probe=$(dirname -- "$probe")
done
dest=$(realpath -m -- "$dest")
case "$dest" in
    /|/scratch|/scratch/pr0201|/home|/tmp|*/drex_runtime|*/drex_runtime/*)
        die "Unsafe or unrelated destination: $dest" ;;
esac
[[ "$dest" == /*/*/* ]] || die "Use a dedicated destination at least three path components deep."

source_host=egorov@93.180.62.99
source_root=/auto/ws/diffusiondrive_workspace
downloads_exclude=/drivemem_data/.downloads/
control=$dest/.transfer-control
marker=$control/source.marker
expected=$(printf 'DriveMemDyn Astra migration v2\nssh=%s:27434\ndataset=%s/dataset/\nexp_v2=%s/exp_v2/\ndestination=%s\nscope=working-set\nexp_v2.exclude=%s' \
    "$source_host" "$source_root" "$source_root" "$dest" "$downloads_exclude")
for path in "$dest/dataset" "$dest/exp_v2" "$control" "$marker" "$control/logs" \
    "$control/partial-dataset" "$control/partial-exp_v2"; do
    [[ ! -L "$path" ]] || die "Destination root/control symlink: $path"
done
if [[ -e "$dest" ]]; then
    [[ -d "$dest" && -f "$marker" ]] || die "Existing destination has no migration marker; refusing to adopt it."
    cmp -s -- "$marker" <(printf '%s\n' "$expected") || die "Source marker mismatch; refusing unrelated destination."
elif [[ "$mode" == verify ]]; then
    die "verify requires a destination previously claimed by this migration."
fi
if [[ "$mode" == verify ]]; then
    [[ "${SOURCE_QUIESCENT:-}" == 1 ]] || die "Set SOURCE_QUIESCENT=1 only after arranging a quiet source."
    for root in dataset exp_v2; do
        [[ -d "$dest/$root" ]] || die "Missing destination root: $dest/$root"
    done
fi

build_command() {
    local root=$1
    local transport="ssh -p 27434"
    if [[ -n "${ASTRA_CONTROL_PATH:-}" ]]; then
        [[ "$ASTRA_CONTROL_PATH" =~ ^/[a-zA-Z0-9_./-]+$ ]] || die "Unsafe ControlPath."
        # A missing/racing master must not fall back to a new network connection.
        transport+=" -S $ASTRA_CONTROL_PATH -o ControlMaster=no -o BatchMode=yes -o ProxyCommand=false"
    fi
    cmd=(rsync -aHS --no-owner --no-group --protect-args
        --rsync-path=/usr/bin/rsync -e "$transport"
        "--partial-dir=$control/partial-$root")
    if [[ "$root" == exp_v2 ]]; then
        cmd+=("--exclude=$downloads_exclude")
    fi
    case "$mode" in
        copy) cmd+=(--info=progress2 --human-readable --stats) ;;
        plan|dry-run) cmd+=(--dry-run --itemize-changes "--out-format=CHANGE %i %n%L" --stats) ;;
        verify) cmd+=(--dry-run --checksum --delete --itemize-changes "--out-format=CHANGE %i %n%L") ;;
    esac
    cmd+=(-- "$source_host:$source_root/$root/" "$dest/$root/")
}
print_command() { printf '%q ' "${cmd[@]}"; printf '\n'; }
echo "Source: $source_host port 27434; working-set scope: $source_root/{dataset,exp_v2}"
echo "Full dataset; all exp_v2 except exp_v2$downloads_exclude"
echo "Excluded download archives remain on Astra; NOT transferred, verified, or deleted by this script."
echo "Destination: $dest (separate dataset/, exp_v2/, .transfer-control/)"
echo "Quota is NOT established by shared free space; check user/project quotas before copy."
if [[ "$mode" == plan ]]; then
    for root in dataset exp_v2; do build_command "$root"; print_command; done
    echo "PLAN ONLY: no connections, writes, or transfers performed."
    exit 0
fi
command -v rsync >/dev/null || die "rsync not found."
command -v ssh >/dev/null || die "ssh not found."
if [[ ! -e "$dest" ]]; then
    mkdir -p -- "$(dirname -- "$dest")"
    mkdir -- "$dest" # Atomic refusal if another process claimed it meanwhile.
    mkdir -- "$control"
    printf '%s\n' "$expected" > "$marker"
fi
mkdir -p -- "$control/logs"
if [[ -n "${ASTRA_LOCK_TOKEN:-}" ]]; then
    [[ "$mode" == copy && -n "${ASTRA_CONTROL_PATH:-}" && \
        -f "$control/lock/token" && ! -L "$control/lock/token" ]] \
        || die "Invalid detached lock handoff."
    [[ "$(cat -- "$control/lock/token")" == "$ASTRA_LOCK_TOKEN" ]] || die "Detached lock owner mismatch."
    # The detached worker owns and releases this lock after transport cleanup.
else
    mkdir -- "$control/lock" 2>/dev/null || die "Migration lock exists: $control/lock (inspect before removing a stale lock)."
    trap 'rmdir -- "$control/lock"' EXIT
fi
run_dir=$(mktemp -d "$control/logs/$(date -u +%Y%m%dT%H%M%SZ).$mode.XXXXXX")
echo "Logs: $run_dir"
printf 'mode=%s\nSOURCE_QUIESCENT=%s\n%s\n' "$mode" "${SOURCE_QUIESCENT:-unset}" "$expected" > "$run_dir/context"
differences=0
for root in dataset exp_v2; do
    build_command "$root"
    if [[ -n "${ASTRA_CONTROL_PATH:-}" ]]; then
        if ! ssh -p 27434 -S "$ASTRA_CONTROL_PATH" -o BatchMode=yes -O check "$source_host"; then
            echo "Missing private SSH master; refusing reconnect/prompt. Partial files retained." >&2
            exit 255
        fi
    fi
    print_command | tee "$run_dir/$root.command"
    if [[ "$mode" == copy ]]; then
        # Overall live progress, no per-file names. pipefail also catches log-write failures.
        if "${cmd[@]}" 2> "$run_dir/$root.stderr" | tee "$run_dir/$root.stdout"; then
            rc=0
        else
            rc=$?
        fi
    else
        if "${cmd[@]}" > "$run_dir/$root.stdout" 2> "$run_dir/$root.stderr"; then
            rc=0
        else
            rc=$?
        fi
        echo "--- $root stdout: last 20 lines (full log retained) ---"
        tail -n 20 -- "$run_dir/$root.stdout"
    fi
    tail -n 20 -- "$run_dir/$root.stderr" >&2
    printf '%s\n' "$rc" > "$run_dir/$root.exit"
    if (( rc != 0 )); then
        echo "FAILED: $root transfer/logging exit=$rc; partial state retained, not complete. See $run_dir" >&2
        exit "$rc" # Includes vanished-source exit 24: never turn it into success.
    fi
    if [[ "$mode" == verify && -s "$run_dir/$root.stdout" ]]; then
        differences=1 # Includes extra target files (*deleting), without actually deleting.
    fi
done
if [[ "$mode" == verify ]]; then
    # Read only; never follow/rewrite links during transfer or the portability audit.
    find "$dest/dataset" "$dest/exp_v2" \
        -path "$dest/exp_v2${downloads_exclude%/}" -prune -o \
        -type l -print0 > "$run_dir/symlinks"
    blockers=0
    while IFS= read -r -d '' link; do
        target=$(readlink -- "$link")
        reason=
        if ! resolved=$(realpath -m -- "$link"); then
            reason=" unresolvable"
            resolved=
        fi
        [[ "$target" != /* ]] || reason="$reason absolute"
        [[ -e "$link" ]] || reason="$reason broken"
        case "$resolved" in "$dest"/*) ;; *) reason="$reason outside-destination" ;; esac
        if [[ -n "$reason" ]]; then
            printf 'PORTABILITY BLOCKER:%s link=%q target=%q\n' "$reason" "$link" "$target" | tee -a "$run_dir/link-blockers"
            blockers=1
        fi
    done < "$run_dir/symlinks"
    (( differences == 0 )) || die "Verification found differences/extras; data unchanged. See $run_dir"
    (( blockers == 0 )) || die "Unresolved symlink portability blockers; not ready. See $run_dir"
    echo "VERIFY PASS: working-set checksum dry-run has no differences/extras and no link blockers."
    echo "Valid only for the user-attested quiet source at this time; no snapshot or environment readiness claim."
elif [[ "$mode" == copy ]]; then
    echo "COPY working-set commands succeeded for both roots; NOT verified/ready. Arrange a quiet source, then run verify."
else
    echo "DRY-RUN succeeded; no data copied. Review differences and quota before explicit copy."
fi
