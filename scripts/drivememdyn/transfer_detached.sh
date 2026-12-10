#!/usr/bin/env bash
# Linux login-host helper: nohup + closed stdin, not a scheduler/reboot guarantee.
# start authenticates once in the actual terminal; status is read-only.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
self=$here/transfer_detached.sh
transfer=$here/transfer_from_astra.sh
source_host=egorov@93.180.62.99
die() { echo "ERROR: $*" >&2; exit 1; }

# Linux process-start identity avoids treating a recycled PID as our worker.
stamp() {
    local line
    local -a fields
    [[ -r "/proc/$1/stat" ]] || return 1
    IFS= read -r line < "/proc/$1/stat" || return 1
    read -r -a fields <<< "${line##*) }"
    [[ -n "${fields[19]:-}" ]] || return 1
    printf '%s\n' "${fields[19]}"
}
write_status() {
    printf 'state=%s\npid=%s\nhost=%s\nprocess_start=%s\nexit_code=%s\nstdout=%s/stdout\nstderr=%s/stderr\n' \
        "$1" "$$" "$(hostname)" "$(stamp "$$" || echo unavailable)" "$2" "$job" "$job" > "$job/status.$$.tmp"
    mv -- "$job/status.$$.tmp" "$job/status"
}
release() {
    # Only the private connection and exact lock token created by this invocation.
    if [[ -n "${socket:-}" ]]; then
        ssh -p 27434 -S "$socket" -o BatchMode=yes -O exit "$source_host" >/dev/null 2>&1 || true
        rm -f -- "$socket"
        rmdir -- "$(dirname -- "$socket")" 2>/dev/null || true
    fi
    if [[ "${1:-}" != keep-lock && -f "$control/lock/token" && \
        "$(cat -- "$control/lock/token")" == "$token" ]]; then
        rm -- "$control/lock/token"
        rmdir -- "$control/lock"
    fi
}
show_status() {
    [[ ! -L "$control/jobs" ]] || die "Unsafe jobs directory."
    [[ -f "$control/latest-job" && ! -L "$control/latest-job" ]] || die "No detached job recorded."
    local name state= pid= host= process_start= exit_code= key value
    IFS= read -r name < "$control/latest-job"
    [[ "$name" =~ ^job\.[a-zA-Z0-9._-]+$ ]] || die "Invalid job record."
    job=$control/jobs/$name
    [[ ! -L "$job" && -f "$job/status" && ! -L "$job/status" ]] || die "Missing/unsafe status record."
    while IFS='=' read -r key value; do
        case "$key" in
            state) state=$value ;; pid) pid=$value ;; host) host=$value ;;
            process_start) process_start=$value ;; exit_code) exit_code=$value ;;
        esac
    done < "$job/status"
    echo "job=$job"
    cat -- "$job/status"
    case "$state" in
        succeeded|failed)
            [[ "$exit_code" =~ ^[0-9]+$ && "$exit_code" -le 255 ]] || die "Invalid exit record."
            [[ "$state" != succeeded ]] || echo "COPY ONLY: no checksum verification or readiness claim."
            return "$exit_code" ;;
        *)
            if [[ "$host" == "$(hostname)" && "$pid" =~ ^[0-9]+$ ]] && \
                kill -0 "$pid" 2>/dev/null && [[ "$process_start" != unavailable && \
                "$(stamp "$pid" || true)" == "$process_start" ]]; then
                echo "worker_process=present (not evidence of completed payload)"
                return 0
            fi
            echo "worker_process=unconfirmed; exit_code=unknown. Inspect logs on $host; do not clear its lock blindly."
            return 3 ;;
    esac
}

if [[ "${1:-}" == --worker ]]; then
    [[ $# == 5 ]] || die "Invalid worker invocation."
    dest=$2 job=$3 socket=$4 token=$5
    control=$dest/.transfer-control
    [[ -f "$control/lock/token" && "$(cat -- "$control/lock/token")" == "$token" ]] || die "Worker lock mismatch."
    [[ "$job" == "$control/jobs/"job.* && ! -L "$job" ]] || die "Invalid worker job."
    [[ "$token" =~ ^dmd\.[a-zA-Z0-9]+$ && "$socket" == "/tmp/$token/s" && \
        -O "/tmp/$token" && ! -L "/tmp/$token" ]] || die "Worker private socket ownership mismatch."
    child=
    finish_worker() {
        local rc=$?
        trap - EXIT
        if (( rc > 128 && rc < 193 )); then
            # A signalled runner may have remaining descendants. Closing our
            # master is safe; releasing its data lock without inspection is not.
            release keep-lock
            echo "Interrupted: lock retained; inspect descendants before any retry." >&2
        else
            release
        fi
        if (( rc == 0 )); then write_status succeeded 0; else write_status failed "$rc"; fi
        exit "$rc"
    }
    trap finish_worker EXIT
    trap '[[ -z "$child" ]] || kill "$child" 2>/dev/null || true; exit 143' TERM
    trap '[[ -z "$child" ]] || kill "$child" 2>/dev/null || true; exit 130' INT
    ssh -p 27434 -S "$socket" -o BatchMode=yes -O check "$source_host"
    write_status running pending
    printf 'ready\n' > "$job/ready.tmp"
    mv -- "$job/ready.tmp" "$job/ready"
    ASTRA_CONTROL_PATH=$socket ASTRA_LOCK_TOKEN=$token bash "$transfer" copy "$dest" &
    child=$!
    wait "$child"
    exit 0
fi

[[ $# -ge 1 && $# -le 2 ]] || die "Usage: $0 {start|status} [DEST]"
mode=$1
[[ "$mode" == start || "$mode" == status ]] || die "Use start or status."
dest=${2:-/scratch/pr0201/drivememdyn}
# The existing entry point alone validates paths, source marker and data scope.
bash "$transfer" plan "$dest" >/dev/null
dest=$(realpath -m -- "$dest")
control=$dest/.transfer-control
if [[ "$mode" == status ]]; then show_status; exit $?; fi
[[ -f "$control/source.marker" ]] || die "Run the existing dry-run first to stage the v2 destination."
for path in "$control/jobs" "$control/latest-job"; do
    [[ ! -L "$path" ]] || die "Unsafe job metadata symlink: $path"
done
for command in ssh nohup bash mktemp; do command -v "$command" >/dev/null || die "Missing $command"; done
mkdir -- "$control/lock" 2>/dev/null || die "Active/stale migration lock exists; not starting another copy."
token= socket= job= handed_off=0
finish_start() {
    local rc=$?
    trap - EXIT
    if (( handed_off == 0 )); then
        release
        if [[ -n "$job" ]]; then write_status failed "$rc"; fi
    fi
    exit "$rc"
}
trap finish_start EXIT
mkdir -p -- "$control/jobs"
job=$(mktemp -d "$control/jobs/job.$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
# Short node-local path; mktemp + umask 077, never a shared/public socket.
socket_dir=$(mktemp -d /tmp/dmd.XXXXXXXX)
socket=$socket_dir/s
token=${socket_dir##*/}
printf '%s\n' "$token" > "$control/lock/token"
write_status authenticating pending
printf '%s\n' "${job##*/}" > "$control/latest-job.$$.tmp"
mv -- "$control/latest-job.$$.tmp" "$control/latest-job"
echo "Authenticate to Astra once in this terminal. Job logs: $job"
SSH_ASKPASS_REQUIRE=never ssh -p 27434 -S "$socket" -o ControlMaster=yes \
    -o ControlPersist=600 -o BatchMode=no -o NumberOfPasswordPrompts=1 -fNT "$source_host"
ssh -p 27434 -S "$socket" -o BatchMode=yes -O check "$source_host"
# Pre-open logs before detaching, so an output-redirection failure cannot report started.
: > "$job/stdout"
: > "$job/stderr"
nohup bash "$self" --worker "$dest" "$job" "$socket" "$token" \
    </dev/null > "$job/stdout" 2> "$job/stderr" &
# From here only the worker releases the lock. A lost acknowledgement must not
# let the launcher remove a lock while a just-started copy could still be active.
handed_off=1
for (( attempt=0; attempt<100; attempt++ )); do
    if grep -Eq '^state=(succeeded|failed)$' "$job/status"; then
        cat -- "$job/status"
        rc=$(sed -n 's/^exit_code=//p' "$job/status")
        [[ "$rc" =~ ^[0-9]+$ && "$rc" -le 255 ]] || die "Invalid worker exit record."
        exit "$rc"
    fi
    if [[ -f "$job/ready" ]]; then
        echo "STARTED: authenticated detached worker; copy is NOT complete/verified."
        printf 'Status: '; printf '%q ' bash "$self" status "$dest"; printf '\n'
        echo "Logs: $job/stdout and $job/stderr"
        echo "nohup protects ordinary terminal disconnect, not reboot or site job-reaping policies."
        exit 0
    fi
    sleep 0.1
done
die "No worker acknowledgement; inspect $job and its lock on $(hostname). No started confirmation; master has a 600s idle timeout."
