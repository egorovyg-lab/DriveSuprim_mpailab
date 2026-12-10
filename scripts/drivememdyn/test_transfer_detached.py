"""Bounded local fake-SSH/rsync checks. No remote connections or real payload."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from test_transfer_from_astra import unix_path, write_unix

HERE = Path(__file__).resolve().parent


class DetachedTests(unittest.TestCase):
    def test_detached_lifecycle(self):
        bash = os.environ.get("BASH_EXE") or shutil.which("bash")
        if not bash:
            self.skipTest("Bash unavailable")
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            bindir = base / "bin"
            bindir.mkdir()
            ssh_trace = base / "ssh.trace"
            rsync_trace = base / "rsync.trace"
            write_unix(bindir / "ssh", r"""#!/usr/bin/env bash
set -eu
socket= operation= master=
args=("$@")
while (( $# )); do
    case "$1" in
        -S) socket=$2; shift ;;
        -O) operation=$2; shift ;;
        -o)
            case "$2" in ControlMaster=*) master=$2 ;; esac
            shift ;;
    esac
    shift
done
if [[ "$operation" == check ]]; then
    printf 'CHECK|%s\n' "$socket" >> "$SSH_TRACE"
    [[ "${MASTER_CHECK_FAIL:-0}" == 0 ]] || exit 255
    [[ -f "$socket" ]] || exit 255
elif [[ "$operation" == exit ]]; then
    printf 'EXIT|%s\n' "$socket" >> "$SSH_TRACE"
    rm -f -- "$socket"
elif [[ "$master" == ControlMaster=yes ]]; then
    printf 'AUTH|%s\n' "$socket" >> "$SSH_TRACE"
    [[ " ${args[*]} " == *' ControlPersist=600 '* ]] || exit 90
    [[ "${SSH_ASKPASS_REQUIRE:-}" == never ]] || exit 91
    [[ "${AUTH_FAIL:-0}" == 0 ]] || exit 255
    : > "$socket"
elif [[ "$master" == ControlMaster=no ]]; then
    printf 'REUSE|%s\n' "$socket" >> "$SSH_TRACE"
    [[ " ${args[*]} " == *' BatchMode=yes '* && " ${args[*]} " == *' ProxyCommand=false '* ]] || exit 92
    [[ -f "$socket" ]] || exit 255
else
    echo "Unexpected fresh SSH connection" >&2
    exit 93
fi
""")
            write_unix(bindir / "rsync", r"""#!/usr/bin/env bash
set -eu
printf 'CALL' >> "$RSYNC_TRACE"
printf '|%s' "$@" >> "$RSYNC_TRACE"
printf '\n' >> "$RSYNC_TRACE"
transport=
while (( $# )); do
    case "$1" in -e) transport=$2; shift ;; esac
    shift
done
if [[ "$transport" == *' -S '* ]]; then
    read -r -a words <<< "$transport"
    "${words[@]}" egorov@93.180.62.99 stub-remote-command
    sleep "${COPY_DELAY:-0.2}"
    [[ "${RSYNC_EXIT:-0}" == 0 ]] || exit "$RSYNC_EXIT"
    if [[ "${DROP_MASTER:-0}" == 1 ]]; then
        for ((i=0; i<${#words[@]}; i++)); do
            if [[ "${words[i]}" == -S ]]; then rm -f -- "${words[i+1]}"; fi
        done
    fi
fi
echo STUB_PROGRESS
""")
            write_unix(bindir / "tee", r"""#!/usr/bin/env bash
if [[ "${FAIL_TEE:-0}" == 1 && "$1" == *.stdout ]]; then
    cat >/dev/null
    exit 74
fi
exec /usr/bin/tee "$@"
""")
            for path in bindir.iterdir():
                path.chmod(0o755)
            bash_env = base / "bash-env"
            write_unix(bash_env, f'export PATH="{unix_path(bindir)}:$PATH"\n')
            env = dict(os.environ, BASH_ENV=unix_path(bash_env),
                       SSH_TRACE=unix_path(ssh_trace), RSYNC_TRACE=unix_path(rsync_trace))
            for key in ("ASTRA_CONTROL_PATH", "ASTRA_LOCK_TOKEN", "AUTH_FAIL", "MASTER_CHECK_FAIL", "RSYNC_EXIT",
                        "DROP_MASTER", "COPY_DELAY", "FAIL_TEE"):
                env.pop(key, None)

            def invoke(script, *args, extra=None):
                result = subprocess.run(
                    [bash, unix_path(HERE / script), *map(str, args)],
                    env=dict(env, **(extra or {})), capture_output=True, text=True, timeout=20,
                    stdin=subprocess.DEVNULL,
                )
                print(f"{script} {args}: rc={result.returncode}\n{result.stdout}{result.stderr}", end="", flush=True)
                return result

            def trace(path):
                return path.read_text().splitlines() if path.exists() else []

            def staged(name):
                dest = base / name
                result = invoke("transfer_from_astra.sh", "dry-run", unix_path(dest))
                self.assertEqual(result.returncode, 0)
                ssh_trace.write_text("")
                rsync_trace.write_text("")
                return dest

            def wait_done(dest):
                control = dest / ".transfer-control"
                name = (control / "latest-job").read_text().strip()
                job = control / "jobs" / name
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    text = (job / "status").read_text()
                    if "state=succeeded\n" in text or "state=failed\n" in text:
                        return job, text
                    time.sleep(0.05)
                self.fail("Worker did not publish terminal status: " + text)

            dest = staged("success")
            marker_before = (dest / ".transfer-control/source.marker").read_bytes()
            start = invoke("transfer_detached.sh", "start", unix_path(dest), extra={"COPY_DELAY": "0.8"})
            self.assertEqual(start.returncode, 0)
            self.assertIn("STARTED: authenticated", start.stdout)
            current = invoke("transfer_detached.sh", "status", unix_path(dest))
            self.assertEqual(current.returncode, 0)
            self.assertIn("worker_process=present", current.stdout)
            pid = next(line.split("=", 1)[1] for line in current.stdout.splitlines() if line.startswith("pid="))
            hup = subprocess.run([bash, "-c", 'kill -HUP "$1"', "fixture", pid],
                                 env=env, capture_output=True, timeout=5)
            self.assertEqual(hup.returncode, 0)
            # The launcher has exited with stdin closed; detached copy remains independent.
            second = invoke("transfer_detached.sh", "start", unix_path(dest))
            self.assertNotEqual(second.returncode, 0)
            job, status = wait_done(dest)
            self.assertIn("state=succeeded\n", status)
            self.assertIn("exit_code=0\n", status)
            self.assertIn("pid=", status)
            self.assertIn("host=", status)
            self.assertIn("STUB_PROGRESS", (job / "stdout").read_text())
            self.assertTrue((job / "stderr").exists())
            seen = trace(ssh_trace)
            auth = [line for line in seen if line.startswith("AUTH|")]
            self.assertEqual(len(auth), 1)
            socket = auth[0].split("|", 1)[1]
            self.assertTrue(socket.startswith("/tmp/dmd."))
            self.assertEqual([line for line in seen if line.startswith("REUSE|")], ["REUSE|" + socket] * 2)
            self.assertEqual([line for line in seen if line.startswith("EXIT|")], ["EXIT|" + socket])
            self.assertEqual(len(trace(rsync_trace)), 2)
            self.assertIn("/dataset/|", trace(rsync_trace)[0])
            self.assertNotIn("--exclude=", trace(rsync_trace)[0])
            self.assertIn("--exclude=/drivemem_data/.downloads/", trace(rsync_trace)[1])
            self.assertFalse((dest / ".transfer-control/lock").exists())
            self.assertEqual((dest / ".transfer-control/source.marker").read_bytes(), marker_before)
            before = (job / "status").read_bytes()
            self.assertEqual(invoke("transfer_detached.sh", "status", unix_path(dest)).returncode, 0)
            self.assertEqual((job / "status").read_bytes(), before)
            write_unix(job / "status", "state=running\npid=99999999\nhost=unknown-host\n"
                       "process_start=unknown\nexit_code=pending\n")
            uncertain = (job / "status").read_bytes()
            self.assertEqual(invoke("transfer_detached.sh", "status", unix_path(dest)).returncode, 3)
            self.assertEqual((job / "status").read_bytes(), uncertain)
            (job / "status").write_bytes(before)

            for name, extra, expected in (
                ("auth-fail", {"AUTH_FAIL": "1"}, 255),
                ("master-check-fail", {"MASTER_CHECK_FAIL": "1"}, 255),
                ("missing-master", {"DROP_MASTER": "1"}, 255),
                ("rsync-23", {"RSYNC_EXIT": "23"}, 23),
                ("rsync-24", {"RSYNC_EXIT": "24"}, 24),
                ("log-fail", {"FAIL_TEE": "1"}, 74),
                ("signal-exit", {"RSYNC_EXIT": "143"}, 143),
            ):
                dest = staged(name)
                result = invoke("transfer_detached.sh", "start", unix_path(dest), extra=extra)
                job, status = wait_done(dest)
                self.assertIn("state=failed\n", status)
                self.assertIn(f"exit_code={expected}\n", status)
                self.assertEqual(invoke("transfer_detached.sh", "status", unix_path(dest)).returncode, expected)
                self.assertEqual((dest / ".transfer-control/lock").exists(), expected == 143)
                seen = trace(ssh_trace)
                auth = [line for line in seen if line.startswith("AUTH|")]
                self.assertEqual(len(auth), 1)
                socket = auth[0].split("|", 1)[1]
                self.assertEqual([line for line in seen if line.startswith("EXIT|")], ["EXIT|" + socket])
                if name in {"auth-fail", "master-check-fail"}:
                    self.assertEqual(result.returncode, 255)
                    self.assertNotIn("STARTED", result.stdout)
                    self.assertEqual(trace(rsync_trace), [])
                if name == "missing-master":
                    self.assertEqual(len(trace(rsync_trace)), 1)
                    self.assertIn("Partial files retained", (job / "stderr").read_text())

            dest = staged("foreground-lock")
            lock = dest / ".transfer-control/lock"
            lock.mkdir()
            (lock / "foreground-note").write_text("do not remove")
            self.assertNotEqual(invoke("transfer_detached.sh", "start", unix_path(dest)).returncode, 0)
            self.assertEqual(trace(ssh_trace), [])
            self.assertEqual((lock / "foreground-note").read_text(), "do not remove")
            self.assertNotEqual(invoke("transfer_from_astra.sh", "copy", unix_path(dest)).returncode, 0)
            self.assertEqual(trace(rsync_trace), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
