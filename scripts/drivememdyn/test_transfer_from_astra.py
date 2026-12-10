"""Local synthetic shell/rsync-stub checks; never opens a remote connection."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("transfer_from_astra.sh").resolve()


def unix_path(path):
    value = str(path).replace("\\", "/")
    return "/" + value[0].lower() + value[2:] if len(value) > 1 and value[1] == ":" else value


def write_unix(path, text):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


class TransferTests(unittest.TestCase):
    def test_staged_migration(self):
        bash = os.environ.get("BASH_EXE") or shutil.which("bash")
        if not bash:
            self.skipTest("Bash unavailable")
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            bindir = base / "bin"
            bindir.mkdir()
            trace = base / "rsync.jsonl"
            stub = base / "stub.py"
            write_unix(stub, """
import json, os, sys
args = sys.argv[1:]
with open(os.environ["TRACE"], "a") as stream:
    stream.write(json.dumps(args) + "\\n")
if os.environ.get("RSYNC_EXIT"):
    sys.exit(int(os.environ["RSYNC_EXIT"]))
if os.environ.get("RSYNC_DIFF"):
    print("*deleting extra-file" if os.environ["RSYNC_DIFF"] == "extra" else "CHANGE >fc........ modified")
if os.environ.get("RSYNC_MANY"):
    for i in range(100):
        print(f"entry-{i:03d}")
        print(f"warning-{i:03d}", file=sys.stderr)
""")
            write_unix(bindir / "rsync", f'#!/usr/bin/env bash\nexec "{unix_path(sys.executable)}" "{unix_path(stub)}" "$@"\n')
            write_unix(bindir / "ssh", "#!/usr/bin/env bash\necho 'Unexpected SSH invocation' >&2\nexit 99\n")
            write_unix(bindir / "tee", """#!/usr/bin/env bash
if [[ -n "${TEE_EXIT:-}" && "$1" == *.stdout ]]; then
    cat >/dev/null
    exit "$TEE_EXIT"
fi
exec /usr/bin/tee "$@"
""")
            for path in bindir.iterdir():
                path.chmod(0o755)
            # Native Python is only a stub: keep rsync's anchored filter literal on Git Bash.
            env = dict(os.environ, TRACE=str(trace), MSYS2_ARG_CONV_EXCL="--exclude=")
            env["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
            env.pop("SOURCE_QUIESCENT", None)
            env.pop("ASTRA_CONTROL_PATH", None)
            env.pop("ASTRA_LOCK_TOKEN", None)
            dest = base / "migration with spaces"

            def calls():
                return [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []

            def run(name, mode, target=dest, extra=None, code=0):
                trace.unlink(missing_ok=True)
                logdir = dest / ".transfer-control/logs"
                before = set(logdir.iterdir()) if logdir.exists() else set()
                result = subprocess.run(
                    [bash, "-c", 'export PATH="$1:$PATH"; shift; source "$@"',
                     "fixture", unix_path(bindir), unix_path(SCRIPT), mode, unix_path(target)],
                    env=dict(env, **(extra or {})), capture_output=True, text=True,
                )
                print(f"{name}: exit={result.returncode}\n{result.stdout}{result.stderr}", end="")
                self.assertEqual(result.returncode, code)
                if mode == "plan" and code == 0:
                    self.assertEqual(result.stdout.count("--exclude=/drivemem_data/.downloads/"), 1)
                    self.assertIn("working-set scope", result.stdout)
                    self.assertIn("remain on Astra", result.stdout)
                for args in calls():
                    filters = [arg for arg in args if arg.startswith("--exclude")]
                    self.assertEqual(
                        filters,
                        ["--exclude=/drivemem_data/.downloads/"] if "/exp_v2/" in args[-2] else [],
                    )
                    self.assertNotIn("--delete-excluded", args)
                if (extra or {}).get("RSYNC_MANY"):
                    self.assertNotIn("entry-000", result.stdout)
                    self.assertNotIn("warning-000", result.stderr)
                    self.assertIn("entry-099", result.stdout)
                    self.assertIn("warning-099", result.stderr)
                    self.assertLess(len((result.stdout + result.stderr).splitlines()), 110)
                    new_log, = set(logdir.iterdir()) - before
                    for root in ("dataset", "exp_v2"):
                        self.assertIn("entry-000", (new_log / f"{root}.stdout").read_text())
                        self.assertIn("warning-000", (new_log / f"{root}.stderr").read_text())
                return calls()

            self.assertEqual(run("plan", "plan"), [])
            self.assertFalse(dest.exists())
            unrelated = base / "unrelated"
            unrelated.mkdir()
            self.assertEqual(run("unmarked-refused", "copy", unrelated, code=1), [])
            run("root-refused", "copy", Path("/"), code=1)
            run("drex-runtime-refused", "copy", base / "drex_runtime/data", code=1)
            dry = run("dry-run", "dry-run")
            self.assertEqual(len(dry), 2)
            self.assertTrue(all("--dry-run" in args for args in dry))
            run("dry-run-bounded-console", "dry-run", extra={"RSYNC_MANY": "1"})
            copy = run("copy-and-claim", "copy")
            self.assertEqual(len(copy), 2)
            for args, root in zip(copy, ("dataset", "exp_v2")):
                self.assertIn(f"egorov@93.180.62.99:/auto/ws/diffusiondrive_workspace/{root}/", args)
                self.assertIn("-aHS", args)
                self.assertIn("--no-owner", args)
                self.assertIn("--no-group", args)
                self.assertIn("ssh -p 27434", args)
                self.assertTrue(any(arg.startswith("--partial-dir=") for arg in args))
                for flag in ("--info=progress2", "--human-readable", "--stats"):
                    self.assertIn(flag, args)
                self.assertNotIn("--itemize-changes", args)
                self.assertFalse(any(arg.startswith("--out-format") for arg in args))
                for forbidden in ("--delete", "--inplace", "--remove-source-files", "--compress",
                                  "-z", "--dry-run", "--checksum", "--copy-links"):
                    self.assertNotIn(forbidden, args)
            run("resume", "copy")
            run("unowned-lock-token", "copy", extra={"ASTRA_LOCK_TOKEN": "not-the-owner"}, code=1)
            marker = dest / ".transfer-control/source.marker"
            original = marker.read_text()
            self.assertIn("migration v2\n", original)
            self.assertIn("scope=working-set\nexp_v2.exclude=/drivemem_data/.downloads/\n", original)
            legacy = original.replace("migration v2\n", "migration v1\n").split("\nscope=working-set")[0] + "\n"
            write_unix(marker, legacy)
            self.assertEqual(run("legacy-full-copy-marker-refused", "copy", code=1), [])
            write_unix(marker, original.replace("/drivemem_data/.downloads/", "/wrong-scope/"))
            self.assertEqual(run("wrong-scope-marker-refused", "dry-run", code=1), [])
            marker.write_text("unrelated\n")
            run("wrong-marker", "copy", code=1)
            write_unix(marker, original)
            run("vanished-24", "copy", extra={"RSYNC_EXIT": "24"}, code=24)
            run("io-error-23", "copy", extra={"RSYNC_EXIT": "23"}, code=23)
            run("tee-error-74", "copy", extra={"TEE_EXIT": "74"}, code=74)
            for root in ("dataset", "exp_v2"):
                (dest / root).mkdir()
            run("verify-without-attestation", "verify", code=1)
            quiet = {"SOURCE_QUIESCENT": "1"}
            verify = run("verify-clean", "verify", extra=quiet)
            self.assertEqual(len(verify), 2)
            for args in verify:
                self.assertNotIn("--stats", args) # Empty stdout still means zero differences.
                for flag in ("--checksum", "--delete", "--dry-run"):
                    self.assertIn(flag, args)
            run("verify-content-difference", "verify", extra=dict(quiet, RSYNC_DIFF="changed"), code=1)
            run("verify-extra", "verify", extra=dict(quiet, RSYNC_DIFF="extra"), code=1)
            run("verify-bounded-console", "verify", extra=dict(quiet, RSYNC_MANY="1"), code=1)
            run("verify-rsync-error", "verify", extra=dict(quiet, RSYNC_EXIT="24"), code=24)
            # Use Bash ln so Git Bash can exercise links on Windows where supported.
            target_file = dest / "exp_v2/weights"
            target_file.write_text("keep")
            link = dest / "dataset/link"

            def link_to(target):
                result = subprocess.run([bash, "-c", 'ln -s -- "$1" "$2"', "fixture", target, unix_path(link)],
                                        env=dict(env, MSYS="winsymlinks"), capture_output=True, text=True)
                if result.returncode:
                    self.fail("Symlink fixture unavailable: " + result.stderr)

            def remove_link():
                subprocess.run([bash, "-c", 'rm -- "$1"', "fixture", unix_path(link)], check=True)

            downloads = dest / "exp_v2/drivemem_data/.downloads"
            downloads.mkdir(parents=True)
            archive = downloads / "keep.tar"
            archive.write_text("archive stays untouched")
            result = subprocess.run(
                [bash, "-c", 'ln -s -- /missing-archive-target "$1"', "fixture",
                 unix_path(downloads / "broken-archive-link")],
                env=dict(env, MSYS="winsymlinks"), capture_output=True,
            )
            self.assertEqual(result.returncode, 0)
            run("verify-skips-excluded-download-audit", "verify", extra=quiet)
            self.assertEqual(archive.read_text(), "archive stays untouched")
            link_to("../exp_v2/weights")
            run("verify-internal-relative-link", "verify", extra=quiet)
            remove_link()
            link_to(unix_path(target_file))
            run("verify-absolute-link", "verify", extra=quiet, code=1)
            remove_link()
            link_to("missing")
            run("verify-broken-link", "verify", extra=quiet, code=1)
            remove_link()
            outside = base / "outside"
            outside.write_text("outside")
            link_to("../../outside")
            run("verify-outside-link", "verify", extra=quiet, code=1)
            remove_link()
            # A symlink at either destination data root must be rejected before rsync.
            (dest / "dataset").rmdir()
            result = subprocess.run([bash, "-c", 'ln -s -- "$1" "$2"', "fixture",
                                     unix_path(dest / "exp_v2"), unix_path(dest / "dataset")],
                                    env=dict(env, MSYS="winsymlinks"), capture_output=True)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(run("symlink-root-refused", "copy", code=1), [])
            self.assertEqual(target_file.read_text(), "keep")
            logs = list((dest / ".transfer-control/logs").iterdir())
            self.assertEqual(len(logs), len({path.name for path in logs}))
            self.assertGreater(len(logs), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
