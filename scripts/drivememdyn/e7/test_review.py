"""Focused review regressions; real A9 pin helpers, no model/scorer/network."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import threading
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import test_pilot as fixtures
e7, p = fixtures.e7, fixtures.p
b = e7.budget


class Review(unittest.TestCase):
    def test_large_shared_tmpfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            job = base / "system.slice/slurmstepd.scope/job_376176"
            job.mkdir(parents=True)
            membership = "0::/system.slice/slurmstepd.scope/job_376176/step_batch/user/task_0"
            for name in ("memory.max", "memory.swap.max"):
                (job / name).write_text("4080218112\n")
            limits = b.job_limits(membership, "376176", base)
            mount = dict(path="/dev/shm", capacity_bytes=1082165420032, job_limits=limits)
            self.assertEqual(b.reserve(mount), 40_000_000_000)
            with self.assertRaises(ValueError):
                b.job_limits(membership, "37617", base)
            for invalid in ("max", "40000000000"):
                (job / "memory.swap.max").write_text(invalid)
                with self.assertRaises(ValueError):
                    b.job_limits(membership, "376176", base)

    def test_worker_no_global_walk_during_atomic_publish_and_shared_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp).resolve()
            out = runtime / "e7-run"
            out.mkdir(mode=0o700)
            mount = b.tmpfs("/dev/shm")
            audit = dict(schema="e7-new-data-ledger-v1", phase="score", recorded_utc="synthetic",
                         other_new_upper_bytes=0, concurrent_writers=False, prior_tmpfs_accounted=True,
                         path="/synthetic", sha256="a"*64)
            envelope = dict(ledger=audit, tmpfs=mount, existing_persistent_bytes=b.size(b.tree(out)),
                            persistent_phase_bound_bytes=b.PERSISTENT_BOUND, global_limit_bytes=b.LIMIT,
                            file_limit_bytes=b.FILE_LIMIT, max_new_file_names=b.MAX_FILES,
                            max_new_directories=b.MAX_DIRS, block_allowance_bytes=b.BLOCK_ALLOWANCE)
            envelope["global_capacity_bound_bytes"] = b.E6 + envelope["existing_persistent_bytes"] + b.PERSISTENT_BOUND + mount["capacity_bytes"]
            original_tempdir = tempfile.tempdir
            with patch.dict(os.environ, {"E7_TMPFS": "/dev/shm"}), \
                 patch.object(tempfile, "tempdir", original_tempdir), \
                 patch.object(e7, "RUNTIME", runtime), \
                 patch.object(b, "admit", return_value=envelope):
                guard = e7.DiskGuard(out, 0)
                root = guard.tmp_root
                try:
                    b.private("coordinator")
                    worker = b.private("worker-0")
                    (worker / "cache/payload").write_bytes(b"x" * 10000)
                    for number in range(1, 4):
                        child = b.private("worker-" + str(number))
                        (child / "tmp/payload").write_bytes(b"x" * 2048)
                    errors = []
                    def publish():
                        try:
                            for n in range(60):
                                pending = out / (str(n) + ".pending")
                                pending.write_bytes(b"x")
                                os.link(pending, out / (str(n) + ".json"))
                                pending.unlink()
                        except BaseException as error:
                            errors.append(error)
                    thread = threading.Thread(target=publish)
                    thread.start()
                    with patch.object(b, "admit", side_effect=AssertionError("worker admission")), \
                         patch.object(b, "persistent_snapshot", side_effect=AssertionError("worker strict snapshot")):
                        for _ in range(30):
                            with e7.WorkerDisk(out, 0) as disk:
                                disk.sample()
                                self.assertEqual(disk.report()["tmpfs_phase_root"], str(root))
                            guard.sample()  # tolerant paired telemetry while pending names disappear
                    thread.join()
                    self.assertFalse(errors)
                    with self.assertRaises(ValueError):
                        b.cleanup_phase(root.parent, guard.tmp_identity)
                    self.assertTrue(root.exists())
                    root.chmod(0o755)
                    with self.assertRaises(ValueError):
                        e7.WorkerDisk(out, 0)
                    root.chmod(0o700)
                    guard.__enter__()
                    guard.finish()
                    report = guard.report()
                    b.validate_disk(report)
                    self.assertGreater(report["sampled_peak_tmpfs_bytes"], 10000)
                    self.assertGreater(report["sampled_peak_persistent_bytes"], 0)
                    self.assertGreaterEqual(report["sampled_peak_bytes"], report["final_persistent_bytes"] + report["final_tmpfs_bytes"])
                    self.assertIn(str(worker), report["tmpfs_private_paths"])
                    self.assertTrue(all(str(root / ("worker-" + str(i))) in report["tmpfs_private_paths"]
                                        for i in range(4)))
                    self.assertFalse(root.exists())
                    self.assertEqual(report["cleanup"], {"status": "removed", "residual_bytes": 0})
                    invalid = dict(report, final_persistent_bytes=report["sampled_peak_persistent_bytes"],
                                   final_tmpfs_bytes=report["sampled_peak_tmpfs_bytes"],
                                   sampled_peak_bytes=max(report["sampled_peak_persistent_bytes"],
                                                          report["sampled_peak_tmpfs_bytes"]))
                    with self.assertRaises(ValueError):
                        b.validate_disk(invalid)
                    failed = e7.DiskGuard(out, 0)
                    try:
                        with self.assertRaises(RuntimeError):
                            with failed:
                                b.private("coordinator")
                                raise RuntimeError("synthetic phase failure")
                        self.assertTrue(failed.tmp_root.exists())
                        self.assertEqual(failed.report()["cleanup"]["status"], "retained")
                        with self.assertRaises(ValueError):
                            b.validate_disk(failed.report())
                    finally:
                        if failed.tmp_root.exists():
                            b.cleanup_phase(failed.tmp_root, failed.tmp_identity)
                finally:
                    if root.exists():
                        b.cleanup_phase(root, guard.tmp_identity)

    def test_real_runtime_pin_helpers_split_ref_core(self):
        ref = Path(os.environ["E7_TEST_RUNTIME_REF"])
        core = Path(os.environ["E7_TEST_CORE"])
        helpers = Path(p.__file__).parent
        files = {"a8_reference/code/" + name: {"sha256": e7.digest(helpers / name)}
                 for name in ("a8_contract.py", "cache_smoke.py", "catalog_tables.py", "a8_runtime.py")}
        files.update({"a8_reference/code/" + name: {"sha256": e7.digest(ref / relative)}
                      for name, relative in (
                          ("replay_temporal.py", "scripts/drivememdyn/replay_temporal.py"),
                          ("error_bank.py", "navsim/agents/drivememdyn/error_bank.py"))})
        runtime = dict(files=files, request=dict(expected=dict(zip(p.gpu.pre.R34_FILES, p.gpu.pre.DIAGNOSTIC)),
                       environment=dict(observed=dict(r34_source_profile="astra_diagnostic_export_off",
                                                      hashes=dict(checkpoint=p.gpu.pre.WEIGHTS)))))
        real_digest = p.cpu.digest
        def available(path):
            return p.gpu.pre.WEIGHTS if path == p.gpu.CHECKPOINT else real_digest(path)
        # Only the unavailable multi-GB checkpoint is substituted. Both actual
        # runtime_pins/source_pins bodies read/check the real LF Git blobs.
        with patch.object(p.cpu, "digest", side_effect=available):
            with self.assertRaises(ValueError):
                p.gpu.runtime_pins(core, runtime)
            expected = e7.runtime_pins(core, ref, runtime, p)
            self.assertEqual(expected, p.cpu.source_pins(core, runtime))
            corrupt = dict(runtime, files=dict(runtime["files"]))
            corrupt["files"]["a8_reference/code/error_bank.py"] = {"sha256": "0"*64}
            with self.assertRaises(ValueError):
                e7.runtime_pins(core, ref, corrupt, p)
        fake_torch = SimpleNamespace(no_grad=lambda: (lambda f: f))
        with patch.dict(sys.modules, {"torch": fake_torch, "numpy": SimpleNamespace(),
                                     "cv2": SimpleNamespace(), "PIL": SimpleNamespace(Image=object())}):
            replay = e7.load_replay(ref, runtime, p)
            self.assertEqual(Path(replay.__file__), ref / "scripts/drivememdyn/replay_temporal.py")
            self.assertNotIn("TemporalMemoryBuffer", vars(replay))

    def test_walk_permission_symlink_and_disappearing_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            def inaccessible(path, **kwargs):
                kwargs["onerror"](PermissionError("synthetic unreadable"))
                yield from ()
            with patch.object(b.os, "walk", side_effect=inaccessible):
                with self.assertRaises(PermissionError):
                    b.tree(root)
            def vanished(path, **kwargs):
                yield str(root), [], ["vanished"]
            with patch.object(b.os, "walk", side_effect=vanished):
                with self.assertRaises(FileNotFoundError):
                    b.tree(root)
                self.assertEqual(len(b.tree(root, transient=True)), 1)
            (root / "link").symlink_to(root / "absent")
            with self.assertRaises(ValueError):
                b.tree(root, transient=True)

    def test_budget_real_ledger_and_tmpfs_capacity_common_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ledger = root / "ledger.json"
            obj = dict(schema="e7-new-data-ledger-v1", other_new_upper_bytes=12345,
                       prior_tmpfs_accounted=True, phase="synthetic",
                       concurrent_writers=False, recorded_utc="2026-12-24T00:00:00Z")
            raw = json.dumps(obj).encode()
            ledger.write_bytes(raw)
            env = dict(E7_LEDGER=str(ledger), E7_LEDGER_SHA256=hashlib.sha256(raw).hexdigest(),
                       E7_TMPFS="/dev/shm", E7_PHASE="synthetic")
            actual_statvfs = b.os.statvfs
            def stats(path):
                if Path(path) == root:
                    return SimpleNamespace(f_frsize=4096, f_bsize=4096, f_favail=10**9, f_bavail=10**9)
                return actual_statvfs(path)
            with patch.dict(os.environ, env), patch.object(b.os, "statvfs", side_effect=stats):
                result = b.admit(root)
                self.assertLessEqual(result["global_capacity_bound_bytes"], b.LIMIT)
                # >32 GB is accepted when the COMMON budget allows it.
                mount = dict(path="/dev/shm", type="tmpfs", device=1, capacity_bytes=64_000_000_000)
                with patch.object(b, "tmpfs", return_value=mount):
                    self.assertLessEqual(b.admit(root)["global_capacity_bound_bytes"], b.LIMIT)
                    mount["capacity_bytes"] = b.LIMIT
                    with self.assertRaises(ValueError):
                        b.admit(root)
                os.environ["E7_LEDGER_SHA256"] = "0"*64
                with self.assertRaises(ValueError):
                    b.admit(root)

    def test_spawn_first_failure_reaps_running_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            original = subprocess.Popen
            started = []
            def child(command, **kwargs):
                number = int(command[-1])
                code = "raise SystemExit(7)" if number == 1 else "import time; time.sleep(60)"
                process = original([sys.executable, "-c", code], **kwargs)
                started.append(process)
                return process
            tick = time.monotonic()
            with patch.object(e7.subprocess, "Popen", side_effect=child):
                with self.assertRaises(ValueError):
                    e7.spawn(out)
            self.assertLess(time.monotonic() - tick, 5)
            self.assertTrue(all(c.poll() is not None for c in started))


if __name__ == "__main__":
    unittest.main()
