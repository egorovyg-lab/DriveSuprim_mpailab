"""Synthetic engineering checks. No CUDA/NAVSIM/data/server/network."""
import ast
from contextlib import ExitStack
import copy
import inspect
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as bulk
import accounting
sys.path.insert(0, str(HERE.parent / "e7"))
# The inherited reference test helpers infer a repository root four parents
# above their source. Keep their source-only export nested even with /tmp.
SOURCE_PARENT = tempfile.TemporaryDirectory(prefix="e73-source-parent-")
with patch.object(tempfile, "tempdir", SOURCE_PARENT.name):
    import test_pilot as fixtures

p, old, fm = fixtures.p, fixtures.old, fixtures.fixture_module
PIN = fixtures.PIN


def factory(context, expected):
    return fm.build, fm.probe


def failing_factory(context, expected):
    def fail(data, poses):
        raise ValueError("synthetic worker failure")
    return fm.build, fail


class FakeGuard:
    """Only for the entry/queue checks; real budget arithmetic tested separately."""
    def __init__(self, out, phase=None, base=None, save=None):
        self.tmp = Path(tempfile.mkdtemp(prefix="e73-phase-", dir="/dev/shm"))
        self.done = []
        self.finished = False

    def sample(self, *args, **kwargs):
        pass

    def completed(self, dest, active=()):
        self.done.append(dest)

    def measured(self, path):
        return bulk.e7.budget.size(bulk.e7.budget.tree(path))

    def finish(self):
        if not self.finished:
            import shutil
            shutil.rmtree(self.tmp)
            self.finished = True

    def report(self):
        return dict(synthetic=True, cleanup=dict(status="removed", residual_bytes=0))


class PartitionTests(unittest.TestCase):
    def test_exact_1835_no_outcomes_disjoint_1180_and_reuse_12(self):
        pool = ["%016x" % (10000+i) for i in range(1847)]
        pilot = pool[:12]
        excluded = ["%016x" % (100000+i) for i in range(1180)]
        result = bulk.partition(pool, pilot, excluded)
        self.assertEqual(len(result["remaining"]), 1835)
        self.assertEqual(len(result["remaining"])*256, 469760)
        self.assertEqual(len(result["remaining"])*514, 943190)
        self.assertEqual(bulk.partition(pool[::-1], pilot[::-1], excluded[::-1]), result)
        for bad in (pool+[pool[0]], pool[:-1], pool[:-1]+[excluded[0]]):
            with self.assertRaises(ValueError):
                bulk.partition(bad, pilot, excluded)
        with self.assertRaises(ValueError):
            bulk.partition(pool, pilot[:-1]+[excluded[0]], excluded)

    def test_ast39_and_causal_entry_contract(self):
        for path in HERE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        source = inspect.getsource(bulk.contexts)
        self.assertNotIn("sealed_pilot(", source)
        self.assertNotIn("report.json", source)
        self.assertNotIn("verified.json", source)
        self.assertNotIn("offline_only", source)
        source = inspect.getsource(bulk.e7.infer)
        self.assertNotIn("offline_only", source)
        self.assertIn('torch.no_grad()', source)
        self.assertIn('torch.float32', source)
        self.assertIn('num_refinement_stage == 1', source)


class BudgetTests(unittest.TestCase):
    def test_actual_job_parser_accepts_large_finite_limits_and_rejects_unbounded(self):
        memory = 96*1024**3
        swap = [str(memory)]
        def contents(path, *args, **kwargs):
            if str(path) == "/proc/self/cgroup":
                return "0::/slurm/uid_1000/job_123/step_batch/task_0\n"
            if path.name == "memory.max":
                return str(memory)
            if path.name == "memory.swap.max":
                return swap[0]
            raise AssertionError(str(path))
        fs = SimpleNamespace(f_blocks=1000000000, f_frsize=4096)
        with patch.object(Path, "read_text", contents), \
             patch.object(accounting.subprocess, "check_output", return_value="tmpfs\n"), \
             patch.object(accounting.os, "statvfs", return_value=fs):
            value = accounting.temporary_mount("/dev/shm", "123")
            self.assertEqual(value["reserve_bytes"], 2*memory)
            swap[0] = "max"
            with self.assertRaises(ValueError):
                accounting.temporary_mount("/dev/shm", "123")
            with self.assertRaises(ValueError):
                accounting.temporary_mount("/dev/shm", "124")

    def test_96g_memory_and_swap_not_pilot_cap(self):
        mount = dict(path="/dev/shm", capacity_bytes=1_000_000_000_000,
                     job_limits={"memory.max": 96*1024**3, "memory.swap.max": 96*1024**3},
                     reserve_bytes=192*1024**3)
        plan = accounting.plan(33_841_741_824, 200_000_000, mount)
        self.assertLess(plan["planned_total_bytes"], 300_000_000_000)
        self.assertGreater(mount["reserve_bytes"], 40_000_000_000)
        with self.assertRaises(ValueError):
            accounting.plan(64_000_000_000, 200_000_000, mount)

    def test_incremental_accounting_no_global_walk_in_samples(self):
        with tempfile.TemporaryDirectory(prefix="e73-budget-") as tmp:
            root = Path(tmp).resolve()
            out = root / "e7-bulk-fixture"
            out.mkdir()
            mount = dict(path="/dev/shm", device=1, host="synthetic", capacity_bytes=1000000,
                         job="1", job_limits={"memory.max": 1000000, "memory.swap.max": 0},
                         reserve_bytes=1000000)
            with patch.dict(os.environ, E73_AUDIT_OK="yes", E73_OTHER_NEW_UPPER_BYTES="0",
                            SLURM_JOB_ID="1"), \
                 patch.object(accounting, "temporary_mount", return_value=mount):
                fake_fs = SimpleNamespace(f_favail=100000000, f_bavail=1000000000, f_frsize=4096)
                with patch.object(accounting.os, "statvfs", return_value=fake_fs):
                    guard = accounting.Guard(out, "infer", bulk.e7, p.save_atomic)
                    dest = out / "attempts/infer/token/attempt"
                    dest.mkdir(parents=True)
                    (dest / "bytes").write_bytes(b"x"*1000)
                    with patch.object(guard, "persistent", side_effect=AssertionError("global walk")):
                        guard.sample([dest], force=True)
                        guard.completed(dest)
                        for _ in range(3):
                            guard.sample(force=True)
                    with self.assertRaises(ValueError):
                        guard.completed(dest)
                    guard.finish()
                    accounting.validate(guard.report(), bulk.e7, "infer")
                    with self.assertRaisesRegex(ValueError, "Ledger changed"):
                        accounting.validate(guard.report(), bulk.e7, "score")
                    self.assertEqual(guard.report()["cleanup"]["residual_bytes"], 0)
                    self.assertFalse(guard.tmp.exists())


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="e73-queue-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.context = fm.fixture(self.root)
        self.context["adapter"] = dict(schema=bulk.SCHEMA, synthetic=True)
        self.out = self.root / "e7-bulk-fixture"
        self.out.mkdir()
        for episode in self.context["episodes"]:
            fixtures.inference(self.out, self.context, episode["point"]["token"])
        self.guard = FakeGuard(self.out)
        self.addCleanup(self.guard.finish)

    def coordinate(self, indices, factory_fn=factory):
        with patch.object(bulk.e7, "E5", self.root / "package"):
            return bulk.coordinate(self.out, self.context, {}, PIN, {},
                                   {"reference_path": str(fixtures.REF)}, indices, 4,
                                   self.guard, factory=(p, old, factory_fn), stagger=0)

    def test_real_dynamic_processes_514_calls_and_verified_resume(self):
        result = self.coordinate(list(range(12)))
        self.assertEqual(len(result), 12)
        self.assertGreaterEqual(len({r["pid"] for r in result}), 2)
        with patch.object(bulk, "COUNT", 12):
            report = bulk.report(self.out, self.context, PIN, p)
        self.assertEqual((report["unique_pairs"], report["calls"]), (3072, 6168))
        self.assertEqual(report["safety_atol"], 0)
        before = {f.name: f.read_bytes() for f in (self.out / "accepted/score").glob("*.json")}
        indices = [i for i, episode in enumerate(self.context["episodes"])
                   if bulk.check_score(self.out, episode, PIN, self.context, p) is None]
        self.assertEqual(indices, [])
        self.assertEqual(self.coordinate(indices), [])
        self.assertEqual(before, {f.name: f.read_bytes() for f in (self.out / "accepted/score").glob("*.json")})
        token = self.context["episodes"][0]["point"]["token"]
        dest = p.accepted(self.out, "score", token, PIN)
        with (dest / "calls.jsonl").open("ab") as stream:
            stream.write(b"{}\n")
        with self.assertRaises(ValueError):
            bulk.check_score(self.out, self.context["episodes"][0], PIN, self.context, p)

    def test_worker_failure_reaps_and_keeps_unaccepted_attempt_for_resume(self):
        with self.assertRaises(ValueError):
            self.coordinate(list(range(4)), failing_factory)
        for episode in self.context["episodes"][:4]:
            self.assertIsNone(p.accepted(self.out, "score", episode["point"]["token"], PIN))
        self.assertFalse(any(c.is_alive() for c in bulk.multiprocessing.active_children()))
        # A failed attempt is not a cache/result to trust; start a fresh private tmpfs.
        self.guard.finish()
        self.guard = FakeGuard(self.out)
        self.coordinate(list(range(4)))
        for episode in self.context["episodes"][:4]:
            self.assertIsNotNone(bulk.check_score(self.out, episode, PIN, self.context, p))


class EntryTests(unittest.TestCase):
    def test_normal_infer_score_verify_and_sealed_no_mutation(self):
        with tempfile.TemporaryDirectory(prefix="e73-entry-") as tmp:
            root = Path(tmp).resolve()
            context = fm.fixture(root)
            out = root / "e7-bulk-fixture"
            out.mkdir()
            control = {"schema": bulk.SCHEMA, "groups": {"remaining": []}}
            runtime = dict(request=dict(environment=dict(observed=dict(packages={}))))
            ref = fixtures.REF
            manifest = dict(schema=bulk.SCHEMA, revision="synthetic", reference_path=str(ref))
            def git(path, *args):
                if args == ("rev-parse", "--show-toplevel"):
                    return str(path)
                if args == ("rev-parse", "HEAD"):
                    return "synthetic"
                return ""
            def infer(out, context, runtime, pin, expected, observed):
                for episode in context["episodes"]:
                    token = episode["point"]["token"]
                    dest = p.transaction(out, "infer", token, pin)
                    p.contract.save(dest / "export.json", context["pools"][token])
                    settings = dict(seed=42, dtype="float32", batch_size=1,
                        teacher_sha256=p.a8.TEACHER_SHA, input_mode="current", gradients_enabled=False,
                        tf32=False, cudnn_benchmark=False, gpu=dict(name="synthetic A100"),
                        checkpoint_sha256=p.gpu.pre.WEIGHTS, vocabulary_key=p.a8.TEACHER_KEY,
                        input_frame=token)
                    p.contract.save(dest / "inference.json", settings)
                    observed.commit(out, "infer", token, dest, pin)
            real_coordinate = bulk.coordinate
            def coordinate(out, full, runtime, pin, expected, manifest, indices, workers, guard):
                return real_coordinate(out, full, runtime, pin, expected, manifest, indices,
                                       4, guard, factory=(p, old, factory), stagger=0)
            env = dict(E73_REV="synthetic", E7_REFERENCE=str(ref), SLURM_JOB_ID="1",
                       SLURM_CPUS_PER_TASK="64")
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, env))
                stack.enter_context(patch.object(tempfile, "tempdir", tempfile.tempdir))
                stack.enter_context(patch.object(bulk, "guard_runtime"))
                stack.enter_context(patch.object(bulk.e7, "git", side_effect=git))
                stack.enter_context(patch.object(bulk.e7, "reference", return_value=(p, old)))
                stack.enter_context(patch.object(bulk, "contexts", return_value=(context, control, runtime, context, control)))
                stack.enter_context(patch.object(bulk, "identity", return_value=manifest))
                stack.enter_context(patch.object(bulk, "source_fence"))
                stack.enter_context(patch.object(bulk, "sealed_pilot"))
                stack.enter_context(patch.object(bulk.e7, "runtime_pins", return_value={}))
                stack.enter_context(patch.object(bulk.e7, "infer", side_effect=infer))
                stack.enter_context(patch.object(p.gpu, "photo_pins"))
                stack.enter_context(patch.object(p.cpu, "source_pins", return_value={}))
                stack.enter_context(patch.object(p.cpu, "loaded_sources"))
                stack.enter_context(patch.object(p.cpu, "map_pins", return_value={}))
                stack.enter_context(patch.object(bulk.e7, "cpu_context", side_effect=lambda *a:
                    dict(context, adapter=dict(synthetic=True))))
                stack.enter_context(patch.object(bulk.e7, "E5", root / "package"))
                stack.enter_context(patch.object(accounting, "Guard", FakeGuard))
                stack.enter_context(patch.object(accounting, "validate"))
                stack.enter_context(patch.object(bulk, "coordinate", side_effect=coordinate))
                stack.enter_context(patch.object(bulk, "COUNT", 12))
                stack.enter_context(patch.object(bulk.resource, "setrlimit"))
                argv = stack.enter_context(patch.object(sys, "argv", ["run.py", "infer", str(out)]))
                bulk.main()
                self.assertTrue((out / "gpu_complete.json").is_file())
                self.assertFalse((out / "accepted/score").exists())
                with self.assertRaises(ValueError):
                    bulk.main()
                sys.argv[1] = "score"
                # External GPU acceptance is mandatory, wrong/missing pins stop.
                with self.assertRaises(ValueError):
                    bulk.main()
                os.environ["E73_GPU_SHA256"] = bulk.e7.digest(out / "gpu_complete.json")
                bulk.main()
                self.assertTrue((out / "verified.json").is_file())
                before = {p.relative_to(out): (p.read_bytes(), p.stat().st_mtime_ns)
                          for p in out.rglob("*") if p.is_file()}
                with self.assertRaises(ValueError):
                    bulk.main()
                sys.argv[1] = "verify"
                os.environ["E73_EXPECT_VERIFIED_SHA256"] = bulk.e7.digest(out / "verified.json")
                bulk.main()
                after = {p.relative_to(out): (p.read_bytes(), p.stat().st_mtime_ns)
                         for p in out.rglob("*") if p.is_file()}
                self.assertEqual(before, after)
                token = context["episodes"][0]["point"]["token"]
                pin = bulk.e7.digest(out / "manifest.json")
                score = p.accepted(out, "score", token, pin)
                with (score / "calls.jsonl").open("ab") as stream:
                    stream.write(b"{}\n")
                with self.assertRaises(ValueError):
                    bulk.main()


if __name__ == "__main__":
    unittest.main()
