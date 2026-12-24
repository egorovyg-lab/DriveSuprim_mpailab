"""Local synthetic engineering evidence; no NAVSIM, CUDA, data or network."""
import ast
import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot as e7


def helpers():
    """Source-only export. Never create/check out a sibling worktree."""
    existing = os.environ.get("E7_TEST_REF")
    if existing:
        return Path(existing), None
    temp = tempfile.TemporaryDirectory(prefix="e7-synthetic-source-")
    dest = Path(temp.name).resolve()
    repo = HERE.parents[2]
    prefix = "scripts/drivememdyn/data_astra/"
    names = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "--name-only",
         e7.REF_REV + ":" + prefix.rstrip("/")], text=True).splitlines()
    for name in names:
        if name.endswith(".py"):
            raw = subprocess.check_output(["git", "-C", str(repo), "show",
                                           e7.REF_REV + ":" + prefix + name])
            (dest / name).write_bytes(raw)
    os.environ["E7_TEST_REF"] = str(dest)
    return dest, temp


REF, SOURCE_TEMP = helpers()
sys.path.insert(0, str(REF))
p = importlib.import_module("a9_pilot")
old = importlib.import_module("a9_pilot_cpu")
fixture_module = importlib.import_module("test_a9_pilot")
PIN = "a" * 64


def inference(out, context, token):
    dest = p.transaction(out, "infer", token, PIN)
    p.contract.save(dest / "export.json", context["pools"][token])
    p.contract.save(dest / "inference.json", dict(
        seed=42, dtype="float32", batch_size=1, teacher_sha256=p.a8.TEACHER_SHA,
        input_mode="current", gradients_enabled=False, tf32=False, cudnn_benchmark=False,
        gpu=dict(name="synthetic A100"), checkpoint_sha256=p.gpu.pre.WEIGHTS,
        vocabulary_key=p.a8.TEACHER_KEY, input_frame=token))
    p.commit(out, "infer", token, dest, PIN)
    return dest


def partition(root, out, number, interrupt=False):
    context = p.contract.read_json(root / "fixture.json")
    for e in context["episodes"][number::4]:
        token = e["point"]["token"]
        pool = context["pools"][token]
        inf = p.accepted(out, "infer", token, PIN)
        done = p.accepted(out, "score", token, PIN)
        model_id = p.cpu.digest(inf / "inference.json")
        log_pin = context["log_sha256"][e["point"]["log"] + ".pkl"]
        if done is not None:
            p.verify_score(done, e, pool, log_pin, model_id)
            continue
        dest = p.transaction(out, "score", token, PIN)
        p.contract.save(dest / "scoring_adapter.json", {"synthetic": True})
        calls = [0]
        def probe(data, poses):
            calls[0] += 1
            if interrupt and calls[0] == 17:
                raise KeyboardInterrupt("synthetic interrupt")
            return fixture_module.probe(data, poses)
        p.score_episode(dest, root / "package", context, e, pool,
                        fixture_module.build, probe, model_id)
        p.commit(out, "score", token, dest, PIN)


def selection_fixture():
    histories, frames, groups = {}, {}, {}
    for n in range(20):
        token = "%016x" % (200000 + n)
        e = fixture_module.projection(token, n)
        h = e["history"]
        histories[token] = h
        frames.update((f["token"], f) for f in e["frames"])
        groups[h["session_id"]] = dict(origin="training_history" if n < 8 else "unknown",
                                       role="candidate_only", count=1)
    return histories, frames, dict(groups=groups)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.h, self.f, self.a = selection_fixture()

    def select(self):
        return e7.select(self.h, self.f, self.a, set(), p.a8)

    def test_deterministic_12_groups_4_8_without_outcomes(self):
        chosen, controls = self.select()
        self.assertEqual(len(chosen), 12)
        self.assertEqual(len({c["group"] for c in controls}), 12)
        self.assertEqual([c["origin"] for c in controls].count("training_history"), 4)
        self.assertEqual([c["origin"] for c in controls].count("unknown"), 8)
        self.h = dict(reversed(list(self.h.items())))
        self.a["groups"] = dict(reversed(list(self.a["groups"].items())))
        self.assertEqual((chosen, controls), self.select())
        self.assertNotIn("origin", chosen[0]["history"])
        self.assertNotIn("role", chosen[0]["frames"][-1])

    def test_role_exclusion_count_and_insufficient_groups_stop(self):
        sid = next(iter(self.a["groups"]))
        for field, value in (("role", "bank"), ("count", 2), ("origin", "query")):
            original = self.a["groups"][sid][field]
            self.a["groups"][sid][field] = value
            with self.assertRaises(ValueError):
                self.select()
            self.a["groups"][sid][field] = original
        with self.assertRaises(ValueError):
            e7.select(self.h, self.f, self.a, {next(iter(self.h))}, p.a8)
        self.a["groups"] = {s: g for s, g in self.a["groups"].items()
                            if g["origin"] == "unknown"}
        with self.assertRaises(ValueError):
            self.select()

    def test_future_or_status_or_history_corruption_stop(self):
        token = next(iter(self.h))
        original = copy.deepcopy(self.h[token])
        self.h[token]["future"] = [1]
        with self.assertRaises(ValueError):
            self.select()
        self.h[token] = original
        f = self.f[self.h[token]["frame_ids"][-1]]
        f["ego_dynamic_state"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.select()
        f["ego_dynamic_state"][0] = 0.
        f["timestamp_us"] -= 500000
        with self.assertRaises(ValueError):
            self.select()

    def test_python39_syntax_and_no_offline_gpu_reads(self):
        for path in HERE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        # A guard against accidentally adding CPU contexts to the GPU function.
        import inspect
        gpu_source = inspect.getsource(e7.infer)
        self.assertNotIn("offline_only", gpu_source)
        self.assertNotIn("package_context", gpu_source)
        self.assertNotIn("verify_old_ids", gpu_source)


class Transactions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="e7-transactions-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.context = fixture_module.fixture(self.root)
        self.out = self.root / "output"
        self.out.mkdir()
        for e in self.context["episodes"]:
            inference(self.out, self.context, e["point"]["token"])
        self.context["adapter"] = {"synthetic": True}

    def test_four_real_processes_full_3072_6168_verify_and_reuse(self):
        original = subprocess.Popen
        calls = []
        def spawn(command, **kwargs):
            number = command[-1]
            calls.append(number)
            return original([sys.executable, "-B", str(HERE / "test_pilot.py"),
                             "--worker", str(self.root), str(self.out), number], **kwargs)
        with patch.object(e7.subprocess, "Popen", side_effect=spawn):
            e7.spawn(self.out)
        self.assertEqual(calls, ["0", "1", "2", "3"])
        report = e7.verify_scores(self.out, self.context, PIN, p)
        self.assertEqual((report["episodes"], report["unique_pairs"], report["calls"]), (12, 3072, 6168))
        pids = {r["worker"]["pid"] for r in report["summary"]}
        self.assertEqual(len(pids), 4)
        markers = {x.name: x.read_bytes() for x in (self.out / "accepted/score").glob("*.json")}
        with patch.object(fixture_module, "build", side_effect=AssertionError("must reuse")), \
             patch.object(fixture_module, "probe", side_effect=AssertionError("must not score")):
            for n in range(4):
                partition(self.root, self.out, n)
        self.assertEqual(markers, {x.name: x.read_bytes() for x in
                                   (self.out / "accepted/score").glob("*.json")})
        token = self.context["episodes"][0]["point"]["token"]
        score = p.accepted(self.out, "score", token, PIN)
        with (score / "calls.jsonl").open("ab") as stream:
            stream.write(b"{}\n")
        with self.assertRaises(ValueError):
            e7.verify_scores(self.out, self.context, PIN, p)

    def test_interruption_unaccepted_attempt_and_resume(self):
        with self.assertRaises(KeyboardInterrupt):
            partition(self.root, self.out, 0, interrupt=True)
        token = self.context["episodes"][0]["point"]["token"]
        self.assertIsNone(p.accepted(self.out, "score", token, PIN))
        partition(self.root, self.out, 0)
        self.assertIsNotNone(p.accepted(self.out, "score", token, PIN))
        self.assertEqual(len(list((self.out / "attempts/score" / token).iterdir())), 2)

    def test_absolute_ids_baseline_safety_repeat_and_ttc_stop(self):
        pool = copy.deepcopy(next(iter(self.context["pools"].values())))
        good = dict.fromkeys(p.contract.METRICS, 1.)
        scores = dict(baseline=good, baseline_repeat=good,
                      forward={str(i): dict(good) for i in pool["candidate_ids"]},
                      reverse={str(i): dict(good) for i in pool["candidate_ids"]})
        result = p.validate_scores(pool, scores)
        self.assertEqual(result["safety_atol"], 0)
        key = str(pool["candidate_ids"][0])
        scores["reverse"][key]["ego_progress"] -= 1e-4
        with self.assertRaises(ValueError):
            p.validate_scores(pool, scores)
        scores["reverse"][key]["ego_progress"] = 1.
        scores["baseline_repeat"] = dict(good, ego_progress=0.9)
        with self.assertRaises(ValueError):
            p.validate_scores(pool, scores)
        scores["baseline_repeat"] = dict(good)
        scores["forward"][key][p.contract.SAFETY[0]] -= 1e-12
        scores["reverse"][key][p.contract.SAFETY[0]] -= 1e-12
        self.assertFalse(p.validate_scores(pool, scores)["admissible"][0])
        pool["candidate_ids"][0] = pool["candidate_ids"][1]
        with self.assertRaises(ValueError):
            p.validate_pool(pool, pool["token"])
        pool = copy.deepcopy(next(iter(self.context["pools"].values())))
        pool["final_traj"] = pool["trajectories"][0]
        with self.assertRaises(ValueError):
            p.validate_pool(pool, pool["token"])
        pool = copy.deepcopy(next(iter(self.context["pools"].values())))
        pool["trajectories"][0] = pool["trajectories"][0][:-1]
        with self.assertRaises(ValueError):
            p.validate_pool(pool, pool["token"])
        raw = dict(settings=dict(stopped_speed_threshold="5e-03", human_penalty_filter=True))
        self.assertEqual(old.effective_protocol(raw)["settings"]["stopped_speed_threshold"], 0.005)
        self.assertEqual(raw["settings"]["stopped_speed_threshold"], "5e-03")
        raw["settings"]["stopped_speed_threshold"] = 0.005
        with self.assertRaises(ValueError):
            old.effective_protocol(raw)

    def test_disk_includes_tmp_and_failed_attempts_and_budget_stop(self):
        tmp = self.out / "worker-private/tmp"
        tmp.mkdir(parents=True)
        (tmp / "temporary").write_bytes(b"x" * 1000)
        before, _ = e7.bytes_used(self.out)
        (tmp / "temporary2").write_bytes(b"x" * 10000)
        after, _ = e7.bytes_used(self.out)
        self.assertGreater(after, before)
        with patch.object(e7, "RUNTIME", self.root), \
             patch.object(e7.budget, "admit", return_value={
                 "existing_persistent_bytes": -e7.budget.PERSISTENT_BOUND,
                 "tmpfs": e7.budget.tmpfs("/dev/shm")}):
            # Root fixture output isn't e7-*; create a counted private path.
            counted = self.root / "e7-pilot"
            counted.mkdir()
            with patch.object(e7.budget, "create_phase", return_value=(counted, {})):
                guard = e7.DiskGuard(counted, 0)
            with self.assertRaisesRegex(ValueError, "persistent envelope exceeded"):
                guard.sample()

    def test_wrong_marker_pin_and_manifest_change_stop(self):
        token = self.context["episodes"][0]["point"]["token"]
        with self.assertRaises(ValueError):
            p.accepted(self.out, "infer", token, "b" * 64)
        value = {"schema": e7.SCHEMA, "revision": "synthetic"}
        p.bound_manifest(self.out, value, create=True)
        with self.assertRaises(ValueError):
            p.bound_manifest(self.out, dict(value, revision="changed"))


class PhaseTests(unittest.TestCase):
    def test_normal_entry_control_then_gpu_cpu_gate_without_models(self):
        with tempfile.TemporaryDirectory(prefix="e7-entry-") as tmp:
            root = Path(tmp).resolve()
            context = fixture_module.fixture(root)
            out = root / "e7-run"
            out.mkdir(mode=0o700)
            global_lock = root / "e7-phase.lock"
            global_lock.touch()
            control = {"schema": e7.SCHEMA, "selection": "synthetic IDs only"}
            manifest = dict(schema=e7.SCHEMA, revision="synthetic", control=control, reference_path=str(REF))
            runtime = dict(request=dict(environment=dict(observed=dict(packages={}))))
            def fake_git(path, *args):
                if args == ("rev-parse", "--show-toplevel"):
                    return str(path)
                if args == ("rev-parse", "HEAD"):
                    return e7.REF_REV if path == REF else "synthetic"
                return ""
            real_stat = Path.stat
            def private_stat(path, *args, **kwargs):
                result = real_stat(path, *args, **kwargs)
                # DrvFS does not implement chmod; this is a synthetic entry
                # test, NOT evidence of POSIX permission enforcement on WSL.
                if path == out:
                    values = {k: getattr(result, k) for k in dir(result) if k.startswith("st_")}
                    values["st_mode"] = result.st_mode & ~0o077
                    return SimpleNamespace(**values)
                return result
            class Watchdog:
                def __init__(self, *args):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def sample(self):
                    return 0
                def finish(self, *args):
                    pass
                def report(self):
                    audit = dict(schema="e7-new-data-ledger-v1", other_new_upper_bytes=0,
                                 prior_tmpfs_accounted=True, phase=os.environ.get("E7_PHASE", "prepare"),
                                 concurrent_writers=False, recorded_utc="synthetic", path="/synthetic", sha256="a"*64)
                    cap = dict(ledger=audit, tmpfs=dict(path="/synthetic", device=1, host="synthetic",
                                                       type="tmpfs", capacity_bytes=1),
                               existing_persistent_bytes=0, persistent_phase_bound_bytes=e7.budget.PERSISTENT_BOUND,
                               global_capacity_bound_bytes=e7.budget.E6 + e7.budget.PERSISTENT_BOUND + 1,
                               global_limit_bytes=e7.budget.LIMIT, file_limit_bytes=e7.budget.FILE_LIMIT,
                               max_new_file_names=e7.budget.MAX_FILES, max_new_directories=e7.budget.MAX_DIRS,
                               block_allowance_bytes=e7.budget.BLOCK_ALLOWANCE)
                    return dict(sample_interval_s=0.25, sampled_peak_bytes=0, samples=1,
                                sampled_peak_persistent_bytes=0, sampled_peak_tmpfs_bytes=0,
                                e6_reserved_bytes=e7.budget.E6, other_new_bytes=0,
                                global_limit_bytes=e7.budget.LIMIT, accounting=e7.budget.ACCOUNTING,
                                capacity_bound=cap, final_persistent_bytes=0, final_tmpfs_bytes=0,
                                tmpfs_phase_root="/synthetic/e7-phase-fixture", tmpfs_private_paths={},
                                cleanup=dict(status="removed", residual_bytes=0), error=None)
            env = dict(E7_REV="synthetic", E7_REFERENCE=str(REF), E7_PHASE="prepare",
                       E7_LOCK_FD="9", SLURM_JOB_ID="synthetic", SLURM_CPUS_PER_TASK="1",
                       CUDA_VISIBLE_DEVICES="", **dict.fromkeys(e7.THREADS, "1"))
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, env, clear=True))
                stack.enter_context(patch.object(e7.sys, "version_info", (3, 9)))
                stack.enter_context(patch.object(e7, "RUNTIME", root))
                stack.enter_context(patch.object(e7, "E5", root / "package"))
                stack.enter_context(patch.object(e7, "git", side_effect=fake_git))
                stack.enter_context(patch.object(e7.socket, "gethostname", return_value="synthetic-compute"))
                stack.enter_context(patch.object(e7.os, "fstat", return_value=global_lock.stat()))
                stack.enter_context(patch.object(Path, "stat", private_stat))
                stack.enter_context(patch.object(e7.resource, "setrlimit"))
                stack.enter_context(patch.object(e7, "reference", return_value=(p, old)))
                stack.enter_context(patch.object(e7, "causal_context", return_value=(context, control, runtime)))
                stack.enter_context(patch.object(e7, "identity", return_value=manifest))
                stack.enter_context(patch.object(e7, "DiskGuard", Watchdog))
                stack.enter_context(patch.object(e7.budget, "ledger", return_value={"other_new_upper_bytes": 0}))
                stack.enter_context(patch.object(e7.budget, "private", return_value=(root, {})))
                stack.enter_context(patch.object(e7, "runtime_pins", return_value={}))
                stack.enter_context(patch.object(tempfile, "tempdir", tempfile.tempdir))
                old_ids = stack.enter_context(patch.object(e7, "verify_old_ids"))
                stack.enter_context(patch.object(e7.sys, "argv", ["pilot.py", "prepare", str(out)]))
                e7.main()
                old_ids.assert_called_once_with(control)
                old_ids.reset_mock()
                # CPU scoring cannot start before all committed GPU exports.
                e7.sys.argv = ["pilot.py", "score", str(out)]
                os.environ["SLURM_CPUS_PER_TASK"] = "4"
                with patch.object(e7, "spawn") as children:
                    with self.assertRaises(ValueError):
                        e7.main()
                    children.assert_not_called()
                old_ids.reset_mock()
                def fake_infer(out, context, runtime, pin, expected, pilot):
                    for e in context["episodes"]:
                        token = e["point"]["token"]
                        dest = p.transaction(out, "infer", token, pin)
                        # Reuse the synthetic settings, but bind actual main manifest.
                        temporary = root / "synthetic-infer"
                        temporary.mkdir(exist_ok=True)
                        src = inference(temporary, context, token)
                        for name in ("export.json", "inference.json"):
                            (dest / name).write_bytes((src / name).read_bytes())
                        p.commit(out, "infer", token, dest, pin)
                e7.sys.argv = ["pilot.py", "infer", str(out)]
                os.environ["E7_PHASE"] = "infer"
                os.environ.update(SLURM_CPUS_PER_TASK="1", SLURM_JOB_GPUS="0", CUDA_VISIBLE_DEVICES="0")
                stack.enter_context(patch.object(p.gpu, "runtime_pins", return_value={}))
                stack.enter_context(patch.object(p.gpu, "photo_pins"))
                stack.enter_context(patch.object(e7, "infer", side_effect=fake_infer))
                e7.main()
                old_ids.assert_not_called()  # GPU never opens A9.7 index.
                done = e7.read(out / "gpu_complete.json")
                self.assertEqual(len(done["accepted_markers"]), 12)
                # Completion reject occurs before another model/inference call.
                with patch.object(e7, "infer", side_effect=AssertionError("must not infer")):
                    with self.assertRaises(ValueError):
                        e7.main()
                # Finish the real E7 worker/scoring/verification path. Only
                # unavailable protocol files, source/maps and heavy build/probe
                # are substituted; transactions and score/marker checks are real.
                os.environ.update(SLURM_CPUS_PER_TASK="4", CUDA_VISIBLE_DEVICES="")
                os.environ["E7_PHASE"] = "score"
                os.environ.pop("SLURM_JOB_GPUS")
                full = dict(context, adapter={"synthetic": True})
                stack.enter_context(patch.object(e7, "cpu_context", return_value=full))
                stack.enter_context(patch.object(p.cpu, "source_pins", return_value={}))
                stack.enter_context(patch.object(p.cpu, "map_pins", return_value={}))
                stack.enter_context(patch.object(old, "production_functions",
                                                 return_value=(fixture_module.build, fixture_module.probe)))
                def workers(output):
                    original_args, parent = e7.sys.argv, os.environ["E7_PARENT"]
                    registry = p.registry
                    def worker_registry(output, stage, tokens):
                        if stage == "score":
                            raise AssertionError("worker must not scan siblings' atomic score markers")
                        return registry(output, stage, tokens)
                    try:
                        os.environ["E7_PARENT"] = str(os.getppid())
                        with patch.object(e7.budget, "phase_root", return_value=(root, {}, {})), \
                             patch.object(p, "registry", side_effect=worker_registry), \
                             patch.object(e7.budget, "admit", side_effect=AssertionError("worker admission")), \
                             patch.object(e7.budget, "persistent_snapshot", side_effect=AssertionError("worker strict snapshot")):
                            for number in range(4):
                                e7.sys.argv = ["pilot.py", "worker", str(output), str(number)]
                                e7.main()
                    finally:
                        e7.sys.argv, os.environ["E7_PARENT"] = original_args, parent
                stack.enter_context(patch.object(e7, "spawn", side_effect=workers))
                e7.sys.argv = ["pilot.py", "score", str(out)]
                original_completion = (out / "gpu_complete.json").read_bytes()
                damaged_completion = json.loads(original_completion)
                damaged_completion["elapsed_s"] = -1
                (out / "gpu_complete.json").write_text(json.dumps(damaged_completion))
                with self.assertRaises(ValueError):
                    e7.main()
                (out / "gpu_complete.json").write_bytes(original_completion)
                e7.main()
                seal = e7.digest(out / "verified.json")
                before = {str(f): f.read_bytes() for f in out.rglob("*") if f.is_file()}
                e7.sys.argv = ["pilot.py", "verify", str(out)]
                with self.assertRaises(ValueError):
                    e7.main()
                os.environ["E7_EXPECT_VERIFIED_SHA256"] = "0"*64
                with self.assertRaises(ValueError):
                    e7.main()
                os.environ["E7_EXPECT_VERIFIED_SHA256"] = seal
                e7.main()
                self.assertEqual(before, {str(f): f.read_bytes() for f in out.rglob("*") if f.is_file()})
                original_seal = (out / "verified.json").read_bytes()
                for field, value in (("status", "FAIL"), ("bank_authorized", True)):
                    corrupt = json.loads(original_seal)
                    corrupt[field] = value
                    (out / "verified.json").write_text(json.dumps(corrupt))
                    os.environ["E7_EXPECT_VERIFIED_SHA256"] = e7.digest(out / "verified.json")
                    with self.assertRaises(ValueError):
                        e7.main()
                (out / "verified.json").write_bytes(original_seal)
                os.environ["E7_EXPECT_VERIFIED_SHA256"] = seal
                (out / "unexpected.json").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    e7.main()
                (out / "unexpected.json").unlink()
                (out / "unexpected-directory").mkdir()
                with self.assertRaises(ValueError):
                    e7.main()
                (out / "unexpected-directory").rmdir()
                e7.sys.argv = ["pilot.py", "score", str(out)]
                with self.assertRaises(ValueError):
                    e7.main()
                self.assertEqual(before, {str(f): f.read_bytes() for f in out.rglob("*") if f.is_file()})


if __name__ == "__main__":
    try:
        if len(sys.argv) == 5 and sys.argv[1] == "--worker":
            partition(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        else:
            unittest.main()
    finally:
        if SOURCE_TEMP is not None:
            SOURCE_TEMP.cleanup()
