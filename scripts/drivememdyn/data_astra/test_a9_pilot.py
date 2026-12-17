"""Local synthetic engineering checks only; no data network, NAVSIM or CUDA."""
import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
if os.name == "nt":
    # Windows has no resource module; do not present this as measured RSS.
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
import a9_pilot as pilot
import a9_pilot_cpu as cpu
from a8_contract import read_json, save, METRICS
from catalog_tables import canonical, sha
from test_a8 import projection
from test_a9_gpu_replay import pool


MODEL = "f"*64
PIN = "a"*64


def fixture(root):
    package = root / "package"
    package.mkdir()
    context = dict(files={}, log_sha256={}, episodes=[], pools={})
    for i in range(12):
        token = "%016x" % (90000+i)
        e = projection(token, i)
        e["point"]["cell"] = "city%d/%s" % (i//3, ("left", "forward", "right")[i % 3])
        context["episodes"].append(e)
        p = pool(token)
        p["candidate_ids"] = [8191-j for j in range(256)]
        p["baseline_id"] = p["candidate_ids"][p["selected_local"]]
        context["pools"][token] = p
        name = "offline_only/trainval/" + e["point"]["log"] + ".pkl"
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = ("opaque-not-pickle-" + token).encode()
        path.write_bytes(raw)
        context["files"][name] = dict(size=len(raw), sha256=sha(raw))
        context["log_sha256"][e["point"]["log"] + ".pkl"] = sha(raw)
    save(root / "fixture.json", context)
    return context


def build(dest, row, raw, index):
    require = pilot.require
    require(raw == ("opaque-not-pickle-" + row["token"]).encode(), "Wrong synthetic source")
    require(index == 10, "Wrong index")
    path = dest / "offline_only" / row["log_name"] / row["token"] / "metric_cache.pkl"
    path.parent.mkdir(parents=True)
    data = b"immutable fake cache"
    path.write_bytes(data)
    return path, data, dict(processor_seconds=0., scene_to_disk_seconds=0.)


def probe(data, poses):
    if data != b"immutable fake cache":
        raise ValueError("Cache bytes changed")
    index = round(poses[0][0]*100)
    values = dict.fromkeys(METRICS, 1.)
    values["pdm_score"] = index / 256
    if index % 2:
        values[METRICS[0]] = .5
    return values


def run_partition(root, out, number, interrupted=False):
    context = read_json(root / "fixture.json")
    for e in context["episodes"][number::4]:
        token = e["point"]["token"]
        p = context["pools"][token]
        log_pin = context["log_sha256"][e["point"]["log"] + ".pkl"]
        done = pilot.accepted(out, "score", token, PIN)
        if done is not None:
            pilot.verify_score(done, e, p, log_pin, MODEL)
            continue
        dest = pilot.transaction(out, "score", token, PIN)
        count = [0]
        def partial(data, poses):
            count[0] += 1
            if count[0] == 17:
                raise KeyboardInterrupt("synthetic interrupt")
            return probe(data, poses)
        pilot.score_episode(dest, root / "package", context, e, p, build,
                            partial if interrupted else probe, MODEL)
        pilot.commit(out, "score", token, dest, PIN)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.context = fixture(self.root)
        self.context["adapter"] = {"revision": "synthetic"}
        self.out = self.root / "serial"
        self.out.mkdir()

    def test_coordinator_and_worker_construct_adapter(self):
        raw = dict(settings=dict(stopped_speed_threshold="5e-03", human_penalty_filter=True))
        causal = dict(files={}, episodes=[], photos={},
                      request=dict(environment=dict(observed=dict(packages={}))))
        metadata = {"a8_reference/protocol.json": raw,
                    "control/provenance.json": dict(log_sha256={"log.pkl": PIN})}
        with ExitStack() as stack:
            for module, name, value in (
                    (pilot, "input_context", causal), (pilot.gpu, "runtime_pins", {}),
                    (pilot, "identity", dict(revision="fixed")), (cpu, "binding", PIN),
                    (pilot.cpu, "package_context", dict(files={}, protocol=raw)),
                    (pilot.cpu, "map_pins", {}), (pilot.cpu, "digest", pilot.cpu.PROTOCOL)):
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch.object(pilot.gpu, "read_pinned",
                                             side_effect=lambda root, files, key: metadata[key]))
            for full_verify in (True, False):
                context = cpu.context_and_manifest(self.out, full_verify)[0]
                self.assertEqual(context["log_sha256"], {"log.pkl": PIN})
                adapter = context["adapter"]
                self.assertEqual(adapter["manifest_sha256"], PIN)
                self.assertEqual(adapter["effective_protocol"]["settings"]["stopped_speed_threshold"], 0.005)
                self.assertEqual(context["protocol"]["settings"]["stopped_speed_threshold"], "5e-03")

    def test_ttc_type_and_legacy_binding(self):
        raw = dict(settings=dict(stopped_speed_threshold="5e-03", human_penalty_filter=True))
        fixed = cpu.effective_protocol(raw)
        self.assertEqual(fixed["settings"]["stopped_speed_threshold"], 0.005)
        self.assertEqual(raw["settings"]["stopped_speed_threshold"], "5e-03")
        raw["settings"]["stopped_speed_threshold"] = "5e-02"
        with self.assertRaises(ValueError):
            cpu.effective_protocol(raw)
        out = self.root / cpu.RECOVERY
        out.mkdir()
        helpers = dict.fromkeys(cpu.LEGACY_BLOBS, "new")
        pin = save(out / "manifest.json", dict(revision=cpu.LEGACY, helpers=cpu.LEGACY_BLOBS, seed=42))
        self.assertEqual(cpu.binding(out, dict(revision="new", helpers=helpers, seed=42)), pin)
        with self.assertRaises(ValueError):
            cpu.binding(out, dict(revision="new", helpers=helpers, seed=41))

    def completed(self):
        for n in range(4):
            run_partition(self.root, self.out, n)

    def test_select_twelve_cells_start_boundary_tie_no_a8(self):
        episodes = copy.deepcopy(self.context["episodes"])
        later = copy.deepcopy(episodes[0])
        later["point"].update(token="ffffffffffffffff", index=99)
        tied = copy.deepcopy(episodes[0])
        tied["point"]["token"] = "fffffffffffffffe"
        expected = [e["point"]["token"] for e in pilot.select(episodes)]
        actual = [e["point"]["token"] for e in pilot.select(list(reversed(episodes+[later, tied])))]
        self.assertEqual(expected, actual)
        self.assertEqual(len(actual), 12)
        with self.assertRaises(ValueError):
            pilot.select(episodes + [episodes[0]])
        with self.assertRaises(ValueError):
            pilot.select(episodes[:-1])
        episodes[0]["point"]["token"] = min(pilot.contract.TOKENS)
        with self.assertRaises(ValueError):
            pilot.select(episodes)

    def test_serial_vs_four_actual_processes_12_3072_6168(self):
        self.completed()
        parallel = self.root / "parallel"
        parallel.mkdir()
        real_popen = subprocess.Popen
        calls = []
        def spawn(command, **kwargs):
            n = command[-1]
            calls.append(n)
            return real_popen([sys.executable, "-B", str(Path(__file__).resolve()),
                               "--synthetic", str(self.root), str(parallel), n], **kwargs)
        with patch.object(cpu.subprocess, "Popen", side_effect=spawn):
            self.assertEqual(cpu.launch_workers(parallel), [0]*4)
        self.assertEqual(calls, ["0", "1", "2", "3"])
        links, count = set(), 0
        pids = set()
        for e in self.context["episodes"]:
            token = e["point"]["token"]
            a = pilot.accepted(self.out, "score", token, PIN)
            b = pilot.accepted(parallel, "score", token, PIN)
            self.assertEqual(read_json(a / "scores.json"), read_json(b / "scores.json"))
            self.assertEqual((a / "calls.jsonl").read_bytes(), (b / "calls.jsonl").read_bytes())
            ea, eb = read_json(a / "episode.json"), read_json(b / "episode.json")
            for key in ("oracle", "constrained_oracle", "admissible", "offline", "max_repeat_delta"):
                self.assertEqual(ea[key], eb[key])
            links.update((token, i) for i in self.context["pools"][token]["candidate_ids"])
            count += 514
            pids.add(eb["worker"]["pid"])
        self.assertEqual((len(links), count, len(pids)), (3072, 6168, 4))
        checkpoint = self.root / "fake.ckpt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        # Exercise the final production disk validator, not just worker counters.
        with patch.object(pilot.gpu, "CHECKPOINT", checkpoint):
            for e in self.context["episodes"]:
                token = e["point"]["token"]
                dest = pilot.transaction(parallel, "infer", token, PIN)
                save(dest / "export.json", self.context["pools"][token])
                save(dest / "inference.json", dict(seed=42, dtype="float32", batch_size=1,
                     teacher_sha256=pilot.a8.TEACHER_SHA, input_mode="current",
                     gradients_enabled=False, tf32=False, cudnn_benchmark=False,
                     checkpoint_sha256=pilot.gpu.pre.WEIGHTS,
                     vocabulary_key=pilot.a8.TEACHER_KEY, input_frame=token, gpu=dict(name="synthetic A100")))
                pilot.commit(parallel, "infer", token, dest, PIN)
                score = pilot.accepted(parallel, "score", token, PIN)
                saved_episode = read_json(score / "episode.json")
                saved_episode["model_id"] = pilot.cpu.digest(dest / "inference.json")
                (score / "episode.json").write_bytes(canonical(saved_episode)+b"\n")
                score_marker = parallel / "accepted/score" / (token + ".json")
                m = read_json(score_marker)
                m["artifacts"]["scoring_adapter.json"] = save(score / "scoring_adapter.json", self.context["adapter"])
                m["artifacts"]["episode.json"] = pilot.cpu.digest(score / "episode.json")
                score_marker.write_bytes(canonical(m)+b"\n")
            save(parallel / "cpu_completion.json", dict(invocation_artifacts={}))
            report = cpu.verify_all(parallel, self.context, PIN)
            self.assertEqual((report["episodes"], report["unique_pairs"], report["calls"]), (12, 3072, 6168))

    def test_interruption_resume_reuses_without_rewrite(self):
        run_partition(self.root, self.out, 0)
        markers = {p: p.read_bytes() for p in (self.out / "accepted").rglob("*.json")}
        with self.assertRaises(KeyboardInterrupt):
            run_partition(self.root, self.out, 1, interrupted=True)
        self.assertEqual(len(list((self.out / "accepted/score").glob("*.json"))), 3)
        partial = list((self.out / "attempts/score").rglob("calls.jsonl"))
        self.assertTrue(any(len(p.read_bytes().splitlines()) == 16 for p in partial))
        self.completed()
        self.assertTrue(all(p.read_bytes() == raw for p, raw in markers.items()))
        before = {p: p.read_bytes() for p in (self.out / "accepted").rglob("*.json")}
        self.completed()
        self.assertEqual(before, {p: p.read_bytes() for p in (self.out / "accepted").rglob("*.json")})
        self.assertEqual(len(before), 12)

    def test_corrupt_log_fails_before_build(self):
        e = self.context["episodes"][0]
        name = "offline_only/trainval/" + e["point"]["log"] + ".pkl"
        (self.root / "package" / name).write_bytes(b"bad")
        with patch(__name__ + ".build", side_effect=AssertionError("Must not build")):
            with self.assertRaisesRegex(ValueError, "Changed package"):
                run_partition(self.root, self.out, 0)
        self.assertFalse((self.out / "accepted").exists())

    def test_transaction_corruption_foreign_duplicate_extra(self):
        run_partition(self.root, self.out, 0)
        e = self.context["episodes"][0]
        token = e["point"]["token"]
        dest = pilot.accepted(self.out, "score", token, PIN)
        with self.assertRaisesRegex(ValueError, "Foreign"):
            pilot.accepted(self.out, "score", token, "b"*64)
        with self.assertRaises(FileExistsError):
            pilot.commit(self.out, "score", token, dest, PIN)
        path = dest / "scores.json"
        original = path.read_bytes()
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            pilot.accepted(self.out, "score", token, PIN)
        path.write_bytes(original)
        (dest / "foreign").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "extra"):
            pilot.accepted(self.out, "score", token, PIN)
        pending = self.out / "accepted/score" / (token + ".json.pending-" + "a"*32)
        pending.write_bytes(b"{")
        pilot.registry(self.out, "score", [e["point"]["token"] for e in self.context["episodes"]])
        extra = self.out / "accepted/score/foreign.json"
        extra.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "foreign"):
            pilot.registry(self.out, "score", [e["point"]["token"] for e in self.context["episodes"]])

    def test_semantic_failures_calls_regret_provenance_cache_and_safety(self):
        run_partition(self.root, self.out, 0)
        e = self.context["episodes"][0]
        token = e["point"]["token"]
        dest = pilot.accepted(self.out, "score", token, PIN)
        p = self.context["pools"][token]
        pin = self.context["log_sha256"][e["point"]["log"] + ".pkl"]
        for filename, change in (
                ("calls.jsonl", lambda raw: b"\n".join(raw.splitlines()[:-1])+b"\n"),
                ("episode.json", lambda raw: canonical(dict(json.loads(raw), model_id="wrong"))),
                ("episode.json", lambda raw: canonical(dict(json.loads(raw), oracle={"candidate_id": 0, "regret": 1.}))),
                ("export.json", lambda raw: canonical(dict(json.loads(raw), baseline_id=999)))):
            path = dest / filename
            original = path.read_bytes()
            path.write_bytes(change(original))
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                pilot.verify_score(dest, e, p, pin, MODEL)
            path.write_bytes(original)
        scores = read_json(dest / "scores.json")
        first, alternate, baseline = (str(p["candidate_ids"][i]) for i in (0, 254, 255))
        bad = copy.deepcopy(scores)
        bad["reverse"][first]["pdm_score"] += 1.1e-8
        with self.assertRaises(ValueError):
            pilot.validate_scores(p, bad)
        good = copy.deepcopy(scores)
        good["reverse"][first]["pdm_score"] += .9e-8
        pilot.validate_scores(p, good)
        # No tolerance in the safety constraint, even below repeat tolerance.
        for direction in ("forward", "reverse"):
            scores[direction][alternate][METRICS[0]] = scores[direction][baseline][METRICS[0]] - 1e-12
        result = pilot.validate_scores(p, scores)
        self.assertFalse(result["admissible"][254])

    def test_manifest_no_overwrite_and_unsafe_paths(self):
        value = dict(schema=pilot.SCHEMA)
        pilot.bound_manifest(self.out, value, create=True)
        pilot.bound_manifest(self.out, value)
        with self.assertRaises(ValueError):
            pilot.bound_manifest(self.out, dict(schema="foreign"), create=True)
        for name in ("../escape", "/absolute", "a\\b", "a/../b"):
            with self.assertRaises(ValueError):
                pilot.cpu.relative(name)
        with self.assertRaises(ValueError):
            pilot.transaction(self.out, "score", "../escape", PIN)

    @unittest.skipIf(os.name != "posix", "POSIX flock; also run under local Linux")
    def test_exclusive_locks_and_symlink_refusal(self):
        with cpu.lock(self.out):
            with self.assertRaises(BlockingIOError):
                with cpu.lock(self.out):
                    self.fail("Duplicate coordinator acquired lock")
        # A previous coordinator's worker lock cannot be taken by a replacement.
        with cpu.lock(self.out, "worker-0.lock"):
            with self.assertRaises(BlockingIOError):
                with cpu.lock(self.out, "worker-0.lock"):
                    self.fail("Duplicate worker acquired lock")
        target = self.root / "foreign"
        target.write_bytes(b"untouched")
        (self.out / "unsafe.lock").symlink_to(target)
        with self.assertRaises(ValueError):
            with cpu.lock(self.out, "unsafe.lock"):
                self.fail("Symlink lock accepted")
        self.assertEqual(target.read_bytes(), b"untouched")

    def test_input_context_reads_no_offline_and_selects_only_pending(self):
        package = self.root / "causal"
        package.mkdir()
        files = {}
        histories, frames, cameras, pending = [], [], {}, []
        for i in range(24):
            e = projection("%016x" % (100000+i), i+20)
            city, command = "city%d" % ((i % 12)//3), i % 3
            # Two candidates per cell; selection remains independent of score.
            for f in e["frames"]:
                f["map_name"] = city
                f["driving_command"] = [int(j == command) for j in range(4)]
            histories.append(e["history"])
            frames.extend(e["frames"])
            pending.append(e["point"]["token"])
            for f in e["frames"]:
                for path in f["camera_paths"]:
                    cameras[path] = dict(path=path, size=1, sha256="d"*64)
                    files["inputs/photos/" + path] = dict(size=1, sha256="d"*64)
        def raw(name, data):
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files[name] = dict(size=len(data), sha256=sha(data))
        raw("control/assignment.json", canonical(dict(pending=pending)))
        for name, rows in (("bank_history", histories), ("bank_frames", frames),
                           ("bank_cameras", list(cameras.values()))):
            raw("inputs/a7/" + name + ".jsonl", b"".join(canonical(r)+b"\n" for r in rows))
        base = dict(files=files, request={})
        seen = []
        original = Path.read_bytes
        def guarded(path):
            seen.append(path.relative_to(package).as_posix())
            self.assertFalse(any(s in str(path) for s in ("offline_only", "/scores/", "/metrics/")))
            return original(path)
        with patch.object(pilot.gpu, "input_context", return_value=base), patch.object(Path, "read_bytes", guarded):
            result = pilot.input_context(package)
        self.assertEqual(len(result["episodes"]), 12)
        self.assertEqual({e["point"]["token"] for e in result["episodes"]}, set(pending[:12]))
        self.assertTrue(all(n.startswith(("inputs/a7/", "control/")) for n in seen))

    def test_cpu_normal_entry_score_verify_and_resume(self):
        self.exercise_cpu(False)

    def test_cpu_recover_ten_plus_two(self):
        self.exercise_cpu(True)

    def exercise_cpu(self, recovery):
        checkpoint = self.root / "fake.ckpt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        # Production worker/main wrappers, injected scorer/data dependencies only.
        with ExitStack() as stack:
            stack.enter_context(patch.object(pilot.gpu, "CHECKPOINT", checkpoint))
            stack.enter_context(patch.object(pilot.gpu, "PACKAGE", self.root / "package"))
            stack.enter_context(patch.object(cpu, "guard"))
            stack.enter_context(patch.object(cpu, "lock", side_effect=lambda *a, **k: nullcontext()))
            stack.enter_context(patch.object(cpu, "no_active_workers"))
            stack.enter_context(patch.object(cpu, "context_and_manifest",
                                              return_value=(self.context, PIN, {}, {}, {"pinned": True})))
            stack.enter_context(patch.object(cpu, "production_functions", return_value=(build, probe)))
            stack.enter_context(patch.object(pilot, "identity", return_value={"pinned": True}))
            stack.enter_context(patch.object(pilot.cpu, "source_pins"))
            stack.enter_context(patch.object(pilot.cpu, "loaded_sources", return_value={}))
            stack.enter_context(patch.object(pilot.cpu, "map_pins", return_value={}))
            stack.enter_context(patch.object(pilot.cpu, "package_context", return_value=self.context))
            stack.enter_context(patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "4", "SLURM_JOB_ID": "synthetic"}))
            missing = tuple(e["point"]["token"] for e in self.context["episodes"][4::4])
            if recovery:
                self.out = self.root / cpu.RECOVERY
                self.out.mkdir()
                stack.enter_context(patch.object(cpu, "MISSING", missing))
                os.environ["SLURM_CPUS_PER_TASK"] = "2"
            for e in self.context["episodes"]:
                token = e["point"]["token"]
                dest = pilot.transaction(self.out, "infer", token, PIN)
                save(dest / "export.json", self.context["pools"][token])
                save(dest / "inference.json", dict(seed=42, dtype="float32", batch_size=1,
                     teacher_sha256=pilot.a8.TEACHER_SHA, input_mode="current", gradients_enabled=False,
                     tf32=False, cudnn_benchmark=False, checkpoint_sha256=pilot.gpu.pre.WEIGHTS,
                     vocabulary_key=pilot.a8.TEACHER_KEY, input_frame=token, gpu=dict(name="synthetic A100")))
                pilot.commit(self.out, "infer", token, dest, PIN)
                if recovery and token not in missing:
                    old = pilot.transaction(self.out, "score", token, PIN)
                    pilot.score_episode(old, self.root / "package", self.context, e,
                                        self.context["pools"][token], build, probe,
                                        pilot.cpu.digest(dest / "inference.json"))
                    pilot.commit(self.out, "score", token, old, PIN)
            def workers(out):
                for n in range(cpu.workers_for(out)):
                    cpu.worker(out, n)
            launch = stack.enter_context(patch.object(cpu, "launch_workers", side_effect=workers))
            argv = ["a9_pilot_cpu.py", "score", str(self.out)]
            with patch.object(sys, "argv", argv):
                cpu.main()
            marker = (self.out / "verified.json").read_bytes()
            self.assertEqual(launch.call_count, 1)
            # Resume completed score does no work; verify is read-only for accepted results.
            with patch.object(sys, "argv", argv):
                cpu.main()
            with patch.object(sys, "argv", ["a9_pilot_cpu.py", "verify", str(self.out)]):
                cpu.main()
            self.assertEqual(launch.call_count, 1)
            self.assertEqual((self.out / "verified.json").read_bytes(), marker)
            report = read_json(self.out / "verified.json")
            self.assertEqual((report["episodes"], report["unique_pairs"], report["calls"]), (12, 3072, 6168))
            self.assertEqual(len(report["completion"]["worker_runs"]), 2 if recovery else 4)
            self.assertEqual(len(report["legacy_score_tokens"]), 10 if recovery else 0)

    def test_ast39_and_launch_scope(self):
        folder = Path(__file__).parent
        for name in ("a9_pilot.py", "a9_pilot_gpu.py", "a9_pilot_cpu.py", "test_a9_pilot.py"):
            ast.parse((folder / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        gpu = (folder / "a9_pilot_gpu.py").read_text()
        self.assertNotIn("package_context(", gpu)
        self.assertNotIn("probe(", gpu)
        self.assertIn("frames[-1]", gpu)
        launcher = (folder / "run_a9_pilot_cpu.sbatch").read_text()
        self.assertNotIn("--gres", launcher)
        self.assertIn("--cpus-per-task=4", launcher)
        for name in ("a9_pilot_launch.sh", "run_a9_pilot.sbatch", "run_a9_pilot_cpu.sbatch"):
            self.assertFalse(any(line.endswith("\\") for line in (folder / name).read_text().splitlines()))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--synthetic":
        run_partition(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        unittest.main()
