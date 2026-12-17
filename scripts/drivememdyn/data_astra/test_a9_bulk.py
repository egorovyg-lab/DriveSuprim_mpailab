"""A9.6 synthetic engineering evidence: no CUDA, NAVSIM, cluster or data."""
import ast
import copy
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import a9_bulk as bulk
import a9_bulk_cpu as cpu
import a9_bulk_gpu as gpu
import a9_pilot as pilot
from a8_contract import read_json, save
from catalog_tables import canonical, sha
from test_a9_pilot import fixture, build, probe, PIN


def factory(context, expected):
    return build, probe


def failing_factory(context, expected):
    count = [0]
    def broken(data, poses):
        count[0] += 1
        if count[0] == 17:
            raise RuntimeError("synthetic scorer failure after 16 calls")
        return probe(data, poses)
    return build, broken


def inference(out, context):
    for e in context["episodes"]:
        token = e["point"]["token"]
        dest = pilot.transaction(out, "infer", token, PIN)
        save(dest / "export.json", context["pools"][token])
        save(dest / "inference.json", dict(
            seed=42, dtype="float32", batch_size=1, teacher_sha256=pilot.a8.TEACHER_SHA,
            input_mode="current", gradients_enabled=False, tf32=False, cudnn_benchmark=False,
            checkpoint_sha256=pilot.gpu.pre.WEIGHTS, vocabulary_key=pilot.a8.TEACHER_KEY,
            input_frame=token, gpu=dict(name="synthetic A100")))
        pilot.commit(out, "infer", token, dest, PIN)


class BulkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.context = fixture(self.root)
        self.context["episodes"] = self.context["episodes"][:4]
        self.context["adapter"] = dict(effective_protocol_id=bulk.EFFECTIVE, synthetic=True)
        self.out = self.root / "run"
        self.out.mkdir()

    def test_exact_partition_exclusions_and_order(self):
        a8 = sorted(pilot.contract.TOKENS)
        pending = ["%016x" % (100000+i) for i in range(1176)]
        groups = bulk.partition(a8 + pending, pending, pending[:12])
        self.assertEqual(groups["remaining"], pending[12:])
        self.assertEqual((len(groups["remaining"])*256, len(groups["remaining"])*514),
                         (297984, 598296))
        self.assertEqual(groups, bulk.partition(list(reversed(a8+pending)),
                                               list(reversed(pending)), pending[:12][::-1]))
        for pool, todo, excluded in (
                (a8+pending+[pending[0]], pending, pending[:12]),
                (a8+pending, pending[1:], pending[:12]),
                (a8+pending, pending, [a8[0]]+pending[:11]),
                (a8+pending, pending, [pending[0]]*12),
                (a8+pending, pending, pending[:11])):
            with self.assertRaises(ValueError):
                bulk.partition(pool, todo, excluded)

    def test_historical_glob_does_not_absorb_new_helpers(self):
        context = dict(episodes=[], photos={})
        raw = b"historical helper\n"
        manifest = dict(revision=bulk.old.LEGACY, dirty=False,
                        helpers={"old.py": sha(raw)}, schema=pilot.SCHEMA)
        pin = save(self.out / "manifest.json", manifest)
        current = dict(manifest, revision="new", helpers={"old.py": "new", "a9_bulk.py": "new"})
        with patch.object(pilot.gpu, "git", return_value="old.py\nREADME.md"), \
                patch.object(bulk.subprocess, "check_output", return_value=raw), \
                patch.object(pilot, "identity", return_value=current):
            self.assertEqual(bulk.historical_manifest(self.out, context, dict(manifest_sha256=pin)),
                             manifest)
            bad = copy.deepcopy(manifest)
            bad["helpers"]["old.py"] = "0"*64
            (self.out / "manifest.json").write_bytes(canonical(bad)+b"\n")
            pin = pilot.cpu.digest(self.out / "manifest.json")
            with self.assertRaisesRegex(ValueError, "helper changed"):
                bulk.historical_manifest(self.out, context, dict(manifest_sha256=pin))

    def test_context_projection_never_reads_offline_or_prior_metrics(self):
        package = self.root / "causal"
        package.mkdir()
        episodes = self.context["episodes"]
        histories = [e["history"] for e in episodes]
        frames = [f for e in episodes for f in e["frames"]]
        cameras, files = {}, {}
        for f in frames:
            f["map_name"] = "city"
            f["driving_command"] = [0, 1, 0, 0]
            for path in f["camera_paths"]:
                cameras[path] = dict(path=path, size=1, sha256="d"*64)
                files["inputs/photos/" + path] = dict(size=1, sha256="d"*64)
        groups = dict(pool=[h["token"] for h in histories], remaining=[h["token"] for h in histories],
                      a8=[], pilot=[])
        for name, rows in (("bank_history", histories), ("bank_frames", frames),
                           ("bank_cameras", list(cameras.values()))):
            path = package / "inputs/a7" / (name + ".jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = b"".join(canonical(r)+b"\n" for r in rows)
            path.write_bytes(raw)
            files[path.relative_to(package).as_posix()] = dict(size=len(raw), sha256=sha(raw))
        original = Path.read_bytes
        seen = []
        def guarded(path):
            name = path.relative_to(package).as_posix()
            seen.append(name)
            self.assertTrue(name.startswith("inputs/a7/"))
            return original(path)
        with patch.object(pilot.gpu, "input_context", return_value=dict(files=files)), \
                patch.object(pilot.gpu, "read_pinned", return_value=dict(pool=groups["pool"], pending=[])), \
                patch.object(bulk, "partition", return_value=groups), patch.object(bulk, "COUNT", 4), \
                patch.object(Path, "read_bytes", guarded):
            context = bulk.input_context(package, dict(groups=groups))
        self.assertEqual([e["point"]["token"] for e in context["episodes"]], groups["remaining"])
        self.assertEqual(len(seen), 3)
        self.assertTrue(context["photos"])

    def test_prepare_pins_prior_acceptance_emits_only_id_control(self):
        prior = self.root / "prior"
        prior.mkdir()
        episodes = read_json(self.root / "fixture.json")["episodes"]
        pending = [e["point"]["token"] for e in episodes] + [
            "%016x" % (200000+i) for i in range(1164)]
        raw_protocol = dict(settings=dict(stopped_speed_threshold="5e-03", human_penalty_filter=True))
        effective = sha(canonical(cpu.old.effective_protocol(raw_protocol)) + b"\n")
        report = dict(manifest_sha256=PIN, adapter=dict(effective_protocol_id=effective),
                      accepted_markers={str(i): PIN for i in range(24)},
                      legacy_score_tokens=pending[:10])
        pin = save(prior / "verified.json", report)
        metadata = {"a8_reference/protocol.json": raw_protocol,
                    "control/provenance.json": dict(log_sha256={}),
                    "control/assignment.json": dict(pool=pending+sorted(pilot.contract.TOKENS),
                                                    pending=pending)}
        control_path = self.root / "control.json"
        with patch.object(bulk, "PILOT", prior), patch.object(bulk, "PILOT_SHA", pin), \
                patch.object(bulk, "EFFECTIVE", effective), \
                patch.object(pilot, "input_context", return_value=dict(episodes=episodes, files={})), \
                patch.object(bulk, "historical_manifest") as historical, \
                patch.object(cpu.old, "verify_all", return_value=report) as verify, \
                patch.object(pilot.gpu, "read_pinned", side_effect=lambda r, f, n: metadata[n]):
            control = bulk.prepare(control_path)
            self.assertEqual(len(control["groups"]["remaining"]), 1164)
            self.assertNotIn("accepted_markers", control)
            self.assertNotIn("adapter", control)
            self.assertEqual(bulk.prepare(control_path), control)
            self.assertEqual((historical.call_count, verify.call_count), (2, 2))
            (prior / "verified.json").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Unaccepted"):
                bulk.prepare(control_path)

    def test_context_preparation_once_per_coordinator(self):
        causal = dict(files={}, episodes=[], photos={},
                      request=dict(environment=dict(observed=dict(packages={}))))
        raw = dict(settings=dict(stopped_speed_threshold="5e-03", human_penalty_filter=True))
        adapter = dict(effective_protocol_id=bulk.EFFECTIVE)
        with ExitStack() as stack:
            for obj, name, value in (
                    (bulk, "control_file", {}), (bulk, "input_context", causal),
                    (pilot.cpu, "source_pins", {}), (bulk, "identity", {"fixed": True}),
                    (pilot, "bound_manifest", PIN), (pilot.cpu, "map_pins", {}),
                    (pilot.gpu, "read_pinned", dict(log_sha256={})),
                    (cpu.old, "provenance", adapter)):
                stack.enter_context(patch.object(obj, name, return_value=value))
            verify = stack.enter_context(patch.object(pilot.cpu, "package_context",
                                                      return_value=dict(files={}, protocol=raw)))
            context = cpu.context_and_manifest(self.out)[0]
            self.assertEqual(context["adapter"], adapter)
            self.assertEqual(verify.call_count, 1)

    def test_gpu_normal_entry_reuses_model_path_and_never_scores(self):
        context = dict(self.context, photos={})
        with ExitStack() as stack:
            for obj, name, value in (
                    (gpu, "guard", None), (gpu, "no_active_workers", None),
                    (bulk, "control_file", {}), (bulk, "input_context", context),
                    (pilot.gpu, "runtime_pins", {}), (bulk, "identity", dict(synthetic=True)),
                    (pilot.gpu, "photo_pins", None), (pilot.cpu, "loaded_sources", None),
                    (cpu, "environment", None)):
                stack.enter_context(patch.object(obj, name, return_value=value))
            # Use the real transaction / inference validator, bound to this manifest.
            def export(out, c, expected, pin):
                with patch(__name__ + ".PIN", pin):
                    inference(out, c)
            stack.enter_context(patch.object(gpu.old_gpu, "infer", side_effect=export))
            if os.name != "posix":
                from contextlib import nullcontext
                stack.enter_context(patch.object(gpu, "lock", side_effect=lambda *a: nullcontext()))
            with patch.object(sys, "argv", ["a9_bulk_gpu.py", str(self.out)]):
                gpu.main()
            self.assertEqual(len(list((self.out / "accepted/infer").glob("*.json"))), 4)
            self.assertFalse((self.out / "accepted/score").exists())

    def test_ast39_and_slurm_resources(self):
        source = Path(__file__).parent
        for name in ("a9_bulk.py", "a9_bulk_cpu.py", "a9_bulk_gpu.py", "test_a9_bulk.py"):
            ast.parse((source / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        text = (source / "run_a9_bulk_cpu.sbatch").read_text()
        for line in ("#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=64"):
            self.assertIn(line, text)
        self.assertNotIn("--nodelist", text)
        self.assertNotIn("--gres", text)

    def test_guard_rejects_multinode_excess_cpus_and_gpu_allocation(self):
        baseline = dict(SLURM_JOB_ID="synthetic", SLURM_NNODES="1", SLURM_NTASKS="1",
                        SLURM_CPUS_PER_TASK="64", CUDA_VISIBLE_DEVICES="",
                        SLURM_JOB_GPUS="", SLURM_GPUS="0", SLURM_GPUS_ON_NODE="0",
                        **dict.fromkeys(cpu.old.THREADS, "1"))
        with patch.object(cpu.sys, "version_info", (3, 9)), \
                patch.object(cpu.socket, "gethostname", return_value="arbitrary-compute"):
            for change, message in ((dict(SLURM_NNODES="2"), "one node"),
                                    (dict(SLURM_NTASKS="2"), "one node"),
                                    (dict(SLURM_CPUS_PER_TASK="65"), "64 or 32"),
                                    (dict(SLURM_JOB_GPUS="0"), "cannot hold GPUs"),
                                    (dict(OPENBLAS_NUM_THREADS="2"), "Threads")):
                with patch.dict(os.environ, dict(baseline, **change)):
                    with self.assertRaisesRegex(ValueError, message):
                        cpu.guard(self.out)

    @unittest.skipUnless(os.name == "posix", "Real fork/flock integration: run on local Linux")
    def test_normal_entry_dynamic_processes_resume_verify_and_corruption(self):
        inference(self.out, self.context)
        manifest = dict(fixed=True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(cpu, "guard"))
            stack.enter_context(patch.object(bulk, "COUNT", 4))
            stack.enter_context(patch.object(pilot.gpu, "PACKAGE", self.root / "package"))
            stack.enter_context(patch.object(cpu, "context_and_manifest",
                                             return_value=(self.context, PIN, {}, {}, manifest)))
            stack.enter_context(patch.object(bulk, "identity", return_value=manifest))
            stack.enter_context(patch.object(pilot.cpu, "package_context",
                                             return_value=dict(files=self.context["files"])))
            stack.enter_context(patch.object(pilot.cpu, "source_pins", return_value={}))
            stack.enter_context(patch.object(pilot.cpu, "map_pins", return_value={}))
            stack.enter_context(patch.object(pilot.cpu, "loaded_sources"))
            stack.enter_context(patch.object(cpu.old, "production_functions", factory))
            stack.enter_context(patch.dict(os.environ, SLURM_CPUS_PER_TASK="2", SLURM_JOB_ID="synthetic"))
            for phase in ("score", "score", "verify"):
                with patch.object(sys, "argv", ["a9_bulk_cpu.py", phase, str(self.out)]):
                    cpu.main()
                if phase == "score" and not hasattr(self, "marker"):
                    self.marker = (self.out / "verified.json").read_bytes()
                self.assertEqual((self.out / "verified.json").read_bytes(), self.marker)
            report = read_json(self.out / "verified.json")
            self.assertEqual((report["episodes"], report["unique_pairs"], report["calls"]),
                             (4, 1024, 2056))
            pids = {r["worker"]["pid"] for r in report["summary"]}
            self.assertEqual(len(pids), 2)
            # A missing/extra accepted token and corrupt bytes are fatal before retry.
            extra = self.out / "accepted/score/foreign.json"
            extra.write_bytes(b"{}")
            with patch.object(sys, "argv", ["a9_bulk_cpu.py", "score", str(self.out)]):
                with self.assertRaisesRegex(ValueError, "foreign"):
                    cpu.main()
            extra.unlink()
            token = self.context["episodes"][0]["point"]["token"]
            dest = pilot.accepted(self.out, "score", token, PIN)
            (dest / "calls.jsonl").write_bytes(b"bad")
            with patch.object(sys, "argv", ["a9_bulk_cpu.py", "score", str(self.out)]):
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    cpu.main()

    @unittest.skipUnless(os.name == "posix", "Real worker failure/resume: run on local Linux")
    def test_worker_failure_partial_attempt_then_resume_no_duplicates(self):
        inference(self.out, self.context)
        with patch.object(pilot.gpu, "PACKAGE", self.root / "package"), \
                patch.object(pilot.cpu, "loaded_sources"):
            with self.assertRaisesRegex(ValueError, "Worker failed"):
                cpu.coordinate(self.out, self.context, PIN, {}, [0, 1], 2,
                               factory=failing_factory, stagger=0)
            self.assertFalse((self.out / "accepted/score").exists())
            partial = list((self.out / "attempts/score").rglob("calls.jsonl"))
            self.assertTrue(any(len(p.read_bytes().splitlines()) == 16 for p in partial))
            reports = cpu.coordinate(self.out, self.context, PIN, {}, [0, 1], 2,
                                     factory=factory, stagger=0)
            self.assertEqual(len(reports), 2)
            markers = list((self.out / "accepted/score").glob("*.json"))
            self.assertEqual(len(markers), 2)
            before = {p: p.read_bytes() for p in markers}
            self.assertEqual(cpu.coordinate(self.out, self.context, PIN, {}, [], 2), [])
            self.assertTrue(all(p.read_bytes() == raw for p, raw in before.items()))
            with self.assertRaises(ValueError):
                cpu.coordinate(self.out, self.context, PIN, {}, [0, 0], 2)


if __name__ == "__main__":
    unittest.main()
