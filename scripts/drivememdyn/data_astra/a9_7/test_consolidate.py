"""Synthetic engineering evidence. No network, cluster, scorer or monkeypatch."""
import ast
import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import consolidate as c
from a8_contract import METRICS, save
from test_a9_gpu_replay import pool


def fixture(root):
    a8 = sorted(c.pilot.contract.TOKENS)
    generated = ["%016x" % (10000+i) for i in range(1174)]
    pilots = list(c.old.MISSING) + generated[:10]
    groups = c.bulk.partition(sorted(a8+pilots+generated[10:]),
                              sorted(pilots+generated[10:]), sorted(pilots))
    rows = []
    for origin in ("a8", "pilot", "remaining"):
        for i, token in enumerate(groups[origin]):
            protocol = "legacy" if origin == "a8" or (
                origin == "pilot" and token not in c.old.MISSING) else "fixed"
            r = (0, .05, .1, .2, .25)[i % 5]
            result = dict(baseline_metrics=dict(pdm_score=.5),
                          oracle=dict(regret=r, candidate_id=0),
                          constrained_oracle=dict(regret=r/2, candidate_id=1),
                          offline=[dict(pdm_score=.5+r), dict(pdm_score=.5+r/2)]
                                  + [dict(pdm_score=.5)]*254,
                          max_repeat_delta=0.)
            rows.append(c.record(token, dict(query_authorized=False),
                                 dict(candidate_ids=list(range(256))), result,
                                 "city%d/%s" % (i % 4, ("left", "forward", "right")[i % 3]),
                                 origin, protocol, {}))
    source = root / "opaque-source"
    source.write_bytes(b"synthetic immutable evidence")
    refs = {}
    c.reference(refs, source)
    return rows, groups, refs


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_normal_pipeline_fixture(self):
        data = fixture(self.root)
        out = self.root / "output"
        out.mkdir()
        log = io.StringIO()
        with redirect_stdout(log):
            marker = c.run(out, dict(synthetic=True, exit_status=0), lambda: data)
        self.assertEqual(marker["counts"]["logical_calls"], 606520)
        self.assertEqual(marker["counts"]["unique_pairs"], 302080)
        self.assertEqual(marker["counts"]["protocols"], dict(legacy=14, fixed=1166))
        self.assertFalse(marker["query_authorized"])
        self.assertIn("A9.7 PASS: 1180 / 302080 / 606520", log.getvalue())
        self.assertIn("NOT a memory effect", log.getvalue())
        for name, pin in marker["artifacts"].items():
            self.assertEqual(c.pilot.cpu.digest(out / name), pin)
        report = c.pilot.contract.read_json(out / "report.json")
        index = c.pilot.contract.read_json(out / "index.json")
        self.assertEqual(c.summarize(index["rows"]), report["statistics"])
        before = c.pilot.cpu.digest(out / "verified.json")
        with self.assertRaises((FileExistsError, ValueError)):
            c.run(out, {}, lambda: data)
        self.assertEqual(c.pilot.cpu.digest(out / "verified.json"), before)

    def test_thresholds_are_strict_and_pp(self):
        result = c.describe([0., 5., 10., 20., 25.], True)
        self.assertEqual([result["strictly_greater_pp"][str(t)]["count"]
                          for t in (0, 5, 10, 20)], [4, 3, 2, 1])
        self.assertEqual(result["zero"], dict(count=1, fraction=.2))
        self.assertEqual((result["mean"], result["median"], result["max"]), (12., 10., 25.))
        rows, _, _ = fixture(self.root)
        summary = c.summarize(rows)
        self.assertEqual(summary["all"]["scores_pp"]["baseline"]["mean"], 50.)
        for r in rows:
            self.assertEqual(r["R_minus_R_safe"], r["R"]-r["R_safe"])

    def test_coverage_duplicates_and_provenance(self):
        rows, groups, _ = fixture(self.root)
        c.coverage(rows, groups)
        variants = []
        bad = copy.deepcopy(rows)
        bad[-1] = copy.deepcopy(bad[-2])
        variants.append(bad)
        bad = copy.deepcopy(rows)
        bad[-1]["absolute_ids"][-1] = bad[-1]["absolute_ids"][0]
        variants.append(bad)
        bad = copy.deepcopy(rows)
        bad[0]["origin"] = "remaining"
        variants.append(bad)
        bad = copy.deepcopy(rows)
        legacy = next(r for r in bad if r["protocol"] == "legacy")
        fixed = next(r for r in bad if r["protocol"] == "fixed")
        legacy["protocol"], fixed["protocol"] = "fixed", "legacy"
        variants.append(bad)
        for bad in variants:
            with self.assertRaises(ValueError):
                c.coverage(bad, groups)
        with self.assertRaises(ValueError):
            c.coverage(rows[:-1], groups)

    def test_corruption_stops_before_marker(self):
        rows, groups, refs = fixture(self.root)
        Path(next(iter(refs))).write_bytes(b"damaged")
        out = self.root / "output"
        out.mkdir()
        with self.assertRaises(ValueError):
            c.run(out, {}, lambda: (rows, groups, refs))
        self.assertFalse((out / "verified.json").exists())
        with self.assertRaises(ValueError):
            c.reference({}, Path(next(iter(refs))), "0"*64)

    def test_pinned_marker_sha_and_authorization(self):
        path = self.root / "verified.json"
        save(path, dict(query_authorized=False))
        pin = c.pilot.cpu.digest(path)
        c.pinned_report(path, pin)
        path.write_bytes(c.canonical(dict(query_authorized=True))+b"\n")
        with self.assertRaises(ValueError):
            c.pinned_report(path, pin)
        with self.assertRaises(ValueError):
            c.pinned_report(path, c.pilot.cpu.digest(path))

    def test_historical_manifest_and_launcher_reconstruction(self):
        # Real local Git objects; no HEAD override, patched globals or filesystem writes.
        helpers = c.historical_files(c.REVISION)
        self.assertNotIn("consolidate.py", helpers)
        self.assertEqual(len(c.historical_files(c.REVISION, True)), 3)
        context = dict(episodes=[], photos={})
        value = c.identity(context, c.REVISION, helpers)
        value.update(schema=c.bulk.SCHEMA,
                     selection_rule="sorted pool minus A8 IDs minus accepted A9.5 IDs",
                     control_sha256=c.CONTROL_SHA, effective_protocol_id=c.bulk.EFFECTIVE,
                     launchers=c.historical_files(c.REVISION, True))
        out = self.root / "historical"
        out.mkdir()
        (out / "manifest.json").write_bytes(c.canonical(value)+b"\n")
        report = dict(manifest_sha256=c.pilot.cpu.digest(out / "manifest.json"))
        self.assertEqual(c.bind_historical(out, context, report, c.REVISION, True), value)
        value["launchers"]["run_a9_bulk.sbatch"] = "0"*64
        (out / "manifest.json").write_bytes(c.canonical(value)+b"\n")
        report["manifest_sha256"] = c.pilot.cpu.digest(out / "manifest.json")
        with self.assertRaises(ValueError):
            c.bind_historical(out, context, report, c.REVISION, True)
        self.assertTrue(c.source_inventory())
        self.assertIn("a9_pilot_cpu.py", c.historical_files(c.old.LEGACY))

    def test_real_disk_validator_fixture_and_corruptions(self):
        """Existing verifier consumes an actual 514-call accepted transaction."""
        token, pin = "%016x" % 10000, "a"*64
        out = self.root / "saved"
        out.mkdir()
        p = pool(token)
        scores = dict(baseline=dict.fromkeys(METRICS, .5),
                      baseline_repeat=dict.fromkeys(METRICS, .5),
                      forward={str(i): dict.fromkeys(METRICS, .5) for i in p["candidate_ids"]},
                      reverse={str(i): dict.fromkeys(METRICS, .5) for i in p["candidate_ids"]})
        result = c.pilot.validate_scores(p, scores)
        repeat = copy.deepcopy(scores)
        repeat["baseline_repeat"]["pdm_score"] += 5e-9
        self.assertGreater(c.with_repeat(result, p, repeat)["max_repeat_delta"], 0.)
        with self.assertRaises(ValueError):
            c.record(token, dict(query_authorized=True), p, result,
                     "city/left", "pilot", "legacy", {})
        request = dict(point=dict(token=token, log="log", time_us=5, cell="city/left"),
                       history=dict(session_id="session"))
        dest = c.pilot.transaction(out, "score", token, pin)
        cache = dest / "offline_only/cache"
        cache.parent.mkdir()
        cache.write_bytes(b"opaque cache; never unpickled")
        e = dict(p, **result, log_name="log", session_id="session", timestamp_us=5,
                 map_name="city", log_sha256="b"*64, protocol_id=c.pilot.cpu.PROTOCOL,
                 scope=c.pilot.cpu.SCOPE, query_authorized=False, model_id="c"*64,
                 cache_path="offline_only/cache", cache_sha256=c.pilot.cpu.digest(cache),
                 worker={}, elapsed_s=0., timings={})
        for name, value in (("export.json", p), ("scores.json", scores), ("episode.json", e)):
            save(dest / name, value)
        calls = c.pilot.calls_expected(p, scores)
        (dest / "calls.jsonl").write_bytes(b"".join(c.canonical(row)+b"\n" for row in calls))
        check = lambda: c.pilot.verify_score(dest, request, p, "b"*64, "c"*64)
        self.assertEqual(check()["calls"], 514)
        c.pilot.commit(out, "score", token, dest, pin)
        self.assertEqual(c.pilot.accepted(out, "score", token, pin), dest)
        # Saved transaction -> existing semantic validator -> complete synthetic
        # bank index -> atomic marker, through the same run() used by main().
        rows, groups, refs = fixture(self.root)
        files = {}
        marker_path = out / "accepted/score" / (token + ".json")
        files["score_marker"] = c.reference(refs, marker_path)
        marker = c.pilot.contract.read_json(marker_path)
        for name, digest in marker["artifacts"].items():
            files[name] = c.reference(refs, dest / name, digest)
        index = next(i for i, row in enumerate(rows) if row["token"] == token)
        rows[index] = c.record(token, e, p, c.with_repeat(result, p, scores),
                               "city/left", "pilot", "legacy", files)
        consolidated = self.root / "consolidated"
        consolidated.mkdir()
        with redirect_stdout(io.StringIO()):
            c.run(consolidated, dict(synthetic=True), lambda: (rows, groups, refs))
        self.assertTrue((consolidated / "verified.json").is_file())
        e["log_sha256"] = "0"*64
        (dest / "episode.json").write_bytes(c.canonical(e)+b"\n")
        with self.assertRaises(ValueError):
            check()
        with self.assertRaises(ValueError):
            c.pilot.accepted(out, "score", token, pin)
        e["log_sha256"] = "b"*64
        (dest / "episode.json").write_bytes(c.canonical(e)+b"\n")
        calls[-1]["absolute_id"] = -1
        (dest / "calls.jsonl").write_bytes(b"".join(c.canonical(row)+b"\n" for row in calls))
        with self.assertRaises(ValueError):
            check()

    def test_cpu_allocation_guards(self):
        env = dict.fromkeys(c.THREADS, "1")
        env.update(SLURM_JOB_ID="synthetic", SLURM_NNODES="1", SLURM_NTASKS="1",
                   SLURM_CPUS_PER_TASK="1", CUDA_VISIBLE_DEVICES="")
        c.allocation(env, "compute.example", (3, 9, 23))
        for key, value in (("SLURM_CPUS_PER_TASK", "2"), ("SLURM_NNODES", "2"),
                           ("SLURM_NTASKS", "2"), ("CUDA_VISIBLE_DEVICES", "0"),
                           ("SLURM_JOB_GPUS", "0"), ("SLURM_GPUS", "1"),
                           ("OMP_NUM_THREADS", "2"), ("SLURM_STEP_GPUS", "0")):
            with self.assertRaises(ValueError):
                c.allocation(dict(env, **{key: value}), "compute", (3, 9))
        with self.assertRaises(ValueError):
            c.allocation(env, "slurm-master01.example", (3, 9))
        with self.assertRaises(ValueError):
            c.allocation(env, "compute", (3, 10))

    def test_ast_python39_and_no_execution_apis(self):
        for path in c.HERE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
        tree = ast.parse((c.HERE / "consolidate.py").read_text(encoding="utf-8"))
        calls = {node.func.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertFalse(calls & {"score_episode", "production_functions", "coordinate", "load", "loads"})
        shell = (c.HERE / "run_a9_7.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --cpus-per-task=1", shell)
        self.assertNotIn("#SBATCH --nodelist", shell)
        self.assertNotIn("#SBATCH --gres", shell)


if __name__ == "__main__":
    unittest.main()
