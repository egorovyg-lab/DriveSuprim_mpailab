"""Local synthetic engineering tests, not evidence about the real bank."""
import ast
import copy
import hashlib
import io
import itertools
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import diagnose as d


def fixture(token="23d78015952f5f06", origin="a8", protocol="legacy"):
    ids = list(range(255, -1, -1))  # deliberately not an ID-rank order
    selection = [10., 10., 9., 9., 9., 9.] + [8.]*250
    plans = [[[0., 0., 0.]]*40]*256
    pool = dict(token=token, candidate_ids=ids, selection_scores=selection,
                selected_local=0, baseline_id=ids[0], trajectories=plans, final_traj=plans[0])
    forward = {}
    for i, absolute in enumerate(ids):
        m = {k: 1. for k in d.METRICS}
        m["pdm_score"] = (.5, .9, .9, .8, .5, .4)[i] if i < 6 else .5
        if i in (1, 2):
            m[d.SAFETY[0]] = 0.
        if i == 2:
            m[d.SAFETY[1]] = 0.
        forward[str(absolute)] = m
    metrics = [forward[str(i)] for i in ids]
    allowed = [i not in (1, 2) for i in range(256)]
    scores = dict(forward=forward, reverse=copy.deepcopy(forward),
                  baseline=forward[str(ids[0])], baseline_repeat=forward[str(ids[0])])
    oracle = dict(candidate_id=ids[1], regret=.9-.5)
    safe = dict(candidate_id=ids[3], regret=.8-.5)
    episode = dict(pool, offline=metrics, admissible=allowed, oracle=oracle,
                   constrained_oracle=safe, baseline_metrics=scores["baseline"],
                   safety=list(d.SAFETY), safety_atol=0, repeat_atol=1e-8, max_repeat_delta=0.,
                   query_authorized=False, scope="engineering_smoke_not_scientific_protocol",
                   protocol_id=d.PROTOCOL, model_id="b"*64, log_name="session_001_002",
                   session_id="session", timestamp_us=123, map_name="city", log_sha256="a"*64)
    if origin == "a8":
        episode["schema"] = "drivememdyn.a8.engineering.v1"
    else:
        episode["adapter"] = dict(effective_protocol_id=d.EFFECTIVE)
    row = dict(token=token, absolute_ids=ids, origin=origin, protocol=protocol,
               baseline=.5, oracle=.9, safe_oracle=.8, R=.9-.5, R_safe=.8-.5,
               R_minus_R_safe=(.9-.5)-(.8-.5), max_repeat_delta=0.,
               map="city", command="forward", files={})
    return row, pool, scores, episode


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(path, d.canonical(value))
    return d.digest(path)


def full_index_rows():
    tokens = sorted(d.A8) + sorted(d.RECOVERED) + ["%016x" % (10000+i) for i in range(1174)]
    groups = dict(a8=sorted(d.A8), pilot=sorted(tokens[4:16]), remaining=sorted(tokens[16:]),
                  pool=sorted(tokens))
    rows = []
    for origin in ("a8", "pilot", "remaining"):
        for token in groups[origin]:
            row = fixture(token, origin)[0]
            row["protocol"] = "legacy" if origin == "a8" or (
                origin == "pilot" and token not in d.RECOVERED) else "fixed"
            rows.append(row)
    return rows, groups


def assignment_fixture(root, index):
    rows, groups = full_index_rows()
    sources = {}
    def store(path, value):
        pin = put(path, value)
        sources[str(path)] = pin
        return pin
    manifests, pins, roots = {}, {}, {}
    markers = {}
    for origin in ("a8", "pilot", "remaining"):
        roots[origin] = root / origin
        if origin == "a8":
            markers[origin] = dict(query_authorized=False, artifacts={})
        else:
            manifests[origin] = dict(query_authorized=False,
                episodes=[dict(point=dict(token=t)) for t in groups[origin]])
            manifest_pin = store(roots[origin] / "manifest.json", manifests[origin])
            markers[origin] = dict(query_authorized=False, manifest_sha256=manifest_pin)
        pins[origin] = store(roots[origin] / "verified.json", markers[origin])
    control_pin = store(roots["remaining"] / "control.json", dict(
        query_authorized=False, effective_protocol_id=d.EFFECTIVE,
        pilot_verified_sha256=pins["pilot"],
        pilot_manifest_sha256=markers["pilot"]["manifest_sha256"], groups=groups))
    store(root / "package/control/assignment.json", dict(
        query_authorized=False, pool=groups["pool"], pilot=groups["a8"],
        pending=sorted(set(groups["pool"])-d.A8)))
    index.update(rows=rows, sources=sources,
                 provenance=dict(raw_protocol_id=d.PROTOCOL, fixed_effective_protocol_id=d.EFFECTIVE,
                     **{k: dict(root=str(roots[k]), verified_sha256=pins[k]) for k in roots}))
    index["provenance"]["remaining"]["control_sha256"] = control_pin
    return groups, sources, pins, control_pin


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_exact_thresholds_and_joint_counts(self):
        for value, expected in ((0, "0"), (.001, "(0,50)"), (49.999, "(0,50)"),
                                (50, "[50,80)"), (80, "[80,90)"), (90, "[90,95)"),
                                (95, "[95,100)"), (100, "100")):
            self.assertEqual(d.baseline_bin(value), expected)
        for value, expected in ((0, "0"), (.01, "(0,5]"), (5, "(0,5]"),
                                (5.0001, "(5,10]"), (10, "(5,10]"),
                                (20, "(10,20]"), (20.001, ">20")):
            self.assertEqual(d.regret_bin(value), expected)
        original = d.diagnose(*fixture())
        rows = [dict(original, token=str(i), baseline_pp=b, R_pp=r)
                for i, (b, r) in enumerate(zip((0, 49, 50, 80, 90, 95, 100),
                                               (0, 5, 10, 20, 21, 0, 0)))]
        report = d.summarize(rows)
        self.assertEqual(len(report["joint_baseline_regret"]), 35)
        self.assertEqual(sum(r["count"] for r in report["joint_baseline_regret"]), 7)
        self.assertAlmostEqual(sum(r["share_total_R"] for r in report["joint_baseline_regret"]), 1.)
        self.assertEqual([report["all"]["R_strictly_greater_pp"][str(t)]["count"]
                          for t in (0, 5, 10, 20)], [4, 3, 2, 1])
        self.assertFalse(report["independent_groups"]["available"])

    def test_safety_forward_ids_not_probe_and_saved_corruption(self):
        data = fixture()
        out = d.diagnose(*data)
        self.assertEqual(out["component_failure_counts"][d.SAFETY[0]], 2)
        self.assertEqual(out["component_failure_counts"][d.SAFETY[1]], 1)
        self.assertEqual(out["joint_failure_counts"], {"00000": 254, "10000": 1, "11000": 1})
        self.assertEqual(out["admissible_count"], 254)
        self.assertEqual(out["better_count"], 3)
        self.assertEqual(out["safe_better_count"], 1)
        self.assertFalse(out["oracle_ids_equal"])
        self.assertEqual(len(out["oracle_maximizer_ids"]), 2)
        self.assertEqual(out["inadmissible_oracle_maximizers"], 2)
        # A standalone repeat differs within tolerance: comparison must still use forward ID.
        row, pool, scores, episode = copy.deepcopy(data)
        scores["baseline"] = copy.deepcopy(scores["baseline"])
        scores["baseline"][d.SAFETY[0]] -= 1e-9
        scores["baseline_repeat"] = copy.deepcopy(scores["baseline"])
        episode["baseline_metrics"] = scores["baseline"]
        row["max_repeat_delta"] = 1. - scores["baseline"][d.SAFETY[0]]
        out = d.diagnose(row, pool, scores, episode)
        self.assertEqual(out["baseline_forward_metrics"][d.SAFETY[0]], 1.)
        for key in ("admissible", "oracle", "constrained_oracle", "offline"):
            bad = copy.deepcopy(data)
            if key == "admissible":
                bad[3][key][1] = True
            elif key == "offline":
                bad[3][key][0]["pdm_score"] = .1
            else:
                bad[3][key]["candidate_id"] = 0
            with self.assertRaises(ValueError, msg=key):
                d.diagnose(*bad)

    def test_rank_is_by_scores_and_boundary_ties(self):
        out = d.diagnose(*fixture())
        ordinary, safe = out["ordinary_rank"], out["safe_rank"]
        self.assertEqual(ordinary["maximizers"], [1, 2])
        self.assertEqual(ordinary["strictly_better_baseline"], [1, 2])
        self.assertEqual(safe["maximizers"], [3, 6])
        self.assertEqual(ordinary["topk"]["1"]["correction"], dict(possible=True, guaranteed=False))
        self.assertEqual(safe["topk"]["1"]["correction"], dict(possible=False, guaranteed=False))
        self.assertEqual(ordinary["topk"]["1"]["available_gain_pp"],
                         dict(possible=40., guaranteed=0.))
        self.assertTrue(safe["topk"]["5"]["correction"]["possible"])
        self.assertFalse(safe["topk"]["5"]["correction"]["guaranteed"])
        self.assertTrue(safe["topk"]["10"]["correction"]["guaranteed"])
        self.assertEqual(ordinary["topk"]["256"]["boundary_slots"], 250)
        self.assertFalse(ordinary["topk"]["256"]["split_boundary"])

    def test_boundary_bounds_exhaustive(self):
        # All 720 boundary permutations: exact possible/guaranteed gain and coverage.
        selection = [10.]*6 + [0.]*250
        pdm = [.5, .9, .8, .6, .2, .5] + [.5]*250
        allowed = [True, False, True, True, True, True] + [True]*250
        result = d.ranking(selection, pdm, allowed, .5)
        for k in (1, 5):
            gains, corrections, oracles = [], [], []
            for order in itertools.permutations(range(6)):
                chosen = order[:k]
                gains.append(100*max([pdm[i]-.5 for i in chosen if allowed[i]]+[0.]))
                corrections.append(any(allowed[i] and pdm[i] > .5 for i in chosen))
                oracles.append(2 in chosen)
            saved = result["topk"][str(k)]
            self.assertEqual(saved["available_gain_pp"], dict(guaranteed=min(gains), possible=max(gains)))
            self.assertEqual(saved["correction"], dict(guaranteed=all(corrections), possible=any(corrections)))
            self.assertEqual(saved["oracle"], dict(guaranteed=all(oracles), possible=any(oracles)))
        self.assertEqual(result["maximizers"], [1, 6])
        self.assertEqual(result["strictly_better_baseline"], [1, 5])

    def test_zero_regret_never_correction_and_zero_total(self):
        out = d.diagnose(*fixture())
        ranking = d.ranking([1.]*256, [.5]*256, [True]*256, .5)
        self.assertIsNone(ranking["strictly_better_baseline"])
        self.assertEqual(ranking["maximizers"], [1, 1])
        for item in ranking["topk"].values():
            self.assertEqual(item["oracle"], dict(guaranteed=True, possible=True))
            self.assertEqual(item["correction"], dict(guaranteed=False, possible=False))
            self.assertEqual(item["available_gain_pp"], dict(guaranteed=0., possible=0.))
        zero = dict(out, R_pp=0., R_safe_pp=0., ordinary_rank=ranking, safe_rank=ranking)
        report = d.summarize([zero])
        self.assertTrue(all(c["share_total_R"] is None for c in report["joint_baseline_regret"]))
        self.assertIsNone(report["rank_topk"]["safe"]["1"]["correction_coverage"]["possible"]["fraction_correctable"])

    def test_mixed_schemas(self):
        a8 = fixture()
        pilot = fixture("000000000000aaaa", "pilot", "legacy")
        recovered = fixture(next(iter(d.RECOVERED)), "pilot", "fixed")
        remaining = fixture("000000000000bbbb", "remaining", "fixed")
        for data in (a8, pilot, recovered, remaining):
            out = d.diagnose(*data)
            self.assertEqual(out["admissible_count"], 254)
            self.assertEqual(out["protocol"], data[0]["protocol"])
        for mutate in ("token", "ids", "scores", "repeat", "query", "selection"):
            bad = copy.deepcopy(a8)
            if mutate == "token":
                bad[1]["token"] = "bad"
            elif mutate == "ids":
                bad[1]["candidate_ids"][-1] = bad[1]["candidate_ids"][0]
            elif mutate == "scores":
                del bad[2]["forward"]["0"]
            elif mutate == "repeat":
                bad[2]["reverse"]["0"]["pdm_score"] = 0.
            elif mutate == "query":
                bad[3]["query_authorized"] = True
            else:
                bad[1]["selection_scores"][0] = float("nan")
            with self.assertRaises(ValueError, msg=mutate):
                d.diagnose(*bad)

    def test_a97_authentication_and_corruption(self):
        rows, _ = full_index_rows()
        counts = dict(episodes=1180, unique_pairs=302080, logical_calls=606520,
                      origins=dict(a8=4, pilot=12, remaining=1164),
                      protocols=dict(legacy=14, fixed=1166))
        common = dict(schema="a9.7-offline-bank-v1", scope=d.SCOPE, query_authorized=False, counts=counts)
        index = dict(common, rows=rows, sources={})
        report = dict(common, statistics=d.a97_statistics(rows))
        artifacts = {name: put(self.root/name, value) for name, value in (
            ("index.json", index), ("report.json", report),
            ("execution.json", dict(dirty=False, exit_status=0, inference=False,
                                     scoring=False, query_authorized=False)))}
        d.save(self.root/"summary.txt", b"synthetic\n")
        artifacts["summary.txt"] = d.digest(self.root/"summary.txt")
        pin = put(self.root/"verified.json", dict(common, status="PASS", artifacts=artifacts))
        reader, result = d.authenticate(self.root, pin)
        self.assertEqual(result, index)
        self.assertEqual(len(reader.used), 5)
        (self.root/"report.json").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            d.authenticate(self.root, pin)
        with self.assertRaises(ValueError):
            d.authenticate(self.root, "0"*64)
        with self.assertRaises(ValueError):
            d.decode(b'{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            d.decode(b'{"a":NaN}')

    def test_full_assignment_1180_and_provenance(self):
        index = {}
        groups, sources, pins, control_pin = assignment_fixture(self.root, index)
        reader = d.Reader(sources)
        got = d.check_assignment(index, reader, pins, control_pin)
        self.assertEqual(got[0], groups)
        self.assertEqual(sum(len(r["absolute_ids"]) for r in index["rows"]), 302080)
        self.assertEqual(CounterProtocol(index["rows"]), {"legacy": 14, "fixed": 1166})
        changed = copy.deepcopy(index)
        changed["provenance"]["fixed_effective_protocol_id"] = "0"*64
        with self.assertRaises(ValueError):
            d.check_assignment(changed, reader, pins, control_pin)
        changed = copy.deepcopy(index)
        changed["provenance"]["remaining"]["verified_sha256"] = pins["pilot"]
        with self.assertRaises(ValueError):
            d.check_assignment(changed, reader, pins, control_pin)

    def test_reference_binding_a8_and_transactions(self):
        for number, origin in enumerate(("a8", "pilot", "remaining")):
            root = self.root / str(number)
            row, pool, scores, episode = fixture()
            token = row["token"]
            row["origin"] = origin
            reader = d.Reader({})
            markers = {origin: dict(artifacts={}, accepted_markers={}, manifest_sha256="c"*64)}
            def ref(path, value):
                pin = put(path, value)
                reader.sources[str(path)] = pin
                return dict(path=str(path), sha256=pin)
            if origin == "a8":
                markers[origin]["artifacts"]["inference.json"] = episode["model_id"]
                for kind, folder, data in (("export", "exports", pool), ("scores", "scores", scores),
                                           ("episode", "episodes", episode)):
                    short = folder+"/"+token+".json"
                    row["files"][kind] = ref(root/short, data)
                    markers[origin]["artifacts"][short] = row["files"][kind]["sha256"]
            else:
                settings = dict(synthetic=True)
                episode["model_id"] = hashlib.sha256(d.canonical(settings)).hexdigest()
                for stage in ("infer", "score"):
                    attempt = "attempts/"+stage+"/"+token+"/"+"d"*32
                    artifacts = {}
                    values = {"export.json": pool, "inference.json": settings} if stage == "infer" else {
                        "export.json": pool, "scores.json": scores, "episode.json": episode}
                    for name, value in values.items():
                        row["files"][stage+"/"+name] = ref(root/attempt/name, value)
                        artifacts[name] = row["files"][stage+"/"+name]["sha256"]
                    marker = dict(stage=stage, token=token, manifest_sha256="c"*64,
                                  attempt=attempt, artifacts=artifacts)
                    row["files"][stage+"_marker"] = ref(root/"accepted"/stage/(token+".json"), marker)
                    markers[origin]["accepted_markers"][stage+"/"+token] = row["files"][stage+"_marker"]["sha256"]
            self.assertEqual(d.row_inputs(row, reader, {origin: root}, markers), [pool, scores, episode])
            reader.recheck()
            target = Path(next(iter(reader.used)))
            target.write_bytes(b"corruption")
            with self.assertRaises(ValueError):
                d.row_inputs(row, reader, {origin: root}, markers)

    def test_publication_final_marker_and_no_replace(self):
        reader = d.Reader({})
        reader.identity = dict(root="synthetic", verified_sha256="0"*64)
        rows = [d.diagnose(*fixture())]
        out = self.root / "output"
        out.mkdir()
        with redirect_stdout(io.StringIO()):
            marker = d.publish(out, rows, reader, dict(episodes=1, unique_pairs=256),
                               dict(synthetic=True, exit_status=0))
        for name, pin in marker["artifacts"].items():
            self.assertEqual(d.digest(out/name), pin)
        before = d.digest(out/"verified.json")
        with self.assertRaises(FileExistsError):
            d.publish(out, rows, reader, {}, {})
        self.assertEqual(d.digest(out/"verified.json"), before)
        source = self.root/"input.json"
        pin = put(source, dict(ok=True))
        reader = d.Reader({str(source): pin})
        reader.identity = dict(root="synthetic", verified_sha256="0"*64)
        reader.json(source)
        source.write_bytes(b"changed")
        failed = self.root/"failed"
        failed.mkdir()
        with self.assertRaises(ValueError):
            d.publish(failed, rows, reader, {}, {})
        self.assertFalse((failed/"verified.json").exists())

    def test_atomic_marker_and_metric_invariants(self):
        path = self.root/"verified.json"
        d.save_marker(path, dict(status="PASS"))
        with self.assertRaises(FileExistsError):
            d.save_marker(path, dict(status="OTHER"))
        self.assertEqual(d.decode(path.read_bytes()), dict(status="PASS"))
        self.assertFalse((self.root/".verified.pending.json").exists())
        # A safety failure exactly at equality is allowed; strict less is not.
        data = fixture()
        out = d.diagnose(*data)
        self.assertTrue(out["admissible"][0])
        for value in (float("nan"), -1., 1.0001, True):
            m = {k: 1. for k in d.METRICS}
            m["pdm_score"] = value
            with self.assertRaises(ValueError):
                d.metrics(m)
        # Baseline=0 and R=100, with full baseline component reporting.
        row, pool, scores, episode = fixture()
        baseid = str(pool["baseline_id"])
        scores["forward"][baseid]["pdm_score"] = 0.
        scores["reverse"][baseid]["pdm_score"] = 0.
        scores["forward"][str(pool["candidate_ids"][1])]["pdm_score"] = 1.
        scores["reverse"][str(pool["candidate_ids"][1])]["pdm_score"] = 1.
        episode["oracle"]["regret"] = 1.
        episode["constrained_oracle"]["regret"] = .8
        row.update(baseline=0., oracle=1., R=1., R_safe=.8, R_minus_R_safe=1.-.8)
        out = d.diagnose(row, pool, scores, episode)
        report = d.summarize([out])
        self.assertEqual(len(report["baseline_zero"]), 1)
        self.assertEqual(len(report["regret_100"]), 1)
        self.assertEqual(set(report["regret_100"][0]["baseline_forward_metrics"]), set(d.METRICS))

    def test_allocation_and_ast39(self):
        env = dict(SLURM_JOB_ID="123", SLURM_NNODES="1", SLURM_NTASKS="1",
                   SLURM_CPUS_PER_TASK="1", CUDA_VISIBLE_DEVICES="", **{k: "1" for k in d.THREADS})
        d.allocation(env, "compute01", (3, 9))
        for extra in (dict(SLURM_NNODES="2"), dict(SLURM_CPUS_PER_TASK="2"),
                      dict(SLURM_JOB_GPUS="0"), dict(CUDA_VISIBLE_DEVICES="0"),
                      dict(OMP_NUM_THREADS="2")):
            with self.assertRaises(ValueError):
                d.allocation(dict(env, **extra), "compute01", (3, 9))
        with self.assertRaises(ValueError):
            d.allocation(env, "slurm-master01", (3, 9))
        with self.assertRaises(ValueError):
            d.allocation(env, "compute01", (3, 13))
        for path in d.HERE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
        self.assertFalse({"torch", "numpy", "navsim"}.intersection(d.sys.modules))


def CounterProtocol(rows):
    return {p: sum(r["protocol"] == p for r in rows) for p in ("legacy", "fixed")}


if __name__ == "__main__":
    unittest.main()
