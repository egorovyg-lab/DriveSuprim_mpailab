"""Focused synthetic engineering evidence, NOT evidence for T5's research claim."""
import ast
import copy
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import numpy as np

import t5
import t5_eval as ev
import t5_sources as src

TEMP = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp/opencode"
if not TEMP.is_dir():
    TEMP = Path(tempfile.gettempdir())


def temporary():
    return tempfile.TemporaryDirectory(dir=str(TEMP), prefix="t5-synthetic-")


def cpu_functions():
    """Unchanged function ASTs from the accepted helper, no sibling checkout."""
    path = "scripts/drivememdyn/data_astra/h1/cpu_pilot.py"
    raw = src.blob(src.REF, path)
    if src.sha(raw) != "b65cdb249a52dd40fa9db5084ca2cb10f999a31ee5df3b813a5910db7fd887f2":
        raise AssertionError("helper SHA")
    names = {"pair_distances", "fit_scales", "scores", "time_weights"}
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(nodes) != 4:
        raise AssertionError("helper definitions")
    ns = dict(np=np, math=math, require=src.check, WINDOWS=("linear11", "current"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    return types.SimpleNamespace(**{n: ns[n] for n in names})


def fixture():
    def bank(prefix, n, groups, offset):
        centers, frames = [], []
        for i in range(n):
            ids, rows = [], []
            group = prefix + str(i % groups)
            for k in range(11):
                token = "%s%03d%02d" % (prefix, i, k)
                ids.append(token)
                rows.append(len(frames))
                frames.append(dict(token=token, session_id=group, log_name=group + "_log",
                     index=k, timestamp_us=500000*k, driving_command=[0, 1, 0, 0],
                     ego_dynamic_state=[offset+i*(1+k*.1), .2*i-k*.01,
                                        .1*i*(1+k*.05), .02*(i-k)]))
            centers.append(dict(token=ids[-1], prefix=group, command="forward",
                                frame_rows=rows, frame_ids=ids))
        return dict(centers=centers, frames=frames, ego_order=["vx", "vy", "ax", "ay"],
                    temporal_order="oldest_to_current")
    old, new = bank("o", 9, 3, 0), bank("n", 8, 4, 1)
    old_pairs = np.asarray([(i, j) for i in range(9) for j in range(i+1, 9)
                            if old["centers"][i]["prefix"] != old["centers"][j]["prefix"]],
                           dtype=np.int64)
    pairs = np.asarray([(i, j) for i in range(8) for j in range(9)], dtype=np.int64)
    cos = np.asarray([[math.sin((i+1)*(j+1)*(k+1))*.8 for k in range(11)]
                      for i, j in pairs], dtype=np.float32)
    return old, new, old_pairs, pairs, cos


def evaluation_fixture():
    rows = []
    for g in ("a", "b", "c"):
        for y in (1, 0):
            rows.append(dict(token=g+str(y), prefix=g, command="forward", map="m",
                             y=y, R256_pp=21 if y else 20, baseline_pp=95))
    # Current always loses, Recent always wins, Distant always ties.
    scores = dict(Current=[1., 0.]*3, Recent=[0., 1.]*3, Distant=[.5]*6)
    hits = dict(Current=[False, True, False, False, True, True],
                Distant=[True, False, True, False, True, True])
    return rows, scores, hits


def seal_context(scales, cross_n):
    """Full synthetic provenance, using pinned source declarations, no server I/O."""
    contract = src.dependency_contract()
    source = dict(temporal="5"*40, core=src.CORE, reference=src.REF, risk=src.RISK, dirty=False,
                  freeze_revision=src.FREEZE_REV, freeze_sha256=src.FREEZE_SHA,
                  git_dependencies=contract["sources"],
                  sources={"scripts/drivememdyn/temporal/"+name:
                           src.sha((Path(__file__).parent / name).read_bytes())
                           for name in ("t5.py", "t5_sources.py", "t5_eval.py", "test_t5.py", "run_t5.sbatch")})
    recent = dict(root=str(src.RECENT), pins=src.RECENT_PINS, column=0,
                  weights="linear11=(1,...,11)/66",
                  meaning="global cross pairs row indices; never donor IDs",
                  report_reference=src.REPORT_PIN,
                  scales=dict(sv2=1., sa2=1., old_pairs=scales["Current"]["old_pairs"], cross_pairs=cross_n))
    inputs = dict(identity=source, pins=contract["pins"], offline_pins=contract["offline_pins"],
                  roots=contract["roots"], recent=recent, bank_changed=False, query_authorized=False,
                  row_order={k: dict(sha256=src.sha(k.encode()), size=1)
                             for k in ("old_observations", "new_observations", "cross_pairs")})
    return source, inputs, recent


def synthetic_seal(out, centers=None):
    if centers is None:
        old, new, op, pairs, cos = fixture()
        table, ranks, scales, spans = t5.rank_new(cpu_functions(), old, new, op, pairs, cos)
    else:
        new = dict(centers=centers)
        table = [dict(c, pool_n=5, S5_Current=.1, S5_Distant=.2) for c in centers]
        rows = np.arange(len(centers)*5, dtype=np.int64)
        ranks = np.column_stack((rows, rows))
        spans = [(i*5, (i+1)*5) for i in range(len(centers))]
        scales = {m: dict(sv2=1., sa2=1., old_pairs=27, weights=w.tolist()) for m, w in t5.WEIGHTS.items()}
    source, inputs, recent = seal_context(scales, len(ranks))
    return t5.seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent)


def evaluated_files(out, cap, result):
    baseline_pin = src.save(out / "baseline.json", [{"token": "synthetic", "baseline_pp": 95.}])
    offline = dict(baseline_sha256=baseline_pin)
    artifacts = t5.publication_pins(cap, offline)
    artifacts["report.json"] = src.save(
        out / "report.json", dict(result, common_seal_sha256=cap.pin, offline=offline))
    artifacts["summary.json"] = src.save(out / "summary.json", dict(text=ev.summary(result)))
    artifacts["execution.json"] = src.save(out / "execution.json", dict(identity=cap.verify()["identity"]))
    return artifacts


def write_recent_chain(root, table, ranks, scales):
    """Rebuild the ENTIRE synthetic chain, so corruption reaches semantic checks."""
    ident = dict(risk=src.RISK, core=src.CORE, reference=src.REF, dirty=False, sources=src.SOURCE_PINS)
    contract = src.dependency_contract()
    inputs = dict(identity=ident, pins=contract["pins"], offline_pins=contract["offline_pins"])
    np.save(root / "ranks.npy", ranks, allow_pickle=False)
    (root / "scores.json").write_bytes(src.canonical(table))
    (root / "inputs.json").write_bytes(src.canonical(inputs))
    artifacts = {name: src.digest(root / name) for name in ("scores.json", "ranks.npy")}
    (root / "score_seal.json").write_bytes(src.canonical(dict(
        inputs, schema="risk-e94-scores-v1", labels_read=False, scales=scales, artifacts=artifacts)))
    pins = {name: src.digest(root / name) for name in
            ("inputs.json", "scores.json", "ranks.npy", "score_seal.json")}
    (root / "verified.json").write_bytes(src.canonical(dict(schema="risk-e94-v1", status="PASS",
        query_authorized=False, artifacts=dict(pins, **{"report.json": src.REPORT_PIN}))))
    pins["verified.json"] = src.digest(root / "verified.json")
    return pins


class SourcesTests(unittest.TestCase):
    def test_pins_available_and_risk_import_without_outcomes(self):
        self.assertEqual(len(src.pinned_sources()), 17)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("outcome read")):
            legacy, labels = src.risk_modules()
        self.assertEqual(legacy.CORE, src.CORE)
        self.assertEqual(legacy.REF, src.REF)
        self.assertEqual(labels.RUNS[0][2], 12)

    def test_grammar39_all_new_python(self):
        paths = list(Path(__file__).parent.glob("t5*.py")) + [Path(__file__)]
        for path in paths:
            ast.parse(path.read_bytes(), filename=str(path), feature_version=(3, 9))

    def test_json_duplicate_nonfinite_and_no_clobber(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}'):
            with self.assertRaises(ValueError):
                src.decode(raw)
        self.assertEqual(src.canonical([dict(token="b", baseline_pp=95.)]),
                         b'[{"baseline_pp":95.0,"token":"b"}]\n')
        with temporary() as tmp:
            path = Path(tmp).resolve() / "data.json"
            src.save(path, {"a": 1})
            pin = src.digest(path)
            with self.assertRaises(FileExistsError):
                src.save(path, {"a": 2})
            path.write_bytes(b'{"a":2}\n')
            with self.assertRaises(ValueError):
                src.read(path, pin)


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = cpu_functions()

    def test_rank_full_precision_independent_reference(self):
        old, new, op, pairs, cos = fixture()
        table, ranks, scales, spans = t5.rank_new(self.cpu, old, new, op, pairs, cos)
        donor = t5.histories(old).astype(np.float64)
        target = t5.histories(new).astype(np.float64)
        for col, mode in enumerate(t5.WEIGHTS):
            w = t5.WEIGHTS[mode]
            velocity, accel = [], []
            for i, j in op:
                delta = donor[i]-donor[j]
                velocity.append(sum(float(w[k])*sum(float(v)**2 for v in delta[k, :2]) for k in range(11)))
                accel.append(sum(float(w[k])*sum(float(v)**2 for v in delta[k, 2:]) for k in range(11)))
            def median(values):
                values = sorted(values)
                n = len(values)
                return (values[(n-1)//2]+values[n//2])/2
            sv, sa = median(velocity), median(accel)
            self.assertAlmostEqual(scales[mode]["sv2"], sv, places=12)
            self.assertAlmostEqual(scales[mode]["sa2"], sa, places=12)
            for i, (lo, hi) in enumerate(spans):
                values = {}
                for row in range(lo, hi):
                    j = int(pairs[row, 1])
                    delta = target[i]-donor[j]
                    visual = sum(float(w[k])*float(max(-1, min(1, cos[row, k]))) for k in range(11))
                    dyn = sum(float(w[k])*math.exp(-.5*(
                        sum(float(v)**2 for v in delta[k, :2])/sv +
                        sum(float(v)**2 for v in delta[k, 2:])/sa)) for k in range(11))
                    values[row] = .5*(visual+dyn)
                expected = sorted(values, key=lambda row: (-values[row], old["centers"][int(pairs[row, 1])]["token"]))
                self.assertEqual(ranks[lo:hi, col].tolist(), expected)
                self.assertAlmostEqual(table[i]["S5_"+mode], values[expected[4]], places=14)
        self.assertEqual(list(scales), ["Current", "Distant"])
        self.assertEqual(t5.WEIGHTS["Distant"][-1], 11/66)

    def test_even_median_and_zero_scale_stop(self):
        pairs = np.asarray([[0, 1], [1, 2]], dtype=np.int64)
        values = np.asarray([[1.]*11, [3.]*11])
        self.assertEqual(self.cpu.fit_scales(pairs, np.ones(3, dtype=bool),
                         values, values, t5.WEIGHTS["Current"]), (2., 2., 2))
        with self.assertRaises(ValueError):
            self.cpu.fit_scales(pairs, np.ones(3, dtype=bool), values*0, values,
                                t5.WEIGHTS["Current"])

    def test_pair_distances_fp64_before_subtraction(self):
        ego = np.asarray([[[1e8, -1e8, 1e8, -1e8]]*11,
                          [[-1e8, 1e8, -1e8, 1e8]]*11], dtype=np.float32)
        dv, da = self.cpu.pair_distances(ego, np.asarray([[0, 1]], dtype=np.int64))
        self.assertEqual(dv.dtype, np.float64)
        self.assertEqual(float(dv[0, 0]), 8e16)
        self.assertEqual(float(da[0, 0]), 8e16)
        # Unlike +/-1e8, this distinguishes FP32 and FP64 subtraction.
        ego = np.asarray([[[1e8, 0., 1e8, 0.]]*11, [[1., 0., 1., 0.]]*11], dtype=np.float32)
        dv, da = self.cpu.pair_distances(ego, np.asarray([[0, 1]], dtype=np.int64))
        expected = (100000000.-1.)**2
        self.assertEqual(float(dv[0, 0]), expected)
        self.assertEqual(float(da[0, 0]), expected)
        fp32_delta = float(np.float32(1e8)-np.float32(1.))
        self.assertNotEqual(float(dv[0, 0]), fp32_delta**2)

    def test_exact_ties_by_string_token(self):
        old, new, op, pairs, cos = fixture()
        # All donor histories identical to one another; fake helper only to
        # isolate tie handling, not to validate scale fitting.
        fake = types.SimpleNamespace(pair_distances=self.cpu.pair_distances,
              fit_scales=lambda *args: (1., 1., len(op)),
              scores=lambda visual, *args: np.zeros((len(visual), 3)))
        table, ranks, _, spans = t5.rank_new(fake, old, new, op, pairs, cos)
        for lo, hi in spans:
            self.assertEqual(ranks[lo:hi, 0].tolist(), list(range(lo, hi)))
        self.assertTrue(all(r["S5_Current"] == 0 for r in table))

    def test_wrong_pool_order_spaces_duplicate_and_old_pairs(self):
        old, new, op, pairs, cos = fixture()
        for bad in (pairs[::-1].copy(), pairs[:, ::-1].copy(), pairs[:-1],
                    np.vstack((pairs[:-1], pairs[:1]))):
            with self.assertRaises(ValueError):
                t5.pools(old, new, bad, cos[:len(bad)])
        with self.assertRaises(ValueError):
            t5.rank_new(self.cpu, old, new, op[::-1], pairs, cos)
        for bad in (cos.astype(np.float64), cos[:, :-1], cos*2):
            with self.assertRaises(ValueError):
                t5.pools(old, new, pairs, bad)
        cos[0, 0] = np.nan
        with self.assertRaises(ValueError):
            t5.pools(old, new, pairs, cos)

    def test_bad_histories_stop(self):
        old = fixture()[0]
        for change in (
            lambda x: x["centers"][0]["frame_rows"].__setitem__(0, 1),
            lambda x: x["centers"][0]["frame_ids"].__setitem__(0, "foreign"),
            lambda x: x["frames"][0].__setitem__("timestamp_us", 500000),
            lambda x: x["frames"][0].__setitem__("log_name", "foreign"),
            lambda x: x["frames"][0]["ego_dynamic_state"].__setitem__(0, float("nan")),
        ):
            bad = copy.deepcopy(old)
            change(bad)
            with self.assertRaises(ValueError):
                t5.histories(bad)

    def test_recent_is_read_only_column_zero_global_rows(self):
        old, new, op, pairs, cos = fixture()
        legacy, _ = src.risk_modules()
        table, ranks, scales = legacy.rank(self.cpu, old, new, op, pairs, cos)
        expected_rank = ranks[:, 0].tolist()
        ranks[:, 1] = -999  # The unused 75/25 column is not consumed.
        with temporary() as tmp:
            root = Path(tmp).resolve()
            pins = write_recent_chain(root, table, ranks, scales)
            # There is deliberately NO report.json on disk before common seal.
            with patch.object(t5, "RECENT", root), patch.object(t5, "RECENT_PINS", pins):
                got, rank, link = t5.load_recent(old, new, pairs, cos, src.Snapshot())
                self.assertEqual(got, table)
                self.assertEqual(rank.tolist(), expected_rank)
                self.assertEqual(link["column"], 0)
                ranks[9, 0] = 0  # donor ID is not a global cross row of this center.
                updated = write_recent_chain(root, table, ranks, scales)
                pins.clear()
                pins.update(updated)
                with self.assertRaisesRegex(ValueError, "rank global cross-row permutation"):
                    t5.load_recent(old, new, pairs, cos, src.Snapshot())

    def test_pinned_risk_producer_contract_scores_ranks_and_metrics(self):
        declarations = src.pinned_sources()
        self.assertEqual(declarations[src.RISK+":scripts/drivememdyn/risk/e94.py"],
                         src.SOURCE_PINS["e94.py"])
        legacy, _ = src.risk_modules()
        old, new, op, pairs, cos = fixture()
        # Actual unchanged producer functions from Git, not a local reimplementation.
        table, ranks, scales = legacy.rank(self.cpu, old, new, op, pairs, cos)
        spans = t5.pools(old, new, pairs, cos)
        t5.validate_rank(table, ranks, new, spans, 2)
        rows = [dict(prefix=c["prefix"], command=c["command"], map="synthetic", y=int(i < 4))
                for i, c in enumerate(new["centers"])]
        producer_scores = [r["S5_50"] for r in table]
        accepted = legacy.concordance(rows, producer_scores)
        local, _, _ = ev.concordances(rows, {m: producer_scores for m in ev.MODES})
        for key in ("cells", "mixed", "positives", "negatives", "prefixes",
                    "informative", "pairs", "wins", "ties", "pair_mean", "prefix_mean"):
            self.assertEqual(local["Recent"][key], accepted[key])
        with temporary() as tmp:
            root = Path(tmp).resolve()
            pins = write_recent_chain(root, table, ranks, scales)
            # A consumer must not refit or rank Recent while importing producer artifacts.
            with patch.object(t5, "RECENT", root), patch.object(t5, "RECENT_PINS", pins), \
                 patch.object(self.cpu, "fit_scales", side_effect=AssertionError("Recent refit")):
                got, imported_rank, _ = t5.load_recent(old, new, pairs, cos, src.Snapshot())
            self.assertEqual([r["S5_50"] for r in got], producer_scores)
            np.testing.assert_array_equal(imported_rank, ranks[:, 0])

    def test_global_rank_permutation_and_any_lookup(self):
        old, new, op, pairs, cos = fixture()
        table, ranks, _, spans = t5.rank_new(self.cpu, old, new, op, pairs, cos)
        flags = [True] + [False]*8
        hits = t5.top5_hits(ranks, pairs, spans, flags)
        for col, mode in enumerate(t5.WEIGHTS):
            expected = [any(int(pairs[r, 1]) == 0 for r in ranks[lo:lo+5, col]) for lo, _ in spans]
            self.assertEqual(hits[mode], expected)
        bad = ranks.copy()
        bad[9:18, 0] -= 9
        with self.assertRaises(ValueError):
            t5.validate_rank(table, bad, new, spans, 2)
        with self.assertRaises(ValueError):
            t5.top5_hits(bad, pairs, spans, flags)


class EvaluationTests(unittest.TestCase):
    def test_recent_parity_exact_counts_tolerance_and_accepted_uncertainty(self):
        actual = dict(cells=175, mixed=55, positives=97, negatives=708, prefixes=69,
                      informative=39, pairs=1795, wins=1023, ties=0, pair_mean=1023/1795,
                      prefix_mean=.653573)
        accepted = dict(actual, valid=2000, empty=0, ci95=[.55, .75],
                        leave_one_range=[.64, .67])
        report = {"metrics": {"50": accepted}}
        got = dict(actual)
        ev.recent_parity(got, report)
        self.assertEqual(got["accepted_ci95"], accepted["ci95"])
        self.assertEqual(got["accepted_leave_one_range"], accepted["leave_one_range"])
        for key, value in (("wins", 1022), ("pairs", 1794), ("prefix_mean", .653574),
                           ("pair_mean", actual["pair_mean"]+2e-12)):
            bad = dict(actual, **{key: value})
            with self.assertRaises(ValueError):
                ev.recent_parity(bad, report)
        near = dict(actual, pair_mean=actual["pair_mean"]+5e-13)
        ev.recent_parity(near, report)
        with self.assertRaises(ValueError):
            ev.recent_parity(dict(actual), {"metrics": {"50": dict(accepted, valid=1999)}})

    def test_direction_ties_denominators_transitions_and_shared_bootstrap(self):
        rows, scores, hits = evaluation_fixture()
        result = ev.evaluate(rows, scores, hits, production=False)
        self.assertEqual(result["s5"]["Current"]["wins"], 0)
        self.assertEqual(result["s5"]["Recent"]["wins"], 3)
        self.assertEqual(result["s5"]["Distant"]["ties"], 3)
        self.assertEqual(result["contrasts"]["Recent-Current"]["delta"], 1.)
        self.assertEqual(result["contrasts"]["Distant-Current"]["delta"], .5)
        self.assertEqual(result["contrasts"]["Recent-Current"]["ci95"], [1., 1.])
        self.assertEqual(result["contrasts"]["Recent-Current"]["decision"], "Recent")
        self.assertEqual(result["contrasts"]["Recent-Current"]["transitions"][0][2], 3)
        self.assertEqual(result["contrasts"]["Distant-Current"]["prefix_signs"], {"+": 3, "0": 0, "-": 0})
        self.assertIn("delta pp", ev.summary(result))
        self.assertEqual(result["coverage"]["mixed"], [6, 6])
        # Both zero-delta and negative contrasts preserve sign, not absolute difference.
        reverse = dict(scores, Current=scores["Recent"], Recent=scores["Current"])
        result2 = ev.evaluate(rows, reverse, hits, production=False)
        self.assertEqual(result2["contrasts"]["Recent-Current"]["decision"], "Current")
        self.assertEqual(result2["contrasts"]["Recent-Current"]["ci95"], [-1., -1.])

    def test_center_weight_any_and_prefix_multiplicity(self):
        rows, scores, hits = evaluation_fixture()
        # Unequal cohort size: a has two centers, b/c one each.
        rows[1]["y"] = 1
        result = ev.evaluate(rows, scores, hits, production=False)
        group = result["any_top5"]["large"]
        self.assertEqual(group["N"], 4)
        self.assertEqual([group[k] for k in ("n00", "n01", "n10", "n11")], [0, 2, 1, 1])
        self.assertEqual(group["delta"], .25)
        self.assertEqual(group["Current"], .5)
        self.assertEqual(group["Distant"], .75)
        # Repeated a contributes twice, not once; b contributes once.
        draws = [["a", "a", "b"]]*2000
        interval = ev.interval(draws, 0, {"a": 1, "b": -1}, {"a": 2, "b": 1})
        self.assertEqual(interval["ci95"], [.2, .2])

    def test_bootstrap_exact_single_rng_and_paired_not_subtracted_bounds(self):
        rows, scores, hits = evaluation_fixture()
        scores["Recent"] = [0., 1., 1., 0., 0., 1.]
        original = random.Random
        instances = []
        class Record:
            def __init__(self, seed):
                self.rng = original(seed)
                self.samples = []
                instances.append(self)
            def choices(self, population, k):
                sample = self.rng.choices(population, k=k)
                self.samples.append(sample)
                return sample
        with patch.object(ev.random, "Random", Record):
            result = ev.evaluate(rows, scores, hits, production=False)
        self.assertEqual(len(instances), 1)
        samples = instances[0].samples
        self.assertEqual(len(samples), 2000)
        rng = original(42)
        self.assertEqual(samples, [rng.choices(["a", "b", "c"], k=3) for _ in range(2000)])
        values = [sum({"a": 1., "b": 0., "c": 1.}[g] for g in sample)/3 for sample in samples]
        np.testing.assert_array_equal(result["contrasts"]["Recent-Current"]["ci95"],
                                      np.percentile(values, [2.5, 97.5]))

    def test_empty_draws_description_only_no_refill(self):
        item = ev.interval([["x"]]*1999 + [["a"]], 1, {"a": 1}, {"a": 1})
        self.assertEqual(item["valid"], 1)
        self.assertEqual(item["empty"], 1999)
        self.assertIsNone(item["ci95"])
        self.assertEqual(item["decision"], "descriptive_only")
        with self.assertRaises(ValueError):
            ev.interval([["x"]]*2000, 1, {"a": 1}, {"a": 1}, require_all=True)

    def test_uninformative_prefix_not_s5_but_resampled(self):
        rows, scores, hits = evaluation_fixture()
        rows.append(dict(token="d", prefix="d", map="m", command="forward",
                         y=0, baseline_pp=95, R256_pp=0))
        for values in scores.values():
            values.append(.1)
        for values in hits.values():
            values.append(False)
        result = ev.evaluate(rows, scores, hits, production=False)
        self.assertEqual(result["s5"]["Current"]["prefixes"], 4)
        self.assertEqual(result["s5"]["Current"]["informative"], 3)
        self.assertEqual(result["bootstrap"]["k"], 4)
        self.assertEqual(result["any_top5"]["baseline_ge95"]["N"], 7)
        with self.assertRaises(ValueError):
            ev.evaluate(rows, scores, hits, recent_report={}, production=True)


class SealTests(unittest.TestCase):
    def test_run_failure_records_stop_never_publishes_or_retries(self):
        with temporary() as tmp:
            out = Path(tmp).resolve()
            source_failure = Mock(side_effect=ValueError("STOP: synthetic pin mismatch"))
            with patch.object(t5, "allocation"), patch.object(t5, "identity", source_failure), \
                 patch.dict(os.environ, {"T5_CORE": str(out), "E7_REFERENCE": str(out)}), \
                 patch.dict(sys.modules, {"resource": types.SimpleNamespace()}), \
                 patch.object(t5.os, "umask"):
                with self.assertRaises(ValueError):
                    t5.run(out)
            self.assertEqual(source_failure.call_count, 1)
            failure = src.decode((out / "failure.json").read_bytes())
            self.assertEqual(failure["status"], "STOP")
            self.assertEqual(failure["exit_status"], 1)
            self.assertFalse((out / "verified.json").exists())

    def test_synthetic_rank_seal_evaluate_publish_and_no_clobber(self):
        old, new, op, pairs, cos = fixture()
        table, ranks, scales, spans = t5.rank_new(cpu_functions(), old, new, op, pairs, cos)
        with temporary() as tmp:
            out = Path(tmp).resolve()
            source, inputs, recent = seal_context(scales, len(ranks))
            cap = t5.seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent)
            # The SAME eight centers and persisted rankings flow through
            # post-seal evaluation and publication, rather than a second fixture.
            rows = [dict(token=c["token"], prefix=c["prefix"], command=c["command"],
                         map="synthetic", y=int(i < 4), baseline_pp=95.,
                         R256_pp=21. if i < 4 else 20.)
                    for i, c in enumerate(new["centers"])]
            sealed_table = src.decode((out / "scores.json").read_bytes())
            sealed_ranks = np.load(out / "ranks.npy", allow_pickle=False)
            scores = {m: [r["S5_"+m] for r in sealed_table] for m in t5.WEIGHTS}
            scores["Recent"] = [.1]*4 + [.9]*4  # provided synthetic sealed values, not recomputed
            hits = t5.top5_hits(sealed_ranks, pairs, spans, [True]*3 + [False]*6)
            result = ev.evaluate(rows, scores, hits, production=False)
            self.assertEqual(result["coverage"]["top5"], [8, 8])
            artifacts = evaluated_files(out, cap, result)
            cap.verify()
            t5.publish(out, artifacts)
            marker = src.read(out / "verified.json", src.digest(out / "verified.json"))
            self.assertEqual(marker["status"], "PASS")
            self.assertTrue(marker["labels_after_seal"])
            with self.assertRaises(FileExistsError):
                t5.publish(out, artifacts)

    def test_no_outcome_access_before_valid_common_seal_or_after_mutation(self):
        labels_module = types.SimpleNamespace(load_labels=Mock(side_effect=AssertionError("early labels")))
        with temporary() as tmp:
            out = Path(tmp).resolve()
            # Bypass constructor only to model an unverified caller capability.
            cap = object.__new__(src.Seal)
            cap.out, cap.pin = out, "0"*64
            with self.assertRaises(FileNotFoundError):
                t5.outcomes(cap, labels_module, None, {}, {}, src.Snapshot())
            labels_module.load_labels.assert_not_called()
            cap = synthetic_seal(out)
            (out / "scores.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "sealed artifact changed"):
                t5.outcomes(cap, labels_module, None, {}, {}, src.Snapshot())
            labels_module.load_labels.assert_not_called()

    def test_correct_sha_incomplete_seals_block_outcomes(self):
        cases = (
            ("empty artifacts", lambda v: v.__setitem__("artifacts", {}), "artifacts contract"),
            ("no ranks", lambda v: v["artifacts"].pop("ranks.npy"), "artifacts contract"),
            ("no Recent", lambda v: v.pop("recent"), "Recent reference"),
            ("empty identity", lambda v: v.__setitem__("identity", {}), "identity"),
            ("no source provenance", lambda v: v["identity"].pop("git_dependencies"), "source provenance"),
            ("wrong freeze", lambda v: v.__setitem__("freeze_sha256", "0"*64), "freeze"),
            ("wrong column", lambda v: v["recent"].__setitem__("column", 1), "Recent reference"),
            ("empty scales", lambda v: v.__setitem__("scales", {}), "scales"),
        )
        for name, mutation, error in cases:
            with self.subTest(name=name), temporary() as tmp:
                out = Path(tmp).resolve()
                cap = synthetic_seal(out)
                value = cap.verify()
                mutation(value)
                if name == "no ranks":
                    (out / "ranks.npy").unlink()
                (out / "score_seal.json").write_bytes(src.canonical(value))
                cap.pin = src.digest(out / "score_seal.json")  # Correct outer SHA!
                loader = types.SimpleNamespace(load_labels=Mock(side_effect=AssertionError("early labels")))
                with self.assertRaisesRegex(ValueError, error):
                    t5.outcomes(cap, loader, None, {}, {}, src.Snapshot())
                loader.load_labels.assert_not_called()
                self.assertFalse((out / "verified.json").exists())

    def test_correct_sha_inputs_missing_row_order_or_broken_recent_link(self):
        for field in ("row_order", "recent"):
            with self.subTest(field=field), temporary() as tmp:
                out = Path(tmp).resolve()
                cap = synthetic_seal(out)
                value = cap.verify()
                inputs = src.read(out / "inputs.json", value["artifacts"]["inputs.json"])
                inputs.pop(field)
                (out / "inputs.json").write_bytes(src.canonical(inputs))
                value["artifacts"]["inputs.json"] = src.digest(out / "inputs.json")
                (out / "score_seal.json").write_bytes(src.canonical(value))
                with self.assertRaisesRegex(ValueError, "row order|inputs links"):
                    src.Seal(out, src.digest(out / "score_seal.json"))

    def test_post_evaluation_baseline_and_other_output_substitution_stops(self):
        for filename in ("baseline.json", "report.json", "summary.json", "execution.json"):
            with self.subTest(filename=filename), temporary() as tmp:
                out = Path(tmp).resolve()
                cap = synthetic_seal(out)
                rows, scores, hits = evaluation_fixture()
                result = ev.evaluate(rows, scores, hits, production=False)
                artifacts = evaluated_files(out, cap, result)
                expected = artifacts[filename]
                (out / filename).write_bytes(b'{"substituted":true}\n')
                self.assertNotEqual(src.digest(out / filename), expected)
                with self.assertRaisesRegex(ValueError, "STOP: publication corruption"):
                    t5.publish(out, artifacts)
                self.assertFalse((out / "verified.json").exists())
                self.assertFalse((out / "verification.pending.json").exists())

    def test_fsync_failure_after_link_rolls_back_own_pass_marker(self):
        with temporary() as tmp:
            out = Path(tmp).resolve()
            cap = synthetic_seal(out)
            rows, scores, hits = evaluation_fixture()
            artifacts = evaluated_files(out, cap, ev.evaluate(rows, scores, hits, production=False))
            def failing_sync(directory):
                self.assertEqual(directory, out)
                self.assertTrue((out / "verified.json").exists())  # Actually AFTER link.
                raise OSError("injected directory fsync failure")
            with patch.object(t5, "sync_directory", failing_sync):
                with self.assertRaisesRegex(OSError, "fsync failure"):
                    t5.publish(out, artifacts)
            self.assertFalse((out / "verified.json").exists())
            self.assertTrue((out / "verification.pending.json").exists())

    def test_snapshot_mutation_and_budget_stop(self):
        with temporary() as tmp:
            root = Path(tmp).resolve()
            path = root / "input"
            path.write_bytes(b"x")
            snap = src.Snapshot()
            snap.add(path)
            path.write_bytes(b"xx")
            with self.assertRaises(ValueError):
                snap.recheck()
            self.assertLess(t5.budget(root, 68_000_000_000), 900_000_000)
            for other in (0, 300_000_000_000):
                with self.assertRaises(ValueError):
                    t5.budget(root, other)

    def test_common_seal_rejects_nonfinite_and_corrupt_permutation(self):
        old, new, op, pairs, cos = fixture()
        table, ranks, scales, spans = t5.rank_new(cpu_functions(), old, new, op, pairs, cos)
        with temporary() as tmp:
            out = Path(tmp).resolve()
            ranks[10, 0] = ranks[9, 0]
            source, inputs, recent = seal_context(scales, len(ranks))
            with self.assertRaisesRegex(ValueError, "rank global cross-row permutation"):
                t5.seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent)
            self.assertFalse((out / "score_seal.json").exists())
            self.assertFalse((out / "verified.json").exists())
        with temporary() as tmp:
            out = Path(tmp).resolve()
            table[0]["S5_Current"] = float("nan")
            with self.assertRaises(ValueError):
                t5.seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent)
            self.assertFalse((out / "score_seal.json").exists())


class SyntheticOutcomeTests(unittest.TestCase):
    def test_exact_risk_label_contract_baseline_separate_pin_and_transactions(self):
        """1847 tiny synthetic episodes, no driving payload or scorer; gated I/O."""
        _, labels_module = src.risk_modules()
        with temporary() as tmp:
            runtime = Path(tmp).resolve()
            out = runtime / "out"
            out.mkdir()
            expected, projection, runs, centers = {}, [], [], []
            for index in range(1847):
                token = "%016x" % index
                prefix = "prefix%02d" % (index % 40 if index < 99 else index % 69)
                expected[token] = prefix
                centers.append(dict(token=token, prefix=prefix, command="forward"))
                projection.append(dict(token=token, prefix=prefix, map="synthetic",
                                       R256_pp=21. if index < 99 else 20.))
            cap = synthetic_seal(out, centers)
            for name, schema, start, stop in (("pilot", "core-e7.2-e5-pilot-v2", 0, 12),
                                             ("bulk", "core-e7.3-e5-remaining-v1", 12, 1847)):
                root = runtime / name
                root.mkdir()
                artifacts, summary_rows = {}, []
                manifest = "a"*64
                for index in range(start, stop):
                    token = "%016x" % index
                    attempt = "attempts/score/" + token + "/" + "b"*32
                    episode_name = attempt + "/episode.json"
                    episode_path = root / episode_name
                    episode_path.parent.mkdir(parents=True)
                    episode = dict(token=token, session_id=expected[token],
                                   query_authorized=False, map_name="synthetic",
                                   oracle={"regret": .21 if index < 99 else .2},
                                   baseline_metrics={"pdm_score": .95 if index < 1180 else .9})
                    src.save(episode_path, episode)
                    artifacts[episode_name] = src.digest(episode_path)
                    accepted_name = "accepted/score/" + token + ".json"
                    accepted_path = root / accepted_name
                    accepted_path.parent.mkdir(parents=True, exist_ok=True)
                    src.save(accepted_path, dict(token=token, manifest_sha256=manifest,
                        stage="score", schema="a9.5-12cell-v1", attempt=attempt,
                        artifacts={"episode.json": artifacts[episode_name]}))
                    artifacts[accepted_name] = src.digest(accepted_path)
                    summary_rows.append(dict(token=token))
                count = stop-start
                src.save(root / "report.json", dict(schema=schema, status="PASS",
                    manifest_sha256=manifest, episodes=count, unique_pairs=count*256,
                    calls=count*514, summary=summary_rows))
                report_pin = src.digest(root / "report.json")
                artifacts["report.json"] = report_pin
                src.save(root / "verified.json", dict(schema=schema, status="PASS",
                    bank_changed=False, bank_authorized=False, query_authorized=False,
                    manifest_sha256=manifest, report_sha256=report_pin, artifacts=artifacts))
                runs.append((name, schema, count, src.digest(root / "verified.json"), report_pin))
            recent = runtime / "recent"
            recent.mkdir()
            projection_pin = src.sha(src.canonical(projection))
            src.save(recent / "report.json", dict(score_seal_sha256=src.RECENT_PINS["score_seal.json"],
                offline={"projection_sha256": projection_pin}, query_authorized=False, bank_changed=False))
            old_rows = [dict(token="%016x" % (10000+i), R256_pp=21 if i < 75 else 20) for i in range(1180)]
            reader = types.SimpleNamespace(identity={"synthetic": True}, used={})
            cpu = types.SimpleNamespace(authenticate_labels=lambda: (old_rows, reader),
                                        join=lambda old, rows: list(reversed(rows)))
            old = {"centers": [dict(token=r["token"]) for r in old_rows]}
            new = {"centers": centers}
            actual_read = labels_module._read_pinned
            actual_verify = cap.verify
            gate = {"verified": False}
            def gate_verify():
                value = actual_verify()
                gate["verified"] = True
                return value
            def gated_read(*args):
                self.assertTrue(gate["verified"])
                return actual_read(*args)
            with patch.object(labels_module, "RUNS", tuple(runs)), \
                 patch.object(labels_module, "_read_pinned", gated_read), \
                 patch.object(cap, "verify", gate_verify), \
                 patch.object(t5, "RUNTIME", runtime), patch.object(t5, "RECENT", recent), \
                 patch.object(t5, "REPORT_PIN", src.digest(recent / "report.json")), \
                 patch.object(t5, "PROJECTION_PIN", projection_pin):
                rows, flags, _, _, provenance = t5.outcomes(
                    cap, labels_module, cpu, old, new, src.Snapshot())
                self.assertEqual(len(rows), 1847)
                self.assertEqual(sum(r["y"] for r in rows), 99)
                self.assertEqual(sum(r["baseline_pp"] >= 95 for r in rows), 1180)
                self.assertEqual(sum(flags), 75)
                self.assertFalse(rows[99]["y"])  # exactly 20 is negative.
                self.assertEqual(src.digest(out / "baseline.json"), provenance["baseline_sha256"])
                self.assertNotEqual(provenance["baseline_sha256"], projection_pin)
                # File substitution must STOP through the unchanged Risk loader.
                episode = runtime / "pilot/attempts/score/0000000000000000" / ("b"*32) / "episode.json"
                episode.write_bytes(b"{}")
                gate["verified"] = False
                with self.assertRaises(ValueError):
                    t5.outcomes(cap, labels_module, cpu, old, new, src.Snapshot())
            self.assertFalse((out / "verified.json").exists())


if __name__ == "__main__":
    unittest.main()
