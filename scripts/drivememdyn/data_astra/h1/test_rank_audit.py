"""H1.1 synthetic ENGINEERING evidence; no real data, GPU or Slurm invocation."""
import ast
import contextlib
import copy
import io
import itertools
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rank_audit as a
from test_cpu_pilot import fixture

c, np = a.c, a.np


def small_pilot(root):
    """Actual pilot math/writer + actual spatial loader format; no fake score references."""
    import gpu_stage as g
    metadata, rows, pairs, ego, visual = fixture()
    cache, labels, pilot = (root / n for n in ("cache", "labels", "pilot"))
    for path in (cache, labels, pilot):
        path.mkdir()
    (cache / "arrays").mkdir()
    g.save(cache / "observations.json", metadata)
    for name in ("execution", "resources", "features_runtime", "cosines_runtime"):
        g.save(cache / (name + ".json"), {})
    features = np.full((len(metadata["frames"]), 1, 1, 1), .5, dtype=np.float32)
    for name, array in (("features", features), ("pairs", pairs), ("cosines", visual)):
        np.save(cache / ("arrays/" + name + ".npy"), array, allow_pickle=False)
    artifacts = {p.relative_to(cache).as_posix(): dict(sha256=g.digest(p), size=p.stat().st_size)
                 for p in cache.rglob("*") if p.is_file()}
    manifest = dict(schema=g.SCHEMA, scope=g.SCOPE, query_authorized=False,
        artifacts=artifacts, feature_shape=list(features.shape), pair_count=len(pairs),
        centers=len(rows), frames=len(features), exit_status=0)
    g.save(cache / "manifest.json", manifest)
    g.save(cache / "verified.json", dict(status="PASS", schema=g.SCHEMA, scope=g.SCOPE,
        query_authorized=False, manifest_sha256=g.digest(cache / "manifest.json")))
    (labels / "per_episode.jsonl").write_bytes(b"".join(c.d.canonical(r) for r in rows))
    marker = dict(status="PASS", schema="a9.9-descriptive-dependence-v1",
        scope="descriptive_bank_dependence_and_support_before_H1", query_authorized=False,
        source={"root": "synthetic-only"}, artifacts={n: "0"*64 for n in
            ("report.json", "summary.txt", "per_episode.jsonl", "inputs.json", "execution.json")})
    marker["artifacts"]["per_episode.jsonl"] = c.d.digest(labels / "per_episode.jsonl")
    (labels / "verified.json").write_bytes(c.d.canonical(marker))
    cache_pin, label_pin = g.digest(cache / "verified.json"), c.d.digest(labels / "verified.json")
    _, reader = c.authenticate_labels(labels, label_pin)
    provenance = dict(cache=dict(root=str(cache), verified_sha256=cache_pin,
        manifest_sha256=g.digest(cache / "manifest.json"), artifacts=manifest["artifacts"]),
        labels=reader.identity, used_label_files=reader.used)
    dv, da = c.pair_distances(ego, pairs)
    populations = {}
    with (pilot / "per_query.jsonl").open("xb") as qs, (
            pilot / "folds.jsonl").open("xb") as fs, (pilot / "per_prefix.jsonl").open("xb") as ps:
        for name in ("full", "without_sg"):
            active = np.array([name == "full" or r["map"] != c.SG for r in rows])
            with contextlib.redirect_stdout(io.StringIO()):
                populations[name] = c.run_population(rows, metadata, pairs, visual, dv, da, active,
                    name, qs, fs, ps, repeats=2, draws=5)
    report = dict(c.protocol(), populations=populations, provenance=provenance)
    execution = dict(revision="synthetic-pilot", dirty=False, exit_status=0, gpu=False,
                     inference=False, scoring=False, training=False, tuning=False, query_authorized=False)
    for name, value in (("report.json", report), ("execution.json", execution),
                        ("provenance.json", provenance)):
        c.d.save(pilot / name, c.d.canonical(value))
    c.d.save(pilot / "summary.txt", b"synthetic only\n")
    c.publish_marker(pilot, {p.name: c.d.digest(p) for p in pilot.iterdir()}, provenance)
    return SimpleNamespace(metadata=metadata, rows=rows, pairs=pairs, ego=ego, visual=visual,
        cache=cache, labels=labels, pilot=pilot, cache_pin=cache_pin, label_pin=label_pin,
        pilot_pin=c.d.digest(pilot / "verified.json"), manifest=manifest)


def hand_case():
    rows = [dict(token=str(i), session_id=str(i), baseline_pp=b, R256_pp=r)
            for i, (b, r) in enumerate(((0, 100), (95, 0), (40, 30), (100, 0)))]
    # First query [0,1,0,1], second [0,0], third empty, fourth [1].
    labels = [np.array(x, dtype=np.int64) for x in ([0, 1, 0, 1], [0, 0], [], [1])]
    case = dict(ids=np.arange(4), labels=labels, ns=np.array([4, 2, 0, 1]),
                ms=np.array([2, 0, 0, 1]), first=np.array([2, 0, 0, 1]))
    return rows, case


class RankMathTest(unittest.TestCase):
    def test_exact_uniform_matches_every_small_permutation_and_stability(self):
        for n in range(8):
            for m in range(n+1):
                actual = a.uniform_hit(n, m)
                for k in range(n+1):
                    combos = list(itertools.combinations(range(n), k))
                    expected = sum(any(i < m for i in v) for v in combos) / len(combos)
                    self.assertAlmostEqual(actual[k], expected, places=14)
                self.assertTrue(np.all(actual[1:] >= actual[:-1]))
                self.assertEqual(actual[-1], float(m > 0))
        huge = a.uniform_hit(100000, 1)
        self.assertAlmostEqual(huge[1], 1e-5, places=15)
        self.assertAlmostEqual(huge[-2], .99999, places=12)
        for n, m in ((-1, 0), (3, 4), (2, -1), (2., 1)):
            with self.assertRaises(ValueError):
                a.uniform_hit(n, m)

    def test_manual_ranks_support_expectation_and_R_coverage(self):
        rows, case = hand_case()
        curves = a.curve_arrays(case)
        one = a.metric_at(rows, case, curves, np.ones(4, dtype=bool), 1)
        self.assertEqual(one["actual"]["hit"], .25)
        self.assertEqual(one["uniform"]["hit"], .375)
        self.assertEqual(one["paired_delta"]["hit"], -.125)
        self.assertAlmostEqual(one["actual"]["fraction"], 1/3)
        self.assertEqual(one["fraction_denominator"], 3)
        self.assertEqual(one["no_support"], 2)
        self.assertEqual(one["empty_pool"], 1)
        self.assertEqual(one["nonempty_without_positive"], 1)
        self.assertEqual(one["actual"]["good_any_hit_fraction"], .5)
        self.assertEqual(one["actual"]["covered_R_large_pp"], 0)
        two = a.metric_at(rows, case, curves, np.ones(4, dtype=bool), 2)
        self.assertEqual(two["actual"]["covered_R_large_pp"], 100)
        self.assertAlmostEqual(two["actual"]["covered_R_large_fraction"], 100/130)
        self.assertAlmostEqual(two["uniform"]["covered_R_large_pp"], 100*5/6)
        full = a.metric_at(rows, case, curves, np.ones(4, dtype=bool), 4)
        self.assertEqual(full["actual"]["hit"], .5)
        self.assertEqual(full["paired_delta"]["hit"], 0)
        self.assertEqual(full["paired_delta"]["count"], 0)
        self.assertEqual(full["paired_delta"]["fraction"], 0)
        dist = a.rank_distribution(case, np.ones(4, dtype=bool))
        self.assertEqual(dist["first_positive_rank_histogram"], {1: 1, 2: 1})
        self.assertEqual(dist["normalized_first_positions"], [.5, 1.])
        self.assertEqual(dist["no_support"], 2)
        empty = a.metric_at(rows, case, curves, np.zeros(4, dtype=bool), 1)
        self.assertIsNone(empty["actual"]["hit"])
        self.assertIsNone(empty["actual"]["good_any_hit_fraction"])
        self.assertIsNone(empty["actual"]["covered_R_large_fraction"])

    def test_short_zero_and_no_support_lists(self):
        rows, case = hand_case()
        case["labels"] = [np.zeros(0, dtype=np.int64) for _ in rows]
        for key in ("ns", "ms", "first"):
            case[key] = np.zeros(4, dtype=np.int64)
        result, curves = a.summarize_case(rows, case)
        self.assertEqual(curves["hit"].shape, (4, 1))
        for at in result["all"]["at_k"].values():
            self.assertEqual(at["actual"]["hit"], 0)
            self.assertIsNone(at["actual"]["fraction"])
            self.assertEqual(at["uniform"]["hit"], 0)
            self.assertEqual(at["no_support"], 4)
        self.assertEqual(result["all"]["distribution"]["normalized_first_positions"], [])

    def test_ties_inclusive_cutoff_stable_subsequence_no_vote(self):
        donors = np.array([0, 1, 2, 3])
        tokens = ["z", "a", "m", "n"]
        sc = np.array([[.6, .6, .6], [.6, .6, .6],
                       [.59, .8, .695], [.9, .59, .745]])
        pool, ranked = c.rank_pool(donors, sc, tokens, None)
        self.assertEqual(pool.tolist(), [3, 2, 1, 0])
        for name, gate in c.GATES:
            mask = a.filter_mask(ranked, "joint", gate)
            ref, score_ref = c.rank_pool(donors, sc, tokens, gate)
            np.testing.assert_array_equal(pool[mask], ref)
            np.testing.assert_array_equal(ranked[mask], score_ref)
        self.assertEqual(pool[a.filter_mask(ranked, "visual_only", (.6, .6))].tolist(), [3, 1, 0])
        self.assertEqual(pool[a.filter_mask(ranked, "dynamic_only", (.6, .6))].tolist(), [2, 1, 0])
        # Negative similarity does not abstain in H1.1 any-hit.
        rows = [dict(R256_pp=100), dict(R256_pp=0)]
        dataset = dict(active=np.array([True, False]), offsets=np.array([0, 2, 2]),
                       donors=np.array([1, 0]), scores=np.array([[-.1, 0., -.05], [-.2, 0., -.1]]))
        case = a.outcome_case(rows, dataset)
        self.assertEqual(case["first"].tolist(), [2])
        self.assertEqual(a.curve_arrays(case)["hit"][0, 2], 1)

    def test_leakage_labels_and_heldout_dynamics_cannot_change_training_scales(self):
        metadata, rows, pairs, ego, visual = fixture()
        dv, da = c.pair_distances(ego, pairs)
        active = np.ones(len(rows), dtype=bool)
        class Capture:
            def __init__(self):
                self.scales = {}
            def fold(self, name, held, tn, qn, window, scales):
                self.scales[held, window] = scales
        p = Capture()
        with contextlib.redirect_stdout(io.StringIO()):
            actual = a.build_rankings(rows, pairs, visual, dv, da, active, "full", p, io.BytesIO())
            changed = copy.deepcopy(rows)
            for r in changed:
                r["R256_pp"] = 100-r["R256_pp"]
                r["baseline_pp"] = 0
            other = a.build_rankings(changed, pairs, visual, dv, da, active, "full",
                                     Capture(), io.BytesIO())
        for window in c.WINDOWS:
            for key in ("donors", "scores", "offsets"):
                np.testing.assert_array_equal(actual[window][key], other[window][key])
            held = rows[0]["session_id"]
            train = np.array([r["session_id"] != held for r in rows])
            changed_ego = ego.copy()
            changed_ego[~train] += 100000
            ev, ea = c.pair_distances(changed_ego, pairs)
            w = c.time_weights(window)
            self.assertEqual(c.fit_scales(pairs, train, dv, da, w),
                             c.fit_scales(pairs, train, ev, ea, w))


class RankEvidenceTest(unittest.TestCase):
    def test_real_synthetic_entry_pilot_parity_private_format_and_corruption(self):
        import gpu_stage as g
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            f = small_pilot(root)
            actual_pilot, actual_auth, actual_join = a.Pilot, c.authenticate_labels, c.join
            resource = SimpleNamespace(RUSAGE_SELF=0,
                                       getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
            modules = {"resource": resource} if os.name == "nt" else {}
            source = dict(revision="synthetic-audit", dirty=False)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(c, "CACHE", f.cache))
                stack.enter_context(patch.object(c, "CACHE_PIN", f.cache_pin))
                stack.enter_context(patch.object(c, "LABELS", f.labels))
                stack.enter_context(patch.object(c, "LABEL_PIN", f.label_pin))
                stack.enter_context(patch.object(c, "allocation"))
                stack.enter_context(patch.object(a, "output_guard"))
                stack.enter_context(patch.object(a, "frozen_sizes"))
                stack.enter_context(patch.object(a, "directed_sizes"))
                stack.enter_context(patch.object(c, "source_identity", return_value=source))
                stack.enter_context(patch.object(a, "Pilot", side_effect=lambda: actual_pilot(f.pilot, f.pilot_pin)))
                stack.enter_context(patch.object(c, "authenticate_labels",
                    side_effect=lambda: actual_auth(f.labels, f.label_pin)))
                stack.enter_context(patch.object(c, "join",
                    side_effect=lambda md, rr: actual_join(md, rr, False)))
                stack.enter_context(patch.dict(sys.modules, modules))
                stack.enter_context(patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic"}))
                loader = stack.enter_context(patch.object(g, "load_cache", wraps=g.load_cache))
                out = root / "out"
                out.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    a.run(out)
                self.assertEqual(loader.call_count, 1)
                marker = c.d.decode((out / "verified.json").read_bytes())
                self.assertEqual(marker["schema"], a.SCHEMA)
                self.assertEqual(marker["status"], "PASS")
                self.assertNotIn("failure.json", marker["artifacts"])
                self.assertNotIn("verification.pending.json", marker["artifacts"])
                for name, pin in marker["artifacts"].items():
                    self.assertEqual(c.d.digest(out / name), pin)
                report = c.d.decode((out / "report.json").read_bytes())
                self.assertEqual(report["pilot_parity"]["records"], 56)
                self.assertEqual(report["pilot_parity"]["report_metric_trees"], 296)
                self.assertEqual(report["pilot_parity"]["folds"], 7)
                self.assertEqual(report["pilot_parity"]["max_score_abs_delta"], 0)
                for name, ncenters in (("full", 8), ("without_sg", 6)):
                    for window in c.WINDOWS:
                        prefix = name + "-" + window + "-"
                        offsets = np.load(out / (prefix+"offsets.npy"), allow_pickle=False)
                        donors = np.load(out / (prefix+"donors.npy"), allow_pickle=False)
                        scores = np.load(out / (prefix+"scores.npy"), allow_pickle=False)
                        self.assertEqual(len(offsets), 9)  # GLOBAL center indices, even without SG.
                        self.assertEqual(scores.shape, (len(donors), 3))
                        self.assertEqual(len(donors), 24 if name == "full" else 12)
                        self.assertEqual(offsets[-1], len(donors))
                        for i in range(8):
                            pool = donors[offsets[i]:offsets[i+1]]
                            if name == "without_sg" and f.rows[i]["map"] == c.SG:
                                self.assertEqual(len(pool), 0)
                            for j in pool:
                                self.assertNotEqual(f.rows[i]["session_id"], f.rows[j]["session_id"])
                                self.assertEqual(f.rows[i]["command"], f.rows[j]["command"])
                                if name == "without_sg":
                                    self.assertNotEqual(f.rows[j]["map"], c.SG)
                        mode = report["populations"][name][window]
                        self.assertEqual(mode["centers"], ncenters)
                        self.assertEqual(len(mode["grid_36"]), 36)
                        self.assertEqual(len(mode["single_modality_filters"]), 12)
                        for cohort, values in report["linear11_minus_current"][name].items():
                            for delta in values["all"].values():
                                if delta is not None:
                                    self.assertAlmostEqual(delta, 0)
                curves = [json.loads(line) for line in (out / "curves.jsonl").read_bytes().splitlines()]
                self.assertTrue(curves)
                self.assertTrue(any(r["k"] == 3 for r in curves))
                self.assertEqual(len((out / "per_center.jsonl").read_bytes().splitlines()), 28)
                for line in (out / "per_center.jsonl").read_bytes().splitlines():
                    row = json.loads(line)
                    if row["m"]:
                        self.assertAlmostEqual(row["uniform_first_rank_supported"],
                                               (row["n"]+1)/(row["m"]+1))
                        self.assertAlmostEqual(row["paired_first_rank_delta"],
                            row["first_positive_rank"]-row["uniform_first_rank_supported"])
                    else:
                        self.assertIsNone(row["first_positive_rank"])
                        self.assertIsNone(row["paired_first_normalized_delta"])
                self.assertEqual(len((out / "centers.jsonl").read_bytes().splitlines()), 8)
                self.assertLess(len((out / "summary.txt").read_bytes()), 2400)
                # Verify marker cannot be published after changed input or partial execution.
                for input_path in (f.pilot / "per_query.jsonl", f.cache / "arrays/cosines.npy"):
                    raw = input_path.read_bytes()
                    input_path.write_bytes(raw+b" ")
                    failed = root / ("failed-" + input_path.stem)
                    failed.mkdir()
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                        a.run(failed)
                    self.assertFalse((failed / "verified.json").exists())
                    self.assertEqual(c.d.decode((failed / "failure.json").read_bytes())["exit_status"], 1)
                    input_path.write_bytes(raw)
                # Reader must reject a bad marker SHA before opening any payload.
                with self.assertRaises(ValueError):
                    actual_pilot(f.pilot, "0"*64)
                p = actual_pilot(f.pilot, f.pilot_pin)
                with self.assertRaisesRegex(ValueError, "binding"):
                    p.bind(dict(f.manifest, artifacts={}), actual_auth(f.labels, f.label_pin)[1])

    def test_stream_corruption_duplicates_close_and_marker_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "folds.jsonl"
            path.write_bytes(b'{"x":1}\n{"x":2}\n')
            pin = c.d.digest(path)
            self.assertEqual(list(a.stream_jsonl(path, pin)), [{"x": 1}, {"x": 2}])
            it = a.stream_jsonl(path, pin)
            self.assertEqual(next(it), {"x": 1})
            path.write_bytes(b'{"x":1}\n{"x":3}\n')
            with self.assertRaises(ValueError):
                list(it)
            with self.assertRaises(ValueError):
                list(a.stream_jsonl(path, pin))
            path.write_bytes(b'{"x":1,"x":2}\n')
            with self.assertRaises(ValueError):
                list(a.stream_jsonl(path, c.d.digest(path)))
            hashes = {"folds.jsonl": c.d.digest(path)}
            with self.assertRaises(ValueError):
                a.publish_marker(root, {"folds.jsonl": "0"*64}, {})
            self.assertFalse((root / "verified.json").exists())
            a.publish_marker(root, hashes, {})
            self.assertTrue((root / "verified.json").is_file())
            before = (root / "verified.json").read_bytes()
            (root / "verification.pending.json").unlink()
            with self.assertRaises(FileExistsError):
                a.publish_marker(root, hashes, {})
            self.assertEqual(before, (root / "verified.json").read_bytes())
        with self.assertRaises(ValueError):
            a.close({"token": "b"}, {"token": "a"}, "synthetic")
        with self.assertRaises(ValueError):
            a.close({"n": 2}, {"n": 1}, "synthetic")
        with self.assertRaises(ValueError):
            a.close(1.00001, 1., "synthetic")

    def test_grammar39_cpu_launcher_and_production_counts(self):
        for name in ("rank_audit.py", "test_rank_audit.py"):
            ast.parse((a.HERE / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        launcher = (a.HERE / "run_rank_audit.sbatch").read_text()
        for line in ("#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=4",
                     "#SBATCH --mem=48G", 'export CUDA_VISIBLE_DEVICES=""'):
            self.assertIn(line, launcher)
        self.assertNotIn("#SBATCH --gres", launcher)
        self.assertNotIn("#SBATCH --gpus", launcher)
        self.assertNotIn("\\\n", launcher)
        with self.assertRaises(ValueError):
            a.frozen_sizes(dict(centers=8, frames=88, pair_count=12, exit_status=0))
        with self.assertRaises(ValueError):
            a.directed_sizes("full", {"linear11": dict(donors=[])} )
        a.frozen_sizes(dict(centers=1180, frames=9652, pair_count=319102, exit_status=0))


if __name__ == "__main__":
    unittest.main()
