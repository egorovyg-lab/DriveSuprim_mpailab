"""Synthetic engineering checks only; no real artifacts, Slurm, model or GPU."""
import ast
import copy
import io
import json
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cpu_pilot as c


def fixture():
    centers, frames, labels = [], [], []
    for p in range(4):
        for cmd in range(2):
            number = 2*p + cmd
            log = "2021.01.01.00.00.00_veh-%s_0_1000" % chr(97+p)
            sid = c.prefix(log)
            ids, indices = [], []
            for t in range(11):
                token = "%016x" % (number*11+t+1)
                ids.append(token)
                indices.append(len(frames))
                frames.append(dict(token=token, log_name=log, session_id=sid,
                    index=20*cmd+t, timestamp_us=(20*cmd+t)*500000,
                    ego_dynamic_state=[p+.1*t+cmd*.02, .2*p*p+.03*t,
                                       .4*p*p+.02*t, .1*p+cmd*.01],
                    driving_command=[1, 0, 0, 0] if cmd == 0 else [0, 1, 0, 0],
                    camera_paths=[]))
            y = number in (0, 3, 4)
            centers.append(dict(token=ids[-1], prefix=sid,
                                command=("left", "forward")[cmd],
                                frame_ids=ids, frame_rows=indices))
            labels.append(dict(token=ids[-1], session_id=sid, log_name=log,
                command=("left", "forward")[cmd], frame_ids=ids,
                timestamp_us=frames[-1]["timestamp_us"], start_us=frames[indices[0]]["timestamp_us"],
                end_us=frames[-1]["timestamp_us"], map=c.SG if p == 3 else "boston",
                baseline_pp=0 if y else 97, R256_pp=100 if y else 0))
    metadata = dict(centers=centers, frames=frames, ego_order=["vx", "vy", "ax", "ay"],
                    temporal_order="oldest_to_current")
    pairs = np.array([(i, j) for i in range(len(centers)) for j in range(i+1, len(centers))
                      if centers[i]["prefix"] != centers[j]["prefix"]
                      and centers[i]["command"] == centers[j]["command"]], dtype=np.int64)
    ego = np.array([[frames[j]["ego_dynamic_state"] for j in cc["frame_rows"]]
                    for cc in centers], dtype=np.float32)
    visual = np.array([[.4 + (i+j)%4*.1 + t*.01 for t in range(11)]
                       for i, j in pairs], dtype=np.float32)
    return metadata, labels, pairs, ego, visual


class CPUCoreTest(unittest.TestCase):
    def test_exact_join_and_historical_command_is_not_filter(self):
        metadata, labels, pairs, ego, visual = fixture()
        self.assertEqual(c.join(metadata, labels[::-1], False), labels)
        metadata["frames"][0]["driving_command"] = [0, 0, 1, 0]
        self.assertEqual(c.join(metadata, labels, False), labels)
        for target in ("prefix", "command", "frame_ids"):
            bad = copy.deepcopy(metadata)
            if target == "frame_ids":
                bad["centers"][0][target] = bad["centers"][0][target][::-1]
            else:
                bad["centers"][0][target] = "wrong"
            with self.assertRaises(ValueError):
                c.join(bad, labels, False)
        bad = copy.deepcopy(labels)
        bad[0]["timestamp_us"] += 1
        with self.assertRaises(ValueError):
            c.join(metadata, bad, False)
        with self.assertRaises(ValueError):
            c.join(metadata, labels[:-1], False)

    def test_train_only_scales_and_unordered_pairs(self):
        metadata, rows, pairs, ego, visual = fixture()
        train = np.array([r["session_id"] != rows[0]["session_id"] for r in rows])
        dv, da = c.pair_distances(ego, pairs)
        for window in c.WINDOWS:
            w = c.time_weights(window)
            sv2, sa2, n = c.fit_scales(pairs, train, dv, da, w)
            manual_v, manual_a = [], []
            for i, j in pairs:
                if train[i] and train[j]:
                    delta = ego[i].astype(float) - ego[j].astype(float)
                    manual_v.append(sum(w[t]*sum(delta[t, :2]**2) for t in range(11)))
                    manual_a.append(sum(w[t]*sum(delta[t, 2:]**2) for t in range(11)))
            self.assertAlmostEqual(sv2, float(np.median(manual_v)))
            self.assertAlmostEqual(sa2, float(np.median(manual_a)))
            self.assertEqual(n, len(manual_a))
            changed = ego.copy()
            changed[~train] = 100000
            xv, xa = c.pair_distances(changed, pairs)
            self.assertEqual(c.fit_scales(pairs, train, xv, xa, w), (sv2, sa2, n))
        with self.assertRaises(ValueError):
            c.fit_scales(pairs, np.zeros(len(rows), dtype=bool), dv, da, w)
        with self.assertRaises(ValueError):
            c.fit_scales(pairs, train, dv*0, da, w)
        bad = dv.copy()
        bad[:] = np.inf
        with self.assertRaises(ValueError):
            c.fit_scales(pairs, train, bad, da, w)

    def test_similarity_parity_linear_current_and_exp_before_mean(self):
        # Existing similarity.py FP32 API is the parity reference, CPU tensors only.
        import torch
        from similarity import aligned_scores
        metadata, rows, pairs, ego, visual = fixture()
        dv, da = c.pair_distances(ego, pairs)
        for window in c.WINDOWS:
            w = c.time_weights(window)
            sv2, sa2, n = c.fit_scales(pairs, np.ones(len(rows), dtype=bool), dv, da, w)
            actual = c.scores(visual, dv, da, sv2, sa2, w)
            for k, (i, j) in enumerate(pairs):
                vv, q, donor = visual[k:k+1], ego[i], ego[j:j+1]
                if window == "current":
                    vv, q, donor = vv[:, -1:], q[-1:], donor[:, -1:]
                ref = aligned_scores(torch.tensor(vv), torch.tensor(q), torch.tensor(donor),
                                     math.sqrt(sv2), math.sqrt(sa2)).numpy()[0]
                np.testing.assert_allclose(actual[k, :2], ref, rtol=2e-6, atol=2e-7)
                self.assertAlmostEqual(actual[k, 2], .5*sum(actual[k, :2]))
        d0 = np.zeros((1, 11))
        d0[0, -1] = 4
        out = c.scores(np.zeros((1, 11)), d0, d0*0, 1, 1, c.time_weights("linear11"))
        expected = 1 - c.time_weights("linear11")[-1]*(1-math.exp(-2))
        self.assertAlmostEqual(out[0, 1], expected)
        self.assertNotAlmostEqual(out[0, 1], math.exp(-.5*(d0 @ c.time_weights("linear11"))[0]))

    def test_inclusive_gates_token_ties_and_all_36(self):
        donors = np.array([0, 1, 2, 3])
        tokens = ["z", "a", "m", "n"]
        sc = np.array([[.6, .6, .6], [.6, .6, .6],
                       [.59, .8, .695], [.9, .59, .745]])
        ids, _ = c.rank_pool(donors, sc, tokens, (.6, .6))
        self.assertEqual(ids.tolist(), [1, 0])
        ids, _ = c.rank_pool(donors, sc, tokens, None)
        self.assertEqual(ids.tolist(), [3, 2, 1, 0])
        self.assertEqual(len(c.GATES), 37)
        self.assertEqual(len(set(n for n, g in c.GATES)), 37)
        self.assertIn(("0.40_0.90", (.4, .9)), c.GATES)
        self.assertEqual(c.rank_pool(donors, sc, tokens, (.95, .95))[0].size, 0)

    def test_top5_empty_incomplete_negative_zero_boundary(self):
        self.assertEqual(c.prediction([], []), ([None, None], "no_donors", None))
        self.assertEqual(c.prediction([1], [.2]), ([1., 1.], "ok", 1.))
        out, reason, fraction = c.prediction([1, 0], [.2, .2])
        self.assertEqual(out, [1., .5])
        self.assertTrue(c.alarms(np.array(out))[1])
        self.assertEqual(fraction, .5)
        self.assertEqual(c.prediction([1, 0], [.2, -.1])[1], "negative_weight")
        self.assertIsNone(c.prediction([1, 0], [.2, -.1])[0][1])
        self.assertEqual(c.prediction([1], [0])[1], "nonpositive_weight_sum")
        self.assertEqual(c.prediction([1]*5+[0], [1]*6)[0], [1., 1.])
        self.assertEqual(c.prediction([0, 1], [-.1, -.2])[0][0], 0.)

    def test_train_shuffle_cells_degenerate_and_label_invariance(self):
        metadata, rows, pairs, ego, visual = fixture()
        train = np.array([r["session_id"] != rows[0]["session_id"] for r in rows])
        a, cells = c.shuffle_train(rows, train, "full", rows[0]["session_id"], repeats=10)
        self.assertTrue(np.isnan(a[:, ~train]).all())
        self.assertTrue(any(cell["degenerate"] for cell in cells))
        for cell in cells:
            ids = [i for i in range(len(rows)) if train[i] and rows[i]["map"] == cell["map"]
                   and rows[i]["command"] == cell["command"]]
            for rep in a:
                self.assertEqual(sum(rep[ids]), cell["positives"])
        changed = copy.deepcopy(rows)
        for i in np.flatnonzero(~train):
            changed[i]["R256_pp"] = 100 - changed[i]["R256_pp"]
        b, _ = c.shuffle_train(changed, train, "full", rows[0]["session_id"], repeats=10)
        np.testing.assert_array_equal(a, b)

    def test_random_same_pool_without_replacement_not_similarity_order(self):
        y = np.array([1., 0., 0., 1., 1., 0.])
        a, ids = c.random_predictions(np.array([4, 1, 3]), y, "full", "p", "t", 100)
        b, ids_b = c.random_predictions(np.array([1, 3, 4]), y, "full", "p", "t", 100)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ids, ids_b)
        for rep, selected in enumerate(ids):
            self.assertEqual(set(selected), {1, 3, 4})
            self.assertEqual(len(selected), len(set(selected)))
            self.assertEqual(a[rep, 0], y[selected[0]])
            self.assertAlmostEqual(a[rep, 1], 2/3)
        self.assertEqual(set(x[0] for x in ids), {1, 3, 4})
        a, ids = c.random_predictions([], y, "full", "p", "t", 2)
        self.assertTrue(np.isnan(a).all())

    def test_symmetry_and_current_only(self):
        metadata, rows, pairs, ego, visual = fixture()
        dv, da = c.pair_distances(ego, pairs)
        ev, ea = c.pair_distances(ego, pairs[:, ::-1])
        np.testing.assert_array_equal(dv, ev)
        np.testing.assert_array_equal(da, ea)
        for i, slots in enumerate(c.adjacency(pairs, len(rows))):
            other = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
            self.assertTrue(all(rows[j]["session_id"] != rows[i]["session_id"]
                                and rows[j]["command"] == rows[i]["command"] for j in other))
        changed = ego.copy()
        changed[:, :-1] += 123
        av, aa = c.pair_distances(changed, pairs)
        w = c.time_weights("current")
        np.testing.assert_array_equal(av @ w, dv @ w)
        np.testing.assert_array_equal(aa @ w, da @ w)


class EvidenceTest(unittest.TestCase):
    def test_normal_run_loads_real_synthetic_cache_publishes_last_and_failure(self):
        """Real loader, label SHA join, grid, controls and writer; mock Slurm/count boundary."""
        import gpu_stage as g
        metadata, rows, pairs, ego, visual = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache, labels, out, failed = (root / n for n in ("cache", "labels", "out", "failed"))
            for path in (cache, labels, out, failed):
                path.mkdir()
            (cache / "arrays").mkdir()
            g.save(cache / "observations.json", metadata)
            for name in ("execution", "resources", "features_runtime", "cosines_runtime"):
                g.save(cache / (name+".json"), {})
            # Tiny normalized maps suffice: the pinned cosine payload is checked, not recomputed.
            features = np.full((len(metadata["frames"]), 1, 1, 1), .5, dtype=np.float32)
            for name, array in (("features", features), ("pairs", pairs), ("cosines", visual)):
                np.save(cache / ("arrays/"+name+".npy"), array, allow_pickle=False)
            artifacts = {p.relative_to(cache).as_posix():
                         dict(sha256=g.digest(p), size=p.stat().st_size)
                         for p in cache.rglob("*") if p.is_file()}
            manifest = dict(schema=g.SCHEMA, scope=g.SCOPE, query_authorized=False,
                artifacts=artifacts, feature_shape=list(features.shape), pair_count=len(pairs),
                centers=len(rows), frames=len(features), exit_status=0)
            g.save(cache / "manifest.json", manifest)
            g.save(cache / "verified.json", dict(status="PASS", schema=g.SCHEMA, scope=g.SCOPE,
                query_authorized=False, manifest_sha256=g.digest(cache / "manifest.json")))
            (labels / "per_episode.jsonl").write_bytes(b"".join(c.d.canonical(r) for r in rows))
            label_marker = dict(status="PASS", schema="a9.9-descriptive-dependence-v1",
                scope="descriptive_bank_dependence_and_support_before_H1", query_authorized=False,
                source={"root": "synthetic-only"}, artifacts={n: "0"*64 for n in
                    ("report.json", "summary.txt", "per_episode.jsonl", "inputs.json", "execution.json")})
            label_marker["artifacts"]["per_episode.jsonl"] = c.d.digest(labels / "per_episode.jsonl")
            (labels / "verified.json").write_bytes(c.d.canonical(label_marker))
            cache_pin, label_pin = g.digest(cache / "verified.json"), c.d.digest(labels / "verified.json")
            actual_loader, actual_auth, actual_join = g.load_cache, c.authenticate_labels, c.join
            actual_population = c.run_population
            loaded = []
            def loader(path, pin):
                loaded.append((path, pin))
                mm, md, arrays = actual_loader(path, pin)
                # Only the frozen real-bank sizes are mocked; every artifact check is real.
                mm = dict(mm, centers=1180, frames=9652, pair_count=319102)
                return mm, md, arrays
            def population(*args, **kwargs):
                return actual_population(*args, **kwargs, repeats=2, draws=20)
            resource = SimpleNamespace(RUSAGE_SELF=0,
                                       getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
            modules = {"resource": resource} if os.name == "nt" else {}
            with patch.object(c, "CACHE", cache), patch.object(c, "CACHE_PIN", cache_pin), (
                    patch.object(c, "allocation")), patch.object(c, "output_guard"), (
                    patch.object(c, "source_identity", return_value={"revision": "synthetic", "dirty": False})), (
                    patch.object(g, "load_cache", side_effect=loader)), (
                    patch.object(c, "authenticate_labels", side_effect=lambda: actual_auth(labels, label_pin))), (
                    patch.object(c, "join", side_effect=lambda md, rr: actual_join(md, rr, False))), (
                    patch.object(c, "run_population", side_effect=population)), (
                    patch.dict(sys.modules, modules)), patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic"}):
                c.run(out)
                self.assertEqual(len(loaded), 1)
                marker = json.loads((out / "verified.json").read_bytes())
                self.assertEqual(marker["status"], "PASS")
                self.assertEqual(set(marker["artifacts"]), {"report.json", "summary.txt",
                    "per_query.jsonl", "per_prefix.jsonl", "folds.jsonl",
                    "execution.json", "provenance.json"})
                for name, pin in marker["artifacts"].items():
                    self.assertEqual(c.d.digest(out / name), pin)
                execution = json.loads((out / "execution.json").read_bytes())
                self.assertFalse(execution["gpu"])
                self.assertEqual(execution["exit_status"], 0)
                self.assertEqual(json.loads((out / "report.json").read_bytes())["populations"]["full"]["n"], 8)
                self.assertFalse((out / "failure.json").exists())
                with patch.object(c, "fit_scales", side_effect=ValueError("synthetic zero scale")):
                    with self.assertRaisesRegex(ValueError, "synthetic zero"):
                        c.run(failed)
                self.assertFalse((failed / "verified.json").exists())
                self.assertEqual(json.loads((failed / "failure.json").read_bytes())["exit_status"], 1)

    def test_manual_metrics_abstentions_and_denominators(self):
        rows = [dict(session_id=p, baseline_pp=b, R256_pp=r)
                for p, b, r in (("a", 0, 100), ("b", 40, 30), ("a", 95, 0), ("c", 100, 0))]
        pred = np.array([1., np.nan, 1., 0.])
        result = c.metrics(rows, pred, np.array([2, 0, 3, 1]), np.array([2, 0, 3, 1]),
                           np.array([.5, np.nan, 1., 0.]), ["ok", "no_donors", "ok", "ok"])
        m = result["all"]
        self.assertEqual((m["n"], m["prefixes"], m["covered"], m["alerts"]), (4, 3, 3, 2))
        self.assertEqual(m["recall_all"], .5)
        self.assertEqual(m["recall_covered"], 1.)
        self.assertEqual(m["precision"], .5)
        self.assertEqual(m["good_alert_fraction"], .5)
        self.assertEqual(m["missed_R_large_pp"], 30.)
        self.assertEqual(m["mean_neighbor_y_fraction"], .5)
        self.assertEqual(result["zero_to100"]["n"], 1)
        self.assertEqual(result["baseline_ge95"]["n"], 2)
        self.assertEqual(result["R256_gt20"]["abstention_reasons"], {"no_donors": 1})
        mean, defined = c.mean_trees([{"x": None, "bins": {0: 2}}, {"x": .5, "bins": {1: 2}}])
        self.assertEqual(mean, {"x": .5, "bins": {0: 1., 1: 1.}})
        self.assertEqual(defined["x"], 1)

    def test_manual_paired_bootstrap_and_empty_replicates(self):
        rows = [dict(session_id=p, R256_pp=r) for p, r in
                (("a", 100), ("a", 100), ("b", 0), ("c", 0))]
        delta = np.array([1., -.5, 0., 0.])
        actual = c.bootstrap(rows, delta, 2000)
        rng = random.Random(42)
        manual, empty = [], 0
        for _ in range(2000):
            sample = rng.choices(["a", "b", "c"], k=3)
            n = sample.count("a")
            if n:
                manual.append(.5*n/(2*n))
            else:
                empty += 1
        self.assertEqual(actual["estimate"], .25)
        self.assertEqual(actual["empty_replicates"], empty)
        self.assertGreater(empty, 0)
        self.assertEqual(actual["percentile_95"], [.25, .25])
        self.assertEqual(actual["valid_replicates"], len(manual))
        # Unequal cluster sizes: compare against a direct, hand-formula quantile.
        rows[2]["R256_pp"] = 30
        delta[2] = -1
        actual = c.bootstrap(rows, delta, 200)
        rng = random.Random(42)
        vals = []
        for _ in range(200):
            sample = rng.choices(["a", "b", "c"], k=3)
            a, b = sample.count("a"), sample.count("b")
            if 2*a+b:
                vals.append((.5*a-b)/(2*a+b))
        vals.sort()
        def q(frac):
            index = (len(vals)-1)*frac
            lo, hi = math.floor(index), math.ceil(index)
            return vals[lo]+(index-lo)*(vals[hi]-vals[lo])
        np.testing.assert_allclose(actual["percentile_95"], [q(.025), q(.975)])
        self.assertAlmostEqual(actual["estimate"], -.5/3)

    def test_pinned_labels_sha_schema_and_atomic_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = c.d.canonical({"token": "a"})
            (root / "per_episode.jsonl").write_bytes(raw)
            marker = dict(status="PASS", schema="a9.9-descriptive-dependence-v1",
                scope="descriptive_bank_dependence_and_support_before_H1", query_authorized=False,
                source={"root": "pinned source"}, artifacts={n: "0"*64 for n in
                    ("report.json", "summary.txt", "per_episode.jsonl", "inputs.json", "execution.json")})
            marker["artifacts"]["per_episode.jsonl"] = c.d.digest(root / "per_episode.jsonl")
            (root / "verified.json").write_bytes(c.d.canonical(marker))
            pin = c.d.digest(root / "verified.json")
            labels, reader = c.authenticate_labels(root, pin)
            self.assertEqual(labels, [{"token": "a"}])
            (root / "per_episode.jsonl").write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                c.authenticate_labels(root, pin)
            with self.assertRaises(ValueError):
                reader.recheck()
            with self.assertRaises(ValueError):
                c.authenticate_labels(root, "1"*64)
            for key, value in (("schema", "not-a9.9"), ("query_authorized", True),
                               ("status", "FAIL")):
                bad = dict(marker, **{key: value})
                (root / "verified.json").write_bytes(c.d.canonical(bad))
                with self.assertRaises(ValueError):
                    c.authenticate_labels(root, c.d.digest(root / "verified.json"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "report.json").write_bytes(b"{}\n")
            hashes = {"report.json": c.d.digest(root / "report.json")}
            c.publish_marker(root, hashes, {})
            marker_bytes = (root / "verified.json").read_bytes()
            self.assertEqual(json.loads(marker_bytes)["artifacts"], hashes)
            (root / "verification.pending.json").unlink()
            with self.assertRaises(FileExistsError):
                c.publish_marker(root, hashes, {})
            self.assertEqual(marker_bytes, (root / "verified.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "report.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.publish_marker(root, {"report.json": "0"*64}, {})
            self.assertFalse((root / "verified.json").exists())

    def test_allocation_guards_and_ast39(self):
        env = dict(SLURM_JOB_ID="1", SLURM_NNODES="1", SLURM_NTASKS="1",
                   SLURM_CPUS_PER_TASK="4", SLURM_MEM_PER_NODE="49152", CUDA_VISIBLE_DEVICES="")
        env.update({k: "1" for k in c.d.THREADS})
        c.allocation(env, "compute", (3, 9, 21))
        for k, v in (("SLURM_JOB_GPUS", "0"), ("SLURM_NNODES", "2"),
                     ("SLURM_CPUS_PER_TASK", "8"), ("CUDA_VISIBLE_DEVICES", "0")):
            bad = dict(env, **{k: v})
            with self.assertRaises(ValueError):
                c.allocation(bad, "compute", (3, 9, 21))
        with self.assertRaises(ValueError):
            c.allocation(env, "slurm-master01", (3, 9, 21))
        for name in ("cpu_pilot.py", "test_cpu_pilot.py"):
            ast.parse((c.HERE / name).read_text(encoding="utf-8"), feature_version=(3, 9))

    def test_small_end_to_end_grid_controls_and_symmetric_sg(self):
        metadata, rows, pairs, ego, visual = fixture()
        dv, da = c.pair_distances(ego, pairs)
        results, records = {}, {}
        for name in ("full", "without_sg"):
            active = np.array([name == "full" or r["map"] != c.SG for r in rows])
            qs, fs, ps = io.BytesIO(), io.BytesIO(), io.BytesIO()
            results[name] = c.run_population(rows, metadata, pairs, visual, dv, da,
                active, name, qs, fs, ps, repeats=3, draws=20)
            records[name] = [json.loads(line) for line in qs.getvalue().splitlines()]
            folds = [json.loads(line) for line in fs.getvalue().splitlines()]
            self.assertEqual(len(results[name]["modes"]), 74)
            self.assertEqual(len(records[name]), int(active.sum())*4)
            self.assertEqual(len(fs.getvalue().splitlines()), 4 if name == "full" else 3)
            self.assertGreater(len(ps.getvalue().splitlines()), 0)
            for fold in folds:
                # Recompute after symmetric donor removal, not a post-hoc query-only slice.
                for scales in fold["scales"].values():
                    self.assertEqual(scales["eligible_train_pairs"], 6 if name == "full" else 2)
            for rec in records[name]:
                self.assertNotEqual(rec["held_prefix"], "")
                for neighbor in rec["neighbors"]:
                    self.assertNotEqual(neighbor["prefix"], rec["held_prefix"])
                train = np.array([bool(active[i]) and r["session_id"] != rec["held_prefix"]
                                  for i, r in enumerate(rows)])
                shuffled, _ = c.shuffle_train(rows, train, name, rec["held_prefix"], repeats=3)
                lookup = {r["token"]: i for i, r in enumerate(rows)}
                near = [lookup[n["token"]] for n in rec["neighbors"]]
                weights = [n["total"] for n in rec["neighbors"]]
                for rep in range(3):
                    pred, reason, fraction = c.prediction(shuffled[rep, near], weights)
                    self.assertEqual(pred, [rec["shuffled"]["top1"][rep],
                                            rec["shuffled"]["top5"][rep]])
            for token in {r["token"] for r in records[name]}:
                linear = next(r for r in records[name] if r["token"] == token
                              and r["window"] == "linear11" and r["gate"] == "ungated")
                current = next(r for r in records[name] if r["token"] == token
                               and r["window"] == "current" and r["gate"] == "ungated")
                self.assertEqual(linear["random"]["donor_tokens"], current["random"]["donor_tokens"])
        excluded = {r["token"] for r in rows if r["map"] == c.SG}
        for rec in records["without_sg"]:
            self.assertNotIn(rec["token"], excluded)
            self.assertFalse(excluded.intersection(n["token"] for n in rec["neighbors"]))
            for ids in rec["random"]["donor_tokens"]:
                self.assertFalse(excluded.intersection(ids))
        report = dict(populations=results)
        self.assertIn("NOT intervention", c.summary(report))
        # Change only a fold's external labels: ALL its forecasts must be identical.
        changed = copy.deepcopy(rows)
        held = rows[0]["session_id"]
        for r in changed:
            if r["session_id"] == held:
                r["R256_pp"] = 100-r["R256_pp"]
                r["baseline_pp"] = 0 if r["R256_pp"] else 97
        qs, fs, ps = io.BytesIO(), io.BytesIO(), io.BytesIO()
        c.run_population(changed, metadata, pairs, visual, dv, da, np.ones(len(rows), dtype=bool),
                         "full", qs, fs, ps, repeats=3, draws=20)
        original = [r for r in records["full"] if r["held_prefix"] == held]
        after = [json.loads(line) for line in qs.getvalue().splitlines()
                 if json.loads(line)["held_prefix"] == held]
        for a, b in zip(original, after):
            for key in ("neighbors", "n", "k", "top1", "top5", "top5_status", "random", "shuffled"):
                self.assertEqual(a[key], b[key], key)


if __name__ == "__main__":
    unittest.main()
