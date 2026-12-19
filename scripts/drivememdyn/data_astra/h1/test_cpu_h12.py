"""Small synthetic ENGINEERING checks; no real data, GPU, Slurm or scientific claim."""
import ast
import contextlib
import copy
import gc
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from sklearn.metrics import average_precision_score

import cpu_h12 as h
import h12_features as f
import h12_metrics as m

c, r, d = h.c, h.r, h.d
TEMP_ROOT = Path(os.environ["TEMP"]) / "opencode" if os.name == "nt" else None


def fixture():
    centers, frames, labels = [], [], []
    for p in range(8):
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
            y = cmd == p % 2
            centers.append(dict(token=ids[-1], prefix=sid,
                command=("left", "forward")[cmd], frame_ids=ids, frame_rows=indices))
            labels.append(dict(token=ids[-1], session_id=sid, log_name=log,
                command=("left", "forward")[cmd], frame_ids=ids,
                timestamp_us=frames[-1]["timestamp_us"], start_us=frames[indices[0]]["timestamp_us"],
                end_us=frames[-1]["timestamp_us"], map=c.SG if p == 7 else "boston",
                baseline_pp=(0 if p % 3 == 0 else 40) if y else 97,
                R256_pp=(100 if p % 3 == 0 else 30) if y else 0))
    metadata = dict(centers=centers, frames=frames, ego_order=["vx", "vy", "ax", "ay"],
                    temporal_order="oldest_to_current")
    pairs = np.array([(i, j) for i in range(len(centers)) for j in range(i+1, len(centers))
                      if centers[i]["prefix"] != centers[j]["prefix"]
                      and centers[i]["command"] == centers[j]["command"]], dtype=np.int64)
    ego = np.array([[frames[j]["ego_dynamic_state"] for j in cc["frame_rows"]]
                    for cc in centers], dtype=np.float32)
    visual = np.array([[.4 + (i+j)%4*.1 + t*.01 for t in range(11)]
                       for i, j in pairs], dtype=np.float32)
    dv, da = c.pair_distances(ego, pairs)
    history = np.column_stack((ego.reshape(len(labels), -1),
                               np.array([cmd % 2 for cmd in range(len(labels))])))
    bank = f.FeatureBank(labels, pairs, visual, dv, da, history, repeats=2)
    return SimpleNamespace(metadata=metadata, rows=labels, pairs=pairs, ego=ego,
                           visual=visual, dv=dv, da=da, history=history, bank=bank)


def reference_rankings(z, active):
    class NoPilot:
        def fold(self, *args):
            pass
    with contextlib.redirect_stdout(io.StringIO()):
        return r.build_rankings(z.rows, z.pairs, z.visual, z.dv, z.da, active,
                                "synthetic", NoPilot(), io.BytesIO())["linear11"]


class IsolationTest(unittest.TestCase):
    def setUp(self):
        self.z = fixture()
        self.bank = self.z.bank
        self.train = np.array([int(i//2) < 6 for i in range(16)])
        self.val = np.array([int(i//2) == 6 for i in range(16)])

    def test_feature_widths_context_isolation_and_joint_shuffle(self):
        trace = []
        features = self.bank.context(self.train, self.val, "full", trace)
        self.assertEqual(len(f.B_NAMES), 29)
        self.assertEqual(len(f.R_NAMES), 11)
        for a in f.WEIGHTS:
            self.assertEqual(features[a]["B"].shape, (16, 29))
            self.assertEqual(features[a]["C"].shape, (16, 40))
            np.testing.assert_array_equal(features[a]["C"][:, :29], features[a]["B"])
            for rep in range(2):
                np.testing.assert_array_equal(features[a]["D%d" % rep][:, :29], features[a]["B"])
        forbidden = set(self.bank.prefixes[~self.train])
        for ctx in trace:
            donors = set(ctx["donor_prefixes"])
            self.assertFalse(donors & forbidden)
            if ctx["own_training_prefix"] is not None:
                self.assertNotIn(ctx["own_training_prefix"], donors)
            self.assertFalse(set(ctx["query_prefixes"]) & donors)
        shuffled, sources, cells = self.bank.permute(self.train, "full")
        self.assertTrue(np.isnan(shuffled[:, ~self.train]).all())
        self.assertTrue((sources[:, ~self.train] == -1).all())
        for rep in range(2):
            np.testing.assert_array_equal(shuffled[rep, self.train],
                                          self.bank.outcomes[sources[rep, self.train]])
            for i in np.flatnonzero(self.train):
                j = sources[rep, i]
                self.assertTrue(self.train[j])
                self.assertEqual(self.z.rows[i]["map"], self.z.rows[j]["map"])
                self.assertEqual(self.z.rows[i]["command"], self.z.rows[j]["command"])
        again, src2, _ = self.bank.permute(self.train, "full")
        np.testing.assert_array_equal(shuffled, again)
        np.testing.assert_array_equal(sources, src2)
        self.assertGreater(len(cells), 0)

    def test_outer_validation_labels_and_motion_cannot_change_training(self):
        a = self.bank.context(self.train, self.val, "full")
        changed = copy.deepcopy(self.z.rows)
        for i in np.flatnonzero(~self.train):
            changed[i]["R256_pp"], changed[i]["baseline_pp"] = 99, 1
        ego = self.z.ego.copy()
        ego[~self.train] += 100000
        dv, da = c.pair_distances(ego, self.z.pairs)
        history = self.z.history.copy()
        history[~self.train] += 100000
        other = f.FeatureBank(changed, self.z.pairs, self.z.visual, dv, da, history, repeats=2)
        b = other.context(self.train, self.val, "full")
        for alpha in f.WEIGHTS:
            for model in f.methods(2):
                np.testing.assert_array_equal(a[alpha][model][self.train], b[alpha][model][self.train])
        # Train normalization cannot consume even arbitrarily extreme validation.
        _, _, na = h.normalized(self.z.history, self.train, self.val)
        _, _, nb = h.normalized(history, self.train, self.val)
        self.assertEqual(na, nb)

    def test_own_training_prefix_labels_never_donors_or_permutation_sources(self):
        a = self.bank.context(self.train, self.val, "full")
        own = self.bank.prefixes == self.bank.prefixes[0]
        changed = copy.deepcopy(self.z.rows)
        for i in np.flatnonzero(own):
            changed[i]["R256_pp"], changed[i]["baseline_pp"] = 77, 23
        other = f.FeatureBank(changed, self.z.pairs, self.z.visual, self.z.dv, self.z.da,
                              self.z.history, repeats=2)
        b = other.context(self.train, self.val, "full")
        for alpha in f.WEIGHTS:
            for model in f.methods(2):
                np.testing.assert_array_equal(a[alpha][model][own], b[alpha][model][own])

    def test_B_unchanged_under_all_outcome_changes_and_without_sg_symmetric(self):
        a = self.bank.context(self.train, self.val, "full")
        changed = copy.deepcopy(self.z.rows)
        for i, row in enumerate(changed):
            row["R256_pp"], row["baseline_pp"] = (77, 23) if i % 3 else (0, 100)
        other = f.FeatureBank(changed, self.z.pairs, self.z.visual, self.z.dv, self.z.da,
                              self.z.history, repeats=2)
        b = other.context(self.train, self.val, "full")
        for alpha in f.WEIGHTS:
            np.testing.assert_array_equal(a[alpha]["B"], b[alpha]["B"])
        active = np.array([row["map"] != c.SG for row in self.z.rows])
        held = self.bank.prefixes[-3]
        trace = []
        self.bank.context(active & (self.bank.prefixes != held),
                          active & (self.bank.prefixes == held), "without_sg", trace)
        sg_groups = set(self.bank.prefixes[~active])
        for context in trace:
            self.assertFalse(set(context["query_prefixes"]) & sg_groups)
            self.assertFalse(set(context["donor_prefixes"]) & sg_groups)

    def test_group_folds_outcome_blind_and_outer_prediction_label_isolation(self):
        train = np.ones(16, bool)
        folds = f.group_folds(self.z.rows, train)
        self.assertEqual(len(set(sum((list(g) for g in folds), []))), 8)
        rows = copy.deepcopy(self.z.rows)
        for row in rows:
            row["R256_pp"], row["baseline_pp"] = 100-row["R256_pp"], 0
        self.assertEqual(folds, f.group_folds(rows, train))
        held = self.bank.prefixes[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("error", h.ConvergenceWarning)
            ids, pred, ev = h.outer_fold(self.bank, train, "full", held, (.01, .1), 2)
            changed = copy.deepcopy(self.z.rows)
            for i in ids:
                changed[i]["R256_pp"], changed[i]["baseline_pp"] = 100, 0
            other = f.FeatureBank(changed, self.z.pairs, self.z.visual, self.z.dv, self.z.da,
                                  self.z.history, repeats=2)
            _, pp, ee = h.outer_fold(other, train, "full", held, (.01, .1), 2)
        self.assertEqual(ev, ee)
        for a in f.WEIGHTS:
            for model in f.methods(2):
                np.testing.assert_array_equal(pred[a][model], pp[a][model])
        np.testing.assert_array_equal(pred[.5]["A"], pred[.75]["A"])

    def test_diverse_selection_padding_and_empty(self):
        # Repeated prefix in nearest list must occupy only one E slot.
        pool = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10])
        sc = np.column_stack((np.linspace(.9, .1, 9), np.linspace(.8, .2, 9),
                              np.linspace(.85, .15, 9)))
        b, rr, near = self.bank.encode(pool, sc, self.bank.outcomes, diverse=True)
        self.assertEqual(near.tolist(), [0, 2, 4, 6, 8])
        self.assertEqual(b[-7+2], 5)  # unique_prefixes
        self.assertEqual(b[-2], 5)
        self.assertEqual(rr[-2], int((self.bank.outcomes[near, 1] >= 95).sum()))
        self.assertEqual(rr[-1], int((self.bank.outcomes[near, 0] > 20).sum()))
        b, rr, _ = self.bank.encode(pool[:1], sc[:1], self.bank.outcomes)
        self.assertEqual(b[1:5].sum(), 0)
        self.assertEqual(rr[1:5].sum(), 0)
        b, rr, _ = self.bank.encode(np.array([], int), np.empty((0, 3)), self.bank.outcomes)
        self.assertEqual(b.sum()+rr.sum(), 0)

    def test_parity_and_corruption_fail_closed(self):
        for name in ("full", "without_sg"):
            active = np.array([name == "full" or row["map"] != c.SG for row in self.z.rows])
            ref = reference_rankings(self.z, active)
            result = h.parity(self.bank, active, ref)
            self.assertEqual(result["status"], "PASS")
            ref["scores"][0, 0] += 1e-5
            with self.assertRaisesRegex(ValueError, "mismatch"):
                h.parity(self.bank, active, ref)
        with self.assertRaises(ValueError):
            self.bank.scales(np.zeros(16, bool))
        with self.assertRaises(ValueError):
            self.bank.context(self.train, self.train, "full")

    def test_parallel_outer_folds_match_serial(self):
        z = self.z
        bank = f.FeatureBank(z.rows, z.pairs, z.visual, z.dv, z.da, z.history, repeats=1)
        active = np.ones(16, bool)
        with contextlib.redirect_stdout(io.StringIO()):
            serial, support = h.train_population(bank, active, "full", io.BytesIO(), io.BytesIO(),
                                                  workers=1, grid=(.01,), splits=2)
            parallel, psupport = h.train_population(bank, active, "full", io.BytesIO(), io.BytesIO(),
                                                    workers=2, grid=(.01,), splits=2)
        for alpha in f.WEIGHTS:
            for model in f.methods(1):
                np.testing.assert_array_equal(serial[alpha][model], parallel[alpha][model])
                if model != "A":
                    np.testing.assert_array_equal(support[alpha][model], psupport[alpha][model])


class MetricsAndNumericsTest(unittest.TestCase):
    def test_bootstrap_AP_ties_matches_explicit_resampling_and_zero_weights(self):
        rows = fixture().rows
        scores = np.array([.5, .5, .9, .1]*4)
        weights = m.prefix_draws(rows, 31)
        values = m.bootstrap_values(rows, scores, weights)
        y = c.cohort_mask(rows, "R256_gt20")
        for b, w in enumerate(weights):
            ids = np.repeat(np.arange(len(rows)), w.astype(int))
            if y[ids].any():
                self.assertAlmostEqual(values["AP"][b], average_precision_score(y[ids], scores[ids]))
            else:
                self.assertTrue(np.isnan(values["AP"][b]))
        for b in range(len(weights)):
            self.assertTrue(np.all(weights[b, ::2] == weights[b, 1::2]))
        diag = m.diagnostics(rows, scores)
        for k, threshold in enumerate(diag["threshold_curve"]["thresholds"]):
            manual = m.diagnostics(rows, scores, threshold)
            for cohort in c.COHORTS:
                curve = diag["threshold_curve"]["cohorts"][cohort]
                self.assertEqual(curve["true_positive"][k], manual[cohort]["true_positive"])
                self.assertAlmostEqual(curve["missed_regret_pp"][k],
                                       manual[cohort]["missed_regret_pp"])

    def test_paired_identical_zero_and_empty_cohorts(self):
        rows = fixture().rows
        scores = np.linspace(.01, .99, len(rows))
        result = m.evaluate(rows, {k: scores for k in f.methods(2)}, draws=2000)
        self.assertEqual(result["bootstrap"]["draws"], 2000)
        for metric in result["paired"]["C-minus-B"].values():
            self.assertIn(metric["estimate"], (0, None))
            if metric["percentile_95"] is not None:
                self.assertEqual(metric["percentile_95"], [0, 0])
        rows = [dict(row, R256_pp=0, baseline_pp=100) for row in rows]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = m.evaluate(rows, {k: scores for k in f.methods(2)}, draws=3)
        self.assertIsNone(result["models"]["A"]["AP"])
        self.assertEqual(result["uncertainty"]["A"]["AP"]["empty"], 3)
        self.assertIsNone(result["models"]["A"]["R256_gt20"]["coverage"])

    def test_logistic_train_only_scaling_gradient_finite_and_failures(self):
        x = np.array([[-2., 4], [-1, 4], [1, 4], [2, 4], [10000, 4]])
        train = np.array([1, 1, 1, 1, 0], bool)
        test = ~train
        xt, xe, norm = h.normalized(x, train, test)
        self.assertTrue(np.all(xt[:, 1] == 0))
        self.assertEqual(norm["n_train"], 4)
        captured = []
        klass = h.LogisticRegression
        def capture(**kw):
            model = klass(**kw)
            captured.append(model)
            return model
        y = np.array([0, 0, 1, 1])
        with patch.object(h, "LogisticRegression", side_effect=capture):
            p, evidence = h.fit_predict(xt, y, xe, .1)
        model = captured[0]
        fitp = model.predict_proba(xt)[:, 1]
        gradient = xt.T @ (fitp-y) + model.coef_[0]/.1
        self.assertLess(float(np.max(np.abs(gradient))), 1e-3)
        self.assertGreater(p[0], .99)
        self.assertGreater(evidence["n_iter"], 0)
        with self.assertRaisesRegex(ValueError, "Single-class"):
            h.fit_predict(xt, y*0, xe, .1)
        with patch.object(h, "MAX_ITER", 1), warnings.catch_warnings():
            warnings.simplefilter("ignore", h.ConvergenceWarning)
            with self.assertRaisesRegex(ValueError, "convergence"):
                h.fit_predict(xt, y, xe, .1)


def make_inputs(root):
    """Tiny actual GPU cache format + A9.9 pins + H1.1 reference arrays."""
    import gpu_stage as g
    z = fixture()
    cache, labels, audit = (root / n for n in ("cache", "labels", "audit"))
    for path in (cache, labels, audit):
        path.mkdir()
    (cache / "arrays").mkdir()
    g.save(cache / "observations.json", z.metadata)
    for name in ("execution", "resources", "features_runtime", "cosines_runtime"):
        g.save(cache / (name + ".json"), {})
    features = np.full((len(z.metadata["frames"]), 1, 1, 1), .5, np.float32)
    for name, array in (("features", features), ("pairs", z.pairs), ("cosines", z.visual)):
        np.save(cache / ("arrays/" + name + ".npy"), array, allow_pickle=False)
    artifacts = {p.relative_to(cache).as_posix(): dict(sha256=d.digest(p), size=p.stat().st_size)
                 for p in cache.rglob("*") if p.is_file()}
    manifest = dict(schema=g.SCHEMA, scope=g.SCOPE, query_authorized=False,
        artifacts=artifacts, feature_shape=list(features.shape), pair_count=len(z.pairs),
        centers=len(z.rows), frames=len(features), exit_status=0)
    g.save(cache / "manifest.json", manifest)
    g.save(cache / "verified.json", dict(status="PASS", schema=g.SCHEMA, scope=g.SCOPE,
        query_authorized=False, manifest_sha256=d.digest(cache / "manifest.json")))
    (labels / "per_episode.jsonl").write_bytes(b"".join(d.canonical(row) for row in z.rows))
    marker = dict(status="PASS", schema="a9.9-descriptive-dependence-v1",
        scope="descriptive_bank_dependence_and_support_before_H1", query_authorized=False,
        source={"root": "synthetic-only"}, artifacts={n: "0"*64 for n in
            ("report.json", "summary.txt", "per_episode.jsonl", "inputs.json", "execution.json")})
    marker["artifacts"]["per_episode.jsonl"] = d.digest(labels / "per_episode.jsonl")
    d.save(labels / "verified.json", d.canonical(marker))
    cp, lp = d.digest(cache / "verified.json"), d.digest(labels / "verified.json")
    _, reader = c.authenticate_labels(labels, lp)
    provenance = dict(cache=dict(root=str(cache), verified_sha256=cp,
        manifest_sha256=d.digest(cache / "manifest.json"), artifacts=manifest["artifacts"]),
        labels=reader.identity, used_label_files=reader.used)
    for name in ("full", "without_sg"):
        active = np.array([name == "full" or row["map"] != c.SG for row in z.rows])
        dataset = reference_rankings(z, active)
        for key in ("offsets", "donors", "scores"):
            np.save(audit / (name+"-linear11-"+key+".npy"), dataset[key], allow_pickle=False)
    (audit / "centers.jsonl").write_bytes(b"".join(d.canonical(dict(center_index=i,
        token=row["token"], prefix=row["session_id"], map=row["map"], command=row["command"],
        baseline_pp=row["baseline_pp"], R256_pp=row["R256_pp"], y=int(row["R256_pp"] > 20)))
        for i, row in enumerate(z.rows)))
    # Frozen production metadata sentinel; synthetic rows/counts bypassed separately.
    report = dict(r.protocol(), provenance=provenance, pilot_parity=dict(folds=55))
    execution = dict(revision="synthetic-only", dirty=False, exit_status=0, gpu=False,
        inference=False, scoring=False, training=False, tuning=False, query_authorized=False)
    for name, obj in (("report.json", report), ("execution.json", execution),
                      ("provenance.json", provenance)):
        d.save(audit / name, d.canonical(obj))
    r.publish_marker(audit, {p.name: d.digest(p) for p in audit.iterdir()}, provenance)
    return z, cache, labels, audit, cp, lp, d.digest(audit / "verified.json")


class EntryTest(unittest.TestCase):
    def test_normal_run_tiny_pinned_cache_full_oof_and_failure(self):
        import gpu_stage as g
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp).resolve()
            z, cache, labels, audit, cp, lp, ap = make_inputs(root)
            auth, join, audit_class = c.authenticate_labels, c.join, h.Audit
            bank_class, train, evaluate = f.FeatureBank, h.train_population, m.evaluate
            resource = SimpleNamespace(RUSAGE_SELF=0,
                                       getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
            with contextlib.ExitStack() as stack:
                for target, name, value in ((c, "CACHE", cache), (c, "CACHE_PIN", cp),
                        (c, "LABELS", labels), (c, "LABEL_PIN", lp)):
                    stack.enter_context(patch.object(target, name, value))
                for target, name in ((h, "allocation"), (h, "output_guard"),
                                     (r, "frozen_sizes"), (h, "frozen_parity")):
                    stack.enter_context(patch.object(target, name))
                stack.enter_context(patch.object(c, "source_identity",
                    return_value=dict(revision="synthetic-only", dirty=False)))
                stack.enter_context(patch.object(c, "authenticate_labels",
                    side_effect=lambda: auth(labels, lp)))
                stack.enter_context(patch.object(c, "join",
                    side_effect=lambda md, rr: join(md, rr, False)))
                stack.enter_context(patch.object(h, "Audit",
                    side_effect=lambda mm, rr, rows: audit_class(mm, rr, rows, audit, ap)))
                # Spatial pooling has dedicated real-shape tests. Here inject an A
                # engineering matrix to keep actual loader/cache footprint <100KB.
                a = np.tile(z.history, (1, 127))[:, :5680]
                self.assertEqual(a.shape, (16, 5680))
                history_mock = stack.enter_context(patch.object(h, "history_features", return_value=a))
                stack.enter_context(patch.object(f, "FeatureBank",
                    side_effect=lambda *args: bank_class(*args, repeats=2)))
                stack.enter_context(patch.object(h, "train_population",
                    side_effect=lambda *args: train(*args, grid=(.01, .1), splits=2)))
                stack.enter_context(patch.object(m, "evaluate",
                    side_effect=lambda *args, **kw: evaluate(*args, draws=17, **kw)))
                if os.name == "nt":
                    stack.enter_context(patch.dict(sys.modules, {"resource": resource}))
                stack.enter_context(patch.dict(os.environ,
                    {"SLURM_JOB_ID": "synthetic", "SLURM_CPUS_PER_TASK": "1"}))
                loader = stack.enter_context(patch.object(g, "load_cache", wraps=g.load_cache))
                out = root / "out"
                out.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    h.run(out)
                # Mock call history otherwise owns the released feature mmap on Windows.
                history_mock.reset_mock()
                self.assertEqual(loader.call_count, 1)
                marker = d.decode((out / "verified.json").read_bytes())
                self.assertEqual(marker["schema"], h.SCHEMA)
                for name, pin in marker["artifacts"].items():
                    self.assertEqual(d.digest(out / name), pin)
                self.assertNotIn("failure.json", marker["artifacts"])
                report = d.decode((out / "report.json").read_bytes())
                self.assertEqual(len(report["results"]), 4)
                self.assertIn("<svg", (out / "report.html").read_text(encoding="utf-8"))
                oof = [json.loads(line) for line in (out / "oof.jsonl").read_bytes().splitlines()]
                self.assertEqual(len(oof), 30)
                self.assertEqual(len((out / "folds.jsonl").read_bytes().splitlines()), 15)
                for row in oof:
                    self.assertEqual(row["scores"]["0.5"]["A"], row["scores"]["0.75"]["A"])
                    if row["population"] == "without_sg":
                        self.assertNotEqual(row["map"], c.SG)
                # Corrupt either source: no training and no accepted marker.
                for path in (cache / "arrays/cosines.npy", audit / "full-linear11-scores.npy"):
                    raw = path.read_bytes()
                    path.write_bytes(raw + b" ")
                    failed = root / ("failed-"+path.parent.name)
                    failed.mkdir()
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                        h.run(failed)
                    self.assertFalse((failed / "verified.json").exists())
                    self.assertEqual(d.decode((failed / "failure.json").read_bytes())["exit_status"], 1)
                    path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    audit_class(z.bank, None, z.rows, audit, "0"*64)
                gc.collect()

    def test_production_guards_marker_and_grammar(self):
        for name in ("cpu_h12.py", "h12_features.py", "h12_metrics.py", "test_cpu_h12.py"):
            ast.parse((h.HERE / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        env = dict(SLURM_JOB_ID="1", SLURM_NNODES="1", SLURM_NTASKS="1",
            SLURM_CPUS_PER_TASK="8", SLURM_MEM_PER_NODE="65536", CUDA_VISIBLE_DEVICES="")
        env.update({k: "1" for k in d.THREADS})
        h.allocation(env, "compute", (3, 9))
        for key, value in (("SLURM_CPUS_PER_TASK", "65"), ("SLURM_NNODES", "2"),
                           ("CUDA_VISIBLE_DEVICES", "0"), ("SLURM_JOB_GPUS", "0"),
                           ("OPENBLAS_NUM_THREADS", "8")):
            with self.assertRaises(ValueError):
                h.allocation(dict(env, **{key: value}), "compute", (3, 9))
        with self.assertRaises(ValueError):
            h.frozen_parity(dict(full=dict(directed_pairs=1), without_sg=dict(directed_pairs=2)))
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp)
            d.save(root / "evidence.json", b"{}\n")
            with self.assertRaises(ValueError):
                h.publish_marker(root, {"evidence.json": "0"*64}, {})
            self.assertFalse((root / "verified.json").exists())
            hashes = {"evidence.json": d.digest(root / "evidence.json")}
            h.publish_marker(root, hashes, {})
            before = (root / "verified.json").read_bytes()
            (root / "verification.pending.json").unlink()
            with self.assertRaises(FileExistsError):
                h.publish_marker(root, hashes, {})
            self.assertEqual((root / "verified.json").read_bytes(), before)
        launcher = (h.HERE / "run_h12.sbatch").read_text()
        for term in ("--gpus", "--gres", "--nodelist", "--cpu-bind", "--hint", "--ntasks-per-core"):
            self.assertNotIn(term, launcher)
        self.assertIn("#SBATCH --nodes=1", launcher)
        self.assertIn("#SBATCH --cpus-per-task=8", launcher)


if __name__ == "__main__":
    unittest.main()
