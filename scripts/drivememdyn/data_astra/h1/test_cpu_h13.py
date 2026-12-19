"""Local synthetic ENGINEERING evidence; no server, private-data publication or H1 claim."""
import ast
import contextlib
import copy
import gc
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import cpu_h12 as h
import cpu_h13 as run
import h12_features as f
import h12_metrics as m
import h13_baseline as b
import h13_features as q
import h13_metrics as v
from test_cpu_h12 import fixture, make_inputs, TEMP_ROOT

c, d = h.c, h.d


def synthetic_bank(z, repeats=5, rows=None, ego=None, history=None, visual=None):
    a = np.tile(z.history, (1, 127))[:, :5680] if history is None else history
    dv, da = (z.dv, z.da) if ego is None else c.pair_distances(ego, z.pairs)
    return q.FeatureBank(z.rows if rows is None else rows, z.pairs,
        z.visual if visual is None else visual, dv, da, q.compact_history(a), repeats=repeats)


class FormulaIsolationTest(unittest.TestCase):
    def setUp(self):
        self.z = fixture()
        self.bank = synthetic_bank(self.z)
        self.train = np.arange(16) < 12
        self.val = (np.arange(16) >= 12) & (np.arange(16) < 14)

    def test_compact_formula_old_to_current_and_unchanged_ego_command(self):
        x = np.zeros((2, 5680), np.float32)
        for i in range(11):
            x[:, i*512:(i+1)*512] = i+1
        x[:, 5632:] = np.arange(48)
        compact = q.compact_history(x)
        self.assertEqual(compact.shape, (2, 560))
        np.testing.assert_allclose(compact[:, :512], sum(i*i for i in range(1, 12))/66,
                                   rtol=0, atol=1e-14)
        np.testing.assert_array_equal(compact[:, 512:], x[:, 5632:])
        for bad in (x[:, :500], x*float("nan")):
            with self.assertRaises(ValueError):
                q.compact_history(bad)

    def test_relative_raw_total_mean_real_donors_padding_and_empty(self):
        base = np.zeros((4, 29))
        exp = np.zeros((4, 40))
        base[:, -2] = [3, 1, 0, 5]
        base[:, :5] = [1, .8, .2, .7, .4]
        base[:, 5:10] = [.4, .2, .8, .1, .6]
        exp[:, 29:34] = [100, 30, 2, 50, 0]
        for alpha in f.WEIGHTS:
            got = q.relative_features(base, exp, alpha)
            for i, k in enumerate([3, 1, 0, 5]):
                totals = alpha*base[i, :k]+(1-alpha)*base[i, 5:5+k]
                expected = (totals-totals.mean())*exp[i, 29:29+k] if k else []
                np.testing.assert_array_equal(got[i, :k], expected)
                np.testing.assert_array_equal(got[i, k:], 0)
        base[0, -2] = 2.5
        with self.assertRaises(ValueError):
            q.relative_features(base, exp, .5)

    def test_exact_H12_base_context_and_five_permutation_parity(self):
        old_trace, trace = [], []
        original = f.FeatureBank(self.z.rows, self.z.pairs, self.z.visual,
            self.z.dv, self.z.da, self.bank.history)
        old = original.context(self.train, self.val, "full", old_trace)
        new = self.bank.context(self.train, self.val, "full", trace)
        self.assertEqual(trace, old_trace)
        for alpha in f.WEIGHTS:
            for new_key, old_key in [("Crel", "C")]+[("Drel%d" % i, "D%d" % i) for i in range(5)]:
                self.assertEqual(new[alpha][new_key].shape, (16, 45))
                np.testing.assert_array_equal(new[alpha][new_key][:, :40], old[alpha][old_key])
                np.testing.assert_array_equal(new[alpha][new_key][:, 40:],
                    q.relative_features(old[alpha]["B"], old[alpha][old_key], alpha))
            np.testing.assert_array_equal(new[alpha]["Acompact"], self.bank.history)
        # Do not silently rerank, diversity-filter, or change any joint assignment.
        allowed = self.train.copy()
        allowed[:2] = False
        aa, sources, cells = self.bank.permute(allowed, "full")
        bb, other_sources, other_cells = original.permute(allowed, "full")
        np.testing.assert_array_equal(aa, bb)
        np.testing.assert_array_equal(sources, other_sources)
        self.assertEqual(cells, other_cells)

    def test_outer_validation_and_own_prefix_isolation(self):
        original = self.bank.context(self.train, self.val, "full")
        for mask, compare in ((~self.train, self.train),
                              (self.bank.prefixes == self.bank.prefixes[0],
                               self.bank.prefixes == self.bank.prefixes[0])):
            rows, ego = copy.deepcopy(self.z.rows), self.z.ego.copy()
            history = np.tile(self.z.history, (1, 127))[:, :5680]
            for i in np.flatnonzero(mask):
                rows[i]["R256_pp"], rows[i]["baseline_pp"] = 88, 12
            # Own ego/history may affect its own query: perturb only forbidden external inputs.
            if np.array_equal(mask, ~self.train):
                ego[mask] += 100000
                history[mask] += 100000
            other = synthetic_bank(self.z, rows=rows, ego=ego, history=history)
            changed = other.context(self.train, self.val, "full")
            for alpha in f.WEIGHTS:
                for model in q.methods():
                    np.testing.assert_array_equal(original[alpha][model][compare],
                                                  changed[alpha][model][compare])
        active = np.array([row["map"] != c.SG for row in self.z.rows])
        trace = []
        held = self.bank.prefixes[0]
        self.bank.context(active & (self.bank.prefixes != held),
                          active & (self.bank.prefixes == held), "without_sg", trace)
        sg = set(self.bank.prefixes[~active])
        self.assertTrue(all(not sg & set(t["donor_prefixes"]+t["query_prefixes"]) for t in trace))

    def test_outer_labels_do_not_change_fit_and_compact_fitted_once(self):
        active = np.ones(16, bool)
        held = self.bank.prefixes[-1]
        calls = []
        fit = h.fit_predict
        def capture(xt, y, xe, regularization):
            calls.append(xt.shape[1])
            return fit(xt, y, xe, regularization)
        with patch.object(h, "fit_predict", side_effect=capture):
            ids, pred, ev = run.outer_fold(self.bank, active, "full", held, (.01,), 2)
        self.assertEqual(calls.count(560), 3)  # two inner fits plus final; not per mixture
        self.assertEqual(calls.count(45), 36)  # six retrieval models x two mixtures x 3 fits
        rows = copy.deepcopy(self.z.rows)
        for i in ids:
            rows[i]["R256_pp"], rows[i]["baseline_pp"] = 100, 0
        other = synthetic_bank(self.z, rows=rows)
        _, changed, evidence = run.outer_fold(other, active, "full", held, (.01,), 2)
        self.assertEqual(ev, evidence)
        for alpha in f.WEIGHTS:
            for model in q.methods():
                np.testing.assert_array_equal(pred[alpha][model], changed[alpha][model])
        np.testing.assert_array_equal(pred[.5]["Acompact"], pred[.75]["Acompact"])

    def test_serial_parallel_exact_parity(self):
        bank = synthetic_bank(self.z, repeats=1)
        active = np.ones(16, bool)
        with contextlib.redirect_stdout(io.StringIO()):
            a, sa = run.train_population(bank, active, "full", io.BytesIO(), io.BytesIO(),
                                        workers=1, grid=(.01,), splits=2)
            z, sz = run.train_population(bank, active, "full", io.BytesIO(), io.BytesIO(),
                                        workers=2, grid=(.01,), splits=2)
        for alpha in f.WEIGHTS:
            for model in q.methods(1):
                np.testing.assert_array_equal(a[alpha][model], z[alpha][model])
                if model != "Acompact":
                    np.testing.assert_array_equal(sa[alpha][model], sz[alpha][model])


class MetricsTest(unittest.TestCase):
    def test_bootstrap_2000_paired_drel_mean_metrics_and_budgets_ties(self):
        rows = fixture().rows
        scores = np.array([.5, .5, .9, .1]*4)
        pred = {key: scores.copy() for key in ("A", "B", "C")+q.methods()+
                tuple("D%d" % i for i in range(5))}
        pred["Drel0"] = 1-scores
        support = {key: None if key in ("A", "Acompact") else np.full(16, 5) for key in pred}
        result = v.evaluate(rows, pred, support, "full")
        self.assertEqual(result["bootstrap"]["draws"], 2000)
        ap_mean = np.mean([result["models"]["Drel%d" % i]["AP"] for i in range(5)])
        self.assertEqual(result["shuffled_mean_metrics"]["Drel_mean"]["metrics"]["AP"], ap_mean)
        self.assertAlmostEqual(result["paired"]["Crel-minus-Drel_mean"]["AP"]["estimate"],
                               result["models"]["Crel"]["AP"]-ap_mean)
        for key in ("Crel-minus-C", "Crel-minus-B", "Acompact-minus-A", "Crel-minus-Acompact"):
            self.assertEqual(result["paired"][key]["AP"]["percentile_95"], [0, 0])
        for key, count in (("top5pct", 1), ("top10pct", 2), ("top20pct", 4), ("top208", 16)):
            item = result["budgets"]["Crel"][key]
            self.assertEqual(item["k"], count)
            self.assertEqual(item["cohorts"]["all"]["selected"], count)
        top = v.budgets(rows, np.full(16, .5), "without_sg")
        self.assertNotIn("top208", top)
        self.assertEqual(top["top10pct"]["boundary_tie_n"], 16)
        selected = sorted(rows, key=lambda x: x["token"])[:2]
        self.assertEqual(top["top10pct"]["cohorts"]["R256_gt20"]["selected"],
                         sum(row["R256_pp"] > 20 for row in selected))
        zeros = [dict(row, R256_pp=0, baseline_pp=100) for row in rows]
        empty = v.evaluate(zeros, pred, support, "without_sg", draws=3)
        self.assertIsNone(empty["budgets"]["Crel"]["top5pct"]["captured_large_regret_fraction"])
        self.assertEqual(empty["paired"]["Crel-minus-C"]["AP"]["empty"], 3)

    def test_nonensemble_mean_differs_from_average_prediction_metric(self):
        rows = fixture().rows
        y = c.cohort_mask(rows, "R256_gt20").astype(float)
        pred = {key: .1+.8*y for key in ("A", "B", "C")+q.methods(2)+("D0", "D1")}
        pred["Drel1"] = .9-.8*y
        support = {key: None for key in pred}
        result = v.evaluate(rows, pred, support, "full", draws=7)
        mean = result["shuffled_mean_metrics"]["Drel_mean"]["metrics"]["AP"]
        ensemble = m.diagnostics(rows, (pred["Drel0"]+pred["Drel1"])/2)["AP"]
        self.assertNotEqual(mean, ensemble)


class EntryTest(unittest.TestCase):
    def test_actual_h12_then_h13_entry_and_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp).resolve()
            z, cache, labels, audit, cp, lp, ap = make_inputs(root)
            auth, join, audit_class = c.authenticate_labels, c.join, h.Audit
            train12, train13, evaluate = h.train_population, run.train_population, v.evaluate
            baseline_class = b.Baseline
            sources = {"scripts/drivememdyn/data_astra/h1/cpu_h12.py": d.digest(h.HERE / "cpu_h12.py")}
            resource = SimpleNamespace(RUSAGE_SELF=0,
                                       getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
            with contextlib.ExitStack() as stack:
                for name, value in (("CACHE", cache), ("CACHE_PIN", cp),
                                    ("LABELS", labels), ("LABEL_PIN", lp)):
                    stack.enter_context(patch.object(c, name, value))
                for target, name in ((h, "allocation"), (h, "output_guard"),
                                     (run, "output_guard"), (h.r, "frozen_sizes"), (h, "frozen_parity")):
                    stack.enter_context(patch.object(target, name))
                stack.enter_context(patch.object(c, "source_identity", return_value=dict(
                    revision=b.REVISION, dirty=False, sources=sources)))
                stack.enter_context(patch.object(c, "authenticate_labels", side_effect=lambda: auth(labels, lp)))
                stack.enter_context(patch.object(c, "join", side_effect=lambda md, rr: join(md, rr, False)))
                stack.enter_context(patch.object(h, "Audit",
                    side_effect=lambda mm, rr, rows: audit_class(mm, rr, rows, audit, ap)))
                a = np.tile(z.history, (1, 127))[:, :5680]
                history = stack.enter_context(patch.object(h, "history_features", return_value=a))
                stack.enter_context(patch.object(h, "train_population",
                    side_effect=lambda *args: train12(*args, grid=(.01,))))
                stack.enter_context(patch.object(run, "train_population",
                    side_effect=lambda *args: train13(*args, grid=(.01,))))
                stack.enter_context(patch.object(v, "evaluate",
                    side_effect=lambda *args: evaluate(*args, draws=17)))
                stack.enter_context(patch.dict(os.environ,
                    {"SLURM_JOB_ID": "367603", "SLURM_CPUS_PER_TASK": "8"}))
                stack.enter_context(patch.object(sys, "argv",
                    ["scripts/drivememdyn/data_astra/h1/cpu_h12.py", b.ROOT.as_posix()]))
                if os.name == "nt":
                    stack.enter_context(patch.dict(sys.modules, {"resource": resource}))
                old = root / "h12"
                old.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    h.run(old)
                pin = d.digest(old / "verified.json")
                stack.enter_context(patch.object(b, "Baseline",
                    side_effect=lambda rows, prov: baseline_class(rows, prov, old, pin)))
                out = root / "h13"
                out.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    run.run(out)
                history.reset_mock()  # release cache mmap references on Windows
                marker = d.decode((out / "verified.json").read_bytes())
                self.assertEqual(marker["schema"], run.SCHEMA)
                self.assertEqual(set(marker["artifacts"]), b.ARTIFACTS)
                for name, sha in marker["artifacts"].items():
                    self.assertEqual(d.digest(out / name), sha)
                self.assertNotIn("failure.json", marker["artifacts"])
                report = d.decode((out / "report.json").read_bytes())
                self.assertEqual(len(report["results"]), 4)
                self.assertIn("<svg", (out / "report.html").read_text(encoding="utf-8"))
                self.assertIn("boundary tie", (out / "report.html").read_text(encoding="utf-8"))
                oof = [d.decode(line) for line in (out / "oof.jsonl").read_bytes().splitlines()]
                folds = [d.decode(line) for line in (out / "folds.jsonl").read_bytes().splitlines()]
                self.assertEqual((len(oof), len(folds)), (30, 15))
                self.assertTrue(all(fold["H1.2_context_parity"] == "PASS" for fold in folds))
                for row in oof:
                    self.assertEqual(set(row["scores"]["0.5"]), set(q.methods()))
                    self.assertEqual(row["scores"]["0.5"]["Acompact"], row["scores"]["0.75"]["Acompact"])
                    self.assertIsNone(row["retrieval_selected_n"]["0.5"]["Acompact"])
                prov = d.decode((old / "provenance.json").read_bytes())
                ref = baseline_class(z.rows, prov, old, pin)
                bank = synthetic_bank(z)
                bank.baseline = ref
                active = np.ones(16, bool)
                train = active & (bank.prefixes != bank.prefixes[-1])
                test = active & ~train
                # Mutated expected context must STOP before any estimator is called.
                validation = f.group_folds(bank.rows, train)[0]
                val = train & np.isin(bank.prefixes, validation)
                fit_mask = train & ~val
                key = ("full", tuple(sorted(set(bank.prefixes[fit_mask]))),
                       tuple(sorted(set(bank.prefixes[val]))))
                ref.contexts[key][0]["sigma_v2"] += 1
                with patch.object(h, "fit_predict") as fit:
                    with self.assertRaisesRegex(ValueError, "context parity"):
                        run.outer_fold(bank, active, "full", bank.prefixes[-1], (.01,))
                    fit.assert_not_called()
                # Corrupt each independent trusted input. No training/no marker.
                for k, path in enumerate((old / "oof.jsonl", old / "folds.jsonl",
                    old / "report.json", old / "execution.json", old / "verified.json",
                    audit / "full-linear11-scores.npy", cache / "arrays/cosines.npy")):
                    raw = path.read_bytes()
                    path.write_bytes(raw+b" ")
                    failed = root / ("failed%d" % k)
                    failed.mkdir()
                    with contextlib.redirect_stdout(io.StringIO()), patch.object(h, "fit_predict") as fit:
                        with self.assertRaises(ValueError):
                            run.run(failed)
                        fit.assert_not_called()
                    self.assertFalse((failed / "verified.json").exists())
                    self.assertEqual(d.decode((failed / "failure.json").read_bytes())["exit_status"], 1)
                    path.write_bytes(raw)
                # Re-sign synthetic artifacts to test semantic, not just hash guards.
                for name, mutate, message in (
                    ("execution.json", lambda x: x.update(revision="wrong"), "revision"),
                    ("report.json", lambda x: x["model"].update(C_grid=[1]), "protocol"),
                    ("provenance.json", lambda x: x.update(labels={}), "input binding")):
                    originals = {n: (old / n).read_bytes() for n in (name, "verified.json")}
                    obj = d.decode(originals[name])
                    mutate(obj)
                    (old / name).write_bytes(d.canonical(obj))
                    mark = d.decode(originals["verified.json"])
                    mark["artifacts"][name] = d.digest(old / name)
                    (old / "verified.json").write_bytes(d.canonical(mark))
                    with self.assertRaisesRegex(ValueError, message):
                        baseline_class(z.rows, prov, old, d.digest(old / "verified.json"))
                    for n, raw in originals.items():
                        (old / n).write_bytes(raw)
                gc.collect()

    def test_marker_last_grammar_and_cpu_launcher(self):
        for name in ("cpu_h13.py", "h13_features.py", "h13_metrics.py", "h13_baseline.py", "test_cpu_h13.py"):
            ast.parse((h.HERE / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        launcher = (h.HERE / "run_h13.sbatch").read_text()
        for term in ("--gpus", "--gres", "--nodelist", "--cpu-bind", "--hint", "--ntasks-per-core"):
            self.assertNotIn(term, launcher)
        for term in ("#SBATCH --nodes=1", "#SBATCH --cpus-per-task=8", "h1-cpu.lock", "cpu_h13.py"):
            self.assertIn(term, launcher)
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp).resolve()
            d.save(root / "test.json", b"{}\n")
            with self.assertRaisesRegex(ValueError, "corruption"):
                run.publish_marker(root, {"test.json": "0"*64}, {})
            self.assertFalse((root / "verified.json").exists())
            hashes = {"test.json": d.digest(root / "test.json")}
            run.publish_marker(root, hashes, {})
            before = (root / "verified.json").read_bytes()
            (root / "verification.pending.json").unlink()
            with self.assertRaises(FileExistsError):
                run.publish_marker(root, hashes, {})
            self.assertEqual((root / "verified.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
