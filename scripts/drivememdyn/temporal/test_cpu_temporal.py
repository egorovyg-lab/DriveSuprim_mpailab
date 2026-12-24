"""Focused synthetic ENGINEERING evidence; no production files, query, GPU or Slurm."""
import ast
import contextlib
import copy
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cpu_temporal as t
from test_cpu_pilot import fixture
from test_rank_audit import small_pilot
# Load transitive loader imports BEFORE patch.dict(sys.modules): do not roll back
# extension-module imports between synthetic entries in the same interpreter.
import similarity

c, h, np, d = t.c, t.h, t.np, t.d
TEMP = str(Path.home() / "AppData/Local/Temp/opencode") if os.name == "nt" else None


class Capture:
    def __init__(self):
        self.scales = {}

    def fold(self, name, held, tn, qn, mode, scales):
        self.scales[name, held, mode] = scales


def identities(rows):
    return [{k: r[k] for k in ("token", "session_id", "command", "map")} for r in rows]


def build(rows, pairs, ego, visual, active=None, name="full"):
    dv, da = c.pair_distances(ego, pairs)
    if active is None:
        active = np.ones(len(rows), dtype=bool)
    ref = Capture()
    result = t.build_rankings(identities(rows), pairs, visual, dv, da, active,
                              name, ref, io.BytesIO())
    return result, ref


@contextlib.contextmanager
def synthetic_entry(root):
    """Run real H1.1 writer/loader/parity to construct reference, not invented scores.

    Only production resource/source/frozen-size guards are replaced. All hashing,
    binding, fold parity, ranking, numerical parity, output publication run normally.
    """
    f = small_pilot(root)
    source = dict(revision="synthetic-only", dirty=False)
    actual_pilot, auth, join, bind = h.Pilot, c.authenticate_labels, c.join, t.Reference.bind
    resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=0))
    with contextlib.ExitStack() as stack:
        for obj, name, value in ((c, "CACHE", f.cache), (c, "CACHE_PIN", f.cache_pin),
                                  (c, "LABELS", f.labels), (c, "LABEL_PIN", f.label_pin)):
            stack.enter_context(patch.object(obj, name, value))
        stack.enter_context(patch.object(c, "allocation"))
        stack.enter_context(patch.object(h, "output_guard"))
        stack.enter_context(patch.object(t, "output_guard"))
        stack.enter_context(patch.object(h, "frozen_sizes"))
        stack.enter_context(patch.object(h, "directed_sizes"))
        stack.enter_context(patch.object(c, "source_identity", return_value=source))
        stack.enter_context(patch.object(t, "source_identity", return_value=source))
        stack.enter_context(patch.object(h, "Pilot", side_effect=lambda: actual_pilot(f.pilot, f.pilot_pin)))
        stack.enter_context(patch.object(c, "authenticate_labels",
            side_effect=lambda: auth(f.labels, f.label_pin)))
        stack.enter_context(patch.object(c, "join", side_effect=lambda md, rr, expected=True: join(md, rr, False)))
        stack.enter_context(patch.object(t.Reference, "bind",
            lambda self, m, md: bind(self, m, md, False)))
        stack.enter_context(patch.dict(sys.modules, {"resource": resource} if os.name == "nt" else {}))
        stack.enter_context(patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic"}))
        audit = root / "audit"
        audit.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            h.run(audit)
        actual_reference = t.Reference
        pin = d.digest(audit / "verified.json")
        stack.enter_context(patch.object(t, "Reference", side_effect=lambda: actual_reference(audit, pin)))
        yield f, audit, actual_reference, pin


class TemporalMathTest(unittest.TestCase):
    def test_exact_three_weights_fixed_current_not_uniform11(self):
        expected = {"recent": list(range(1, 11)), "uniform_past": [5.5]*10,
                    "distant": list(range(10, 0, -1))}
        for mode, past in expected.items():
            w = t.weights(mode)
            self.assertEqual(w.dtype, np.dtype("float64"))
            np.testing.assert_array_equal(w, np.array(past + [11], dtype=np.float64)/66)
            self.assertAlmostEqual(float(w.sum()), 1)
            self.assertEqual(w[-1], 11/66)
            self.assertAlmostEqual(float(w[:-1].sum()), 55/66)
        np.testing.assert_array_equal(t.weights("recent"), c.time_weights("linear11"))
        self.assertNotEqual(t.weights("uniform_past")[-1], 1/11)
        with self.assertRaises(ValueError):
            t.weights("uniform11")

    def test_fp64_manual_scales_scores_exp_before_mean_and_ties(self):
        _, rows, pairs, ego, visual = fixture()
        # Nonstationary synthetic history: exercises separate scales for each mode.
        ego = ego.copy()
        for i in range(len(ego)):
            ego[i, :, :] += (i+1)*np.arange(11)[:, None]**2 * .013
        dv, da = c.pair_distances(ego, pairs)
        actual, ref = build(rows, pairs, ego, visual)
        held = rows[0]["session_id"]
        train = np.array([r["session_id"] != held for r in rows])
        keep = train[pairs[:, 0]] & train[pairs[:, 1]]
        scales = []
        for mode in t.MODES:
            w = t.weights(mode)
            sv = float(np.median(np.sum(dv[keep]*w, axis=1)))
            sa = float(np.median(np.sum(da[keep]*w, axis=1)))
            record = ref.scales["full", held, mode]
            self.assertAlmostEqual(record["sigma_v2"], sv)
            self.assertAlmostEqual(record["sigma_a2"], sa)
            self.assertEqual(record["eligible_train_pairs"], int(keep.sum()))
            scales.append(record["sigma_v2"])
            pool, sc = h.get_rank(actual[mode], 0)
            self.assertEqual(sc.dtype, np.dtype("float64"))
            for donor, score in zip(pool, sc):
                slot = next(k for k, p in enumerate(pairs) if set(p) == {0, int(donor)})
                v = float(np.sum(visual[slot].astype(np.float64)*w))
                dynamic = float(np.sum(np.exp(-.5*(dv[slot]/sv + da[slot]/sa))*w))
                np.testing.assert_allclose(score, [v, dynamic, .5*(v+dynamic)], rtol=2e-14, atol=2e-14)
        self.assertEqual(len(set(scales)), 3)
        pool, _ = c.rank_pool(np.array([0, 1, 2]), np.full((3, 3), -.5), ["z", "a", "m"], None)
        self.assertEqual(pool.tolist(), [1, 2, 0])

    def test_label_and_heldout_leakage_and_symmetric_population(self):
        _, rows, pairs, ego, visual = fixture()
        original, _ = build(rows, pairs, ego, visual)
        changed = copy.deepcopy(rows)
        for r in changed:
            r["R256_pp"], r["baseline_pp"] = 0, 100
        other, _ = build(changed, pairs, ego, visual)
        held = rows[0]["session_id"]
        train = np.array([r["session_id"] != held for r in rows])
        altered = ego.copy()
        altered[~train] += 100000
        dv, da = c.pair_distances(ego, pairs)
        ev, ea = c.pair_distances(altered, pairs)
        for mode in t.MODES:
            for k in t.RANK_KEYS:
                np.testing.assert_array_equal(original[mode][k], other[mode][k])
            self.assertEqual(c.fit_scales(pairs, train, dv, da, t.weights(mode)),
                             c.fit_scales(pairs, train, ev, ea, t.weights(mode)))
        active = np.array([r["map"] != c.SG for r in rows])
        without, scales = build(rows, pairs, ego, visual, active, "without_sg")
        for ds in without.values():
            self.assertTrue((np.diff(ds["offsets"])[~active] == 0).all())
            self.assertTrue(active[ds["donors"]].all())
        self.assertTrue(all(k[0] == "without_sg" for k in scales.scales))
        with self.assertRaises(ValueError):
            t.build_rankings(rows, pairs, visual, dv, da, active, "full", Capture(), io.BytesIO())
        with self.assertRaises(ValueError):
            c.fit_scales(pairs, train, dv*0, da, t.weights("distant"))

    def test_recent_minus_distant_sign_and_prefix_range(self):
        rows = [dict(token=str(i), session_id="p"+str(min(i, 2)),
                     baseline_pp=0 if i < 2 else 95, R256_pp=30 if i < 2 else 0)
                for i in range(7)]
        # Only center 0 changes: positive donor 1 ranks fifth vs sixth.
        ds = dict(offsets=np.array([0] + [6]*7), donors=np.array([2, 3, 4, 5, 1, 6]),
                  scores=np.zeros((6, 3)), active=np.ones(7, dtype=bool))
        datasets = {"full": {m: copy.deepcopy(ds) for m in t.MODES}}
        datasets["full"]["distant"]["donors"] = np.array([2, 3, 4, 5, 6, 1])
        stream = io.BytesIO()
        totals = t.analyze(rows, datasets, stream)["full"]["groups"]["all_prefixes"]
        key = "recent_minus_distant"
        item = totals["R256_gt20"]
        stats = item["paired"][key]
        self.assertEqual((stats["gains"], stats["losses"], stats["delta_pp"]), (1, 0, 50.))
        self.assertEqual(item["omit_one_prefix"][key],
                         dict(valid=3, omitted_empty=0, min_pp=0., max_pp=100.))
        self.assertEqual(totals["baseline_ge95"]["omit_one_prefix"][key]["omitted_empty"], 1)
        self.assertEqual(d.decode(stream.getvalue().splitlines()[0])["paired_hit_delta"][key], 1)
        populations = {name: dict(groups=dict(all_prefixes=copy.deepcopy(totals))) for name in t.SLICES}
        self.assertFalse(t.decision(populations)["continue_recency_check"])
        for pop in populations.values():
            groups = pop["groups"]["all_prefixes"]
            large = groups["R256_gt20"]
            large["paired"]["recent_minus_uniform_past"]["net"] = 1
            large["omit_one_prefix"][key]["min_pp"] = 1.
        self.assertTrue(t.decision(populations)["continue_recency_check"])
        groups["baseline_ge95"]["paired"][key]["net"] = 1
        self.assertTrue(t.decision(populations)["review_tradeoff"])
        large["omit_one_prefix"][key]["min_pp"] = -1.
        self.assertFalse(t.decision(populations)["continue_recency_check"])

    def test_hand_paired_counts_empty_negative_scores_and_prefix_denominators(self):
        b, a = np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 1, 0], dtype=bool)
        stats = t.paired(b, a, np.ones(4, dtype=bool))
        self.assertEqual(stats, dict(denominator=4, before_hits=2, after_hits=2, gains=1,
                                    losses=1, both=1, neither=1, net=0, delta_pp=0.))
        self.assertIsNone(t.paired(b, a, np.zeros(4, dtype=bool))["delta_pp"])
        rows = [dict(token=str(i), session_id="p"+str(i//2), baseline_pp=b, R256_pp=r)
                for i, (b, r) in enumerate(((0, 100), (95, 0), (0, 30), (100, 0)))]
        ds = dict(offsets=np.array([0, 1, 1, 2, 3]), donors=np.array([2, 1, 0]),
                  scores=np.full((3, 3), -.5), active=np.ones(4, dtype=bool))
        # Negative scores are NOT grounds for abstention; empty list false.
        ev = t.evaluate(rows, ds)
        self.assertEqual(ev["hit"].tolist(), [True, False, False, True])
        datasets = {"full": {m: copy.deepcopy(ds) for m in t.MODES}}
        datasets["full"]["uniform_past"]["donors"] = ds["donors"].copy()
        stream = io.BytesIO()
        report = t.analyze(rows, datasets, stream)
        groups = report["full"]["groups"]
        self.assertEqual(groups["all_prefixes"]["R256_gt20"]["modes"]["recent"]["hits"], 1)
        self.assertEqual(groups["all_prefixes"]["baseline_ge95"]["modes"]["recent"]["denominator"], 2)
        self.assertEqual(groups["p0"]["R256_gt20"]["modes"]["recent"]["denominator"], 1)
        self.assertEqual(len(stream.getvalue().splitlines()), 4)
        bad = copy.deepcopy(datasets)
        bad["full"]["distant"]["donors"][0] = 1
        with self.assertRaises(ValueError):
            t.analyze(rows, bad, io.BytesIO())


class TemporalEntryTest(unittest.TestCase):
    def test_normal_entry_parity_formats_provenance_no_clobber_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root = Path(tmp).resolve()
            with synthetic_entry(root) as (f, audit, reference_cls, pin):
                out = root / "out"
                out.mkdir()
                with patch.object(c, "authenticate_labels", side_effect=AssertionError("no A9 label reads")):
                    with contextlib.redirect_stdout(io.StringIO()):
                        t.run(out)
                marker_pin = d.digest(out / "verified.json")
                marker = t.verify_output(out, marker_pin)
                self.assertEqual(set(marker["artifacts"]), t.ARTIFACTS)
                report = d.decode((out / "report.json").read_bytes())
                for name, count in (("full", 24), ("without_sg", 12)):
                    self.assertEqual(report["recent_parity"][name]["directed_pairs"], count)
                    self.assertEqual(report["recent_parity"][name]["top5_max_abs_delta"], 0.)
                    totals = report["populations"][name]["groups"]["all_prefixes"]
                    self.assertEqual(totals["all"]["modes"]["recent"]["denominator"], 8 if name == "full" else 6)
                    for mode in t.MODES:
                        sc = np.load(out / (name+"-"+mode+"-scores.npy"), allow_pickle=False)
                        self.assertEqual(sc.shape, (count, 3))
                        self.assertEqual(sc.dtype, np.dtype("float64"))
                trace = [d.decode(line) for line in (out / "per_center.jsonl").read_bytes().splitlines()]
                self.assertEqual(len(trace), 14)
                self.assertEqual(set(trace[0]["modes"]), set(t.MODES))
                folds = [d.decode(line) for line in (out / "folds.jsonl").read_bytes().splitlines()]
                self.assertEqual(len(folds), 21)
                self.assertEqual(report["provenance"]["h1_1"]["verified_sha256"], pin)
                # Atomic marker publication refuses both corrupt payload and existing marker.
                with self.assertRaises(FileExistsError):
                    t.publish_marker(out, marker["artifacts"], marker["provenance"])
                with self.assertRaises(FileExistsError):
                    with contextlib.redirect_stdout(io.StringIO()):
                        t.run(out)
                (out / "summary.txt").write_bytes(b"corruption")
                with self.assertRaises(ValueError):
                    t.verify_output(out, marker_pin)
                # A changed upstream artifact is rejected, even under the same marker.
                (audit / "centers.jsonl").write_bytes(b"{}\n")
                with self.assertRaises(ValueError):
                    reference_cls(audit, pin)

    def test_negative_parity_and_center_alignment_stop_without_marker(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root = Path(tmp).resolve()
            with synthetic_entry(root) as (f, audit, reference_cls, pin):
                ref = reference_cls(audit, pin)
                rows = ref.bind(f.manifest, f.metadata)
                actual, _ = build(rows, f.pairs, f.ego, f.visual)
                ds = actual["recent"]
                good = t.compare_recent(rows, "full", ds, ref)
                self.assertEqual(good["top5_max_abs_delta"], 0)
                for kind in ("score", "tolerance_boundary", "id", "count"):
                    bad = copy.deepcopy(ds)
                    if kind == "score":
                        bad["scores"][0, 2] += 1e-8
                    elif kind == "tolerance_boundary":
                        bad["scores"][0, 2] += 2.5e-12
                    elif kind == "id":
                        bad["donors"][:2] = bad["donors"][:2][::-1]
                    else:
                        bad["offsets"][1] -= 1
                    with self.assertRaises(ValueError):
                        t.compare_recent(rows, "full", bad, ref)
                bad = copy.deepcopy(f.metadata)
                bad["centers"][0]["command"] = "right"
                with self.assertRaises(ValueError):
                    ref.bind(f.manifest, bad)
                bad = copy.deepcopy(f.metadata)
                bad["centers"][0]["frame_ids"] = bad["centers"][0]["frame_ids"][::-1]
                with self.assertRaises(ValueError):
                    ref.bind(f.manifest, bad)
                key = next(iter(ref.folds))
                fold = ref.folds[key]
                scales = copy.deepcopy(fold["scales"]["linear11"])
                scales["sigma_v2"] += 1.
                with self.assertRaises(ValueError):
                    ref.fold(*key, fold["train_n"], fold["test_n"], "recent", scales)
                ref.centers[0]["y"] = 0
                with self.assertRaises(ValueError):
                    ref.bind(f.manifest, f.metadata)
                out = root / "stopped"
                out.mkdir()
                with patch.object(t, "compare_recent", side_effect=ValueError("injected nonparity")):
                    with self.assertRaisesRegex(ValueError, "nonparity"):
                        t.run(out)
                self.assertFalse((out / "verified.json").exists())
                self.assertTrue((out / "failure.json").exists())
                folds = [d.decode(line) for line in (out / "folds.jsonl").read_bytes().splitlines()]
                self.assertEqual({row["mode"] for row in folds}, {"recent"})
                # Fixed source pins are not command-line tunables.
                with self.assertRaises(ValueError):
                    reference_cls(audit, "0"*64)

    def test_production_guards_counts_allocation_and_python39_grammar(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            with self.assertRaises(ValueError):
                t.output_guard(Path(tmp).resolve())
        with self.assertRaises(ValueError):
            c.allocation({}, "local", (3, 9))
        with self.assertRaises(ValueError):
            h.directed_sizes("full", {"recent": {"donors": []}})
        with self.assertRaises(ValueError):
            h.frozen_sizes(dict(centers=8, frames=88, pair_count=12, exit_status=0))
        for filename in ("cpu_temporal.py", "test_cpu_temporal.py"):
            ast.parse((t.HERE / filename).read_text(encoding="utf-8"), feature_version=(3, 9))


if __name__ == "__main__":
    unittest.main()
