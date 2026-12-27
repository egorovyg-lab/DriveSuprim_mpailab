"""Synthetic engineering checks for H2; no data files or cluster access."""
import copy
import hashlib
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.drivememdyn.h2 import old, run, transfer as t


def path(x, y=0, step=1):
    return [[0., 0., 0.] if i < step else [x, y, 0.] for i in range(1, 41)]


def metric(value):
    return dict.fromkeys(t.SAFETY, 1.) | {"pdm_score": value}


def fixture(base=0.4):
    ids = list(reversed(range(256)))
    scores = [metric(1.) for _ in ids]
    scores[2] = metric(base)
    paths = [path(i) for i in ids]
    center = dict(token="a", prefix="prefix", command="left")
    row = dict(token="a", command="left", absolute_ids=ids, map="city", baseline=base,
               oracle=1., R=1.-base)
    episode = dict(token="a", session_id="prefix", log_name="prefix_000_100", map_name="city",
                   candidate_ids=ids, selected_local=2, selection_scores=[0., 0., 1.] + [0.]*253,
                   trajectories=paths, baseline_id=253, final_traj=paths[2],
                   query_authorized=False, offline=scores,
                   oracle=dict(candidate_id=253 if base == 1. else 255, regret=1.-base))
    return row, center, episode


class DonorTest(unittest.TestCase):
    def test_baseline_ties_are_not_corrections(self):
        view, _, ties = old.unpack(*fixture(1.), {})
        self.assertEqual(ties, [])
        self.assertEqual(view["baseline"], 253)

    def test_exact_ties_and_stable_order(self):
        row, c, e = fixture()
        e["offline"][1] = metric(1.-1e-14)
        view, _, ties = old.unpack(row, c, e, {})
        self.assertEqual(ties[:2], [255, 252])
        self.assertEqual([view["ranks"][i] for i in (253, 255, 254)], [1, 2, 3])
        self.assertEqual(set(view), {"baseline", "ranks"})
        e["oracle"]["candidate_id"] = 252
        with self.assertRaisesRegex(ValueError, "B identity"):
            old.unpack(row, c, e, {})

    def test_same_id_requires_same_plan_and_role(self):
        row, c, e = fixture()
        with self.assertRaisesRegex(ValueError, "geometry"):
            old.unpack(row, c, e, {255: path(1)})
        with self.assertRaisesRegex(ValueError, "identity"):
            old.unpack(row, dict(c, prefix="other"), e, {})
        e["selection_scores"][0] = 1.
        with self.assertRaisesRegex(ValueError, "baseline"):
            old.unpack(row, c, e, {})

    def test_driver_sample_indices_mean_xy_and_deterministic_tie(self):
        demo = [(float(i), 0.) for i in range(1, 9)]
        a = path(100.)
        a[4::5] = [[x, y, 99.] for x, y in demo]
        b = copy.deepcopy(a)
        b[4][1] = 3.
        other = copy.deepcopy(a)
        for p in other[4::5]:
            p[1] = .5
        # Mean Euclidean 3/8 < 1/2, but not RMS, distance at t=4 or export order.
        self.assertEqual(old.d1([2, 7], {2: other, 7: b}, demo), 7)
        self.assertEqual(old.d1([9, 7], {9: a, 7: a}, demo), 7)
        with self.assertRaisesRegex(ValueError, "complete"):
            old.d1([9, 7], {9: a, 7: a}, demo[:-1])

    def test_driver_frame_time_and_initial_axes(self):
        frames = [dict(token=str(i), log_name="L", map_location="C", timestamp=i*500000,
                       ego2global_translation=[9., 7.+i, 0.], ego2global_rotation=[1, 0, 0, 0])
                  for i in range(10)]
        stub = types.SimpleNamespace(Quaternion=lambda *args: types.SimpleNamespace(
            yaw_pitch_roll=(math.pi/2, 0., 0.)))
        with patch.dict("sys.modules", pyquaternion=stub):
            xy = old.demonstration(frames, "1", "L", 500000, "C")
            self.assertAlmostEqual(xy[-1][0], 8.)
            self.assertAlmostEqual(xy[-1][1], 0.)
            frames[4]["timestamp"] += 50001
            with self.assertRaisesRegex(ValueError, "alignment"):
                old.demonstration(frames, "1", "L", 500000, "C")

    def test_untrusted_raw_log_not_deserialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            name = "offline_only/trainval/L.pkl"
            (root/name).parent.mkdir(parents=True)
            (root/name).write_bytes(b"bad")
            files = {str(i): {} for i in range(29043)}
            files[name] = dict(sha256="0"*64, size=3)
            meta = dict(status="PASS", index_sha256=old.PACK_INDEX,
                        query_authorized=False, files=len(files))
            with patch.object(old, "PACK", root), patch.object(old, "read",
                 side_effect=[meta, dict(files=files)]), patch.object(old.pickle, "loads") as loads:
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    old.resolve_drivers({"L": [dict(log_sha256="0"*64)]}, {}, [])
                loads.assert_not_called()


class TransferTest(unittest.TestCase):
    def test_marker_publication_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "check_revision"):
            out, pins = Path(tmp), {}
            run.publish(out, pins, "e10.json", {"test": 1})
            sha = run.seal(out, "e10.verified.json", "schema", pins, "rev", "job")
            self.assertEqual(run.read(out/"e10.verified.json", sha)["artifacts"], pins)
            (out/"e10.verified.json.pending").unlink()
            with self.assertRaises(FileExistsError):
                run.seal(out, "e10.verified.json", "other", pins, "newrev", "job")
            self.assertEqual(run.read(out/"e10.verified.json", sha)["revision"], "rev")

    def test_no_donor_shopping_or_self_input(self):
        views = [dict(baseline=9, ranks={9: 1, 4: 2})]*3
        pools = [[1, 2], [0, 2], [1, 0]]
        y = dict(B=[4, 17, 4])
        first = t.select(views, pools, y)[0]
        self.assertEqual(first["B"]["current"]["hits"], [])  # ID 17 absent, no backfill
        self.assertEqual(first["B"]["uniform"]["hits"], [[4, 2, 1]])
        y["B"][0] = None
        self.assertEqual(first, t.select(views, pools, y)[0])
        for invalid in ([], [0], [1, 1], [-1], [3]):
            with self.assertRaisesRegex(ValueError, "donor role"):
                t.select(views, [invalid] + pools[1:], y)

    def test_exact_random_expectation_not_averaged_over_hits(self):
        view = dict(baseline=10, ranks={10: 1, 9: 64, 8: 65, 7: 67})
        trial = t.proposals(view, [None, 50, 10, 9, 9, 8, 7, 7])
        scores = {10: metric(.5), 9: metric(.75), 8: metric(0.), 7: metric(.5)}
        for name in t.SAFETY[:2]:
            scores[9][name] = 0.
        r = t.score(trial, 10, scores, 256)
        self.assertEqual([r[k]*8 for k in ("no_fix", "missing", "exact", "same", "switch",
                         "win", "loss", "tie", "safety_loss")], [1, 1, 6, 1, 5, 2, 1, 2, 2])
        self.assertEqual((r["gain_pp"], r["ceiling_pp"], r["loss_pp"]), (0., 6.25, 6.25))
        s = t.score(trial, 10, scores, 64)
        self.assertEqual((s["gain_pp"], s["exact"], s["missing"]), (6.25, 3/8, 4/8))

    def test_direction_independent_of_id_and_support(self):
        ref = t.first_offset(path(0.), path(.5, step=4))
        d = t.first_offset(path(0.), path(-.7, step=15))
        self.assertIsNone(t.first_offset(path(0.), path(.4999)))
        self.assertEqual(ref, (4, 1., 0.))
        compare = t.alignment([ref, ref, None], [d, ref, None], [[0], [1, 2], [0, 2]])
        self.assertEqual(compare["n"], dict(both=1.5, center_only=.5, neither=.5, donor_only=.5))
        self.assertAlmostEqual(compare["cosine"], -1/3)
        self.assertAlmostEqual(compare["abs_dt_s"], 1.1/1.5)
        self.assertIsNone(t.alignment([None], [d], [[0]])["cosine"])

    def test_seal_then_paired_report(self):
        c = [dict(prefix=p) for p in ("p", "q", "r")]
        views = [dict(baseline=100, ranks={100: 1, 101: 2, 102: 3})]*3
        pools = [[1, 2], [0, 2], [1, 0]]
        targets = dict(B=[None, 101, 102], D1=[None, 102, 102])
        labels = [{100: metric(1.), 101: metric(0.), 102: metric(1.)},
                  {100: metric(0.), 101: metric(1.), 102: metric(1.)},
                  {100: metric(0.), 101: metric(.2), 102: metric(.2)}]
        with tempfile.TemporaryDirectory() as tmp:
            pins = {}
            out = Path(tmp)
            f = run.publish(out, pins, "offers.json", dict(
                rows=t.select(views, pools, targets), targets=targets))
            self.assertEqual(hashlib.sha256((out/"offers.json").read_bytes()).hexdigest(),
                             pins["offers.json"])
            with self.assertRaises(FileExistsError):
                run.publish(out, pins, "offers.json", {})
            with patch.object(run, "check_revision"):
                (out/"offers.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA"):
                    run.seal(out, "verified.json", "schema", pins, "rev", "job")
                self.assertFalse((out/"verified.json").exists())
        report, _ = t.evaluate(c, pools, f, labels, {100: path(0), 101: path(1), 102: path(-1)})
        self.assertEqual(report["counts"], dict(all=3, large=1, good=1))  # strict > 20
        table = report["pools"]["256"]
        self.assertAlmostEqual(table["variants"]["B_current"]["all"]["gain_pp"], -80/3)
        self.assertAlmostEqual(table["comparisons"]["D1_minus_B_current"]["delta_pp"], 100/3)
        self.assertEqual(table["variants"]["B_current"]["good"]["loss"], 1)


if __name__ == "__main__":
    unittest.main()
