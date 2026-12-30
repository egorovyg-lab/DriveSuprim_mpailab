"""Synthetic engineering evidence only; no external data, fit, or scorer."""
import copy
import json
import unittest

import numpy as np

from scripts.drivememdyn.h3 import selector as h3
from scripts.drivememdyn.mvp import selector as s


def fixture():
    ids = [8001, 41, 7003] + list(range(100, 353))
    paths = [[[float(k), float(t), 0.] for t in range(40)] for k in ids]
    export = dict(token="synthetic", candidate_ids=ids, trajectories=paths,
                  selected_local=2, baseline_id=7003, final_traj=paths[2],
                  selection_scores=[1., 1., 2.] + [0.]*253)
    matches = {k: dict(donor_id=500+i, cosine=.5, tied=False) for i, k in enumerate(ids)}
    outcomes = {500+i: dict(pdm_score=.5, **{k: .5 for k in h3.HEADS}) for i in range(256)}
    pred = np.zeros((255, 6))
    pred[:2, 0] = [2., 1.]
    return export, pred, matches, outcomes


class SelectorTest(unittest.TestCase):
    def test_switch_next_allowed_and_evidence(self):
        e, p, m, o = fixture()
        before = copy.deepcopy((e, m, o))
        o[501]["pdm_score"] = .6
        r = s.decide(e, p, m, o)
        self.assertEqual((r["baseline"], r["no_memory"], r["mvp"]), (7003, 8001, 41))
        self.assertTrue(r["switched"])
        self.assertEqual((r["eligible"], r["supported"], r["reason"]), (2, 1, "switch"))
        self.assertEqual(r["baseline_traj"], e["final_traj"])
        self.assertEqual(r["final_traj"], e["trajectories"][1])
        self.assertEqual(len(r["evidence"]), 256)
        self.assertAlmostEqual(r["evidence"][1]["delta_pp"], 10.)
        self.assertEqual(set(r["evidence"][1]["donor_metrics"]), {"pdm_score", *h3.HEADS})
        self.assertIsNone(r["evidence"][2]["prediction"])
        json.dumps(r, allow_nan=False)
        self.assertEqual((e, m), before[:2])
        expected = before[2]
        expected[501]["pdm_score"] = .6
        self.assertEqual(o, expected)

    def test_fallback_strict_comparisons_and_all_five_guards(self):
        e, p, m, o = fixture()
        r = s.decide(e, p, m, o)
        self.assertEqual((r["mvp"], r["supported"], r["reason"]), (7003, 0, "no_supported"))
        o[500]["pdm_score"] = np.nextafter(.5, 1.)
        self.assertEqual(s.decide(e, p, m, o)["mvp"], 8001)
        for j in range(1, 6):
            with self.subTest(head=j):
                q = p.copy()
                q[0, j] = -1.e-12
                self.assertEqual(s.decide(e, q, m, o)["mvp"], 7003)
        p[:, 0] = 0.
        r = s.decide(e, p, m, o)
        self.assertEqual((r["no_memory"], r["mvp"], r["reason"]), (7003, 7003, "no_eligible"))

    def test_ties_many_to_one_and_unchanged_no_memory(self):
        e, p, m, o = fixture()
        p[:2, 0] = 1.
        m[41] = dict(m[8001], tied=True)
        o[500]["pdm_score"] = .8
        r = s.decide(e, p, m, o)
        self.assertEqual((r["no_memory"], r["mvp"], r["supported"]), (8001, 8001, 2))
        self.assertTrue(r["evidence"][1]["tied"])
        self.assertEqual(s.view(e)["ranks"][8001], 2)
        self.assertEqual(r["no_memory"], h3.alternatives(s.view(e), p)[0])
        m[7003] = m[8001]
        self.assertFalse(s.decide(e, p, m, o)["switched"])

    def test_invalid_inputs(self):
        changes = [
            lambda e, p, m, o: m.pop(8001),
            lambda e, p, m, o: o.pop(755),
            lambda e, p, m, o: m[8001].update(donor_id=999),
            lambda e, p, m, o: m[8001].update(cosine=float("nan")),
            lambda e, p, m, o: m[8001].update(tied=1),
            lambda e, p, m, o: o[755].update(pdm_score=1.1),
            lambda e, p, m, o: o[755].pop(h3.HEADS[-1]),
            lambda e, p, m, o: e["candidate_ids"].__setitem__(0, 41),
            lambda e, p, m, o: e.update(selected_local=0),
            lambda e, p, m, o: e.update(final_traj=[[0.]*3]*40),
            lambda e, p, m, o: e.update(trajectories=[]),
            lambda e, p, m, o: p.__setitem__((0, 0), float("nan")),
        ]
        for i, change in enumerate(changes):
            with self.subTest(case=i):
                args = fixture()
                change(*args)
                with self.assertRaises(ValueError):
                    s.decide(*args)
        e, p, m, o = fixture()
        for bad in (p[:254], p.tolist()):
            with self.assertRaises(ValueError):
                s.decide(e, bad, m, o)
