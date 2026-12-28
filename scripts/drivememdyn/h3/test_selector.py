"""Synthetic engineering checks. No external data or cluster access."""
import math
import unittest

import numpy as np

from scripts.drivememdyn.h2 import old
from scripts.drivememdyn.h2.test_transfer import fixture, metric
from scripts.drivememdyn.h3 import run, selector as s


def view():
    keys = [255, 7, 0] + [k for k in range(1, 255) if k != 7]
    return dict(baseline=255, ranks={k: i+1 for i, k in enumerate(keys)})


def labels(q):
    return {k: metric(q) for k in range(256)}


class SelectorTest(unittest.TestCase):
    def test_feature_order_and_no_offline_input(self):
        row, c, e = fixture()
        e["logits"] = {name: [0.]*256 for name in s.HEADS}
        e["logits"][s.HEADS[0]][0] = math.log(3)
        e["trajectories"][0] = [[253., 3., 9.]]*20 + [[257., 0., -9.]]*20
        vocab = {}
        v, ys, _ = old.unpack(row, c, e, vocab)
        x = run.export_features(v, vocab, row, e)
        self.assertEqual(x.shape, (255, 12))
        self.assertAlmostEqual(x[0, 0], .25)
        self.assertEqual(x[0, 8:].tolist(), [-1., 2., 1.5, 3.5])
        self.assertEqual(s.targets(v, ys)[0].tolist(), [60., 0., 0., 0., 0., 0.])
        e.update(offline=None, oracle=None, admissible=None, map_name=None)
        self.assertTrue((run.export_features(v, vocab, row, e) == x).all())
        with self.assertRaisesRegex(ValueError, "rank order"):
            run.export_features(v, vocab, row, dict(e, selection_scores=[1.] + [0.]*255))
        e["logits"][s.HEADS[0]][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Model export"):
            run.export_features(v, vocab, row, e)

    def test_ridge_closed_form_and_train_only_scale(self):
        # Two collinear columns reduce to the same standardized predictor.
        x = np.zeros((3, 255, 12))
        x[:, :, 0], x[:, :, 1] = 2., 6.
        y = np.zeros((3, 255, 6))
        y[2] = [4., 1., 0., -2., 0., 3.]
        groups = [[0, 1], [2]]
        pred, folds = s.crossfit(x, y, groups)
        for j in range(6):
            self.assertAlmostEqual(pred[0, 0, j], y[2, 0, j]*2/(2+s.PENALTY))
        self.assertEqual(folds[0]["train_centers"], 1)
        y[:2] = -100.
        x[1] *= 100
        changed, fit = s.crossfit(x, y, groups)
        self.assertEqual(fit[0], folds[0])
        self.assertTrue((pred[0] == changed[0]).all())
        self.assertFalse((pred[2] == changed[2]).all())
        with self.assertRaisesRegex(ValueError, "partition"):
            s.crossfit(x, y, [[0, 1], [1, 2]])

    def test_freeze_no_offer_or_label_leakage(self):
        x = np.zeros((4, 255, 12))
        x[:, 1, 2] = 1.
        ys = [labels(.5) for _ in range(4)]
        for y in ys:
            y[0] = metric(1.)
        groups = [[0, 1], [2, 3]]
        first = run.freeze([view()]*4, x, ys, groups, [[0]]*4)
        self.assertEqual(first["rows"][0]["current"], 0)
        self.assertEqual(first["rows"][0]["no_memory"], 0)
        ys[0][0] = ys[1][0] = metric(0.)
        other = run.freeze([view()]*4, x, ys, groups, [[0], [None], [7], [None]])
        self.assertEqual(first["rows"][0], other["rows"][0])
        self.assertEqual(first["folds"][0], other["folds"][0])
        self.assertEqual(other["rows"][1]["no_memory"], 0)
        self.assertEqual(other["rows"][1]["current"], 255)
        self.assertEqual(other["rows"][2]["no_memory"], 255)

    def test_strict_gate_no_backfill_and_model_tie_break(self):
        pred = np.zeros((255, 6))
        pred[:2, 0] = 1.
        r = s.decide(view(), pred, [None, 0, 255])
        self.assertEqual((r["no_memory"], r["current"], r["uniform"]), (7, 255, [255, 0, 255]))
        for j in range(1, 6):
            p = pred.copy()
            p[0, j] = -1.e-10
            r = s.decide(view(), p, [7, 0])
            self.assertEqual((r["reason"], r["current"], r["no_memory"]), ("risk", 255, 0))
        pred[:] = 0.
        r = s.decide(view(), pred, [0, 7])
        self.assertEqual((r["reason"], r["current"], r["no_memory"]), ("nonpositive", 255, 255))
        with self.assertRaisesRegex(ValueError, "Relative"):
            s.decide(view(), pred, [256])

    def test_paired_actions_and_uniform_harm_before_averaging(self):
        pred = np.zeros((255, 6))
        pred[:2, 0] = [2., 1.]
        rows = [s.decide(view(), pred, [0, None, 7, 255]), s.decide(view(), pred*0, [None, 0])]
        y = labels(.5)
        y[0], y[7] = metric(1.), metric(0.)
        y[7][s.SAFETY[1]] = 0.
        report, by_center = run.evaluate([view()]*2, rows, [y, labels(1.)], [[0], [1]])
        u = by_center["uniform"][0]
        self.assertEqual((u["gain_pp"], u["switch"], u["win"], u["severe_loss"]), (0., .5, .25, .25))
        self.assertEqual((u["safety_loss"], u[s.SAFETY[1]]), (.25, .25))
        self.assertEqual(report["current_minus"]["uniform"]["delta_pp"], 25.)
        self.assertEqual(report["current_minus"]["no_memory"]["delta_pp"], 50.)
        self.assertEqual(report["variants"]["current"]["large"]["win"], 1)
        self.assertEqual(report["decision"], "STOP")  # some draws only include abstentions
        rows[0]["current"] = 7
        with self.assertRaisesRegex(ValueError, "Frozen"):
            run.evaluate([view()]*2, rows, [y, labels(1.)], [[0], [1]])

    def test_strict_decimal_loss_boundary(self):
        y = labels(.8)
        y[7], y[0], y[1] = metric(.6), metric(.5999999999999999), metric(.6000000000000001)
        self.assertEqual(run.measure(view(), [7], y)["severe_loss"], 0.)
        self.assertEqual(run.measure(view(), [0], y)["severe_loss"], 1.)
        self.assertEqual(run.measure(view(), [1], y)["severe_loss"], 0.)
        self.assertEqual(run.measure(view(), [0, 7, 7, 1], y)["severe_loss"], .25)
        y[255], y[7] = metric(.2), metric(0.)
        self.assertEqual(run.measure(view(), [7], y)["severe_loss"], 0.)

    def test_continue_requires_every_condition(self):
        c = dict(safety_loss=0, severe_loss=0)
        d = {k: dict(delta_pp=.10, ci95_pp=[.001, .2]) for k in run.CONTROLS}
        self.assertEqual(run.criteria(c, d)["decision"], "CONTINUE")
        for key in c:
            self.assertEqual(run.criteria({**c, key: 1}, d)["decision"], "STOP")
        for key in d:
            d[key]["ci95_pp"][0] = 0
            self.assertEqual(run.criteria(c, d)["decision"], "STOP")
            d[key]["ci95_pp"][0] = .001
        d["baseline"]["delta_pp"] = .0999
        self.assertEqual(run.criteria(c, d)["decision"], "STOP")
