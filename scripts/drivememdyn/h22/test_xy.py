"""Synthetic engineering checks only."""
import math
import unittest

import numpy as np

from scripts.drivememdyn.h2.test_transfer import metric, path
from scripts.drivememdyn.h22 import xy


def fixture():
    views = [dict(baseline=10, ranks={12: 3, 11: 2, 10: 1}),
             dict(baseline=3, ranks={3: 1, 0: 2}), dict(baseline=7, ranks={7: 1})]
    pools = [[1, 2], [0, 2], [0, 1]]
    vocab = {10: path(10), 11: path(12), 12: path(4), 3: path(2.2), 0: path(4.2), 7: path(1)}
    return views, pools, [None, 0, None], vocab


class XYTest(unittest.TestCase):
    def test_matched_donors_no_backfill_no_self_label(self):
        views, pools, targets, vocab = fixture()
        rows = xy.select(views, pools, targets, vocab)["rows"]
        self.assertEqual(rows["absolute"], [[12, None], [None, None], [None, 7]])
        self.assertEqual(rows["relative"], [[11, None], [None, None], [None, 7]])
        targets[0] = 12
        changed = xy.select(views, pools, targets, vocab)["rows"]
        for m in xy.METHODS:
            self.assertEqual(rows[m][0], changed[m][0])
        pools[0] = [0, 1]
        with self.assertRaisesRegex(ValueError, "donor role"):
            xy.select(views, pools, targets, vocab)

    def test_tie_uses_rank_not_id_or_yaw(self):
        views, pools, targets, vocab = fixture()
        vocab[0] = [[11., 0., 99.]]*40
        result = xy.select(views, pools, targets, vocab)
        self.assertEqual(result["rows"]["absolute"][0][0], 10)
        self.assertEqual(result["tied_trials"]["absolute"], dict(current=1, pairs=1))

    def test_mean_xy_not_rms_or_endpoint(self):
        plans = np.array([path(1.2, 1.6), path(3., step=21)])[:, :, :2]
        winner, tied = xy.nearest(plans, np.zeros((1, 40, 2)))
        self.assertEqual((winner.tolist(), tied.tolist()), ([1], [False]))

    def test_all_256_and_chunk_boundary_against_scalar(self):
        ids = list(range(256))
        vocab = {k: path(k/3, k % 5, step=1+k % 7) for k in ids}
        views = [dict(baseline=k, ranks={j: 1+(j-k) % 256 for j in ids}) for k in range(36)]
        pools = [list(range(1, 36))] + [[0]]*35
        targets = [None] + [None if k == 17 else 220+k for k in range(1, 36)]
        rows = xy.select(views, pools, targets, vocab)["rows"]
        for j in pools[0]:
            if targets[j] is None:
                continue
            for m in xy.METHODS:
                ref = [p[:2] if m == "absolute" else [b[d]+(p[d]-a[d]) for d in (0, 1)]
                       for b, p, a in zip(vocab[0], vocab[targets[j]], vocab[j])]
                def distance(k):
                    return sum(math.hypot(x-u, y-v) for (x, y, _), (u, v) in zip(vocab[k], ref))
                self.assertEqual(rows[m][0][j-1], min(ids, key=distance))

    def test_paired_estimate_with_abstentions_and_safety(self):
        views, pools, targets, vocab = fixture()
        centers = [dict(prefix=p) for p in "abc"]
        labels = [{10: metric(.5), 11: metric(.9), 12: metric(.1)},
                  {3: metric(.6), 0: metric(1.)}, {7: metric(1.)}]
        labels[0][12][xy.t.SAFETY[0]] = 0.
        original = xy.t.select(views, pools, {"B": targets})
        exact = {"D1_"+s: [xy.t.score(r["B"][s], r["baseline"], y, 256)
                           for r, y in zip(original, labels)] for s in ("current", "uniform")}
        frozen = xy.select(views, pools, targets, vocab)
        report, by_center = xy.evaluate(centers, views, frozen, labels, exact)
        self.assertAlmostEqual(report["comparisons"][xy.PRIMARY]["delta_pp"], 80/3)
        self.assertEqual(by_center["exact_current"][0]["missing"], 1.)
        self.assertEqual(by_center["absolute_uniform"][0]["safety_loss"], .5)
        self.assertEqual(by_center["relative_uniform"][0]["ceiling_pp"], 20.)
        self.assertEqual(by_center["relative_current"][2]["no_fix"], 1.)
        frozen["rows"]["relative"][0][1] = 10
        with self.assertRaisesRegex(ValueError, "abstention"):
            xy.evaluate(centers, views, frozen, labels, exact)
