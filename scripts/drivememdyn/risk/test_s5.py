import unittest

import numpy as np

from s5 import concordance, fifth


class S5Test(unittest.TestCase):
    def test_weight_direction_ties_and_matching(self):
        rows = [dict(prefix=g, y=y, map="city", command="left")
                for g, y in zip("aabbbbc", (1, 0, 1, 0, 0, 0, 0))]
        rows += [dict(rows[1], command="right"), dict(rows[1], map="other")]
        scores = [0, 1, .5, 0, 0, .5, 1, 0, 0]
        r = concordance(rows, scores)
        self.assertEqual((r["pairs"], r["wins"], r["ties"], r["informative"]), (4, 1, 1, 2))
        self.assertAlmostEqual(r["prefix_mean"], (1 + 1/6)/2)
        self.assertEqual(r["pair_mean"], 1.5/4)
        self.assertEqual(r["empty"], 66)  # all three draws select the uninformative prefix
        self.assertEqual(r, concordance(rows[::-1], scores[::-1]))
        self.assertEqual(concordance(rows, [1]*9)["ci95"], [.5, .5])

    def test_full_rerank_and_exclusion(self):
        rows = [dict(prefix=str(i), token=str(i), command="left") for i in range(7)]
        ids = np.array([j for i in range(7) for j in range(7) if i != j])
        scores = np.array(([[1., 1., 1.]]*4 + [[0., 1., .5], [.8, 0., .4]])*7)
        args = rows, list(range(0, 43, 6)), ids, scores
        a, b = fifth(*args)
        self.assertEqual(a, [.5]*7)
        self.assertAlmostEqual(b[0], .6)
        ids[0] = 0
        with self.assertRaisesRegex(ValueError, "donor pool"):
            fifth(*args)
