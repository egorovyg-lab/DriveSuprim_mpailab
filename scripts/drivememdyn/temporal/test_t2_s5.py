import unittest

import t2_s5 as t


class PairedTest(unittest.TestCase):
    def test_equal_prefix_not_equal_pairs_and_half_ties(self):
        rows = [dict(prefix=p, map="A", command=cmd, y=y) for p, cmd, y in
                [("a", 0, 1), ("a", 0, 0), ("a", 0, 0), ("b", 0, 1), ("b", 0, 0),
                 ("b", 1, 0), ("c", 1, 0)]]
        r = t.paired(rows, [3, 1, 2, 1, 2, 0, 0], [0, 1, 2, 1, 1, 0, 0])
        self.assertEqual(r["counts"], [4, 2, 2, 3, 3, 2, 3])
        d = r["linear11_minus_current"]
        self.assertEqual((d["prefix_mean"], d["pair_mean"], d["leave"]), (.25, .5, [-.5, 1.]))
        self.assertEqual(r["ties"], [0, 1])
        self.assertEqual(r["pair_changes"], dict(gain=2, loss=1, unchanged=0))
        self.assertLess(r["valid"], 2000)
        s = [3, 1, 2, 1, 2, 0, 0]
        self.assertEqual(t.paired(rows, s, s)["linear11_minus_current"]["ci95"], [0., 0.])

    def test_fifth_and_tie_order(self):
        np = t.np
        rows = [dict(prefix=str(i), token=str(i), command=0) for i in range(7)]
        ids = np.array([j for i in range(7) for j in range(7) if i != j], dtype=np.int64)
        offsets = np.array(range(0, 43, 6), dtype=np.int64)
        scores = np.array([[x]*3 for x in [1., 1., .8, .7, .4, .2]*7])
        self.assertEqual(t.fifth(rows, offsets, ids, scores), [.4]*7)
        ids[0], ids[1] = ids[1], ids[0]
        with self.assertRaisesRegex(ValueError, "rank/tie"):
            t.fifth(rows, offsets, ids, scores)
        ids[0] = ids[1]
        with self.assertRaisesRegex(ValueError, "eligible"):
            t.fifth(rows, offsets, ids, scores)
