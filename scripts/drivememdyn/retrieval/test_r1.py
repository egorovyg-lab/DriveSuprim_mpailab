import unittest
from unittest.mock import patch

import numpy as np

from navsim.agents.drivememdyn.retrieval.rerank import rerank_top5
from scripts.drivememdyn.retrieval import r1


class RerankTest(unittest.TestCase):
    def test_bad_marker_stops_before_loading_data(self):
        with patch.object(r1.Path, "read_bytes", return_value=b"{}") as read:
            with self.assertRaisesRegex(ValueError, "SHA mismatch: verified.json"):
                r1.main()
            read.assert_called_once()

    def test_sg_excluded_in_both_roles(self):
        rows = [dict(token=str(i), prefix=str(i), command=1, map=name,
                     R256_pp=0, baseline_pp=95)
                for i, name in enumerate(("other", "sg-one-north"))]
        with patch.dict(r1.EXPECTED, without_sg=(1, 1, 1, (0, 0, 0), (1, 0, 0))):
            for offsets, donor, error in (([0, 1, 1], 1, "Ineligible donor"),
                                           ([0, 0, 1], 0, "Excluded center")):
                with self.assertRaisesRegex(ValueError, error):
                    r1.evaluate(rows, "without_sg", np.array(offsets, dtype=np.int64),
                                np.array([donor], dtype=np.int64), np.ones((1, 3)))

    def test_orders_and_ties(self):
        # Exact binary fractions. 50/50 ties b,c,d,e; 75/25 ties e,f.
        pool = [("a", 1., 1.), ("b", .25, 1.), ("c", .5, .75),
                ("d", .75, .5), ("e", .875, .375), ("f", 1., 0.)]
        self.assertEqual(r1.select(pool), [(0, 1, 2, 3, 4), (0, 5, 4, 3, 2),
                                           (0, 1, 2, 3, 4), (0, 4, 5, 3, 2)])
        self.assertEqual(rerank_top5(pool[::-1], visual_weight=.5), (5, 4, 3, 2, 1))
        with self.assertRaises(ValueError):
            r1.select(pool[::-1])

    def test_bounds(self):
        self.assertEqual(r1.select([]), [()] * 4)
        pool = [(str(i), -.5, i/20) for i in range(20)]
        self.assertEqual(rerank_top5(pool, visual_weight=0), (19, 18, 17, 16, 15))
        for bad in (pool + [("x", 1, 1)], pool[:1]*2, [("x", float("nan"), 0)]):
            with self.assertRaises(ValueError):
                rerank_top5(bad, visual_weight=.5)
        for weight in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                rerank_top5([], visual_weight=weight)

    def test_paired_counts_not_net_only(self):
        base, lines = r1.summarize([("a", True, [1, 0, 1, 1]),
                                    ("a", True, [0, 1, 1, 0]),
                                    ("b", True, [0, 1, 0, 0])])
        self.assertEqual(base, (3, 1, 3))
        self.assertEqual(lines[1], (1., 2, 2, 1, 1, 0, 1))

    def test_fixed_pool_and_outcome_separation(self):
        rows = [dict(token=f"t{i:02}", prefix=str(i), command=1, map="other",
                     R256_pp=21 if i in (0, 20, 21) else 20,
                     baseline_pp=95 if i == 1 else 0) for i in range(22)]
        # Donor 20 enters via visual. Donor 21 would beat it visually but is outside.
        scores = np.array([[.4, .9, .65]] * 19 + [[.8, .4, .6], [1., 0., .5]])
        offsets = np.array([0] + [21]*22, dtype=np.int64)
        donors = np.arange(1, 22, dtype=np.int64)
        expected = (21, 22, 22, (3, 0, 1), (1, 0, 0))
        with patch.dict(r1.EXPECTED, full=expected), patch.object(
                r1, "select", wraps=r1.select) as spy:
            lines = r1.evaluate(rows, "full", offsets, donors, scores)
            self.assertEqual(lines[2], "1.0 1 1 0 1 0 2")
            before = spy.call_args_list[0]
            self.assertEqual(len(before.args[0]), 20)
            rows[20]["R256_pp"] = 20
            spy.reset_mock()
            with self.assertRaisesRegex(ValueError, "R0 mismatch"):
                r1.evaluate(rows, "full", offsets, donors, scores)
            self.assertEqual(before, spy.call_args_list[0])
            rows[1]["prefix"] = "0"
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                with patch.dict(r1.EXPECTED, full=(21, 22, 21, *expected[3:])):
                    r1.evaluate(rows, "full", offsets, donors, scores)
