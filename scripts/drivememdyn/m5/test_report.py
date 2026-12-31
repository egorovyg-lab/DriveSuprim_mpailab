"""Synthetic engineering evidence only; no real data, selection or file I/O."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.drivememdyn.m5 import report


def row(i=0, prefix="a", **kw):
    result = dict(center_row=i, current="center"+str(i), donor="donor",
                  held_out_prefix=prefix, baseline=1000, no_memory=1000,
                  mvp=1000, shuffled=[1000]*100, eligible=0, supported=0, ceiling=False)
    result.update(kw)
    return result


def scores(base=.8, alternatives=None):
    values = {1000+i: dict(pdm_score=base, **{k: 1. for k in report.SAFETY})
              for i in range(256)}
    for k, v in (alternatives or {}).items():
        values[k]["pdm_score"] = v
    return values


class ReportTest(unittest.TestCase):
    def evaluate(self, rows, labels):
        calls = []

        def read(i):
            calls.append(i)
            return labels[i]

        result = report.evaluate(rows, read)
        self.assertEqual(calls, list(range(len(rows))))
        json.dumps(result, allow_nan=False)
        return result

    def test_all_center_denominator_and_changed_tie(self):
        rows = [row(), row(1, mvp=1001), row(2, mvp=1002, no_memory=1001)]
        result = self.evaluate(rows, [scores(), scores(), scores(alternatives={1002: 1.})])
        m = result["summary"]["mvp"]
        self.assertEqual((m["n"], m["switch"], m["win"], m["tie"], m["loss"]),
                         (3, 2, 1, 1, 0))
        self.assertAlmostEqual(m["pdm_pp"], 260/3)
        self.assertAlmostEqual(m["gain_pp"], 20/3)
        self.assertAlmostEqual(result["mvp_minus_no_memory_pp"], 20/3)
        pair = result["mvp_minus"]["no_memory"]
        self.assertEqual((pair["same"], pair["changed"], pair["win"], pair["tie"]),
                         (1, 2, 1, 1))
        self.assertEqual(result["summary"]["baseline"]["tie"], 0)

    def test_strict_severe_boundary_and_five_protections(self):
        rows = [row(mvp=1001), row(1, mvp=1002)]
        labels = [scores(alternatives={1001: .6}), scores(alternatives={1002: .599999})]
        for k in report.SAFETY:
            labels[0][1001][k] = .9
        result = self.evaluate(rows, labels)
        m = result["summary"]["mvp"]
        self.assertEqual((m["loss"], m["severe_loss"], m["safety_loss"]), (2, 1, 1))
        for k in report.SAFETY:
            self.assertEqual(m[k], 1)

    def test_direct_pair_is_not_difference_of_baseline_win_counts(self):
        rows = [row(no_memory=1001, mvp=1002), row(1, no_memory=1001)]
        labels = [scores(.5, {1001: .9, 1002: .7}) for _ in rows]
        r = self.evaluate(rows, labels)
        p = r["mvp_minus"]["no_memory"]
        self.assertEqual((p["changed"], p["win"], p["tie"], p["loss"]), (2, 0, 0, 2))
        self.assertAlmostEqual(p["delta_pp"], -30.)
        self.assertEqual(r["summary"]["mvp"]["win"], 1)
        self.assertEqual(r["summary"]["no_memory"]["win"], 2)

    def test_compare_raw_values_before_pp_rounding(self):
        x, y = .644, .6440000000000001
        self.assertEqual(100*x, 100*y)
        r = self.evaluate([row(mvp=1001, no_memory=1002)], [scores(0., {1001: y, 1002: x})])
        self.assertEqual(r["mvp_minus"]["no_memory"]["win"], 1)
        self.assertGreater(r["mvp_minus_no_memory_pp"], 0)

    def test_each_safety_component_independently_and_positive_not_safe(self):
        for safety in report.SAFETY:
            with self.subTest(safety=safety):
                labels = scores(alternatives={1001: 1.})
                labels[1001][safety] = 0.
                r = self.evaluate([row(mvp=1001)], [labels])
                m = r["summary"]["mvp"]
                self.assertGreater(m["gain_pp"], 0)
                self.assertEqual(m["safety_loss"], 1)
                self.assertEqual(sum(m[k] for k in report.SAFETY), 1)

    def test_unequal_prefix_bootstrap_scene_weighting(self):
        rows = [row(0, "a", mvp=1001)] + [row(i, "b", mvp=1002) for i in range(1, 4)]
        labels = [scores(.5, {1001: .9, 1002: .3}) for _ in rows]
        r = self.evaluate(rows, labels)
        pair = r["mvp_minus"]["baseline"]
        self.assertAlmostEqual(pair["delta_pp"], -5.)
        # Independent arithmetic for two groups of sizes 1 and 3.
        draws = np.random.default_rng(42).integers(0, 2, size=(2000, 2))
        bootstrap = []
        for a, b in draws:
            totals, sizes = (40., -60.), (1, 3)
            bootstrap.append((totals[a]+totals[b])/(sizes[a]+sizes[b]))
        np.testing.assert_allclose(pair["ci95_pp"], np.percentile(bootstrap, [2.5, 97.5]))
        self.assertEqual((pair["prefix_positive"], pair["prefix_negative"]), (1, 1))
        self.assertEqual(r["prefixes"]["b"]["n"], 3)
        self.assertAlmostEqual(r["prefixes"]["b"]["mvp_minus"]["baseline"]["delta_pp"], -20)

    def test_shuffled_aligned_repeat_not_independent_scene_average(self):
        choices = [1000]*50 + [1001]*50
        rows = [row(shuffled=choices), row(1, shuffled=list(choices))]
        r = self.evaluate(rows, [scores(.5, {1001: 1.}) for _ in rows])
        c = r["shuffled"]
        self.assertEqual(c["repeats"], 100)
        self.assertEqual(c["pdm_pp"]["mean"], 75.)
        self.assertEqual(c["pdm_pp"]["min"], 50.)
        self.assertEqual(c["pdm_pp"]["max"], 100.)
        self.assertEqual(c["switch"]["mean"], 1.)
        self.assertEqual(c["switch"]["max"], 2)
        self.assertEqual(c["mvp_minus_shuffled_pp"]["mean"], -25.)

    def test_ceiling_and_donor_concentration(self):
        rows = [row(ceiling=True), row(1, eligible=2, supported=1, ceiling=True),
                row(2, donor="other", eligible=1)]
        r = self.evaluate(rows, [scores() for _ in rows])
        self.assertEqual(r["ceiling"]["all"], dict(n=3, count=2, fraction=2/3))
        self.assertEqual(r["ceiling"]["eligible"], dict(n=2, count=1, fraction=.5))
        self.assertEqual(r["donors"]["counts"], {"donor": 2, "other": 1})
        self.assertAlmostEqual(r["donors"]["hhi"], 5/9)
        empty = self.evaluate([row()], [scores()])
        self.assertIsNone(empty["ceiling"]["eligible"]["fraction"])

    def test_bad_rows_fail_before_any_score_read(self):
        cases = [[], [row(center_row=1)], [row(shuffled=[1000]*99)],
                 [row(mvp=True)], [row(supported=1)], [row(), row(1, current="center0")]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                report.evaluate(rows, lambda i: self.fail("premature score read"))

    def test_invalid_scores(self):
        for case in ("missing", "nan", "bool", "range", "unknown"):
            labels = scores()
            rows = [row()]
            if case == "missing":
                labels.pop(1255)
            elif case == "nan":
                labels[1000]["pdm_score"] = float("nan")
            elif case == "bool":
                labels[1000]["pdm_score"] = True
            elif case == "range":
                labels[1000]["pdm_score"] = 1.01
            else:
                rows[0]["shuffled"][-1] = 9999
            with self.subTest(case=case), self.assertRaises(ValueError):
                report.evaluate(rows, lambda i: labels)

    def test_input_unchanged_and_py39_syntax(self):
        rows, labels = [row(mvp=1001)], [scores(alternatives={1001: .6})]
        before = deepcopy((rows, labels))
        self.evaluate(rows, labels)
        self.assertEqual((rows, labels), before)
        for path in (Path(report.__file__), Path(__file__)):
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))


if __name__ == "__main__":
    unittest.main()
