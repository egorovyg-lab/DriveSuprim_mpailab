"""Synthetic sign-transfer checks. No access to files, real outcomes or Slurm."""
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.drivememdyn.veto import pair_transfer as pair


SAFETY = pair.ids.s1.SAFETY
PAIRS = [(2, 8), (4, 1), (6, 7), (10, 11), (12, 13), (14, 15), (16, 17)]


def center(i, top, extra=()):
    keys = list(top) + list(extra)
    start = 1000 + i * 300
    pool = keys + list(range(start, start + 256 - len(keys)))
    return pair.ids.Center(f"{i:016x}", "x" if i < 7 else "y", "left" if i == 6 else "forward",
                           tuple(top) + (start, start+1, start+2), frozenset(pool))


def metrics(pdm, **overrides):
    return dict(dict.fromkeys(SAFETY, 1.0), pdm_score=pdm, **overrides)


class TransferTest(unittest.TestCase):
    def setUp(self):
        x = [center(i, top) for i, top in enumerate(PAIRS)]
        # The three donors' own first two IDs are never the target pair.
        y = [center(7, (70, 71), [2, 8, 4, 1, 6, 7, 10, 12, 13, 14, 15]),
             center(8, (80, 81), [2, 8, 4, 1, 10, 11, 12, 13]),
             center(9, (90, 91), [2, 8])]
        self.centers = x + y
        # Ties use canonical token order. No other left-turn center exists.
        self.offsets = np.array([0, 3, 6, 9, 12, 15, 18, 18, 24, 30, 36], dtype=np.int64)
        self.donors = np.array([7, 8, 9] * 6 + list(range(6)) * 3, dtype=np.int64)
        self.scores = np.array([[.5, .5, .5]] * 36)
        self.plan = pair.prepare(self.centers, self.offsets, self.donors, self.scores)
        self.pdm = {
            y[0].token: {2: .5, 8: .5000000000000001, 4: 0, 1: 1, 6: 0, 7: 1,
                         12: 1, 13: 1, 14: 1, 15: 0},
            y[1].token: {2: 1, 8: 0, 4: 1, 1: 0, 12: 0, 13: 1},
            y[2].token: {2: .5, 8: .5},
        }
        # No labels for unsupported targets or for pair (10,11) at the later donor.
        self.target = {
            x[0].token: {2: metrics(.25), 8: metrics(.75)},
            x[1].token: {4: metrics(1), 1: metrics(.75, **{SAFETY[0]: .5, SAFETY[1]: 0})},
            x[2].token: {6: metrics(.5), 7: metrics(.5, **{SAFETY[0]: .75})},
            x[4].token: {12: metrics(.25), 13: metrics(.75)},
            x[5].token: {14: metrics(.75), 15: metrics(.25)},
        }

    def predict(self):
        return pair.predict(self.plan, donor_pdm=lambda token, k: self.pdm[token][k])

    def grade(self, signals):
        return pair.evaluate(self.plan, signals, target_metrics=lambda token, k: self.target[token][k],
                             is_good=lambda q: q == 1)

    def test_support_no_backfill_and_positive_fraction_not_mean_sign(self):
        s = self.predict()
        self.assertEqual(len(s), 10)
        self.assertEqual([(v.current_sign, v.matched, v.positive) for v in s[:6]],
                         [(1, 3, 1), (1, 2, 1), (1, 1, 1), (None, 0, 0), (0, 2, 1), (-1, 1, 0)])
        self.assertTrue(all(v.current_sign is None and not v.matched for v in s[6:]))
        self.assertEqual((s[1].pair.first, s[1].pair.second), (4, 1))

    def test_all_centers_paired_centers_and_exact_control(self):
        r = self.grade(self.predict())
        json.dumps(r, allow_nan=False)
        t = r["all_centers"]
        self.assertEqual((t["centers"], t["supported"], t["single_donor"], t["current_donor_ties"]),
                         (10, 5, 2, 1))
        self.assertEqual(t["donors_disagree_on_warning"], 3)
        c, u = t["current"], t["uniform_matched"]
        self.assertEqual([c[k] for k in ("warnings", "helped", "harmed", "tied")], [3, 1, 1, 1])
        self.assertEqual((c["gain_pp_sum"], c["loss_pp_sum"], c["net_pp_all"], c["net_pp_supported"]),
                         (50, 25, 2.5, 5))
        self.assertAlmostEqual(u["warnings"], 1/3 + 1/2 + 1 + 1/2)
        self.assertAlmostEqual(u["helped"], 1/3 + 1/2)
        self.assertEqual((u["harmed"], u["tied"]), (.5, 1))
        self.assertAlmostEqual(u["net_pp_all"], (50/3 - 25/2 + 50/2)/10)
        self.assertAlmostEqual(u["net_pp_supported"], 2*u["net_pp_all"])
        self.assertLess(t["excess_pp_all"], 0)  # positive vs baseline is not enough
        self.assertAlmostEqual(t["excess_pp_supported"], 5 - u["net_pp_supported"])
        self.assertAlmostEqual(t["excess_pp_all"], 2.5 - u["net_pp_all"])
        for arm in (c, u):
            self.assertAlmostEqual(arm["warnings"], sum(arm[k] for k in ("helped", "harmed", "tied")))
            self.assertAlmostEqual(arm["gain_pp_sum"] - arm["loss_pp_sum"], 10 * arm["net_pp_all"])
            self.assertEqual(arm["worst_possible_loss_pp"], 25)
        self.assertEqual(r["by_prefix"]["y"]["current"]["net_pp_all"], 0)
        self.assertIsNone(r["by_prefix"]["y"]["uniform_matched"]["net_pp_supported"])

    def test_omit_targets_not_donors_and_empty_support(self):
        r = self.grade(self.predict())
        x, y = (r["without_target_prefix"][k] for k in ("x", "y"))
        self.assertEqual((x["centers"], x["supported"], x["current_pp_all"], x["excess_pp_all"]),
                         (3, 0, 0, 0))
        self.assertIsNone(x["excess_pp_supported"])
        self.assertIsNone(x["current_pp_supported"])
        # All donors live in y. Removing y from the bank instead would zero this contrast.
        self.assertEqual((y["centers"], y["supported"], y["current_pp_all"]), (7, 5, 25/7))
        self.assertAlmostEqual(y["excess_pp_all"], r["all_centers"]["excess_pp_all"] * 10 / 7)
        self.assertEqual(y["current_pp_supported"], 5)

    def test_protect_good_and_count_safety_harm_even_on_ties(self):
        self.target[self.plan[0].token][2][SAFETY[1]] = 0  # improvement cannot cancel a drop
        r = self.grade(self.predict())["all_centers"]
        c, u = r["current"], r["uniform_matched"]
        self.assertEqual((r["good_supported"], c["good_changed"], c["good_harmed"], c["good_loss_pp_sum"]),
                         (1, 1, 1, 25))
        self.assertEqual(c["any_safety_drop"], 2)
        self.assertEqual(c["safety"][SAFETY[0]],
                         dict(drops=2, loss_pp_sum=75, improvements=0, gain_pp_sum=0))
        self.assertEqual(c["safety"][SAFETY[1]],
                         dict(drops=1, loss_pp_sum=100, improvements=1, gain_pp_sum=100))
        self.assertEqual((u["any_safety_drop"], u["good_harmed"]), (1.5, .5))

    def test_good_change_even_on_pdm_tie_and_safety_loss_on_gain(self):
        self.target[self.plan[1].token][1]["pdm_score"] = 1
        self.target[self.plan[0].token][8][SAFETY[-1]] = 0
        c = self.grade(self.predict())["all_centers"]["current"]
        self.assertEqual((c["good_changed"], c["good_harmed"], c["tied"]), (1, 0, 2))
        self.assertEqual((c["helped"], c["any_safety_drop"]), (1, 3))

    def test_target_outcomes_only_affect_grading(self):
        signals = self.predict()
        before = self.grade(signals)
        self.target[self.centers[0].token][8] = metrics(0)
        self.assertEqual(signals, self.predict())
        after = self.grade(signals)
        self.assertNotEqual(before, after)
        self.assertEqual(after["all_centers"]["current"]["warnings"], 3)

    def test_one_shared_bank_reciprocal_roles_exclude_whole_prefix(self):
        centers = [center(i, (2, 8)) for i in (0, 1, 7, 8)]
        plan = pair.prepare(centers, np.array([0, 2, 4, 6, 8], dtype=np.int64),
                            np.array([2, 3, 2, 3, 0, 1, 0, 1], dtype=np.int64), self.scores[:8])
        values = {c.token: {2: .5, 8: 0} for c in centers}

        def signs():
            return pair.predict(plan, donor_pdm=lambda token, k: values[token][k])

        before = signs()
        values[centers[0].token][8] = 1
        after = signs()
        self.assertEqual(before[:2], after[:2])  # self and sibling
        self.assertEqual([s.current_sign for s in before], [-1] * 4)
        self.assertEqual([(s.current_sign, s.probability) for s in after[2:]], [(1, .5)] * 2)

    def test_exact_zero_contrast_is_not_a_positive_rounding_residue(self):
        x = [center(i, PAIRS[i]) for i in (0, 1)]
        y = [center(i, (70, 71), [2, 8, 4, 1]) for i in (7, 8, 9)]
        plan = pair.prepare(x+y, np.array([0, 3, 6, 8, 10, 12], dtype=np.int64),
                            np.array([2, 3, 4]*2 + [0, 1]*3, dtype=np.int64), self.scores[:12])
        labels = {c.token: {2: 0, 8: int(i < 2), 4: 0, 1: int(i == 1)} for i, c in enumerate(y)}
        signals = pair.predict(plan, donor_pdm=lambda token, k: labels[token][k])
        r = pair.evaluate(plan, signals, is_good=lambda q: q >= .95,
                          target_metrics=lambda t, k: metrics(.75 if k in (8, 1) else .25))
        # (1 - 2/3) - 1/3 in binary floating point would pass a strict > 0 gate.
        self.assertEqual(r["all_centers"]["current"]["net_pp_all"], 10)
        self.assertEqual(r["all_centers"]["excess_pp_all"], 0)
        self.assertEqual(r["without_target_prefix"]["y"]["excess_pp_all"], 0)

    def test_reject_invalid_compatibility_before_any_donor_label(self):
        self.donors[-1] = 6  # wrong command in the final row
        reader = Mock()
        with self.assertRaisesRegex(ValueError, "compatible pool"):
            plan = pair.prepare(self.centers, self.offsets, self.donors, self.scores)
            pair.predict(plan, donor_pdm=reader)
        self.donors[-1] = 7  # same command but another center in the donor's own prefix
        with self.assertRaisesRegex(ValueError, "compatible pool"):
            pair.prepare(self.centers, self.offsets, self.donors, self.scores)
        forged = self.plan[:-1] + (replace(self.plan[-1], donors=(self.plan[7].token,)),)
        with self.assertRaisesRegex(ValueError, "donor plan"):
            pair.predict(forged, donor_pdm=reader)
        reader.assert_not_called()

    def test_bad_signals_rejected_before_target_access(self):
        signals = self.predict()
        reader = Mock()
        p = self.plan[0]
        for invalid in [(), list(signals), signals[:-1], signals[::-1], signals + signals[-1:],
                        signals[:-1] + signals[:1]]:
            with self.assertRaises(ValueError):
                pair.evaluate(self.plan, invalid, target_metrics=reader, is_good=bool)
        for i, changes in [(0, dict(positive=v)) for v in (0, -1, 4, .5, True)] + [
                (0, dict(pair=replace(p, first=p.second, second=p.first))),
                (0, dict(pair=replace(p, donors=p.donors[:1]))),
                (0, dict(current_sign=None)), (0, dict(current_sign=True)), (0, dict(current_sign=2)),
                (2, dict(current_sign=-1)), (4, dict(positive=2)),
                (9, dict(positive=1)), (9, dict(current_sign=0))]:
            invalid = signals[:i] + (replace(signals[i], **changes),) + signals[i+1:]
            with self.subTest(i=i, changes=changes), self.assertRaises(ValueError):
                pair.evaluate(self.plan, invalid, target_metrics=reader, is_good=bool)
        reader.assert_not_called()

    def test_no_comparable_actions_no_labels(self):
        reader = Mock()
        plan = pair.prepare(self.centers[:1], np.array([0, 0], dtype=np.int64),
                            self.donors[:0], self.scores[:0])
        signals = pair.predict(plan, donor_pdm=reader)
        r = pair.evaluate(plan, signals, target_metrics=reader, is_good=reader)
        reader.assert_not_called()
        self.assertIsNone(r["without_target_prefix"]["x"])
        self.assertEqual(r["all_centers"]["excess_pp_all"], 0)
        self.assertIsNone(r["all_centers"]["current"]["net_pp_supported"])

    def test_missing_and_invalid_labels_fail_not_abstain(self):
        signals = self.predict()
        del self.pdm[self.centers[7].token][1]
        with self.assertRaises(KeyError):
            self.predict()
        for bad in (True, float("nan"), -1, 1.001):
            self.pdm[self.centers[7].token][1] = bad
            with self.assertRaisesRegex(ValueError, "offline value"):
                self.predict()
            self.target[self.centers[1].token][4][SAFETY[0]] = bad
            with self.assertRaisesRegex(ValueError, "offline value"):
                self.grade(signals)
