"""Synthetic diagnostics only. No server, released inputs or scheduler required."""
from dataclasses import replace
from fractions import Fraction
import itertools
import json
import unittest
from unittest.mock import Mock, patch

from scripts.drivememdyn.veto import risk_transfer as risk
from scripts.drivememdyn.veto.test_pair_transfer import metrics, SAFETY


def plan_for(pools):
    p = risk.pair.Pair
    active = tuple(p(f"target-{i}", f"p{i}", 2*i, 2*i+1, tuple(pool))
                   for i, pool in enumerate(pools))
    return active + tuple(p(j, "other", 100, 101, ()) for j in "xyz")


class RiskTest(unittest.TestCase):
    def setUp(self):
        self.plan = plan_for(["xyz", "xy", "xyz", "xy", "x"])
        self.donor, self.target = {}, {}

        def first(q, *flags):
            return metrics(q, **{SAFETY[k]: .5 for k in flags})

        # A first donor can flag a risk on a tie. Donors for the same pair
        # need not agree on the category, preference or the failed component.
        evidence = [
            [(first(.95, 0), .95), (first(.95), 1), (first(.125), .25)],
            [(first(.25, 0), .5), (first(.25), .25)],
            [(first(.95), 1), (first(.25, 0), 1), (first(.25, 0, 1), .5)],
            [(first(.75), 1), (first(.75), 1)],
            [(first(1), 0)],
        ]
        targets = [(first(.95, 0), first(.9)), (first(.25, 1), first(.75, 1)),
                   (first(1), first(0, 0, 1)), (first(.5), first(.5, 1)),
                   (first(.5, 1), first(1))]
        for p, donors, (b, a) in zip(self.plan, evidence, targets):
            for j, (left, right) in zip(p.donors, donors):
                self.donor[j, p.first] = left
                self.donor[j, p.second] = dict(pdm_score=right)
            self.target[p.token, p.first] = b
            self.target[p.token, p.second] = a

    def grade(self):
        pending = set(self.donor)

        def fetch(j, k):
            pending.remove((j, k))
            return self.donor[j, k]

        def target(i, k):
            self.assertFalse(pending, "target lookup before last donor")
            return self.target[i, k]

        return risk.evaluate(self.plan, donor_metrics=fetch, target_metrics=target)

    def test_absolute_risk_not_preference_or_safety_delta(self):
        t = self.grade()
        self.assertEqual((t["centers"], t["supported"], t["good_supported"]), (8, 5, 2))
        r = t["risk"]
        self.assertEqual((r["target_flags"], r["target_high_overlap"]), (3, 1))
        c, u, p = r["current"], r["uniform_matched"], r["precision"]
        self.assertEqual([c[k] for k in ("tp", "fp", "tn", "fn")], [2, 0, 2, 1])
        self.assertEqual((c["donor_high_overlap"], c["same_component_hits"]), (1, 1))
        self.assertEqual((c["distinct_hit_sources"], c["distinct_hit_prefixes"]), (1, 2))
        self.assertEqual((p["current"], p["baseline"], p["common_count"]), (1, .6, 1.5))
        self.assertEqual(c["recall"], 2/3)
        self.assertEqual(c["recall_at_common_count"], .5)
        self.assertAlmostEqual(u["tp"], 5/6)
        self.assertAlmostEqual(u["fp"], 2/3)
        self.assertAlmostEqual(u["fn"], 13/6)
        self.assertAlmostEqual(u["tn"], 4/3)
        self.assertAlmostEqual(u["same_component_hits"], 1/3)
        self.assertAlmostEqual(p["uniform_matched"], 5/9)
        self.assertAlmostEqual(u["recall_at_common_count"], 5/18)
        self.assertEqual(p["status"], "positive")
        # Remove the only matched false alarms. Matched precision becomes one.
        omitted = t["by_prefix"]["p2"]["omit_risk"]
        self.assertEqual(omitted["common_count"], 5/6)
        self.assertEqual(omitted["excess"], 0)
        self.assertEqual(t["decision"]["risk"], "fragile")
        self.assertNotIn("target-", json.dumps(t, allow_nan=False))

    def test_joint_category_swap_cost_and_unthinned_budgets(self):
        t = self.grade()
        d, g, low = [t["classes"][c] for c in risk.CLASSES]
        self.assertEqual([v["current"]["warnings"] for v in (d, g, low)], [1, 1, 1])
        self.assertEqual(d["current"]["helped"], 1)
        self.assertEqual(d["current"]["target_flags"], 1)
        self.assertEqual(d["current"]["same_component_hits"], 0)
        self.assertEqual(g["current"]["good_changed"], 1)
        self.assertEqual(g["current"]["good_harmed"], 1)
        self.assertEqual(g["current"]["good_loss_pp_sum"], 100)
        self.assertEqual(g["current"]["any_safety_drop"], 1)
        self.assertEqual(low["current"]["tied"], 1)
        self.assertEqual(low["current"]["any_safety_drop"], 1)
        self.assertEqual([v["zero_budgets_met"] for v in (d, g, low)], [True, False, False])
        # Two G events with mass 1/3: donor y at p0 and donor x at p2.
        self.assertEqual(g["equal_pp_all"]["common_count"], 2/3)
        self.assertAlmostEqual(g["equal_pp_all"]["current"], -100/12)
        # Row 0 has both D and a preference in the pool, but never together.
        self.assertEqual(t["by_prefix"]["p0"]["D"][1], [0, 0])
        eq = d["equal_pp_all"]
        self.assertAlmostEqual(eq["matched_count"], 7/6)
        self.assertEqual((eq["common_count"], eq["current"]), (1, 6.25))
        self.assertAlmostEqual(eq["uniform_matched"], (25-200/3)/(7/6)/8)
        self.assertEqual(t["by_prefix"]["p1"]["omit_D"]["status"], "undefined")
        self.assertEqual(t["decision"]["danger_swap"], "fragile")
        self.assertTrue(t["decision"]["danger_swap_zero_budgets_met"])

    def test_joint_expectation_by_enumeration_and_old_pair_parity(self):
        t = self.grade()
        draws = list(itertools.product(*(p.donors for p in self.plan if p.donors)))
        self.assertEqual(len(draws), 36)
        counts = {k: [] for k in ("D", "G", "L")}
        for draw in draws:
            subtotal = dict.fromkeys(counts, 0)
            for p, j in zip(self.plan, draw):
                b, a = self.donor[j, p.first], self.donor[j, p.second]
                if a["pdm_score"] > b["pdm_score"]:
                    category = "D" if min(b[k] for k in SAFETY) < 1 else "L" if b["pdm_score"] < .95 else "G"
                    subtotal[category] += 1
            for k in counts:
                counts[k].append(subtotal[k])
        for k, values in counts.items():
            self.assertAlmostEqual(t["classes"][k]["uniform_matched"]["warnings"], sum(values)/36)

        old = risk.pair.predict(self.plan, donor_pdm=lambda j, k: self.donor[j, k]["pdm_score"])
        ref = risk.pair.evaluate(self.plan, old, target_metrics=lambda i, k: self.target[i, k],
                                 is_good=risk.bank._good)["all_centers"]
        for arm in risk.ARMS:
            pieces = [v[arm] for v in t["classes"].values()]
            for key in (*risk._FIELDS, "net_pp_all", "net_pp_supported"):
                self.assertAlmostEqual(sum(r[key] for r in pieces), ref[arm][key])
            for k in SAFETY:
                for key, value in ref[arm]["safety"][k].items():
                    self.assertAlmostEqual(sum(r["safety"][k][key] for r in pieces), value)

    def test_fixed_draws_renormalized_after_each_target_omission(self):
        t = self.grade()
        active = [p for p in self.plan if p.donors]
        draws = list(itertools.product(*(p.donors for p in active)))
        self.assertEqual((len(draws), len(t["by_prefix"])), (36, 6))

        def flag(m):
            return any(m[k] < 1 for k in SAFETY)

        def totals(paths, omit, swap):
            count = value = 0
            for path in paths:
                # Omit targets, never donors, even when removing "other".
                for p, j in zip(active, path):
                    b, a = self.donor[j, p.first], self.donor[j, p.second]
                    if p.prefix == omit or not flag(b) or (swap and a["pdm_score"] <= b["pdm_score"]):
                        continue
                    left, right = self.target[p.token, p.first], self.target[p.token, p.second]
                    count += 1
                    value += Fraction(right["pdm_score"]) - Fraction(left["pdm_score"]) if swap else flag(left)
            return Fraction(count, len(paths)), Fraction(value, len(paths))

        for omit in (None, *t["by_prefix"]):
            n = sum(p.prefix != omit for p in self.plan)
            kept = [p for p in active if p.prefix != omit]
            prevalence = Fraction(sum(flag(self.target[p.token, p.first]) for p in kept), len(kept))
            for event, full in (("risk", t["risk"]["precision"]), ("D", t["classes"]["D"]["equal_pp_all"])):
                with self.subTest(omit=omit, event=event):
                    a = full if omit is None else t["by_prefix"][omit]["omit_" + event]
                    c, x = totals(draws[:1], omit, event == "D")
                    u, y = totals(draws, omit, event == "D")
                    budget = min(c, u)
                    self.assertEqual((a["current_count"], a["matched_count"], a["common_count"]),
                                     (c, float(u), float(budget)))
                    if not budget:
                        self.assertEqual(a["status"], "undefined")
                        self.assertIsNone(a["excess"])
                        continue
                    scale = 100 * budget / n if event == "D" else 1
                    base = 0 if event == "D" else prevalence
                    self.assertEqual(a["vs_baseline"], float(scale * x/c - base))
                    self.assertEqual(a["excess"], float(scale * (x/c - y/u)))

    def test_strict_boundaries_plan_validation_and_support_only(self):
        predict = lambda: risk.predict(self.plan, donor_metrics=lambda j, k: self.donor[j, k])
        s = predict()
        self.assertEqual([e.category for e in s[0]], ["D", "G", "L"])
        self.assertEqual(s[5:], ((), (), ()))
        self.assertFalse(s[0][0].prefers_second)
        with patch.dict(self.donor["x", 1], pdm_score=.9500000000000001):
            self.assertTrue(predict()[0][0].prefers_second)
        for invalid in (True, -1, 1.01, float("nan")):
            with patch.dict(self.donor["x", 0], {SAFETY[0]: invalid}), self.assertRaises(ValueError):
                predict()
        read = Mock()
        for donors in (("x", "x"), ("missing",), ("target-0",)):
            p = (replace(self.plan[0], donors=donors), *self.plan[1:])
            with self.assertRaisesRegex(ValueError, "risk plan"):
                risk.evaluate(p, donor_metrics=read, target_metrics=read)
        read.assert_not_called()

    def test_no_events_no_donor_contrast_and_constant_truth(self):
        blank = risk.evaluate(plan_for([""]), donor_metrics=Mock(side_effect=AssertionError),
                              target_metrics=Mock(side_effect=AssertionError))
        self.assertIsNone(blank["risk"]["precision"]["current"])
        self.assertIsNone(blank["classes"]["D"]["equal_pp_all"]["current"])
        self.assertEqual(blank["decision"]["risk"], "undefined")
        self.assertEqual(blank["decision"]["danger_swap"], "undefined")
        json.dumps(blank, allow_nan=False)
        same = risk.evaluate(plan_for(["x"]*5), donor_metrics=lambda j, k: self.donor[j, k],
                             target_metrics=lambda i, k: self.target[i, k])
        self.assertEqual(same["decision"]["risk"], "no_donor_contrast")
        self.assertEqual(same["decision"]["danger_swap"], "no_donor_contrast")
        for record in self.target.values():
            record.update(dict.fromkeys(SAFETY, 1))
        self.assertEqual(self.grade()["decision"]["risk"], "undefined")
        self.assertIsNone(self.grade()["risk"]["current"]["recall"])

    def test_stable_risk_and_swap_do_not_override_protection(self):
        plan = plan_for(["xy"]*4)

        def donor(j, k):
            flag = (j == "x") == (k < 4)
            return metrics(1 if k % 2 else .25, **{SAFETY[4]: 0 if flag else 1})

        def target(i, k):
            return metrics(1 if k % 2 else .95 if k < 4 else .75,
                           **{SAFETY[4]: 0 if k < 4 and k % 2 == 0 else 1})

        t = risk.evaluate(plan, donor_metrics=donor, target_metrics=target)
        # Matched would also act on rows without the original donor's flag.
        self.assertEqual(t["decision"]["risk"], "stable_positive")
        self.assertEqual(t["decision"]["danger_swap"], "not_better_than_both")
        self.assertFalse(t["decision"]["danger_swap_zero_budgets_met"])
        self.assertEqual(t["classes"]["D"]["current"]["good_changed"], 2)

        def weaker_second(i, k):
            return metrics(.5) if k >= 4 and k % 2 else target(i, k)

        t = risk.evaluate(plan, donor_metrics=donor, target_metrics=weaker_second)
        self.assertEqual(t["decision"]["danger_swap"], "stable_positive")
        self.assertFalse(t["decision"]["danger_swap_zero_budgets_met"])

    def test_fraction_zero_is_not_positive(self):
        # Current acts only on the middle outcome. Uniform has equal mass on
        # the two extremes, so after rate matching the paired difference is zero.
        rows = [risk._Row("x", False, False, Fraction(d), (), {"D": (w, u)}, ())
                for d, w, u in [(1, 0, Fraction(1, 3)), (.5, 1, Fraction(2, 7)),
                                (0, 0, Fraction(1, 3))]]
        comp = risk._compare(rows, 3, "D")
        self.assertGreater(comp["vs_baseline"], 0)
        self.assertEqual(comp["excess"], 0)
        self.assertEqual(comp["status"], "not_better_than_both")

    def test_fail_closed_on_drift_in_accepted_raw_totals(self):
        t = self.grade()
        with self.assertRaisesRegex(ValueError, "target parity"):
            risk._audit(t)
        t.update(centers=1180, supported=551, good_supported=378, target_second_better=116,
                 target_ties=294, by_prefix=dict.fromkeys(range(29)))
        with self.assertRaisesRegex(ValueError, "382944 current warnings"):
            risk._audit(t)
        # Emulate a conserving partition; test the guard independently of the real files.
        for arm in risk.ARMS:
            for c in risk.CLASSES:
                entry = t["classes"][c][arm]
                entry.update(dict.fromkeys(risk._FIELDS, 0), worst_possible_loss_pp=0)
                for component in entry["safety"].values():
                    component.update(dict.fromkeys(component, 0))
            slot = t["classes"]["G"][arm]
            slot.update(dict(zip(risk._FIELDS, risk._PAIR[arm])), worst_possible_loss_pp=100)
            for key, values in zip(SAFETY, risk._SAFETY[arm]):
                slot["safety"][key].update(zip(("drops", "loss_pp_sum", "improvements", "gain_pp_sum"), values))
        risk._audit(t)
        t["classes"]["D"]["uniform_matched"]["safety"][SAFETY[3]]["gain_pp_sum"] = .001
        with self.assertRaisesRegex(ValueError, "safety parity"):
            risk._audit(t)
