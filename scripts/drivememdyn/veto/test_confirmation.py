"""Synthetic confirmation checks. No real bank, outcomes, or Slurm."""
from dataclasses import replace
from fractions import Fraction
import itertools
import json
import unittest
from unittest.mock import Mock, patch

from scripts.drivememdyn.veto import confirmation as c
from scripts.drivememdyn.veto.test_pair_transfer import metrics, SAFETY


def fixture(rows):
    """First donor flags, ordered K flags, target flags, target PDM. No donor PDM."""
    plan, donors, targets = [], {}, {}

    def fields(flags):
        return {key: .5 if str(i) in flags else 1 for i, key in enumerate(SAFETY)}

    for i, (first, pool, truth, q) in enumerate(rows):
        # x has j's prefix and NO record; l and m are separate donors in one prefix.
        eligible = "klmn"[:len(pool)]
        p = c.pair.Pair(f"t{i}", f"group{i}", 2*i, 2*i+1, tuple("jx" + eligible))
        plan.append(p)
        donors["j", p.first] = fields(first)
        for token, failed in zip(eligible, pool):
            donors[token, p.first] = fields(failed)
        targets[p.token, p.first] = metrics(q, **fields(truth))
    plan.extend(c.pair.Pair(j, group, 100, 101, ()) for j, group in zip("jxklmn", "JJHLLN"))
    return tuple(plan), donors, targets


def run(rows):
    plan, donors, targets = fixture(rows)
    return c.evaluate(plan, donor_metrics=lambda *k: donors[k], target_metrics=lambda *k: targets[k])


MIXED = [
    ("01", ["0", "12", "", "2"], "1", .8),  # C and TP, but NOT a triple
    ("0", ["2", "0"], "0", .9),             # B but not C
    ("0", ["", "0", "0"], "", .95),         # E: never backfill k
    ("0", [], "0", .95),                    # A without E; target H and risk may overlap
    ("", ["0"], "1", .94),                  # no A
    ("34", ["34", "", ""], "34", 1),        # count the event once
]


def synthetic_bank():
    """Same outer dimensions and audited margins, invented signals and group names."""
    plan = []
    for i in range(1180):
        prefix = i % 27 if i < 1177 else (27 if i == 1177 else 28)
        pool = ("private-1177", "private-1178", "private-1179") if i < 551 else ()
        plan.append(c.pair.Pair(f"private-{i}", f"hidden-{prefix}", 2*i, 2*i+1, pool))

    def donor(t, b):
        flagged = {1177: b < 60, 1178: b < 6, 1179: b >= 6}[int(t.split("-")[1])]
        return metrics(0, **{SAFETY[0]: .5 if flagged else 1})

    def target(t, b):
        i = b//2
        good = 5 <= i < 30 or 50 <= i < 403
        flag = i < 5 or 30 <= i < 50
        return metrics(.95 if good else .5, **{SAFETY[int(i >= 3)]: 0 if flag else 1})

    return c.evaluate(tuple(plan), donor_metrics=donor, target_metrics=target)


class ConfirmationTest(unittest.TestCase):
    def test_blind_assignment_and_labels(self):
        plan, donors, targets = fixture(MIXED)
        self.assertEqual(c._pools(plan)[:4], tuple(map(tuple, ("klmn", "kl", "klm", ""))))
        # Do not stop excluding j's prefix after the first eligible second.
        late = (replace(plan[0], donors=tuple("jklxmn")),) + plan[1:]
        calls = []

        def donor(*key):
            calls.append(key)
            return donors[key]

        def target(*key):
            # Every required flag, no unsupported center, preference or second ID.
            self.assertEqual(set(calls), set(donors) - {("k", 8)})
            return targets[key]

        t = c.evaluate(late, donor_metrics=donor, target_metrics=target)
        self.assertEqual(t, run(MIXED))
        self.assertEqual(len(calls), len(set(calls)))
        other = c.evaluate(plan, donor_metrics=donor, target_metrics=lambda *_: metrics(0))
        for arm in c.ARMS:
            self.assertEqual(t["raw"][arm]["n"], other["raw"][arm]["n"])
        self.assertEqual(t["concentration"]["B"], other["concentration"]["B"])
        self.assertEqual(other["target_flags"], 0)
        self.assertEqual(t["target_high_overlap"], 2)
        self.assertEqual((t["supported"], t["good_supported"], t["target_flags"]), (6, 3, 5))
        self.assertEqual(t["first_component_hits"], 4)
        for k, n, tp, h in zip(c.STAGES, (5, 4, 3, 2), (4, 3, 3, 2), (3, 2, 1, 1)):
            r = t["raw"][k]
            self.assertEqual([r[f] for f in ("n", "tp", "fp", "high", "precision", "recall", "retained")],
                             [n, tp, n-tp, h, tp/n, tp/5, tp/4])
        self.assertEqual(t["losses"]["E-B"], dict(n=1, tp=0, fp=1, high=1))
        self.assertEqual(t["losses"]["A-E"], dict(n=1, tp=1, fp=0, high=1))
        self.assertEqual(t["losses"]["B-C"], dict(n=1, tp=1, fp=0, high=0))
        self.assertEqual(t["raw"]["C"]["triple"], 1)
        self.assertEqual(t["raw"]["B"]["triple"], 1)
        self.assertEqual(t["concentration"]["B_tp"]["both_roles"], [3, 3])
        self.assertEqual(t["concentration"]["B_tp"]["target_groups"], [1, 1, 1])
        self.assertEqual(t["concentration"]["B_tp"]["pairs"], [3])
        self.assertNotIn("group", json.dumps(t["raw"], allow_nan=False))

    def test_joint_controls_by_exhaustive_draws(self):
        t = run(MIXED)
        # Enumerate the complete draws, with independent choices on the fixed supports.
        for arm, support, draws in (("U_B", [0, 1, 2, 5], 72), ("U_C+", [0, 1, 5], 6)):
            pools = [MIXED[i][1] for i in support]
            component = arm == "U_C+"
            if component:
                pools = [list(filter(bool, pool)) for pool in pools]
            totals = dict(n=0, tp=0, high=0, triple=0)
            outcomes = list(itertools.product(*pools))
            self.assertEqual(len(outcomes), draws)
            for choices in outcomes:
                for i, chosen in zip(support, choices):
                    first, _, truth, q = MIXED[i]
                    shared = set(chosen).intersection(first)
                    accepted = bool(shared) if component else bool(chosen)
                    if accepted:
                        totals["n"] += 1
                        totals["tp"] += bool(truth)
                        totals["high"] += q >= .95
                        totals["triple"] += bool(shared.intersection(truth))
            for key, value in totals.items():
                self.assertEqual(t["raw"][arm][key], value/draws)
        self.assertEqual(t["primary"]["m"], 2.75)
        self.assertEqual(t["descriptive"]["m"], 2)
        self.assertEqual(t["descriptive"]["status"], "descriptive")
        for key in ("primary", "descriptive"):
            comparison = t[key]
            for arm, matched in comparison["equal"].items():
                for field in ("tp", "high"):
                    raw = t["raw"][arm]
                    self.assertAlmostEqual(matched[field], raw[field] * comparison["m"] / raw["n"])

    def test_all_omissions_recomputed_by_hand_with_fixed_assignments(self):
        t = run(MIXED)
        # Columns: B A E U_B y H. Includes a target with risk and no A.
        matrix = [(1, 1, 1, Fraction(3, 4), 1, 0), (1, 1, 1, 1, 1, 0),
                  (0, 1, 1, Fraction(2, 3), 0, 1), (0, 1, 0, 0, 1, 1),
                  (0, 0, 0, 0, 1, 0), (1, 1, 1, Fraction(1, 3), 1, 1)]
        self.assertEqual(len(t["by_prefix"]), 10)
        for name, group in t["by_prefix"].items():
            idx = int(name[5:]) if name.startswith("group") else -1
            rest = [r for i, r in enumerate(matrix) if i != idx]
            omitted = group["omit_B"]
            n = [sum(r[j] for r in rest) for j in range(4)]
            self.assertEqual(omitted["m"], float(min(n)))
            for f, col in (("tp", 4), ("high", 5)):
                expected = [Fraction(sum(r[j] * r[col] for r in rest), n[j])*min(n) for j in range(4)]
                for j, arm in enumerate(("B", "A", "E", "U_B")):
                    self.assertEqual(omitted["equal"][arm][f], float(expected[j]))
                    if j:
                        self.assertEqual(omitted["gaps"][arm][f], float(expected[0]-expected[j]))
        for donor_group in "JHLN":
            self.assertEqual(t["by_prefix"][donor_group]["omit_B"], t["primary"])
        self.assertEqual(t["by_prefix"]["group2"]["omit_B"]["status"], "constant_E")
        self.assertEqual(t["decision"]["primary"], "fragile")

    def test_strict_primary_and_unthinned_protection(self):
        tp = ("0", ["0", ""], "0", .9)
        fp = ("0", ["", "0"], "", .95)
        t = run([tp, tp, fp, fp])
        self.assertEqual(t["decision"], dict(primary="stable_positive", stop_no_tp=False,
                                             zero_high=True, E_has_high=True, uniform_has_high=True,
                                             discuss_next_check=True))
        self.assertEqual(t["primary"]["same"], ["A=E", "A=U_B", "E=U_B"])
        self.assertEqual(t["descriptive"]["same"], ["C=B", "C=U_C+", "B=U_C+"])
        self.assertEqual(t["primary"]["gaps"]["U_B"], dict(tp=1, high=-1))
        self.assertEqual(t["concentration"]["B_tp"]["second"], [2])
        one = run([tp, fp, fp])
        self.assertEqual(one["raw"]["B"]["precision"], 1)
        self.assertEqual(one["decision"]["primary"], "fragile")
        bad = run([tp, tp, fp, fp, ("0", ["0", ""], "", .95)])
        self.assertEqual(bad["decision"]["primary"], "stable_positive")
        self.assertFalse(bad["decision"]["zero_high"] or bad["decision"]["discuss_next_check"])
        self.assertLess(bad["primary"]["equal"]["B"]["high"], 1)
        for pool, has_high in (([], False), ([""], True)):
            h = run([tp, ("0", pool, "", 1), ("0", ["", "0"], "", .7)])
            self.assertTrue(h["decision"]["zero_high"])
            self.assertEqual(h["decision"]["E_has_high"], has_high)
            self.assertFalse(h["decision"]["uniform_has_high"])

    def test_empty_constant_invariant_and_tied_controls(self):
        miss = ("0", [], "0", .5)
        stop = ("0", [""], "0", .5)
        tp = ("0", ["0"], "0", .5)
        fp = ("0", ["0", ""], "", .9)
        for rows in ([miss], [stop], [("", [], "", 1)]):
            t = run(rows)
            self.assertIsNone(t["raw"]["B"]["precision"])
            self.assertEqual(t["primary"]["status"], "empty")
            self.assertTrue(t["decision"]["stop_no_tp"])
            self.assertFalse(t["decision"]["discuss_next_check"])
        self.assertIsNone(t["raw"]["A"]["retained"])
        self.assertIsNone(t["raw"]["A"]["recall"])
        self.assertEqual(run([tp, stop])["primary"]["status"], "constant_E")
        invariant = run([tp, ("0", [""], "", .9)])
        self.assertEqual(invariant["primary"]["status"], "no_donor_contrast")
        self.assertIn("B=U_B", invariant["primary"]["same"])
        tied = run([("0", ["0", ""], "0", .5), fp])
        self.assertEqual(tied["primary"]["gaps"]["U_B"]["tp"], 0)
        self.assertEqual(tied["primary"]["status"], "not_superior")
        self.assertEqual(run([stop, fp])["primary"]["m"], .5)
        self.assertTrue(run([stop, fp])["decision"]["stop_no_tp"])

    def test_tie_with_uniform_alone_blocks_success(self):
        # B=1/2, A=E=2/5, U_B=1/2 from weights (1/2,1/2,1/2,1/4,1/4).
        fp = ("0", ["", "0", "", ""], "", .95)
        t = run([("0", ["0", ""], "0", .5), ("0", ["0", ""], "", .5),
                 ("0", ["", "0"], "0", .5), fp, fp])
        p = t["primary"]
        self.assertEqual([p["gaps"][arm]["tp"] for arm in ("A", "E", "U_B")], [.2, .2, 0])
        self.assertEqual(p["status"], "not_superior")

    def test_same_donor_in_opposite_roles(self):
        tp = ("0", ["0"], "0", .5)
        plan, _, _ = fixture([tp, tp])
        plan = (plan[0], replace(plan[1], donors=("l", "j"))) + plan[2:]
        flagged = metrics(.5, **{SAFETY[0]: 0})
        t = c.evaluate(plan, donor_metrics=lambda *_: flagged, target_metrics=lambda *_: flagged)
        hits = t["concentration"]["B_tp"]
        self.assertEqual((hits["first"], hits["second"]), ([1, 1], [1, 1]))
        self.assertEqual(hits["both_roles"], [2, 1, 1])
        self.assertEqual(hits["donor_groups"], [2, 1, 1])

    def test_bad_plan_fails_before_lookups_and_bad_flags_fail_closed(self):
        plan, donors, targets = fixture(MIXED)
        read = Mock()
        invalid = [plan + plan[:1], list(plan), ()]
        for d in (("j", "t0"), ("a",), ("j", "j")):
            invalid.append((replace(plan[0], donors=d),) + plan[1:])
        for bad in invalid:
            with self.assertRaisesRegex(ValueError, "plan"):
                c.evaluate(bad, donor_metrics=read, target_metrics=read)
        read.assert_not_called()
        for record in (donors["k", 0], targets["t0", 0]):
            with patch.dict(record, {SAFETY[-1]: float("nan")}), self.assertRaisesRegex(ValueError, "offline"):
                c.evaluate(plan, donor_metrics=lambda *k: donors[k], target_metrics=lambda *k: targets[k])

    def test_accepted_reference_parity(self):
        t = synthetic_bank()
        a = t["raw"]["A"]
        c._audit(t)
        self.assertEqual(len(t["by_prefix"]), 29)
        self.assertEqual(t["decision"]["primary"], "stable_positive")
        self.assertEqual(t["concentration"]["B_tp"]["both_roles"], [3, 3])
        self.assertLess(len(json.dumps(t, allow_nan=False)), 1 << 19)
        for g in t["by_prefix"].values():
            others = [x["raw"] for x in t["by_prefix"].values() if x is not g]
            counts = {k: sum(x[k]["n"] for x in others) for k in c.PRIMARY}
            m = min(counts.values())
            self.assertEqual(m, g["omit_B"]["m"])
            for k, n in counts.items():
                for f in ("tp", "high"):
                    expected = m * sum(x[k][f] for x in others) / n
                    self.assertAlmostEqual(expected, g["omit_B"]["equal"][k][f])
        with patch.dict(a, high=2), self.assertRaisesRegex(ValueError, "382957"):
            c._audit(t)
        for obj in (a, t):
            for k, v in obj.items():
                if k in ("centers", "supported", "good_supported", "target_flags", "target_high_overlap",
                         "first_component_hits", "n", "tp"):
                    with patch.dict(obj, {k: v-1}), self.assertRaisesRegex(ValueError, "382957"):
                        c._audit(t)
