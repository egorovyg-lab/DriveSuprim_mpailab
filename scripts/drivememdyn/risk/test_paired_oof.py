import unittest

import paired_oof as p


def fixture():
    # Reverse token order; Crel ties, A misses, shuffled fits alternate.
    records = []
    for pop in ("full", "without_sg"):
        for token, regret in (("b", 20), ("a", 70)):
            scores = {m: float((token == "a") == (m in p.REPEATS[::2])) for m in p.MODELS}
            scores["Crel"] = .5
            records.append(dict(population=pop, token=token, prefix=token, map="city", command=1,
                                R256_pp=regret, baseline_pp=95 if token == "b" else 0,
                                y=int(regret > 20), scores={a: scores.copy() for a in p.MIXES}))
    return records


def reference():
    models, budgets = {}, {}
    for m in p.MODELS:
        hit = int(m == "Crel" or m in p.REPEATS[::2])
        models[m] = {"AP": 1 if m in p.REPEATS[::2] else .5}
        budgets[m] = {}
        for name in ("top5pct", "top10pct", "top20pct", "top208"):
            both = name == "top208"
            budgets[m][name] = dict(k=2 if both else 1, captured_large_regret_pp=70 if both or hit else 0,
                                    boundary_score=.5 if m == "Crel" else int(not both),
                                    boundary_tie_n=2 if m == "Crel" else 1,
                                    boundary_tie_selected=2 if m == "Crel" and both else 1,
                                    cohorts={"R256_gt20": {"selected": 1 if both else hit},
                                             "baseline_ge95": {"selected": 1 if both else 1-hit}})
    return dict(models=models, budgets=budgets)


class PairedTest(unittest.TestCase):
    def test_cells_and_influence(self):
        groups = p.populations(fixture())
        for mix in p.MIXES:
            for name, rows in groups.items():
                result = p.analyze(rows, mix, reference())
                self.assertEqual(result["AP"]["Drel_mean"], .8)
                self.assertIsNone(result["AP_excluding_prefix"]["a"])
                self.assertEqual(result["AP_excluding_prefix"]["b"]["Crel"], 1)
                self.assertEqual("top208" in result["budgets"], name == "full")
                cells = result["budgets"]["top5pct"]
                self.assertEqual(cells["Drel0"]["prefix"]["a"]["101"]["large_pp"], 70)
                self.assertEqual(cells["Drel1"]["map"]["city"]["011"]["good"], 1)
                self.assertEqual(cells["Drel1"]["all"]["all"]["100"]["large"], 1)
                if name == "full":
                    self.assertEqual(result["budgets"]["top208"]["Drel0"]["all"]["all"]["111"]["n"], 2)

    def test_pooled_ties_and_slice_totals(self):
        scores = {a: dict.fromkeys(p.MODELS, .5) for a in p.MIXES}
        rows = [dict(fixture()[1], token="%02d" % i, map=str(i % 2), prefix=str(i % 6),
                     scores=scores) for i in reversed(range(21))]
        expected = {"top5pct": 2, "top10pct": 3, "top20pct": 5, "top208": 21}
        ref = reference()
        for m in p.MODELS:
            ref["models"][m]["AP"] = 1
            for name, k in expected.items():
                ref["budgets"][m][name].update(
                    k=k, captured_large_regret_pp=70*k, boundary_score=.5,
                    boundary_tie_n=21, boundary_tie_selected=k,
                    cohorts={"R256_gt20": {"selected": k}, "baseline_ge95": {"selected": 0}})
        result = p.analyze(rows, "0.5", ref)
        for name, k in expected.items():
            cells = result["budgets"][name]["Drel0"]
            self.assertEqual(cells["map"]["0"]["111"]["n"], (k+1)//2)
            for slices in cells.values():
                self.assertEqual(sum(c["n"] for s in slices.values() for c in s.values()), 21)
                self.assertEqual(sum(s.get("111", {}).get("large_pp", 0) for s in slices.values()), 70*k)
        ref["budgets"]["Crel"]["top5pct"]["boundary_tie_selected"] = 3
        with self.assertRaisesRegex(ValueError, "Budget mismatch"):
            p.analyze(rows, "0.5", ref)

    def test_population_integrity(self):
        rows = fixture()
        sg = dict(rows[0], token="sg", map="sg-one-north")
        self.assertEqual(len(p.populations(rows + [sg])["full"]), 3)
        for invalid in (rows[:-1], rows + [rows[0]], rows + [sg, dict(sg, population="without_sg")],
                        [dict(rows[0], y=1)] + rows[1:], [dict(rows[0], prefix="bad")] + rows[1:]):
            with self.assertRaises(ValueError):
                p.populations(invalid)
        rows[0]["scores"]["0.5"]["Crel"] = float("nan")
        with self.assertRaises(ValueError):
            p.populations(rows)

    def test_parity_stop(self):
        rows = p.populations(fixture())["full"]
        ref = reference()
        ref["models"]["Crel"]["AP"] = 1
        with self.assertRaisesRegex(ValueError, "AP mismatch"):
            p.analyze(rows, "0.5", ref)
        ref = reference()
        ref["budgets"]["Drel4"]["top208"]["k"] = 1
        with self.assertRaisesRegex(ValueError, "Budget mismatch"):
            p.analyze(rows, "0.75", ref)


if __name__ == "__main__":
    unittest.main()
