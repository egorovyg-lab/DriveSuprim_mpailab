import unittest

import r3


class Geography(unittest.TestCase):
    def test_orders_and_components(self):
        rows = [dict(map=city, y=y) for city, y in zip("aabb", (1, 0, 0, 1))]
        for right, expected in [([1, 0, 2, 3], (1, 0)), ([2, 3, 0, 1], (0, 1)),
                                ([2, 3, 1, 0], (.5, .5)), ([0, 1, 2, 3], (0, 0))]:
            for sign, a, b in [(1, range(4), right), (-1, right, range(4))]:
                t = r3.split_hits(rows, a, b, 1)["total"]
                self.assertEqual((sign*t["rank"], sign*t["quota"]), expected)
                full = r3.split_hits(rows, a, b, len(rows))["total"]
                self.assertEqual((full["rank"], full["quota"]), (0, 0))

    def test_population_specific_b(self):
        rows = [dict(population=pop, token="same", scores={"0.5": {}, "0.75": {}})
                for pop in ("full", "without_sg")]
        legacy = {(r["population"], "same"): dict(scores={"0.5": {"B": i}, "0.75": {"B": 1-i}})
                  for i, r in enumerate(rows)}
        for mix, expected in (("0.5", [0, 1]), ("0.75", [1, 0])):
            joined = r3.with_b(rows, legacy, mix)
            self.assertEqual([r["scores"][mix]["B"] for r in joined], expected)
            self.assertNotIn("B", rows[0]["scores"][mix])

    def test_local_ties_exclusion_and_macro(self):
        rows = [dict(map=city, y=y, prefix=token, token=token,
                     scores={"m": dict.fromkeys((r3.C,) + r3.CONTROLS, .5)})
                for city, y, token in zip("aab", (0, 1, 1), "bac")]
        order = r3.orders(rows, "m")
        self.assertEqual(order["B"], [1, 0, 2])
        cities = r3.local_ap(rows, "m", order)
        self.assertEqual(r3.macro(cities)["Drel_mean"], .75)
        self.assertEqual(r3.macro(cities, "b")["B"], 1)
        self.assertIsNone(r3.macro(cities, "a"))
        self.assertIsNone(r3.macro(cities, "c"))
