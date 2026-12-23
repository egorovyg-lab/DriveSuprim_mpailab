import unittest
from pathlib import Path

import solution_space as s


class Tests(unittest.TestCase):
    def test_tied_peak_and_direction(self):
        paths = [[(0,0,0)]*40, [(0,0,0)]*9+[(1,0,0)]*31,
                 [(0,-2,0)]*40, [(0,.25,0)]*40]
        r = s.describe(paths, [301,204,700,17], [0,1,1,.99], 0, [True,False,True,True])
        self.assertEqual(r["exact"]["count"], 2)
        self.assertEqual(r["near"]["count"], 3)
        self.assertEqual(r["exact"]["dy_m"], [-2,-1,0])
        self.assertAlmostEqual(r["exact"]["diameter_m"], 5**.5)
        self.assertEqual(r["closest_guarded_best"]["id"], 700)
        self.assertEqual(r["closest_guarded_improvement"]["id"], 17)
        self.assertEqual(r["closest_best"]["id"], 204)
        self.assertEqual(r["closest_near_improvement"]["id"], 17)
        self.assertEqual(r["exact"]["first_1m"]["seconds"], [.1,.55,1])
        self.assertEqual(r["exact"]["first_2m"]["missing"], 1)

    def test_tied_baseline_and_missing(self):
        r = s.describe([[(0,0,0)]*40]*3, [1,100,2], [1,1,.8], 1, [True]*3)
        self.assertEqual(r["closest_best"]["id"],100)
        self.assertEqual(r["equal_other"],1)
        self.assertEqual(r["worse"],1)
        self.assertIsNone(r["closest_near_improvement"])
        self.assertIsNone(r["closest_guarded_improvement"])
        self.assertIsNone(r["exact"]["first_0.5m"]["seconds"])
        self.assertEqual(s.distribution([None]),dict(n=0,missing=1))

    def test_full_path_not_endpoint(self):
        tr = [[(0,0,0)]*40, [(4,0,0)]+[(0,0,0)]*39, [(1,0,0)]*40]
        r = s.describe(tr,[1,2,3],[.99,.999,1],0,[True]*3)
        self.assertEqual(r["closest_improvement"]["id"],3)
        self.assertEqual(r["exact"]["count"],1)
        self.assertIsNone(r["exact"]["pair_median_m"])


sample = Path("exp/drivememdyn/h1-scenes")


@unittest.skipUnless(sample.exists(), "optional local bank fixture")
class Local(unittest.TestCase):
    def test_real(self):
        rows = s.bank(sample/"a97-marker.json",sample/"a97-index.json")
        self.assertEqual({k:sum(k in s.groups(r) for r in rows) for k in s.COHORTS},s.COHORTS)
        results = {}
        for path in sample.glob("offline-*-export.json"):
            i = int(path.name.split("-")[1])
            results[i] = s.episode(i,rows[i],*s.inputs(rows[i],sample,i))
        self.assertGreaterEqual(len(results),36)
        for i,n,d in [(730,68,18.35),(414,89,9.946),(635,2,8.127)]:
            self.assertEqual(results[i]["exact"]["count"],n)
            self.assertAlmostEqual(results[i]["exact"]["diameter_m"],d,delta=.001)
        stats = s.summary(list(results.values()))
        self.assertIn(b"<table>",s.overview({"sample":stats}))
        row = rows[475]
        export,scores = s.inputs(row,sample,475)
        with self.assertRaises(ValueError):
            s.episode(475,dict(row,R_safe=-1),export,scores)
        export["candidate_ids"].reverse()
        with self.assertRaises(ValueError):
            s.episode(475,row,export,scores)
        with self.assertRaises(ValueError):
            s.read(sample/"a97-marker.json","0"*64)


if __name__ == "__main__":
    unittest.main()
