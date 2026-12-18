import math
import unittest

import torch

from similarity import aligned_scores, eligible_indices, rank, spatial_rows


class SimilarityTest(unittest.TestCase):
    def test_positions_before_pooling(self):
        x = torch.tensor([[[[2., 0.]], [[0., 3.]]]])
        a = spatial_rows(x)
        b = spatial_rows(torch.cat([x * 3, x.flip(-1), -x, x * 0]))
        self.assertTrue(torch.allclose(a @ b.T, torch.tensor([[1., 0., -1., 0.]])))

    def test_time_and_units(self):
        for n in (1, 11, 21, 31, 41):
            v = torch.zeros(2, n)
            v[0, 0] = v[1, -1] = 1
            q = torch.zeros(n, 4)
            d = torch.zeros(2, n, 4)
            d[0, 0, 0] = 2
            d[1, -1, 3] = 3
            s = aligned_scores(v, q, d, 2, 3)
            for i, w in enumerate((2 / (n * (n + 1)), 2 / (n + 1))):
                self.assertAlmostEqual(s[i, 0].item(), w, places=6)
                self.assertAlmostEqual(s[i, 1].item(), 1 - w * (1 - math.exp(-.5)), places=6)
            u = aligned_scores(v, q, d, 2, 3, "uniform")
            self.assertTrue(torch.allclose(u[0], u[1]))

    def test_same_prefix_and_command(self):
        self.assertEqual(eligible_indices("a", "left", ["a", "b", "c"],
                                          ["left", "right", "left"]), [2])

    def test_thresholds_ranking_and_abstention(self):
        s = torch.tensor([[1., .59], [.59, 1.], [.6, .6], [.8, .7], [.7, .8]])
        self.assertEqual(rank(s, .6, .6), [3, 4, 2])
        self.assertEqual(rank(s, .9, .9), [])
        self.assertEqual(rank(s[:0], .6, .6), [])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            spatial_rows(torch.full((1, 2, 2, 2), float("nan")))
        for n, scale in ((10, 1), (11, 0)):
            with self.assertRaises(ValueError):
                aligned_scores(torch.zeros(1, n), torch.zeros(n, 4),
                               torch.zeros(1, n, 4), scale, 1)
