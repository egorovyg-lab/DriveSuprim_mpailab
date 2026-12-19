"""Synthetic engineering checks for H1.2 A."""
import unittest
import numpy as np
from history_features import history_features


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.maps = np.zeros((12, 512, 16, 64), dtype=np.float32)
        for i in range(12):
            self.maps[i, i, :8] = 1/32
        self.meta = dict(frames=[dict(ego_dynamic_state=[i, 1, 2, 3],
                                     driving_command=[0, 1, 0, 0]) for i in range(12)],
                         centers=[dict(frame_rows=list(range(i, i+11))) for i in range(2)])
        self.meta["frames"][10]["driving_command"] = [1, 0, 0, 0]

    def test_alignment_and_isolation(self):
        x = history_features(self.meta, self.maps)
        self.assertEqual(x.shape, (2, 5680))
        for i in range(2):
            for t in range(11):
                self.assertEqual(x[i, t*512+i+t], .5)
                self.assertEqual(x[i, 5632+4*t], i+t)
        self.assertEqual(x[:, -4:].tolist(), [[1, 0, 0, 0], [0, 1, 0, 0]])
        self.maps[11] = 0
        self.meta["centers"][0]["R256_pp"] = 100
        self.assertTrue(np.array_equal(x[0], history_features(self.meta, self.maps)[0]))

    def test_bad_rows(self):
        self.meta["centers"][0]["frame_rows"][0] = -1
        with self.assertRaises(ValueError):
            history_features(self.meta, self.maps)

    def test_invalid_map(self):
        self.maps[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            history_features(self.meta, self.maps)
