"""Engineering checks only; synthetic inputs, no server or evaluation data."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import e94

sys.path.insert(0, str(e94.HERE.parent / "data_astra/h1"))
import cpu_pilot as cpu


def metadata(prefix, positions):
    rows, frames = [], []
    for i, x in enumerate(positions):
        start = len(frames)
        name = prefix + str(i)
        rows.append(dict(token=name, prefix=name, command="left", frame_rows=list(range(start, start+11))))
        frames.extend(dict(session_id=name, timestamp_us=t, ego_dynamic_state=[x, 0, 0, 2*x])
                      for t in range(11))
    return dict(centers=rows, frames=frames, temporal_order="oldest_to_current",
                ego_order=["vx", "vy", "ax", "ay"])


class FixtureIO:
    @staticmethod
    def save(path, obj):
        with path.open("x") as f:
            json.dump(obj, f, allow_nan=False)

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def read(path, pin):
        if FixtureIO.digest(path) != pin:
            raise ValueError("bad SHA")
        return json.loads(path.read_bytes())


class Risk94(unittest.TestCase):
    def setUp(self):
        self.old = metadata("o", range(6))
        self.new = metadata("n", [5, 0])
        self.op = np.array([(i, j) for i in range(6) for j in range(i+1, 6)])
        self.cp = np.array([(i, j) for i in range(2) for j in range(6)])
        self.v = np.zeros((12, 11), dtype=np.float32)

    def rank(self):
        return e94.rank(cpu, self.old, self.new, self.op, self.cp, self.v)

    def test_scales_rectangular_rank_and_rerank(self):
        self.v[0, -1] = 1
        self.v[0, 0] = -1
        self.v[0, 5] = .5
        rows, ranks, scales = self.rank()
        self.assertAlmostEqual(scales["sv2"], 4.)
        self.assertAlmostEqual(scales["sa2"], 16.)
        for i, x in enumerate((5, 0)):
            for col, alpha in enumerate((.5, .75)):
                expected = []
                for j in range(6):
                    v = 13/66 if (i, j) == (0, 0) else 0
                    expected.append(alpha*v + (1-alpha)*math.exp(-(x-j)**2/4))
                order = sorted(range(6), key=lambda j: (-expected[j], j))
                self.assertEqual(ranks[i*6:i*6+6, col].tolist(), [i*6+j for j in order])
                self.assertAlmostEqual(rows[i]["S5_"+e94.MIXES[col]], expected[order[4]])
        self.assertFalse(np.array_equal(ranks[:, 0], ranks[:, 1]))
        self.new["frames"][0]["ego_dynamic_state"][0] = 5000
        self.assertEqual(self.rank()[2], scales)

    def test_ties_and_fail_closed(self):
        self.new = metadata("n", [2.5, 0])
        self.assertEqual(self.rank()[1][:6, 0].tolist(), [2, 3, 1, 4, 0, 5])
        self.cp[1, 1] = 0
        with self.assertRaisesRegex(ValueError, "pool"):
            self.rank()
        self.cp[1, 1] = 1
        self.new["centers"][0]["command"] = "right"
        with self.assertRaisesRegex(ValueError, "pool"):
            self.rank()
        self.new["frames"][0]["timestamp_us"] = 2
        with self.assertRaisesRegex(ValueError, "history"):
            self.rank()

    def test_seal_before_labels_and_frozen_counts(self):
        table, targets = [], {}
        for i in range(1847):
            g = i % (40 if i < 99 else 69)
            table.append(dict(token=str(i), prefix=str(g), command="forward", pool_n=5,
                              S5_50=float(i >= 99), S5_75=float(i < 99)))
            targets[str(i)] = dict(map="m", R256_pp=20.0001 if i < 99 else 20.)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            class Offline:
                PINS = {"engineering": True}

                @staticmethod
                def load_labels(runtime, expected):
                    seal = json.loads((out / "score_seal.json").read_bytes())
                    self.assertEqual(seal["artifacts"]["scores.json"], FixtureIO.digest(out / "scores.json"))
                    self.assertFalse(seal["labels_read"])
                    self.assertEqual(len(expected), 1847)
                    return targets, {}

            args = out, FixtureIO, (table, np.zeros((1, 2)), {}), {}, Offline
            result, _ = e94.score_then_evaluate(*args)
            self.assertEqual(result["decision"], "supported")
            self.assertEqual(result["metrics"]["75"]["ci95"], [0., 0.])
            self.assertEqual(result["coverage"]["prefixes"], [40, 69])
            self.assertEqual(result["metrics"]["50"]["valid"], 2000)
            with self.assertRaises(FileExistsError):
                e94.score_then_evaluate(*args)
        for row in table:
            row["S5_50"] = 1.
        self.assertEqual(e94.evaluate(table, targets)["decision"], "not_established")
        targets["0"]["R256_pp"] = 20.
        with self.assertRaisesRegex(ValueError, "counts"):
            e94.evaluate(table, targets)


if __name__ == "__main__":
    unittest.main()
