import ast
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import t2b_s5 as b


class T2bTest(unittest.TestCase):
    def test_paired_mapping_and_parity(self):
        rows = [dict(prefix=p, map="A", command=0, y=y) for p in "ab" for y in (1, 0)]
        scores = dict(current=[2, 1, 2, 1], distant=[0, 1, 0, 1],
                      recent=[0, 1, 2, 1], uniform_past=[1, 1, 1, 1])
        with patch.object(b, "COUNTS", [2, 2, 2, 2, 2, 2, 2]):
            result = b.compare(rows, scores)
            self.assertEqual(result["exploratory_direction"], "distant")
            contrasts = result["contrasts"]
            self.assertEqual(contrasts["distant_minus_current"]["ci95"], [1., 1.])
            self.assertEqual(contrasts["distant_minus_recent"]["prefix_mean"], .5)
            self.assertEqual(contrasts["uniform_past_minus_current"]["prefix_mean"], .5)
            self.assertEqual(result["modes"]["uniform_past"]["ties"], 2)
            self.assertEqual(json.loads(json.dumps(result)), result)
            with self.assertRaisesRegex(ValueError, "parity"):
                b.parity(result["modes"])
            scores["distant"] = [2, 1, 2, 1]
            self.assertEqual(b.compare(rows, scores)["exploratory_direction"], "unresolved")
            scores["current"] = [0, 1, 0, 1]
            self.assertEqual(b.compare(rows, scores)["exploratory_direction"], "current")
        with self.assertRaisesRegex(ValueError, "sample"):
            b.compare(rows, scores)

    def test_corrupt_rank_stops_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "full-distant-offsets.npy"
            buf = io.BytesIO()
            b.t2.np.save(buf, b.t2.np.array([0, 5]))
            (Path(tmp)/name).write_bytes(buf.getvalue())
            with self.assertRaisesRegex(ValueError, name):
                b.past_scores(Path(tmp), {"artifacts": {name: "bad"}}, [], "distant")
        ast.parse(Path(b.__file__).read_text(encoding="utf8"), feature_version=(3, 9))
