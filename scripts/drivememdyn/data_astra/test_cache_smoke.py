"""Synthetic input gates only; no NAVSIM installation or real pickle needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cache_smoke as smoke


class Gates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.log = self.root / "source.pkl"
        self.log.write_bytes(b"log")
        self.ref = self.root / "metric_cache" / smoke.LOG / "unknown" / smoke.TOKEN / "metric_cache.pkl"
        self.ref.parent.mkdir(parents=True)
        self.ref.write_bytes(b"old")
        self.row = dict(role="memory", token=smoke.TOKEN, log_name=smoke.LOG,
                        session_id="s", timestamp_us=smoke.INDEX*500000, map_name="map")
        self.manifest = dict(records=[self.row], allocation={"memory": ["s"]},
                             log_sha256={smoke.LOG: smoke.sha(b"log")})
        info = {"path": str(self.ref), "sha256": smoke.sha(b"old")}
        (self.root / "cache_index.json").write_text(json.dumps({smoke.TOKEN: info}))

    def load(self):
        split = json.dumps(self.manifest).encode()
        (self.root / "splits.json").write_bytes(split)
        (self.root / "split_identity.json").write_text(json.dumps({"splits": "00b88133synthetic"}))
        sha = smoke.sha
        with patch.object(smoke, "sha", lambda b: "00b88133synthetic" if b == split else sha(b)):
            return smoke.verified_inputs(self.root, self.log)

    def test_role_and_session_boundary(self):
        self.assertEqual(self.load()[1:3], (b"log", b"old"))
        self.row["role"] = "test"
        with self.assertRaisesRegex(ValueError, "approved"):
            self.load()
        self.row["role"] = "memory"
        self.manifest["allocation"]["test"] = ["s"]
        with self.assertRaisesRegex(ValueError, "allocation"):
            self.load()

    def test_changed_files_rejected_before_unpickle(self):
        self.ref.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "reference"):
            self.load()
        self.log.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source"):
            self.load()

    def test_scene_identity_and_continuity(self):
        frames = [dict(log_name=smoke.LOG, timestamp=i*500000, map_location="map",
                       token=smoke.TOKEN if i == smoke.INDEX else str(i), roadblock_ids=["road"])
                  for i in range(125)]
        self.assertEqual(len(smoke.scene_window(frames, self.row)), 14)
        frames[69]["timestamp"] += 60000
        with self.assertRaisesRegex(ValueError, "Noncontinuous"):
            smoke.scene_window(frames, self.row)
        frames[0]["token"] = smoke.TOKEN
        with self.assertRaisesRegex(ValueError, "Token"):
            smoke.scene_window(frames, self.row)


if __name__ == "__main__":
    unittest.main()
