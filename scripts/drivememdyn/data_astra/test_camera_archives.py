"""Synthetic archive checks. Run with python -B path/to/test_camera_archives.py."""
import io
import pickle
import tarfile
import tempfile
import unittest
from pathlib import Path

import audit_camera_archives as a3
import audit_metadata as a2


def archive(path, entries):
    with tarfile.open(path, "w:gz") as tar:
        for key, data in entries:
            info = tarfile.TarInfo("/".join((*a3.PREFIX, key)))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class CoverageTest(unittest.TestCase):
    def test_decode_pixels_and_reject_truncation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.tgz"
            buf = io.BytesIO()
            Image.new("RGB", (64, 64)).save(buf, "JPEG")
            jpeg = buf.getvalue()
            entries = [("log/CAM_L0/a.jpg", jpeg), ("log/CAM_R0/b.jpg", jpeg[:-12]),
                       ("log/CAM_F0/c.jpg", b"not an image"), ("log/CAM_B0/x.jpg", b"ignored")]
            archive(path, entries)
            audit = a3.DecodeAudit()
            self.assertEqual(a3.scan([path], audit), a3.scan([path]))
            self.assertEqual(audit.decoded, {"CAM_L0": 1})
            self.assertEqual(set(audit.failures), {"log/CAM_R0/b.jpg", "log/CAM_F0/c.jpg"})
            self.assertEqual(audit.layouts, {"JPEG/RGB/64x64": 1})

    def test_union_history_only_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames, entries = [], []
            for i in range(31):
                paths = {cam: {"data_path": f"log/{cam}/{i}.jpg"} for cam in a3.CAMERAS}
                frames.append(dict(token=str(i), log_name="log", timestamp=i*500000,
                                   roadblock_ids=["road"], driving_command=[0, 1, 0, 0],
                                   ego_dynamic_state=[0]*4, ego2global_translation=[0]*3,
                                   ego2global_rotation=[1, 0, 0, 0], cams=paths, map_location="city"))
                if i <= 20:  # no future cameras; enough for exactly one 10s history
                    entries.extend((item["data_path"], b"abc") for item in paths.values())
            paths = [root / "a.tgz", root / "b.tgz"]
            archive(paths[0], entries[::2])
            archive(paths[1], entries[1::2] + [entries[0], ("extra/CAM_F0/f.jpg", b"xyz")])
            images, stats, conflicts = a3.scan(paths)
            self.assertEqual((len(images), stats["b.tgz"]["counts"]["identical_repeats"], conflicts),
                             (64, 1, []))
            raw = b"""num_history_frames: 4
num_future_frames: 10
frame_interval: 1
has_route: true
max_scenes: null
log_names: [log]
tokens: ['20']
"""
            def measure():
                (root / "log.pkl").write_bytes(pickle.dumps(frames))
                observer = a3.Coverage(images)
                base = a2.audit(root, raw, observer)
                return observer.summary(base["summary"])

            result = measure()
            self.assertEqual(result["windows"]["10"], [1, 1, 1, 1, 1, 1])
            self.assertEqual(result["complete_triple_bytes"], 189)
            self.assertEqual(result["navtrain_plus4_by_map_command"]["city/forward"], [1, 1, 1, 0])
            frames[10]["timestamp"] += 60000
            self.assertEqual(measure()["windows"]["10"], [0]*6)
            frames[10]["timestamp"] -= 60000
            archive(paths[1], entries[1::2] + [(entries[0][0], b"def")])
            images, _, conflicts = a3.scan(paths)
            self.assertEqual(conflicts, [entries[0][0]])
            self.assertEqual(measure()["windows"]["10"], [1, 0, 0, 0, 0, 0])
            paths[1].write_bytes(paths[1].read_bytes()[:-6])
            with self.assertRaises((EOFError, OSError, tarfile.TarError)):
                a3.scan(paths)


if __name__ == "__main__":
    unittest.main()
