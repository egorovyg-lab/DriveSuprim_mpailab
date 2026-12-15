"""Synthetic input, content and probe gates; no NAVSIM installation or real pickle needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Record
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

    def load(self, pin=None):
        split = json.dumps(self.manifest).encode()
        (self.root / "splits.json").write_bytes(split)
        digest = smoke.sha(split)
        (self.root / "split_identity.json").write_text(json.dumps({"splits": digest}))
        with patch.multiple(smoke, SPLIT_SHA=pin or digest, LOG_SHA=smoke.sha(b"log"), REF_SHA=smoke.sha(b"old")):
            return smoke.verified_inputs(self.root, self.log)

    def test_pins_reject_matching_local_metadata(self):
        digest = smoke.sha(json.dumps(self.manifest).encode())
        with self.assertRaisesRegex(ValueError, "split"):
            self.load(digest[:8] + "0"*56)
        self.ref.write_bytes(b"other")
        info = {"path": str(self.ref), "sha256": smoke.sha(b"other")}
        (self.root / "cache_index.json").write_text(json.dumps({smoke.TOKEN: info}))
        with self.assertRaisesRegex(ValueError, "reference"):
            self.load()
        self.log.write_bytes(b"other")
        self.manifest["log_sha256"][smoke.LOG] = smoke.sha(b"other")
        with self.assertRaisesRegex(ValueError, "source"):
            self.load()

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


class Timing(unittest.TestCase):
    def setUp(self):
        sessions = [f"2021.07.09.16.12.19_veh-{i}" for i in range(10)]
        rows = [dict(session_id=sid, log_name=sid+"_01234_01456", role="memory",
                     token=f"{i:016x}", map_name="A" if i < 9 else "B")
                for i, sid in enumerate(sessions)]
        rows.append(dict(rows[0], token="ffffffffffffffff"))
        rows.append(dict(rows[0], session_id="other", log_name="other_0_1", role="test",
                         token="eeeeeeeeeeeeeeee"))
        self.manifest = dict(records=rows, allocation={"memory": sessions, "test": ["other"]})

    def test_bounded_selection(self):
        rows = smoke.timing_rows(self.manifest)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({r["session_id"] for r in rows}), 8)
        self.assertEqual([r["map_name"] for r in rows[:2]], ["A", "B"])
        self.assertTrue(all(r["role"] == "memory" for r in rows))
        self.manifest["records"].reverse()
        self.assertEqual(smoke.timing_rows(self.manifest), rows)

    def test_mixed_and_duplicate_rejected(self):
        rows = self.manifest["records"]
        rows[-2]["role"] = "test"
        with self.assertRaisesRegex(ValueError, "Mixed"):
            smoke.timing_rows(self.manifest)
        rows[-2]["role"] = "memory"
        rows[-1]["token"] = rows[0]["token"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            smoke.timing_rows(self.manifest)


class Comparisons(unittest.TestCase):
    def test_probe_rejects_nonfinite_deltas_and_broadcasting(self):
        values = [0.] * 9
        states = [[0., 0.], [1., 1.]]
        baseline = (values, states)
        self.assertEqual(smoke.compare_probe(baseline, baseline, "ok")["max_metric_delta"], 0)
        for bad in (([float("nan")] + values[1:], states), (values, [[0., 0.], [1., float("inf")]]),
                    ([2e-6] + values[1:], states), (values, [[0., 0.], [1., 1.001]]),
                    (values, [[0., 0.]]), (values[:-1], states)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                smoke.compare_probe(baseline, bad, "bad")

    def test_paired_plans(self):
        plans = dict(smoke.plans())
        self.assertEqual(len({tuple(plan) for plan in plans.values()}), 5)
        self.assertTrue(all(len(p) == 40 and all(len(row) == 3 for row in p) for p in plans.values()))
        settings = {"human_penalty_filter": True}
        with patch.object(smoke, "probe", return_value=([0.] * 9, [[1.]])) as probe:
            results = smoke.run_probes(b"new", b"old", None, settings)
        self.assertEqual(len(results), 10)
        self.assertEqual(probe.call_count, 20)
        self.assertTrue(settings["human_penalty_filter"])
        for i in range(0, 20, 2):
            a, b = [call.args for call in probe.call_args_list[i:i+2]]
            self.assertEqual((a[0], b[0]), (b"new", b"old"))
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(a[2]["human_penalty_filter"], i < 10)

    def test_tracks_ignore_order_not_changes(self):
        def obj(token, x=1., vx=2.):
            return Record(track_token=token, tracked_object_type="car", velocity=Record(x=vx, y=0.),
                          center=Record(x=x, y=0., heading=0.), box=Record(length=4., width=2., height=1.))

        def frame(*objects):
            return [Record(tracked_objects=objects)]

        actual = frame(obj("a"), obj("b"))
        self.assertEqual(smoke.compare_frames(actual, frame(obj("b"), obj("a")), "tracks"), 2)
        for changed in (frame(obj("a")), frame(obj("a"), obj("a")), frame(obj("a"), obj("c")),
                        frame(obj("a", x=1.01), obj("b")), frame(obj("a", vx=3.), obj("b"))):
            with self.assertRaises(ValueError):
                smoke.compare_frames(actual, changed, "tracks")

    def test_singleton_diagnostic_not_interpolator(self):
        source = [{"a"} for _ in range(9)]
        source[4].add("future")
        observed = [{"a", "future"} for _ in range(41)]
        report = smoke.singleton_report(source, observed)
        self.assertEqual(report["future_singletons_at_zero"], 1)
        self.assertEqual(report["singletons_at_every_step"], 1)
        observed[0].remove("future")
        self.assertEqual(smoke.singleton_report(source, observed)["future_singletons_at_zero"], 0)


if __name__ == "__main__":
    unittest.main()
