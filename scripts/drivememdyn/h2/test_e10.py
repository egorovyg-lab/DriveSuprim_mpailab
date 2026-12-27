"""Small synthetic engineering checks; no server inputs or scientific claims."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.drivememdyn.h2 import e10


class CatalogueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.old = self.metadata(1, "old")
        self.new = self.metadata(101, "new", 2)

    def metadata(self, start, prefix, count=1):
        frames, centers = [], []
        for j in range(count):
            ids = [format(start + j*11 + i, "016x") for i in range(11)]
            offset = len(frames)
            frames.extend(dict(token=t, session_id=prefix, log_name=prefix + "-log")
                          for t in ids)
            centers.append(dict(token=ids[-1], prefix=prefix, command="forward",
                                frame_ids=ids, frame_rows=list(range(offset, offset+11))))
        return dict(centers=centers, frames=frames)

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value, sort_keys=True).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest(), len(raw)

    def replace(self, name, value):
        p = patch.object(e10, name, value)
        p.start()
        self.addCleanup(p.stop)

    def fixture(self):
        """Publish synthetic metadata with closed pins; arrays/scores don't exist."""
        preflight = {"synthetic": True}
        pf_pin, _ = self.save(self.root / "new/preflight.json", preflight)
        self.replace("PREFLIGHT", pf_pin)
        self.replace("COUNTS", {"old": (1, 11), "new": (2, 22)})
        pins = {}
        for kind, meta in (("old", self.old), ("new", self.new)):
            root = self.root / kind
            artifacts = {}
            for name in ("features", "pairs", "cosines"):
                artifacts["arrays/" + name + ".npy"] = dict(sha256="a"*64, size=1)
            values = {"observations.json": meta}
            if kind == "new":
                meta["old_centers"] = copy.deepcopy(self.old["centers"])
                values.update({"preflight.json": preflight, "execution.json": dict(
                    old_cache=str(self.root / "old"), old_marker_sha256=pins["old"],
                    preflight_sha256=pf_pin, query_authorized=False)})
            for name, obj in values.items():
                pin, size = self.save(root / name, obj)
                artifacts[name] = dict(sha256=pin, size=size)
            schema, scope = e10.SCHEMAS[kind]
            manifest = dict(schema=schema, scope=scope, query_authorized=False,
                            exit_status=0, centers=len(meta["centers"]),
                            frames=len(meta["frames"]),
                            feature_shape=[len(meta["frames"]), 512, 16, 64],
                            artifacts=artifacts)
            if kind == "new":
                manifest.update(old_cache=str(self.root / "old"),
                                old_marker_sha256=pins["old"], old_centers=1)
            mp, _ = self.save(root / "manifest.json", manifest)
            pins[kind], _ = self.save(root / "verified.json", dict(
                schema=schema, scope=scope, status="PASS", query_authorized=False,
                manifest_sha256=mp))
        self.replace("OLD", ("old", pins["old"]))
        self.replace("NEW", ("new", pins["new"]))
        ip, _ = self.save(self.root / "a97/index.json", dict(query_authorized=False,
            rows=[dict(token=c["token"], command=c["command"]) for c in self.old["centers"]]))
        self.replace("A97", ("a97", ip))
        sources = []
        for name, c in zip(("pilot", "bulk"), self.new["centers"]):
            key = "accepted/score/" + c["token"] + ".json"
            pin, _ = self.save(self.root / name / "verified.json", dict(status="PASS",
                query_authorized=False, bank_authorized=False, bank_changed=False,
                artifacts={key: "b"*64, "report.json": "c"*64}))
            sources.append((name, pin, 1))
        self.replace("E7", tuple(sources))

    def repin(self, kind, name, change):
        root = self.root / kind
        path = root / name
        value = json.loads(path.read_bytes())
        change(value)
        pin, size = self.save(path, value)
        manifest = json.loads((root / "manifest.json").read_bytes())
        manifest["artifacts"][name] = dict(sha256=pin, size=size)
        mp, _ = self.save(root / "manifest.json", manifest)
        marker = json.loads((root / "verified.json").read_bytes())
        marker["manifest_sha256"] = mp
        vp, _ = self.save(root / "verified.json", marker)
        self.replace(kind.upper(), (kind, vp))

    def test_build_no_arrays_or_outcomes_and_no_writes(self):
        self.fixture()
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        read = e10.read
        opened = []

        def guarded(path, *args):
            opened.append(str(path))
            self.assertNotIn("accepted", str(path))
            self.assertNotIn("report.json", str(path))
            self.assertNotIn(".npy", str(path))
            return read(path, *args)

        with patch.object(e10, "read", guarded):
            result = e10.build(self.root)
        self.assertFalse(result["query_authorized"])
        self.assertEqual([r["cache_row"] for r in result["old"]], [0])
        self.assertEqual([r["cache_row"] for r in result["new"]], [0, 1])
        for kind, meta in (("old", self.old), ("new", self.new)):
            for row, original in zip(result[kind], meta["centers"]):
                self.assertEqual({k: row[k] for k in original}, original)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertEqual(len(opened), 11)

    def test_tampered_observations(self):
        self.fixture()
        (self.root / "new/observations.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            e10.build(self.root)

    def test_wrong_external_marker(self):
        self.fixture()
        self.replace("NEW", ("new", "0"*64))
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            e10.build(self.root)

    def test_history_row_corruption(self):
        self.new["centers"][0]["frame_rows"][0] = 21
        self.fixture()
        with self.assertRaisesRegex(ValueError, "Center/history"):
            e10.build(self.root)

    def test_prefix_overlap(self):
        for c in self.new["centers"]:
            c["prefix"] = "old"
        for f in self.new["frames"]:
            f["session_id"] = "old"
        self.fixture()
        with self.assertRaisesRegex(ValueError, "overlap"):
            e10.build(self.root)

    def test_missing_new_score(self):
        self.fixture()
        self.replace("E7", e10.E7[:1])
        with self.assertRaisesRegex(ValueError, "1:1 coverage"):
            e10.build(self.root)

    def test_pilot_bulk_overlap(self):
        self.fixture()
        self.replace("E7", (e10.E7[0], e10.E7[0]))
        with self.assertRaisesRegex(ValueError, "Pilot/bulk overlap"):
            e10.build(self.root)

    def test_wrong_population(self):
        self.fixture()
        self.replace("COUNTS", {"old": (1, 11), "new": (3, 22)})
        with self.assertRaisesRegex(ValueError, "counts/layout"):
            e10.build(self.root)

    def test_frozen_parent_changed(self):
        self.fixture()
        self.repin("new", "observations.json",
                   lambda m: m["old_centers"][0].update(command="left"))
        with self.assertRaisesRegex(ValueError, "Frozen parent changed"):
            e10.build(self.root)

    def test_center_order_changed(self):
        self.fixture()
        self.repin("new", "observations.json", lambda m: m["centers"].reverse())
        with self.assertRaisesRegex(ValueError, "Noncanonical"):
            e10.build(self.root)

    def test_log_overlap(self):
        for f in self.new["frames"]:
            f["log_name"] = "old-log"
        self.fixture()
        with self.assertRaisesRegex(ValueError, "frames/log_name"):
            e10.build(self.root)

    def test_execution_parent_changed(self):
        self.fixture()
        self.repin("new", "execution.json", lambda m: m.update(old_marker_sha256="0"*64))
        with self.assertRaisesRegex(ValueError, "execution provenance"):
            e10.build(self.root)

    def test_manifest_chain_tampered(self):
        self.fixture()
        (self.root / "new/manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            e10.build(self.root)

    def test_frame_token_overlap(self):
        # Keep new histories aligned and canonical while sharing an old frame.
        self.new["frames"][0]["token"] = self.old["frames"][0]["token"]
        self.new["centers"][0]["frame_ids"][0] = self.old["frames"][0]["token"]
        self.fixture()
        with self.assertRaisesRegex(ValueError, "frames/token"):
            e10.build(self.root)

    def test_duplicate_json_keys(self):
        path = self.root / "duplicate.json"
        raw = b'{"a":1,"a":2}'
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            e10.read(path, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
