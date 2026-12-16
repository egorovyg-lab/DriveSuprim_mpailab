"""Synthetic engineering evidence only; no Astra data or model/scorer execution."""
import ast
import gzip
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import a9_pack as pack
import a9_pack_io as wire
from catalog_tables import canonical, encoded, sha


class PackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.out = self.root / "out"
        self.out.mkdir()

    def archive(self, mode="ok"):
        root = self.root / "archives"
        root.mkdir()
        name = "openscene_sensor_trainval_camera_0.tgz"
        path = root / name
        wanted = {}
        with tarfile.open(path, "w:gz") as tar:
            for cam in ("CAM_L0", "CAM_F0", "CAM_R0"):
                p = "log/" + cam + "/0.jpg"
                member = "openscene-v1.1/sensor_blobs/trainval/" + p
                raw = b"synthetic-not-decoded-jpeg-" + cam.encode()
                row = dict(path=p, archive=name, member=member, size=len(raw), sha256=sha(raw))
                wanted[p] = row
                info = tarfile.TarInfo(member)
                info.size = len(raw)
                if mode == "link" and cam == "CAM_F0":
                    info.type, info.linkname, info.size = tarfile.SYMTYPE, "/secret", 0
                if mode != "missing" or cam != "CAM_F0":
                    tar.addfile(info, io.BytesIO(raw))
                if mode == "duplicate" and cam == "CAM_F0":
                    tar.addfile(info, io.BytesIO(raw))
            extra = tarfile.TarInfo("unrelated/secret.txt")
            extra.size = 6
            tar.addfile(extra, io.BytesIO(b"secret"))
        if mode == "trailer":
            raw = bytearray(path.read_bytes())
            raw[-8] ^= 0xFF
            path.write_bytes(raw)
        stat = path.stat()
        return root, wanted, {name: dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)}

    def test_stream_copy_index_atomic_marker(self):
        root, wanted, pins = self.archive()
        w = wire.Writer(self.out)
        with patch.object(wire.gzip, "open", wraps=gzip.open) as opened:
            wire.photos(w, wanted, root, pins)
            self.assertEqual(opened.call_count, 1)
        raw_log = self.root / "opaque.pkl"
        raw_log.write_bytes(b"not even a pickle; never deserialized")
        w.copy("offline_only/trainval/log.pkl", raw_log, sha(raw_log.read_bytes()))
        w.json("control/assignment.json", dict(pilot=["a"], pending=["b"]))
        pin = w.finish(dict(query_authorized=False))
        self.assertEqual(pin, sha((self.out / "verified.json").read_bytes()))
        marker = json.loads((self.out / "verified.json").read_bytes())
        index_raw = (self.out / "index.json").read_bytes()
        self.assertEqual(marker["index_sha256"], sha(index_raw))
        index = json.loads(index_raw)["files"]
        self.assertEqual(len(index), 5)
        for name, row in index.items():
            saved = self.out / name
            self.assertEqual(saved.stat().st_size, row["size"])
            self.assertEqual(sha(saved.read_bytes()), row["sha256"])
        self.assertFalse((self.out / "verified.json.partial").exists())
        self.assertFalse(any("secret" in p.name for p in self.out.rglob("*")))

    def test_archive_failures_never_publish(self):
        for mode in ("missing", "duplicate", "link", "trailer", "bad_sha", "bad_identity"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                # Each attempted package has an independent fresh private root.
                old = self.root
                self.root = Path(tmp).resolve()
                try:
                    out = self.root / "out"
                    out.mkdir()
                    root, wanted, pins = self.archive(mode)
                    if mode == "bad_sha":
                        next(iter(wanted.values()))["sha256"] = "0"*64
                    if mode == "bad_identity":
                        next(iter(pins.values()))["size"] += 1
                    with self.assertRaises((ValueError, OSError, EOFError)):
                        wire.photos(wire.Writer(out), wanted, root, pins)
                    self.assertFalse((out / "verified.json").exists())
                finally:
                    self.root = old

    def test_paths_and_fresh_root(self):
        for name in ("../x", "/x", "a\\x", "C:/x", "a//b", "./x", "a/../x", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                wire.relative(name)
        w = wire.Writer(self.out)
        w.raw("inputs/x", b"accepted")
        with self.assertRaises(ValueError):
            wire.Writer(self.out)
        with self.assertRaises(ValueError):
            w.raw("inputs/x", b"replacement")
        (self.out / "inputs/x").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            w.finish({})
        self.assertFalse((self.out / "verified.json").exists())

    def test_copy_missing_sha_and_existing_data(self):
        source = self.root / "source.pkl"
        source.write_bytes(b"old unchanged")
        w = wire.Writer(self.out)
        with self.assertRaises(ValueError):
            w.copy("offline_only/x.pkl", source, "0"*64)
        self.assertEqual(source.read_bytes(), b"old unchanged")
        with self.assertRaises((ValueError, FileNotFoundError)):
            w.copy("offline_only/missing.pkl", self.root / "missing", "0"*64)
        self.assertFalse((self.out / "verified.json").exists())

    def test_symlink_source_stops(self):
        source, link = self.root / "source", self.root / "link"
        source.write_bytes(b"x")
        try:
            link.symlink_to(source)
        except OSError:
            self.skipTest("OS does not grant symlink creation")
        with self.assertRaises(ValueError):
            wire.Writer(self.out).copy("x", link, sha(b"x"))

    def projection_fixture(self):
        pool = sorted(pack.TOKENS | {"synthetic%04d" % i for i in range(1176)})
        ids = ["history%04d" % i for i in range(10)] + pool
        frames, histories, cameras, offline, points = [], [], [], [], {}
        for i, t in enumerate(ids):
            paths = ["log/" + c + "/" + t + ".jpg" for c in ("CAM_L0", "CAM_F0", "CAM_R0")]
            frames.append(dict(token=t, log_name="log", session_id="session", index=i,
                               timestamp_us=i*500000, map_name="map",
                               driving_command=[0, 1, 0, 0], ego_dynamic_state=[0]*4,
                               camera_paths=paths))
            cameras.extend(dict(path=p, archive="a.tgz", member=p, size=1, sha256=sha(b"x"))
                           for p in paths)
            if i < 10:
                continue
            histories.append(dict(token=t, log_name="log", session_id="session",
                                  timestamp_us=i*500000, frame_ids=ids[i-10:i+1]))
            offline.append(dict(token=t, passed=True, reasons=[],
                                sampling={"num_poses": 40, "interval_s": 0.1},
                                window_indices=[i-3, i+10]))
            points[t] = dict(token=t, log="log", prefix="session", index=i,
                             time_us=i*500000, cell="map/forward", keep=True)
        request = dict(selection=dict(pool=pool), a7_pins={})
        for name, rows in dict(bank_history=histories, bank_frames=frames,
                               bank_cameras=cameras, offline_checks=offline).items():
            path = self.root / (name + ".jsonl")
            raw = encoded(name, rows)
            path.write_bytes(raw)
            request["a7_pins"][str(path)] = sha(raw)
        inputs = dict(points=points, groups={"session": dict(role="bank")})
        return inputs, request

    def test_exact_1180_causal_projection_and_rejection(self):
        inputs, request = self.projection_fixture()
        projected = pack.project(inputs, request, self.root)
        self.assertEqual(len(projected["bank_history"]), 1180)
        self.assertEqual(len(projected["bank_frames"]), 1190)
        self.assertEqual(len(projected["bank_cameras"]), 3570)
        self.assertEqual({h["token"] for h in projected["bank_history"]},
                         set(request["selection"]["pool"]))
        inputs["points"][request["selection"]["pool"][0]]["keep"] = False
        with self.assertRaisesRegex(ValueError, "Unauthorized"):
            pack.project(inputs, request, self.root)
        inputs["points"][request["selection"]["pool"][0]]["keep"] = True
        request["selection"]["pool"].append("replacement")
        with self.assertRaisesRegex(ValueError, "pool"):
            pack.project(inputs, request, self.root)

    def test_a7_hash_and_future_frame_rejection(self):
        inputs, request = self.projection_fixture()
        path = self.root / "bank_frames.jsonl"
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "Changed A7"):
            pack.project(inputs, request, self.root)
        rows = [json.loads(line) for line in raw.splitlines()]
        rows[0]["timestamp_us"] = 999999999
        raw = encoded("bank_frames", rows)
        path.write_bytes(raw)
        request["a7_pins"][str(path)] = sha(raw)
        with self.assertRaisesRegex(ValueError, "Noncausal"):
            pack.project(inputs, request, self.root)

    def test_log_pin_binding_no_deserialization(self):
        raw = canonical(dict(log_sha256={"log.pkl": sha(b"opaque")}))
        path = self.root / "report.json"
        path.write_bytes(raw)
        dest = self.root / "drivemem_data/navsim_logs/trainval"
        dest.mkdir(parents=True)
        (dest / "log.pkl").write_bytes(b"opaque")
        request = dict(a7_pins={str(path): sha(raw)})
        proj = dict(bank_history=[dict(log_name="log")])
        inputs = dict(historical_log_hashes={"log": [sha(b"opaque")]})
        result = pack.log_sources(inputs, request, proj, self.root, self.root)
        self.assertEqual(result["log.pkl"][1], sha(b"opaque"))
        inputs["historical_log_hashes"]["log"] = ["0"*64]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            pack.log_sources(inputs, request, proj, self.root, self.root)

    def test_reference_allowlist_excludes_cache_photos(self):
        root = self.root / "pilot"
        root.mkdir()
        names = ["execution.json", "request.json", "check.json", "inference.json",
                 "exports.json", "protocol.json", "score_complete.json"]
        names += [p + "_runtime.json" for p in ("check", "prepare", "infer", "score")]
        names += [folder + "/" + t + ".json" for folder in ("exports", "scores", "episodes")
                  for t in sorted(pack.TOKENS)]
        names += ["code/a8_contract.py", "photos/log/cam/a.jpg", "cache/x.pkl"]
        pins = {}
        for name in names:
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"synthetic")
            pins[name] = sha(b"synthetic")
        raw = canonical(dict(artifacts=pins))
        (root / "verified.json").write_bytes(raw)
        w = wire.Writer(self.out)
        with patch.object(pack.audit, "MARKER", sha(raw)):
            pack.reference(w, root)
        self.assertTrue("a8_reference/code/a8_contract.py" in w.index)
        self.assertFalse(any("/photos/" in n or "/cache/" in n for n in w.index))
        (root / "inference.json").write_bytes(b"corrupt")
        out2 = self.root / "out2"
        out2.mkdir()
        with self.assertRaises(ValueError):
            with patch.object(pack.audit, "MARKER", sha(raw)):
                pack.reference(wire.Writer(out2), root)

    def test_relative_split_pins(self):
        hashes = {str(p): sha((pack.ROOT / p).read_bytes())
                  for p in (pack.NAVTEST, pack.NAVTEST.with_name("navtrain.yaml"))}
        pack.check_pins(dict(hashes=hashes), dict(a7_pins={}))
        with self.assertRaisesRegex(ValueError, "Historical input changed"):
            pack.check_pins(dict(hashes={str(pack.NAVTEST): "bad"}), dict(a7_pins={}))
        with self.assertRaisesRegex(ValueError, "Unexpected relative"):
            pack.check_pins(dict(hashes={"../navtest.yaml": "bad"}), dict(a7_pins={}))

    def test_reuse_only_pinned_jpegs(self):
        old = self.root / "old"
        name = "log/CAM_L0/a.jpg"
        src = old / "inputs/photos" / name
        src.parent.mkdir(parents=True)
        src.write_bytes(b"abc")
        (old / "index.json").write_bytes(b"not trusted")
        wanted = {name: dict(size=3, sha256=sha(b"abc"))}
        w = wire.Writer(self.out)
        pack.reuse_photos(w, wanted, old)
        self.assertEqual(list(w.index), ["inputs/photos/" + name])
        src.write_bytes(b"bad")
        self.assertEqual((self.out / "inputs/photos" / name).read_bytes(), b"abc")
        other = self.root / "other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "SHA/size mismatch"):
            pack.reuse_photos(wire.Writer(other), wanted, old)
        self.assertFalse((other / "verified.json").exists())

    def test_host_gate_stops_before_inputs(self):
        with patch.object(pack.socket, "gethostname", return_value="not-astra"), \
                patch.object(pack.a8, "frozen_inputs") as load, \
                patch.object(pack.sys, "argv", ["a9_pack.py"]):
            with self.assertRaisesRegex(ValueError, "egorov@astra"):
                pack.main()
            load.assert_not_called()

    def test_normal_entry_synthetic_package(self):
        inputs, request = self.projection_fixture()
        a7 = self.root / "dataastra-a7.pglltlnu"
        a7.mkdir()
        for old in list(request["a7_pins"]):
            source = Path(old)
            dest = a7 / source.name
            source.rename(dest)
            request["a7_pins"][str(dest)] = request["a7_pins"].pop(old)
        report = canonical(dict(log_sha256={"log.pkl": sha(b"opaque")}))
        (a7 / "report.json").write_bytes(report)
        request["a7_pins"][str(a7 / "report.json")] = sha(report)
        inputs["hashes"] = {}
        logdir = self.root / "drivemem_data/navsim_logs/trainval"
        logdir.mkdir(parents=True)
        (logdir / "log.pkl").write_bytes(b"opaque")  # Invalid pickle, deliberately.
        archive_root = self.root / "drivemem_data/.downloads/drivemem_camera"
        archive_root.mkdir(parents=True)
        path = archive_root / "a.tgz"
        cameras = [json.loads(line) for line in (a7 / "bank_cameras.jsonl").read_bytes().splitlines()]
        with tarfile.open(path, "w:gz") as tar:
            for row in cameras:
                info = tarfile.TarInfo(row["member"])
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
        stat = path.stat()
        request["archives"] = {"a.tgz": dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)}
        pilot = dict(artifacts=186, protocol_sha256=pack.PROTOCOL_SHA)
        todo = dict(pack.A91, cells={str(i): 1 for i in range(12)})

        def fake_git(*args):
            return {"branch": "DriveMemDyn-DataAstra", "status": "", "rev-parse": "synthetic"}[args[0]]

        with ExitStack() as stack:
            stack.enter_context(patch.object(pack.socket, "gethostname", return_value="astra"))
            stack.enter_context(patch.object(pack.getpass, "getuser", return_value="egorov"))
            stack.enter_context(patch.object(pack.sys, "argv", ["a9_pack.py"]))
            stack.enter_context(patch.object(pack, "git", side_effect=fake_git))
            stack.enter_context(patch.object(pack.a8, "BASE", self.root))
            stack.enter_context(patch.object(Path, "home", return_value=self.root))
            stack.enter_context(patch.object(pack.os, "umask"))
            stack.enter_context(patch.object(pack.a8, "frozen_inputs", return_value=(inputs, request)))
            stack.enter_context(patch.object(pack.audit, "audit_pilot", return_value=pilot))
            stack.enter_context(patch.object(pack.audit, "inventory", return_value=todo))
            stack.enter_context(patch.object(pack, "reference", side_effect=lambda w, r:
                                            w.json("a8_reference/synthetic.json", {})))
            pack.main()
        output, = self.root.glob("dataastra-a9-pack.*")
        self.assertTrue((output / "verified.json").is_file())
        index = json.loads((output / "index.json").read_bytes())["files"]
        self.assertEqual(len([n for n in index if n.startswith("inputs/photos/")]), 3570)
        self.assertEqual((output / "offline_only/trainval/log.pkl").read_bytes(), b"opaque")
        assignment = json.loads((output / "control/assignment.json").read_bytes())
        self.assertEqual(len(assignment["pool"]), 1180)
        self.assertEqual(len(assignment["pending"]), 1176)
        self.assertEqual(set(assignment["pilot"]), pack.TOKENS)
        self.assertFalse(any("assignment" in n for n in index if n.startswith("inputs/")))

    def test_permission_failure_no_alternate_source(self):
        source = self.root / "private.pkl"
        source.write_bytes(b"unchanged")
        w = wire.Writer(self.out)
        with patch.object(Path, "open", side_effect=PermissionError("synthetic access denied")):
            with self.assertRaises(PermissionError):
                w.copy("offline_only/x.pkl", source, sha(b"unchanged"))
        self.assertEqual(source.read_bytes(), b"unchanged")
        self.assertFalse(list(self.out.rglob("*.pkl")))
        self.assertFalse((self.out / "verified.json").exists())

    def test_ast39_and_checkpoint_pins(self):
        for name in ("a9_pack.py", "a9_pack_io.py", "test_a9_pack.py"):
            ast.parse((Path(__file__).parent / name).read_text(encoding="utf-8"),
                      filename=name, feature_version=(3, 9))
        state = (pack.ROOT / "docs/drivememdyn/STATE.md").read_text(encoding="utf-8")
        for pin in (pack.PENDING_SHA, pack.PROTOCOL_SHA, pack.audit.MARKER):
            self.assertIn(pin, state)


if __name__ == "__main__":
    unittest.main()
