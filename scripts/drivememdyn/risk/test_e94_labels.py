"""Synthetic engineering evidence only; never opens real E7 runs."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import Mock, patch

import e94_labels as labels

FIRST = "attempts/score/" + "0"*16 + "/" + "f"*32 + "/episode.json"


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


class LabelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name).resolve()
        cls.expected = {"%016x" % i: "session-%02d" % (i % 69) for i in range(1847)}
        cls.positive = set(range(40)) | set(range(69, 109)) | set(range(138, 157))
        cls.pins = []
        for run, schema, count, _, _ in labels.RUNS:
            directory = cls.root / run
            directory.mkdir()
            start = 0 if count == 12 else 12
            artifacts, rows = {}, []
            def save(name, value):
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = encoded(value)
                path.write_bytes(data)
                artifacts[name] = digest(data)
            for i in range(start, start + count):
                token = "%016x" % i
                attempt = "attempts/score/" + token + "/" + "f"*32
                save(attempt + "/episode.json",
                     dict(token=token, session_id=cls.expected[token], map_name="synthetic", query_authorized=False,
                          oracle={"regret": 0.20123456789 if i in cls.positive else 0.2},
                          constrained={"regret": 0.99}))
                save("accepted/score/" + token + ".json",
                     dict(token=token, stage="score", attempt=attempt, manifest_sha256="a"*64,
                          schema="a9.5-12cell-v1", artifacts={"episode.json": artifacts[attempt + "/episode.json"]}))
                rows.append(dict(token=token))
            report = dict(schema=schema, status="PASS", episodes=count, summary=rows,
                          manifest_sha256="a"*64, unique_pairs=count*256, calls=count*514)
            save("report.json", report)
            marker = dict(schema=schema, status="PASS", manifest_sha256="a"*64,
                          report_sha256=artifacts["report.json"], artifacts=artifacts,
                          bank_changed=False, bank_authorized=False, query_authorized=False)
            data = encoded(marker)
            (directory / "verified.json").write_bytes(data)
            cls.pins.append((run, schema, count, digest(data), artifacts["report.json"]))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.saved = {}
        self.active_pins = list(self.pins)
        self.patcher = patch.object(labels, "RUNS", self.active_pins)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.restore)

    def restore(self):
        for path, data in self.saved.items():
            path.write_bytes(data)

    def write(self, path, data):
        if path not in self.saved:
            self.saved[path] = path.read_bytes()
        path.write_bytes(data)

    def change(self, name, mutate, index=0, raw=None):
        """Reseal synthetic data so failures exercise validation beyond SHA."""
        run, schema, count, _, _ = self.active_pins[index]
        directory = self.root / run
        path = directory / name
        value = json.loads(path.read_bytes())
        mutate(value)
        data = encoded(value) if raw is None else raw
        self.write(path, data)
        marker_path = directory / "verified.json"
        marker = json.loads(marker_path.read_bytes())
        marker["artifacts"][name] = digest(data)
        if name == FIRST:
            relative = "accepted/score/" + "0"*16 + ".json"
            accepted = json.loads((directory / relative).read_bytes())
            accepted["artifacts"]["episode.json"] = digest(data)
            self.write(directory / relative, encoded(accepted))
            marker["artifacts"][relative] = digest(encoded(accepted))
        report_pin = marker["report_sha256"]
        if name == "report.json":
            report_pin = marker["report_sha256"] = digest(data)
        marker_data = encoded(marker)
        self.write(marker_path, marker_data)
        self.active_pins[index] = (run, schema, count, digest(marker_data), report_pin)

    def load(self):
        return labels.load_labels(self.root, self.expected)

    def test_projection_and_reproducibility(self):
        result, provenance = self.load()
        self.assertEqual(len(result), 1847)
        self.assertEqual(result["%016x" % 40]["R256_pp"], 20.0)
        self.assertEqual(result["%016x" % 0]["R256_pp"], 100 * 0.20123456789)
        self.assertEqual(provenance["positive_prefixes"], 40)
        self.assertEqual([s["episodes"] for s in provenance["sources"]], [12, 1835])
        rows = [dict(token=t, prefix=self.expected[t], **r) for t, r in result.items()]
        data = (json.dumps(rows, sort_keys=True, separators=(",", ":"))+"\n").encode()
        self.assertEqual(provenance["projection_sha256"], digest(data))
        with patch.object(labels, "RUNS", tuple(self.active_pins)):
            self.assertEqual(self.load(), (result, provenance))
        json.dumps(provenance, allow_nan=False)

    def test_import_has_no_input_io_and_python39_syntax(self):
        path = Path(labels.__file__)
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        spec = importlib.util.spec_from_file_location("e94_labels_fresh", path)
        module = importlib.util.module_from_spec(spec)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("import I/O")), \
                patch.object(Path, "open", side_effect=AssertionError("import I/O")):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.load_labels))
        self.assertEqual(set(module.PINS), {"e7-pilot.dm9cGUYa", "e7-bulk-n10sIhw8"})
        self.assertEqual(module.PINS["e7-pilot.dm9cGUYa"]["verified_sha256"],
                         "cfc1704e34c97f21d6c76a6abaec7a639b8ce0df62a36d54533b14bba6d167ad")
        self.assertEqual(module.PINS["e7-bulk-n10sIhw8"]["report_sha256"],
                         "9cb4bd7fdb8c469ce3325ff2e19baba68dc308525b99814c722bdc15f46f612c")
        self.assertEqual(json.loads(json.dumps(module.PINS)), module.PINS)

    def test_external_marker_pin_before_json_parse(self):
        path = self.root / self.pins[0][0] / "verified.json"
        self.write(path, b"not JSON")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.load()

    def test_external_report_pin_not_replaced_by_marker(self):
        path = self.root / self.pins[0][0] / "report.json"
        self.write(path, path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.load()

    def test_episode_sha_before_parse(self):
        path = self.root / self.pins[0][0] / FIRST
        self.write(path, b"{")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.load()

    def test_accepted_sha_before_parse(self):
        path = self.root / self.pins[0][0] / "accepted/score/0000000000000000.json"
        self.write(path, b"{")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.load()

    def test_read_only_api(self):
        with patch.object(Path, "write_bytes", side_effect=AssertionError("write")), \
                patch.object(Path, "write_text", side_effect=AssertionError("write")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")), \
                patch.object(Path, "unlink", side_effect=AssertionError("unlink")):
            self.assertEqual(len(self.load()[0]), 1847)

    def test_bad_episode_identity_and_numeric_fields(self):
        name = FIRST
        for field, value in (("token", "0"*15+"1"), ("session_id", "foreign"),
                             ("map_name", ""), ("oracle", {"regret": True}),
                             ("oracle", {"regret": -1}), ("oracle", {"regret": 1.01}),
                             ("oracle", {"regret": 1e309})):
            with self.subTest(field=field, value=value):
                original = (self.root / self.pins[0][0] / name).read_bytes()
                if field == "oracle" and value["regret"] == float("inf"):
                    raw = original.replace(b"0.20123456789", b"1e309")
                    self.change(name, lambda x: None, raw=raw)
                else:
                    self.change(name, lambda x: x.update({field: value}))
                with self.assertRaises(ValueError):
                    self.load()
                self.change(name, lambda x: None, raw=original)

    def test_accepted_identity_and_unsafe_paths(self):
        name = "accepted/score/0000000000000000.json"
        original = (self.root / self.pins[0][0] / name).read_bytes()
        for changes in ({"token": "1"*16}, {"manifest_sha256": "b"*64},
                        {"stage": "infer"}, {"attempt": "../escape"},
                        {"attempt": "/absolute"}, {"attempt": "C:/escape"},
                        {"attempt": "attempts\\score\\escape"},
                        {"attempt": "attempts/score/../escape"},
                        {"path": "attempts/score/ambiguous"}):
            with self.subTest(changes=changes):
                self.change(name, lambda x: x.update(changes))
                with self.assertRaises(ValueError):
                    self.load()
                self.change(name, lambda x: None, raw=original)

    def test_report_counts_and_duplicate_or_foreign_tokens(self):
        for mutate in (lambda r: r.update(episodes=13),
                       lambda r: r.update(calls=0),
                       lambda r: r["summary"].append({"token": "f"*16}),
                       lambda r: r["summary"][1].update(token="0"*16),
                       lambda r: r["summary"][0].update(token="f"*16)):
            self.change("report.json", mutate)
            with self.assertRaises(ValueError):
                self.load()
            self.restore()
            self.active_pins[:] = self.pins

    def test_pilot_bulk_overlap(self):
        self.change("report.json", lambda r: r["summary"][0].update(token="0"*16), index=1)
        with self.assertRaisesRegex(ValueError, "partition overlap"):
            self.load()

    def test_wrong_expected_join_and_counts(self):
        self.expected = dict(self.expected)
        self.expected["0"*16] = "session-01"
        with self.assertRaisesRegex(ValueError, "session mismatch"):
            self.load()
        self.expected.pop("0"*16)
        with self.assertRaisesRegex(ValueError, "1847"):
            self.load()

    def test_aggregate_mismatch(self):
        self.change(FIRST,
                    lambda e: e.update(oracle={"regret": 0.2}))
        with self.assertRaisesRegex(ValueError, "E8 class/prefix counts"):
            self.load()

    def test_duplicate_keys_and_nonfinite_constants(self):
        name = FIRST
        for data in (b'{"token":"x","token":"x"}', b'{"value":NaN}'):
            self.change(name, lambda x: None, raw=data)
            with self.assertRaises(ValueError):
                self.load()

    def test_missing_artifact_pin(self):
        path = self.root / self.pins[0][0] / "verified.json"
        marker = json.loads(path.read_bytes())
        marker["artifacts"].pop(FIRST)
        data = encoded(marker)
        self.write(path, data)
        old = self.active_pins[0]
        self.active_pins[0] = old[:3] + (digest(data), old[4])
        with self.assertRaisesRegex(ValueError, "Unsealed artifact"):
            self.load()

    def test_symlink_rejection_without_host_privileges(self):
        info = Mock(st_mode=stat.S_IFLNK, st_file_attributes=0)
        with patch.object(Path, "lstat", return_value=info):
            with self.assertRaisesRegex(ValueError, "Symlink/reparse"):
                labels._safe(self.root, "synthetic-link")

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            link = root / self.pins[0][0]
            try:
                link.symlink_to(self.root / self.pins[0][0], target_is_directory=True)
            except OSError as exc:
                self.skipTest("Symlinks not permitted on this host: " + str(exc))
            with self.assertRaisesRegex(ValueError, "Symlink/reparse"):
                labels.load_labels(root, self.expected)


if __name__ == "__main__":
    unittest.main()
