from hashlib import sha256
import json
import unittest

from . import cross_traffic_archive as archive


TOKENS = ("1" * 16, "2" * 16)


def fixture():
    records = [{"token": token, "session_id": drive} for token, drive in zip(TOKENS, ("drive-A", "drive-B"))]
    request = {
        "records": [row.copy() for row in records],
        "candidates": [
            {"token": token, "candidate_local": local, "candidate_vocab": 45,
             "metric_keys": ["extra", *reversed(archive.METRICS)], "expected_raw": [None, .123456, 0, 0, 1],
             "irrelevant": "/private/unread.json"}
            for token, local in ((TOKENS[0], 0), (TOKENS[0], 1), (TOKENS[1], 0))
        ],
    }
    return request, {"records": records, "source_sha256": archive.ANCHOR, "split": archive.SPLIT,
                     "experiment": "drex-train651-route-ac-v1"}


def digest(blob):
    return sha256(blob).hexdigest()


def encoded(obj):
    return json.dumps(obj).encode()


class ArchiveReadinessTests(unittest.TestCase):
    def scan(self, request, inventory, tick=lambda: None):
        return archive.scan(request, inventory, source_pin=archive.ANCHOR, expected_scenes=2,
                            expected_drives=2, expected_rows=3, tick=tick)

    def test_lineage_gates_stop_before_later_reads(self):
        manifest = b'{"unknown_members":"/private/unread.json"}'
        request = encoded({"package_manifest_sha256": digest(manifest)})
        identity = encoded({"request_sha256": digest(request)})
        files = {"identity.json": identity, "audit_request.json": request, "package_manifest.json": manifest,
                 "report.json": b'{"status":"complete","metric_parity_passed":3}'}
        opened = []

        def load(path, _):
            opened.append(path.name)
            return files[path.name]

        def check(pin=digest(identity)):
            opened.clear()
            return archive.checked_request(load, identity_pin=pin, expected_rows=3)

        _, pins = check()
        self.assertEqual(pins["historical_metric_parity_reported"], 3)
        self.assertEqual(pins["historical_report_sha256_observed"], digest(files["report.json"]))
        self.assertEqual(opened, list(files))
        with self.assertRaisesRegex(archive.GateError, "identity SHA"):
            check("0" * 64)
        self.assertEqual(opened, ["identity.json"])
        files["audit_request.json"] += b"\n"
        with self.assertRaisesRegex(archive.GateError, "request SHA"):
            check()
        self.assertEqual(opened, ["identity.json", "audit_request.json"])
        files["audit_request.json"] = request
        files["package_manifest.json"] += b"\n"
        with self.assertRaisesRegex(archive.GateError, "manifest SHA"):
            check()
        self.assertNotIn("report.json", opened)
        files["package_manifest.json"] = manifest
        files["report.json"] = b'{"status":"complete","metric_parity_passed":3.0}'
        with self.assertRaisesRegex(archive.GateError, "completion/parity"):
            check()

    def test_scene_sessions_must_match_by_token_not_marginal_counts(self):
        request, inventory = fixture()
        a, b = request["records"]
        a["session_id"], b["session_id"] = b["session_id"], a["session_id"]
        with self.assertRaisesRegex(archive.GateError, "scene-session binding"):
            self.scan(request, inventory)
        request, inventory = fixture()
        request["records"][1] = request["records"][0]
        with self.assertRaisesRegex(archive.GateError, "duplicate request scene"):
            self.scan(request, inventory)
        request, inventory = fixture()
        request["records"].pop()
        with self.assertRaisesRegex(archive.GateError, "scene-session binding"):
            self.scan(request, inventory)

    def test_candidate_selector_is_scene_local_and_exactly_bound(self):
        request, inventory = fixture()
        self.assertEqual(self.scan(request, inventory)["unique_scene_local_selectors"], 3)
        candidates = request["candidates"]
        candidates[1]["candidate_local"] = 0
        with self.assertRaisesRegex(archive.GateError, "duplicate scene-local"):
            self.scan(request, inventory)
        candidates[1]["token"] = "3" * 16
        with self.assertRaisesRegex(archive.GateError, "foreign candidate scene"):
            self.scan(request, inventory)
        candidates[1]["token"], candidates[1]["candidate_local"] = TOKENS[0], 1
        candidates[2]["token"], candidates[2]["candidate_local"] = TOKENS[0], 2
        with self.assertRaisesRegex(archive.GateError, "missing candidates for archive scene"):
            self.scan(request, inventory)

    def test_score_coverage_is_not_provenance_and_report_is_aggregate_only(self):
        request, inventory = fixture()
        complete, missing, invalid = request["candidates"]
        missing["metric_keys"].pop()
        missing["expected_raw"].pop()
        invalid["expected_raw"][1] = float("nan")
        report = {**archive.receipt(), **self.scan(request, inventory), "status": "complete"}
        self.assertEqual(report["stored_vectors"], {"complete": 1, "missing": 1, "invalid": 1})
        self.assertEqual(report["candidate_rows_per_scene"], {"min": 1, "max": 2})
        self.assertFalse(report["pilot_ready"])
        self.assertIn("original_stock_baseline_id", report["open_gates"])
        self.assertIn("exact_scored_pose_bytes_vocab_frame_and_timestamps", report["open_gates"])
        self.assertIn("causal_observation_producer_origin_and_time", report["open_gates"])
        output = json.dumps(report, allow_nan=False)
        for secret in (*TOKENS, "drive-A", "drive-B", ".123456", "/private/unread.json",
                       "candidate_vocab", "candidate_local", "expected_raw"):
            self.assertNotIn(secret, output)
        self.assertEqual(archive.score_availability(complete), "complete")
        complete["metric_keys"].append("pdm_score")
        self.assertEqual(archive.score_availability(complete), "invalid")
        complete["expected_raw"].append(1)
        self.assertEqual(archive.score_availability(complete), "invalid")
        invalid["expected_raw"][1] = True
        self.assertEqual(archive.score_availability(invalid), "invalid")

    def test_budget_and_duplicate_json_abort_without_dumping_input(self):
        def expired():
            raise archive.GateError("wall budget reached")

        with self.assertRaisesRegex(archive.GateError, "^wall budget reached$"):
            self.scan(*fixture(), tick=expired)
        with self.assertRaisesRegex(archive.GateError, "^duplicate JSON key$"):
            archive.document(b'{"private": 1, "private": 3}', "invalid JSON")
