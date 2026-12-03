from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import cross_traffic_binding_smoke as smoke
from .cross_traffic_archive import GateError, METRICS


TOKENS = ("0123456789abcdef", "fedcba9876543210", "0123456789abcdee")
LOG = "private-log-name"
KEYS = (*METRICS, "private-metric-column")
STOCK = "private-stock-id"
T0 = 123456789


def fixture(token):
    rows = [dict(token=token, candidate_local=i if i else STOCK, candidate_vocab=100 + i,
                 metric_keys=list(KEYS), expected_raw=[0.485769, 1, 0, 0, 1]) for i in range(64)]
    vocab = {row["candidate_vocab"]: np.full((40, 3), 9.87654321) for row in rows}
    return rows, vocab


def core():
    return {"traffic_agents": "non_reactive", "agent_sampling": {"num_poses": 40, "interval_length": 0.1}}


class InitialOnly:
    log_name = LOG
    timepoint = NS(time_us=T0)
    ego_state = NS(time_point=NS(time_us=T0))

    def __init__(self, actors):
        self.current_tracked_objects = [NS(tracked_objects=actors)]

    def __getattr__(self, name):
        if name == "token":
            raise AttributeError(name)
        raise AssertionError("not a t0 allowlisted cache field")


class BindingSmokeTests(unittest.TestCase):
    def test_hash_selection_is_permutation_invariant_and_failure_does_not_resample(self):
        expected = min(TOKENS, key=lambda t: (sha256(
            ("drexdrive-cross-traffic/binding-smoke-v0:" + t).encode()).hexdigest(), t))
        token = smoke.select_token(TOKENS)
        self.assertEqual(token, expected)
        self.assertEqual(smoke.select_token(TOKENS[::-1]), token)
        rows, _ = fixture(token)
        bound = Mock(side_effect=GateError("private external failure"))
        with self.assertRaisesRegex(GateError, "^one-scene archive reader contract failed$"):
            smoke.bind_one((token, {}, {}, rows), bound, Mock(), Mock(), KEYS, np, lambda: None, smoke.receipt())
        bound.assert_called_once_with(smoke.archive.PACKAGE, smoke.archive.REPO, [rows[0]])

    def test_prior_identity_mismatch_stops_before_archive_or_cache(self):
        load = Mock(return_value=b'{"status":"complete","revision":"wrong"}')
        with self.assertRaisesRegex(GateError, "QsKJGS aggregate identity"):
            smoke.metadata(load, Path("/synthetic"), lambda: None)
        load.assert_called_once_with(Path("/synthetic/prior.json"), "cannot read staged QsKJGS receipt")

    def test_missing_baseline_vocab_id_and_wrong_pose_shape_fail_closed(self):
        rows, vocab = fixture(TOKENS[0])
        link = lambda baseline=STOCK: smoke.pose_link(rows, baseline, vocab, KEYS, np)
        with self.assertRaisesRegex(GateError, "stock baseline ID missing"):
            link("not-stock")
        for bad in (np.zeros((41, 3)), np.full((40, 3), np.nan)):
            vocab[100] = bad
            with self.assertRaisesRegex(GateError, "pose shape or finiteness"):
                link()
        del vocab[100]
        with self.assertRaisesRegex(GateError, "vocab index"):
            link()
        rows[0]["candidate_local"] = rows[1]["candidate_local"]
        with self.assertRaisesRegex(GateError, "ID/index/metric binding"):
            link()

    def test_pose_link_digest_is_order_independent_and_binds_scores_by_rows_not_values(self):
        rows, vocab = fixture(TOKENS[0])
        original = smoke.pose_link(rows, STOCK, vocab, KEYS, np)
        rows.reverse()
        rows[0]["expected_raw"] = object()  # do not consult scores in linkage
        self.assertEqual(original, smoke.pose_link(rows, STOCK, vocab, KEYS, np))
        rows[0]["candidate_vocab"] = rows[1]["candidate_vocab"]
        self.assertNotEqual(original, smoke.pose_link(rows, STOCK, vocab, KEYS, np))

    def test_frame_is_future_rear_axle_not_prototype_center(self):
        report = smoke.frame_contract(core())
        self.assertEqual((report["future_poses"], report["first_s"], report["last_s"]), (40, 0.1, 4))
        self.assertEqual(report["frame"], "ego_rear_axle_relative")
        self.assertFalse(report["includes_t0_pose"])
        self.assertFalse(report["prototype_equivalence"])
        for bad in (dict(core(), traffic_agents="reactive"),
                    dict(core(), agent_sampling={"num_poses": 41, "interval_length": 0.1}),
                    dict(core(), agent_sampling={"num_poses": 40, "interval_length": 0.2})):
            with self.assertRaises(GateError):
                smoke.frame_contract(bad)

    def test_current_only_timestamp_evidence_absent_partial_and_mismatch(self):
        def check(cache, records=()):
            return smoke.current_time(cache, log_name=LOG, token=TOKENS[0], records=records)
        empty = check(InitialOnly([]))
        self.assertEqual(empty["archive_timestamp"], "not_present")
        self.assertEqual(empty["actor_timestamp_evidence"], "not_observed")
        partial = check(InitialOnly([NS(metadata=NS(timestamp_us=T0)), NS()]), ({"timestamp_us": T0},))
        self.assertEqual((partial["actor_timestamps_checked"], partial["actor_timestamps_missing"]), (1, 1))
        self.assertEqual(partial["actor_timestamp_evidence"], "partial")
        self.assertEqual(partial["archive_timestamp"], "matched")
        self.assertFalse(partial["upstream_annotation_and_velocity_causality_verified"])
        with self.assertRaisesRegex(GateError, "actor timestamp"):
            check(InitialOnly([NS(metadata=NS(timestamp_us=T0 + 1))]))
        with self.assertRaisesRegex(GateError, "archive record and cache timestamps"):
            check(InitialOnly([]), ({"timestamp_us": T0 + 1},))
        cache = InitialOnly([])
        cache.current_tracked_objects = [NS(), NS()]
        with self.assertRaisesRegex(GateError, "one current actor frame"):
            check(cache)

    def test_binding_order_one_cache_and_aggregate_only(self):
        token = smoke.select_token(TOKENS)
        rows, vocab = fixture(token)
        pin, path = "a" * 64, Path("/synthetic/private-cache")
        inv, record = {"session_id": "private-drive"}, {"timestamp_us": T0}
        selection = token, inv, record, rows
        bound = Mock(return_value=({}, {token: {"log_name": LOG}}, vocab, {}, {token: {}}))
        baseline = Mock(return_value={"baseline_local": STOCK, "irrelevant": object()})
        report = smoke.receipt()
        with patch.object(smoke, "cache_entry", return_value=(path, pin, LOG)), \
                patch.object(smoke, "read_cache", return_value=InitialOnly([])) as read:
            baseline.return_value["baseline_local"] = "not-in-archive"
            with self.assertRaisesRegex(GateError, "baseline ID missing"):
                smoke.bind_one(selection, bound, lambda _: core(), baseline, KEYS, np, lambda: None, report)
            read.assert_not_called()
            self.assertEqual(report["status"], "incomplete")
            bound.reset_mock()
            baseline.reset_mock()
            baseline.return_value["baseline_local"] = STOCK
            tick = lambda: None
            smoke.bind_one(selection, bound, lambda _: core(), baseline, KEYS, np, tick, report)
            read.assert_called_once_with(path, pin, tick)
            bound.assert_called_once_with(smoke.archive.PACKAGE, smoke.archive.REPO, [rows[0]])
            baseline.assert_called_once_with(smoke.archive.PACKAGE, token, {}, vocab)
        self.assertEqual((report["status"], report["linked_candidate_rows"], report["linked_scenes"]),
                         ("complete", 64, 1))
        self.assertFalse(report["pilot_ready"])
        output = json.dumps(report)
        for private in (*TOKENS, LOG, STOCK, str(path), pin, "private-drive", str(T0),
                        "0.485769", "9.87654321", "expected_raw", "candidate_local", "candidate_vocab"):
            self.assertNotIn(private, output)
