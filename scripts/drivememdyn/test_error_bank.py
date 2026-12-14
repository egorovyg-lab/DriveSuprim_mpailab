"""Synthetic contract checks only; no dataset or real scorer."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from navsim.agents.drivememdyn.error_bank import COMPONENTS, build_episode, write_episode


def prediction():
    vocab = torch.arange(300, dtype=torch.float32)[:, None, None].expand(-1, 40, 3)
    ids = torch.arange(299, 43, -1)[None]
    h = {k: torch.zeros(1, 256) for k in COMPONENTS}
    h["ego_progress"][0, 7] = 2
    stage = dict(indices_absolute=ids, trajs=vocab[ids], layer_results=[h])
    return dict(trajectory_vocab=vocab, refinement=[stage], final_traj=vocab[[292]])


class BankTest(unittest.TestCase):
    def setUp(self):
        self.pred = prediction()
        self.calls = []
        self.overrides = {}

    def evaluate(self, token, key, poses):
        self.assertEqual(token, "scene")
        self.assertEqual(poses[0][0], key)
        self.calls.append(key)
        poses[0][0] = -1
        row = dict.fromkeys(COMPONENTS, 1.0)
        row["pdm_score"] = 0.25
        row.update(self.overrides.get(key, {}))
        return row

    def build(self, **changes):
        args = dict(token="scene", timestamp_us=123, log_name="log", session_id="session",
                    model_id="synthetic", protocol_id="mock", use_imi=False,
                    safety=COMPONENTS[:2], atol=0)
        args.update(changes)
        return build_episode(self.pred, self.evaluate, **args)

    def test_roundtrip(self):
        self.overrides = {299: {"pdm_score": 1, COMPONENTS[1]: 0.5}, 44: {"pdm_score": 0.75}}
        with TemporaryDirectory() as d:
            path = Path(d) / "episode.json"
            write_episode(path, self.build())
            r = json.loads(path.read_text())
            with self.assertRaises(FileExistsError):
                write_episode(path, r)
        self.assertEqual(self.calls, list(range(299, 43, -1)))
        self.assertEqual(r["candidate_ids"], self.calls)
        self.assertEqual(r["trajectories"][0][0][0], 299)
        self.assertEqual(len(r["offline"]), 256)
        self.assertEqual((r["selected_local"], r["baseline_id"]), (7, 292))
        self.assertEqual(r["oracle"], dict(candidate_id=299, regret=0.75))
        self.assertEqual(r["constrained_oracle"], dict(candidate_id=44, regret=0.5))

    def test_zero_and_ties(self):
        r = self.build()
        for field in ("oracle", "constrained_oracle"):
            self.assertEqual(r[field], dict(candidate_id=292, regret=0))

    def test_tolerance(self):
        self.overrides[298] = {"pdm_score": 1, COMPONENTS[0]: 1 - 1e-9}
        self.assertEqual(self.build()["constrained_oracle"]["regret"], 0)
        self.assertEqual(self.build(atol=1e-8)["constrained_oracle"]["regret"], 0.75)

    def test_imi(self):
        h = self.pred["refinement"][0]["layer_results"][0]
        h["ego_progress"].zero_()
        h["imi"] = torch.zeros(1, 256)
        h["imi"][0, 7] = 1
        self.assertEqual(self.build(use_imi=True)["baseline_id"], 292)

    def test_bad_pool_before_scoring(self):
        for case in ("short", "duplicate", "swapped", "negative", "baseline", "nan", "missing"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.pred = prediction()
                stage = self.pred["refinement"][0]
                ids = stage["indices_absolute"]
                if case == "short":
                    stage["indices_absolute"] = ids[:, :-1]
                elif case == "duplicate":
                    ids[0, 1] = ids[0, 0]
                elif case == "swapped":
                    ids[:, :2] = ids[:, :2].flip(1)
                elif case == "negative":
                    ids[0, 0] = -1
                elif case == "baseline":
                    self.pred["final_traj"] = stage["trajs"][:, 0]
                elif case == "nan":
                    stage["layer_results"][0]["ego_progress"][0, 1] = float("nan")
                else:
                    del stage["layer_results"][0]["lane_keeping"]
                self.build()
        self.assertFalse(self.calls)

    def test_invalid_labels(self):
        for bad in (float("nan"), float("inf"), -0.01, 1.01, True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.overrides[299] = {"pdm_score": bad}
                self.build()
        self.overrides[299] = {"lane_keeping": float("nan")}
        with self.assertRaises(ValueError):
            self.build()

    def test_requires_explicit_safety(self):
        for keys in ((), ("unknown",), COMPONENTS[:1] * 2):
            with self.assertRaises(ValueError):
                self.build(safety=keys)
        self.assertFalse(self.calls)
