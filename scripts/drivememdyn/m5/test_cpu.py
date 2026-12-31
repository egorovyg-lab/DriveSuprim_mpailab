"""Synthetic crossed-role LOPO replay on disk, including real B1 and H3 logic."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts.drivememdyn.b1.latent import PlanKeys
from scripts.drivememdyn.m5 import cpu as c
from scripts.drivememdyn.mvp.test_replay import pair, scene, save


class CPUTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.out = root/"out"
        self.out.mkdir()
        self.catalog = []
        for manager in (patch.object(c.old, "PACK", root/"pack"),
                        patch.object(c.e10, "RUNTIME", root),
                        patch.object(c.plan, "NATIVE", {"remaining": "bank"}),
                        patch.object(c.replay, "catalog", return_value=self.catalog),
                        patch.object(c.h3, "fit", side_effect=AssertionError),
                        redirect_stdout(StringIO())):
            manager.__enter__()
            self.addCleanup(manager.__exit__, None, None, None)
        centers, controls, keys, baselines = [], [], [], []
        for i, prefix in enumerate(("a", "b", "c", "b")):
            token = sorted(c.plan.A8)[0] if i == 1 else f"{i:016x}"
            center = dict(prefix=prefix, command="left", token=token)
            ep, row = scene(root, i, center)
            path = Path(ep["export"]["path"])
            pool = json.loads(path.read_bytes())
            pool["use_imi"] = True
            pool["logits"]["imi"] = [0.]*256
            if i == 1:
                pool.update({k: True for k in c.plan.A8_FLAGS})
                path = c.old.PACK/"a8_reference"/"exports"/(token+".json")
                score = row["files"]["score/scores.json"]
                labels = c.read(Path(score["path"]), score["sha256"])
                p = c.old.PACK/"a8_reference"/"scores"/(token+".json")
                files = dict(export=dict(path=str(path), sha256=save(path, pool)),
                             scores=dict(path=str(p), sha256=save(p, labels)))
                row.update(files=files, origin="a8", protocol="legacy")
            else:
                data = json.dumps(pool).encode()
                path.write_bytes(data)
                for stage in ("infer", "score"):
                    row["files"][stage+"/export.json"]["sha256"] = c.keys.s1.digest(data)
            self.catalog.append(row)
            centers.append(center)
            b, ids = ep["baseline_id"], ep["candidate_ids"]
            controls.append(dict(baseline=b, no_memory=b if prefix == "b" else ids[0],
                                 eligible=0 if prefix == "b" else 2))
            baselines.append(b)
            keys.append(PlanKeys(token, tuple(ids), torch.eye(256)))
        self.s = c.plan.schedule(centers, self.catalog, [[1], [0], [1], [0]])
        self.e = c.bind(self.s, keys, baselines)
        self.passes = keys, deepcopy(keys)
        self.pins = {}
        self.trained = dict(folds=[], rows=controls)
        for fold in self.s["folds"]:
            slopes = [[0.]*6 for _ in c.h3.FEATURES]
            if fold["prefix"] != "b":
                slopes[c.h3.FEATURES.index("mean_dx")][0] = 1.
            test = fold["test_rows"]
            self.trained["folds"].append(dict(test_rows=test, train_centers=4-len(test), slopes=slopes))

    def match(self):
        anchors = {self.e[0]["token"]: pair(self.e[0], self.e[1])}
        return c.match_all(self.out, self.pins, self.e, self.s["first"], self.passes, self.trained, anchors)

    def freeze(self, assignments, predictions):
        return c.freeze(self.out, self.pins, self.s, self.e, assignments, predictions, {})

    def test_freeze_role_boundary_a8_reuse_real_switch_and_final_evaluation(self):
        log, original = [], c.replay.outcomes

        def guarded(ep):
            self.assertIn("assignments.json", self.pins)
            log.append((ep["center_row"], "decisions.json" in self.pins))
            return original(ep)

        # A change in the analog of a forbidden action is measured, not vetoed.
        z = self.passes[0][0].vectors
        z[[54, 56]] = z[[56, 54]]
        with patch.object(c.replay, "outcomes", guarded):
            matches, preds = self.match()
            self.assertFalse(log)
            self.assertEqual(matches["stats"]["total"], 1024)
            self.assertEqual(matches["stats"]["anchor_changes"], {self.e[0]["token"]: 2})
            self.assertEqual(matches["rows"][0]["unstable_or_tied"],
                             [self.e[0]["candidate_ids"][j] for j in (54, 56)])
            frozen = self.freeze(matches, preds)
            self.assertEqual(log, [(1, False), (0, False), (0, False), (1, False)])
            rows = frozen["rows"]
            result = c.report.evaluate(rows, lambda i: c.replay.outcomes(self.e[i]))
        self.assertEqual(log[4:], [(i, True) for i in range(4)])
        self.assertEqual(result["summary"]["mvp"]["switch"], 2)
        self.assertEqual(result["summary"]["mvp"]["win"], 2)
        self.assertEqual(result["summary"]["no_memory"]["loss"], 2)
        self.assertEqual([r["reason"] for r in rows], ["switch", "no_eligible"]*2)
        for i in (0, 2):
            ids = self.e[i]["candidate_ids"]
            self.assertEqual((rows[i]["mvp"], rows[i]["no_memory"]), (ids[1], ids[0]))
        # Same donor, other held-out prefix: identical permutation numbers.
        self.assertEqual(*[[self.e[i]["candidate_ids"].index(k) for k in rows[i]["shuffled"]]
                           for i in (0, 2)])
        self.assertEqual(len(frozen["evidence"]), 3)
        for name, pin in frozen["evidence"].items():
            for d in c.read(self.out/name, pin)["decisions"]:
                self.assertEqual(len(d["evidence"]), 256)
                self.assertEqual(len(d["final_traj"]), 40)
        self.assertEqual(c.read(self.out/"decisions.json", self.pins["decisions.json"]), frozen)

    def test_shuffled_equals_full_selector_even_with_ties_and_many_to_one(self):
        q, d = self.e[:2]
        export, pred = c.replay.predict(q, self.e, self.trained)
        pred[0] = pred[1]
        _, allowed, _ = c.h3.alternatives(c.selector.view(export), pred)
        matches = {k: dict(donor_id=v, tied=False, cosine=.8)
                   for k, v in zip(q["candidate_ids"], d["candidate_ids"])}
        matches[q["candidate_ids"][1]] = matches[q["candidate_ids"][0]]
        labels = c.replay.outcomes(d)
        for i, metrics in enumerate(labels.values()):
            metrics["pdm_score"] = (i % 5) / 4.
        actual = c.shuffled(d, labels, q["baseline_id"], matches, allowed)
        expected = []
        for perm in c.permutations(d, labels):
            self.assertEqual({id(v) for v in labels.values()}, {id(v) for v in perm.values()})
            expected.append(c.selector.decide(export, pred, matches, perm)["mvp"])
        self.assertEqual(len(expected), 100)
        self.assertEqual(set(expected), {q["candidate_ids"][0], q["baseline_id"]})
        self.assertEqual(actual, expected)

    def test_changed_baseline_blocks_before_all_outcomes(self):
        z = self.passes[1][0].vectors
        z[[2, 4]] = z[[4, 2]]
        with patch.object(c.replay, "outcomes", side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, "decision-relevant"):
            self.match()
        saved = c.read(self.out/"assignments.json", self.pins["assignments.json"])
        self.assertEqual(saved["rows"][0]["critical"], [self.e[0]["baseline_id"]])
        self.assertNotIn("decisions.json", self.pins)

    def test_tied_eligible_even_without_id_change_blocks(self):
        z = self.passes[1][1].vectors
        z[5] = z[0]
        with self.assertRaisesRegex(ValueError, "decision-relevant"):
            self.match()
        row = c.read(self.out/"assignments.json", self.pins["assignments.json"])["rows"][0]
        self.assertEqual(row["critical"], [self.e[0]["candidate_ids"][0]])
        self.assertEqual(len({v[0][0] for v in row["choices"].values()}), 1)

    def test_bad_control_or_fold(self):
        self.trained["rows"][0]["eligible"] = 1
        with self.assertRaisesRegex(ValueError, "control mismatch"):
            self.match()
        self.trained["rows"][0]["eligible"] = 2
        frozen, pred = self.match()
        self.s["folds"][0]["donor_rows"].append(0)
        with patch.object(c.replay, "outcomes", side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, "Fold role"):
            self.freeze(frozen, pred)

    def test_corrupted_score_cannot_publish_decisions(self):
        frozen, pred = self.match()
        Path(self.e[1]["scores"]["path"]).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.freeze(frozen, pred)
        self.assertNotIn("decisions.json", self.pins)
        self.catalog[1]["files"]["scores"] = self.e[0]["scores"]
        with self.assertRaisesRegex(ValueError, "Wrong score path"):
            c.bind(self.s, self.passes[0], [e["baseline_id"] for e in self.e])
