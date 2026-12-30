"""Synthetic CPU contracts for the two-extraction stability diagnostic."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.drivememdyn.b1 import latent, run_stability as runner, stability
from scripts.drivememdyn.b1.test_diagnose import example
from scripts.drivememdyn.b1.test_latent import Teacher


class StabilityTest(unittest.TestCase):
    def setUp(self):
        self.q = latent.PlanKeys("q", tuple(range(256)), torch.eye(256))
        self.d = latent.PlanKeys("d", tuple(range(999, 743, -1)), torch.eye(256))

    def test_change_in_crosses_only_not_hidden_by_diagonal(self):
        def swap(k):
            z = k.vectors.clone()
            z[[0, 7]] = z[[7, 0]]
            return k._replace(vectors=z)

        q, d = self.q, self.d
        x = stability.compare_pair(q, swap(q), d, swap(d), 7)
        self.assertEqual((x["stable_ids"], x["stable_untied"], x["any_tie"]), (254, 254, 0))
        self.assertEqual([x["combinations"][k]["same_as_Q1D1"] for k in stability.COMBINATIONS],
                         [256, 254, 254, 256])
        self.assertEqual([r["current_id"] for r in x["rows"] if not r["stable"]], [0, 7])
        self.assertEqual([v["donor_id"] for v in x["rows"][7]["choices"].values()], [992, 999, 999, 992])
        y = stability.compare_pair(q, swap(q), d, d, 7)
        self.assertEqual([y["combinations"][k]["same_as_Q1D1"] for k in stability.COMBINATIONS],
                         [256, 254, 256, 254])
        with self.assertRaisesRegex(ValueError, "identity"):
            stability.compare_pair(q, q, d, d._replace(ids=d.ids[::-1]), 7)

    def test_fp64_gap_and_ties_in_only_one_extraction(self):
        q, d = self.q, self.d
        q.vectors[:] = torch.eye(256)[0]
        d.vectors[1, :2] = torch.tensor([1., 1e-4])
        tie = d._replace(vectors=d.vectors.clone())
        tie.vectors[1] = tie.vectors[0]
        x = stability.compare_pair(q, q, d, tie, 0)
        self.assertEqual((x["stable_ids"], x["stable_untied"], x["any_tie"]), (256, 0, 256))
        stats = x["combinations"]
        self.assertEqual((stats["Q1D1"]["distinct"], stats["Q1D1"]["max_count"]), (1, 256))
        self.assertEqual([stats[k]["ties"] for k in stability.COMBINATIONS], [0, 0, 256, 256])
        row = x["rows"][0]["choices"]
        self.assertAlmostEqual(row["Q1D1"]["gap"], 1 - (1 + 1e-8)**-0.5, places=14)
        self.assertEqual(row["Q1D2"]["gap"], 0.)
        self.assertEqual((row["Q1D2"]["donor_id"], row["Q1D2"]["runner_up_id"]), (999, 998))


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()
        self.teacher = Teacher().eval()
        self.image = torch.zeros(1, 3, 512, 2048)
        self.status = torch.zeros(8)
        pool = example()
        self.samples = [(i, dict(deepcopy(pool), token=f"token{i}")) for i in range(4)]
        self.plan = dict(pairs=[[0, 1], [2, 3]], episodes=[
            dict(token=p["token"], candidate_ids=p["candidate_ids"], baseline_id=p["baseline_id"])
            for _, p in self.samples])
        self.identity = dict(job="42", revision="test")
        self.pins = {}
        output = redirect_stdout(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def observe(self, frame):
        return self.image, self.status + frame

    def process(self, label, pid, previous=None):
        artifacts = runner.measure(self.out, label, self.teacher, self.observe, self.samples, previous)
        record = dict(label=label, identity=self.identity, pid=pid, environment={"device": "synthetic"},
                      forwards=[p["token"] for _, p in self.samples], artifacts=artifacts)
        runner.run.publish(self.out, self.pins, label + ".json", record)
        return runner.restore(self.out, label, self.pins[label + ".json"], self.plan, self.identity)

    def test_plan_pinned_before_extraction(self):
        path = self.out / "plan.json"
        pin = runner.s1.save(path, self.plan)
        with patch.multiple(runner.diagnose, PLAN=path, PLAN_SHA=pin), patch.object(
                runner.pilot, "prepare", return_value=(self.plan, self.samples, None)):
            self.assertEqual(runner.prepare()[0], self.plan)
            self.plan["pairs"].reverse()
            with self.assertRaisesRegex(ValueError, "frozen"):
                runner.prepare()
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                runner.prepare()

    def test_numeric_archive_drift_eight_captures_same_pass_heads_and_roundtrip(self):
        for _, pool in self.samples:
            pool["logits"]["imi"][0] += 1e-6
            pool["selection_scores"][0] += 1e-6
        _, first, x = self.process("P1", 1)
        self.assertEqual(self.teacher.calls, 4)
        self.assertTrue(all(torch.equal(k.vectors, torch.eye(256)) for k in x))
        self.assertTrue(all(not s["archive"]["exact"] for s in first))
        self.assertTrue(all(len(s["head_replay"]) == 9 for s in first))
        self.teacher = Teacher().eval()
        self.teacher.z[0, 0, 1] = 1e-6
        self.process("P2", 2, first)
        self.assertEqual(self.teacher.calls, 4)
        with patch.object(runner.run, "check_revision"):
            r = runner.finish(self.out, self.plan, self.identity, self.pins)
        self.assertEqual((r["forwards"], r["archive_exact"], r["heads_exact"]), (8, 0, 72))
        self.assertFalse(r["pilot_accepted"] or r["query_authorized"])
        self.assertEqual(len(r["artifacts"]), 18)
        self.assertEqual([v["hidden"]["different"] for v in r["repeats"]], [1]*4)
        self.assertEqual(r["matching"]["stable_untied"], 512)
        for pair in r["matching"]["pairs"]:
            self.assertEqual(len(pair["rows"]), 256)
            self.assertEqual(pair["rows"][7]["current_id"], pair["baseline_id"])
            self.assertEqual(set(pair["combinations"]), set(stability.COMBINATIONS))
        for name, pin in r["artifacts"].items():
            runner.pinned_bytes(self.out / name, pin)

    def test_exact_discrete_gate_type_guard_and_hook_cleanup(self):
        pool = self.samples[0][1]
        scene, _ = stability.extract(self.teacher, self.image, self.status[None], pool)
        self.assertTrue(scene["archive"]["exact"])
        for field in ("token", "candidate_ids", "trajectories", "selected_local",
                      "baseline_id", "final_traj", "use_imi"):
            broken = deepcopy(scene)
            broken["archive"]["ordered"][field] = False
            with self.assertRaisesRegex(ValueError, "Action/identity"):
                stability.check_scene(broken)
        pool["logits"]["imi"][0] = False
        scene, _ = stability.extract(self.teacher, self.image, self.status[None], pool)
        with self.assertRaisesRegex(ValueError, "type mismatch"):
            stability.check_scene(scene)
        for mode, error in (("error", RuntimeError), ("twice", ValueError)):
            self.teacher.mode = mode
            with self.assertRaises(error):
                stability.extract(self.teacher, self.image, self.status[None], pool)
            self.assertFalse(self.teacher._trajectory_offset_head.transformer_blocks[0]._forward_hooks)

    def test_head_failure_retains_first_scene_and_stops(self):
        self.teacher.mode = "misaligned"
        pred = self.teacher({})
        pool = self.samples[0][1]
        pool.update(latent.export_candidates(pred, token=pool["token"], use_imi=True),
                    final_traj=pred["final_traj"][0].tolist())
        with self.assertRaisesRegex(ValueError, "Same-pass head"):
            self.process("P1", 1)
        self.assertEqual(self.teacher.calls, 2)  # Reference, then one extraction.
        self.assertEqual({p.name for p in self.out.iterdir()}, {"P1_0.npy", "P1_0.json"})

    def test_disjoint_ids_preserved_but_never_matched(self):
        self.samples[0][1]["candidate_ids"] = list(range(500, 756))
        with self.assertRaisesRegex(ValueError, "Action/identity"):
            self.process("P1", 1)
        self.assertEqual(self.teacher.calls, 1)
        self.assertEqual({p.name for p in self.out.iterdir()}, {"P1_0.npy", "P1_0.json"})

    def test_input_mismatch_and_corruption(self):
        _, first, keys = self.process("P1", 1)
        with self.assertRaisesRegex(ValueError, "Plan/key"):
            stability.compare_plan(self.plan, keys, keys[::-1])
        self.status += 1.
        with self.assertRaisesRegex(ValueError, "repeat inputs"):
            self.process("P2", 2, first)
        self.assertEqual(self.teacher.calls, 4)
        self.assertFalse(any(self.out.glob("P2*")))
        self.assertNotIn("P2.json", self.pins)
        (self.out / "P1_2.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            runner.restore(self.out, "P1", self.pins["P1.json"], self.plan, self.identity)

    def test_same_process_rejected(self):
        _, first, _ = self.process("P1", 1)
        self.process("P2", 1, first)
        with self.assertRaisesRegex(ValueError, "Process isolation"):
            runner.finish(self.out, self.plan, self.identity, self.pins)
        self.assertFalse((self.out / "stability.json").exists())
