"""Synthetic CPU contracts only: no checkpoint, scene data, scorer or training."""
import unittest

import torch
from torch import nn

from navsim.agents.drivememdyn.error_bank import COMPONENTS, export_candidates
from scripts.drivememdyn.b1.latent import Match, PlanKeys, capture, match
from scripts.drivememdyn.test_error_bank import prediction


class Decoder(nn.Module):
    def forward(self, x):
        return [x + 2, -x, x]


class Head(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = nn.Parameter(torch.tensor(float(factor)), requires_grad=False)

    def forward(self, x):
        return self.factor * x[..., 7:8]


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        ref = self._trajectory_offset_head = nn.Module()
        ref.transformer_blocks = nn.ModuleList([Decoder()])
        ref.multi_stage_heads = nn.ModuleList([nn.ModuleDict(
            {k: Head(2 if k == "ego_progress" else 0) for k in (*COMPONENTS, "imi")})])
        self.register_buffer("z", torch.eye(256)[None])
        self.calls = 0
        self.mode = "normal"

    def forward(self, features):
        self.calls += 1
        ref = self._trajectory_offset_head
        block = ref.transformer_blocks[0]
        z = block(self.z)[-1]
        if self.mode == "error":
            raise RuntimeError("interrupted")
        if self.mode == "twice":
            block(z)
        if self.mode == "misaligned":
            z = z.roll(1, dims=1)
        pred = prediction()
        stage = pred["refinement"][0]
        stage["trajs_status"] = -self.z
        stage["layer_results"] = [{k: h(z).squeeze(-1) for k, h in ref.multi_stage_heads[0].items()}]
        if self.mode == "misaligned":
            pred["final_traj"] = stage["trajs"][:, 8]
        return pred


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.teacher = Teacher().eval()
        self.image = torch.zeros(1, 3, 512, 2048)
        self.status = torch.zeros(1, 8)

    def reference(self):
        p = self.teacher(dict(camera_feature=[self.image], status_feature=[self.status]))
        return dict(export_candidates(p, token="q", use_imi=True),
                    final_traj=p["final_traj"][0].tolist(), use_imi=True)

    def extract(self, expected):
        return capture(self.teacher, self.image, self.status, token="q", expected=expected)

    def test_last_layer_parity_ids_and_snapshot(self):
        expected = self.reference()
        calls = self.teacher.calls
        state = {k: v.clone() for k, v in self.teacher.state_dict().items()}
        keys = self.extract(expected)
        self.assertEqual(self.teacher.calls, calls + 1)
        after = self.teacher.state_dict()
        self.assertEqual(state.keys(), after.keys())
        self.assertTrue(all(torch.equal(v, after[k]) for k, v in state.items()))
        self.assertEqual(expected, self.reference())
        self.assertEqual(keys.ids, tuple(range(299, 43, -1)))
        self.assertEqual(keys.ids[7], expected["baseline_id"])
        self.assertEqual(keys.token, "q")
        a8 = dict(expected, teacher_input_parity=True, teacher_final_traj_parity=True)
        self.assertTrue(torch.equal(self.extract(a8).vectors, keys.vectors))
        self.teacher.z.zero_()
        self.assertTrue(torch.equal(keys.vectors, torch.eye(256)))

    def test_drift_labels_training_and_head_alignment_fail_closed(self):
        expected = self.reference()
        for change in (dict(token="other"), dict(candidate_ids=expected["candidate_ids"][::-1]),
                       dict(baseline_id=44), dict(offline=[]), dict(teacher_input_parity=True),
                       dict(selected_local=7.), dict(use_imi=1), dict(baseline_id=292.),
                       dict(logits=dict(expected["logits"], imi=[False]*256)),
                       dict(selection_scores=[0.] * 256), dict(final_traj=[])):
            with self.assertRaisesRegex(ValueError, "export mismatch"):
                self.extract(dict(expected, **change))
        self.teacher.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            self.extract(expected)
        self.teacher.eval()
        self.teacher.mode = "misaligned"
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.extract(self.reference())

    def test_hook_cleanup_even_on_failure(self):
        expected = self.reference()
        for mode, error in (("error", RuntimeError), ("twice", ValueError)):
            self.teacher.mode = mode
            with self.assertRaises(error):
                self.extract(expected)
            self.teacher.mode = "normal"
            self.extract(expected)  # A leaked hook would observe a second call.


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.q = PlanKeys("q", tuple(range(256)), 3 * torch.eye(256))
        self.d = PlanKeys("d", tuple(range(999, 743, -1)), torch.eye(256))

    def test_all_ids_permutation_and_cosine_not_dot(self):
        self.d.vectors[0, :2] = 100
        donor = self.d._replace(vectors=self.d.vectors.roll(13, dims=0))
        m = match(self.q, donor)
        self.assertEqual(tuple(m), self.q.ids)
        for i in self.q.ids:
            self.assertEqual(m[i].donor_id, donor.ids[(i+13) % 256])
            self.assertAlmostEqual(m[i].cosine, 2**-0.5 if i == 0 else 1)
            self.assertFalse(m[i].tied)
        self.assertEqual(self.d.vectors[0, 0].item(), 100)

    def test_many_to_one_negative_and_first_frozen_tie(self):
        self.q.vectors[:] = torch.eye(256)[0]
        self.d.vectors[:] = -self.q.vectors
        m = match(self.q, self.d)
        self.assertEqual(len(m), 256)
        self.assertEqual(set(m.values()), {Match(999, -1., True)})

    def test_invalid_roles_ids_and_vectors(self):
        for bad in (self.q, self.d._replace(ids=(2,)*256), self.d._replace(ids=tuple(range(8000, 8256))),
                    self.d._replace(vectors=torch.eye(255)), self.d._replace(vectors=torch.eye(256).double())):
            with self.assertRaises(ValueError):
                match(self.q, bad)
        for value in (0., float("nan"), float("inf")):
            self.q.vectors[9, 9] = value
            with self.assertRaises(ValueError):
                match(self.q, self.d)
