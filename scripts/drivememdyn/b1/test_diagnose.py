"""Synthetic CPU contracts; no production checkpoint, bank, Slurm or scoring."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch
import unittest

import numpy as np
import torch

from scripts.drivememdyn.b1 import diagnose as d, parity, test_pilot
from scripts.drivememdyn.b1.test_latent import Teacher


def example():
    pred = Teacher().eval()({})
    return dict(d.latent.export_candidates(pred, token=d.TOKEN, use_imi=True),
                use_imi=True, final_traj=pred["final_traj"][0].tolist())


class CompareTest(unittest.TestCase):
    def test_order_is_not_parity_even_with_identical_actions(self):
        x = example()
        y = deepcopy(x)
        for values in (y["candidate_ids"], y["trajectories"], y["selection_scores"], *y["logits"].values()):
            values.reverse()
        y["selected_local"] = 255 - x["selected_local"]
        z = np.eye(256, dtype=np.float32)
        r = parity.compare(x, y, (z, z[::-1]))
        self.assertFalse(r["exact"])
        self.assertTrue(r["ids"]["same_set"])
        self.assertFalse(r["ids"]["same_order"])
        self.assertEqual(r["ids"]["different_positions"], 256)
        self.assertEqual(r["ids"]["first"], dict(index=0, left=299, right=44))
        self.assertTrue(r["ordered"]["baseline_id"])
        self.assertFalse(r["ordered"]["selected_local"])
        self.assertFalse(r["ordered_heads"]["ego_progress"])
        self.assertTrue(r["ordered_heads"]["imi"])
        for diff in (r["trajectories"], *r["logits"].values(), r["selection_scores"], r["hidden"]):
            self.assertEqual(diff["different"], 0)
        y["logits"]["imi"][-2] = 4.0
        self.assertEqual(parity.compare(x, y)["logits"]["imi"]["first"]["id"], 298)

    def test_missing_ids_and_numeric_deltas(self):
        x = example()
        y = deepcopy(x)
        y["candidate_ids"][0] = 8000
        y["trajectories"][0][0][0] += 999.0  # No counterpart, must not enter the maximum.
        y["trajectories"][1][4][2] += 0.125
        for k in parity.HEADS:
            y["logits"][k][2] += 0.25
        y["selection_scores"][9] += 8.0
        y.update(selected_local=9, baseline_id=290, final_traj=y["trajectories"][9])
        r = parity.compare(x, y)
        self.assertEqual((r["ids"]["left_only"], r["ids"]["right_only"]), ([299], [8000]))
        self.assertEqual(r["ids"]["common"], 255)
        traj = r["trajectories"]
        self.assertEqual((traj["total"], traj["different"], traj["max_abs"]), (255*120, 1, 0.125))
        self.assertEqual((traj["first"]["id"], traj["first"]["index"]), (298, [0, 4, 2]))
        self.assertEqual(len(r["logits"]), 9)
        for field in r["logits"].values():
            self.assertEqual((field["different"], field["max_abs"], field["first"]["id"]), (1, 0.25, 297))
        self.assertEqual(r["selection_scores"]["max_abs"], 8.0)
        self.assertFalse(r["scalars"]["baseline_id"]["exact"])
        self.assertEqual((r["final_traj"]["different"], r["final_traj"]["max_abs"]), (120, 2.0))
        y["candidate_ids"] = list(range(500, 756))
        self.assertIsNone(parity.compare(x, y)["selection_scores"]["different"])

    def test_no_numeric_coercion_or_ambiguous_alignment(self):
        x = example()
        y = deepcopy(x)
        y.update(use_imi=1, selected_local=7.0)
        y["logits"]["imi"][:2] = [False, 0]
        self.assertEqual(x, y)
        r = parity.compare(x, y)
        self.assertFalse(r["exact"])
        self.assertFalse(r["ordered"]["use_imi"])
        self.assertFalse(r["ordered"]["selected_local"])
        h = r["logits"]["imi"]
        self.assertEqual((h["different"], h["type_differences"], h["max_abs"]), (2, 2, 0.))
        self.assertEqual(h["first"]["right_type"], "bool")
        for bad in (299.0, False, 298, 8192):
            y["candidate_ids"][0] = bad
            with self.assertRaisesRegex(ValueError, "candidate_ids"):
                parity.compare(x, y)
        del x["logits"]["imi"]
        with self.assertRaisesRegex(ValueError, "fields"):
            parity.compare(x, x)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        fixture = test_pilot.ReplayTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = fixture.root
        self.out = self.root / "run"
        self.out.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.teacher = fixture.teacher
        self.center = dict(fixture.c, token=d.TOKEN, frame_ids=["past", d.TOKEN], frame_rows=[0, 1])
        self.frame = dict(fixture.frame, token=d.TOKEN, timestamp_us=123)
        self.files = fixture.files

    def bind(self):
        # A full set of synthetic manifests, except for the already tested H1 reader.
        root = self.root
        save = d.s1.save
        name = "inputs/a7/bank_frames.jsonl"
        (root / name).parent.mkdir()
        pin = save(root / name, self.frame)
        self.files[name] = dict(sha256=pin, size=(root / name).stat().st_size)
        package = save(root / "index.json", dict(files=self.files))
        marker = save(root / "verified.json", dict(index_sha256=package, status="PASS", query_authorized=False))
        a97 = root / "index"
        a97.mkdir()
        dest = root / "attempts/infer" / d.TOKEN / "attempt-1"
        dest.mkdir(parents=True)
        pool = example()
        pool["baseline_id"] = pool["candidate_ids"][7] = 7090
        info = dict(input_frame=d.TOKEN, input_mode="current", seed=42, batch_size=1, dtype="float32",
                    gradients_enabled=False, tf32=False, cudnn_benchmark=False,
                    checkpoint_sha256=d.replay.CHECKPOINT, teacher_sha256=d.pilot.VOCAB,
                    gpu=dict(name="NVIDIA A100-SXM4-80GB", cuda_version="11.8"))
        refs = {}
        for key, value in (("export.json", pool), ("inference.json", info)):
            path = dest / key
            refs["infer/" + key] = dict(path=str(path), sha256=save(path, value))
        # No score paths, sibling scenes, Current rankings or outcomes exist.
        row = dict(token=d.TOKEN, origin="remaining", files=refs, absolute_ids=pool["candidate_ids"])
        index = save(a97 / "index.json", dict(rows=[row], query_authorized=False))
        seal = save(a97 / "verified.json", dict(status="PASS", query_authorized=False,
                                               artifacts={"index.json": index}))
        photos = {k: self.files["inputs/photos/" + k] for k in self.frame["camera_paths"]}
        scene = dict(token=d.TOKEN, center_row=0, origin="remaining", frame_row=1, photos=photos,
                     export=refs["infer/export.json"], baseline_id=7090, candidate_ids=pool["candidate_ids"])
        plan = save(root / "plan.json", dict(episodes=[scene], h1_sha256=d.e10.OLD[1], a97_sha256=seal,
                                             index_sha256=index, package_sha256=marker, package_index_sha256=package))
        cache = (None, dict(centers=[self.center], frames=[None, self.frame]), {})
        self.stack.enter_context(patch.object(d.e10, "cache", return_value=cache))
        self.stack.enter_context(patch.multiple(d.old, PACK=root, PACK_MARKER=marker, PACK_INDEX=package))
        self.stack.enter_context(patch.multiple(d.s1, SOURCE=a97, INDEX=index, MARKER=seal))
        self.stack.enter_context(patch.dict(d.pilot.ROOTS, remaining=root))
        self.stack.enter_context(patch.multiple(d, PLAN=root / "plan.json", PLAN_SHA=plan))

    def test_two_orders_persist_before_comparison_despite_archive_drift(self):
        self.bind()
        pins, calls = {}, []
        for pid, order in enumerate(d.ORDERS, 1):
            pool, source, frame, native, photos = d.prepare()
            teacher = Teacher().eval()
            if order == "BA":
                native["ego_dynamic_state"][2] += 0.25  # Prove this is a separate preprocessing path.
            decoder = teacher._trajectory_offset_head.transformer_blocks[0]
            original = decoder.forward

            def trace(x):
                calls.append((order, len(decoder._forward_hooks), torch.is_grad_enabled()))
                return original(x)

            with patch.object(decoder, "forward", trace):
                result = d.measure(self.out, order, teacher, lambda a: torch.from_numpy(a).permute(2, 0, 1).float(),
                                   "cpu", frame, native, photos)
            self.assertEqual(teacher.calls, 2)
            self.assertFalse(decoder._forward_hooks)
            self.assertTrue(all((self.out / (order + "_" + m + ".json")).is_file() for m in order))
            self.assertFalse((self.out / "diagnostic.json").exists())
            result.update(pid=pid, job="1", revision="test", environment={}, source=source)
            d.run.publish(self.out, pins, order + ".json", result)
        self.assertEqual(calls, [("AB", 0, False), ("AB", 1, False), ("BA", 1, False), ("BA", 0, False)])
        with patch.object(d.run, "check_revision"):
            report = d.finish(self.out, pool, pins, "test", "1")
        self.assertFalse(report["pilot_accepted"])
        self.assertEqual(report["archive_exact"], 0)
        self.assertEqual(report["inputs"]["AB"]["image"]["different"], 0)
        self.assertEqual(report["inputs"]["BA"]["status"]["max_abs"], 0.25)
        self.assertEqual(report["same_inputs_across_processes"], dict(a9=False, b1=True))
        comparisons = report["comparisons"]
        self.assertEqual(len(comparisons), 8)
        self.assertEqual(comparisons["AB_B:BA_B"]["hidden"]["different"], 0)
        self.assertEqual(sum(r["exact"] for r in comparisons.values()), 4)
        for label in d.LABELS:
            self.assertEqual(comparisons["A9:" + label]["ids"]["left_only"], [7090])
        (self.out / "AB_B.npy").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            d.load_order(self.out, "AB", pins["AB.json"], "1", "test")

    def test_provenance_and_hook_failure(self):
        self.bind()
        with patch.object(d, "PLAN_SHA", "0"*64), self.assertRaisesRegex(ValueError, "SHA mismatch"):
            d.prepare()
        next(self.root.rglob("inference.json")).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            d.prepare()
        image, status = torch.zeros(1, 3, 512, 2048), torch.zeros(1, 8)
        teacher = self.teacher
        pool, z = d.forward(teacher, image, status, "B")
        keys = d.latent.capture(teacher, image, status, token=d.TOKEN, expected=pool)
        self.assertTrue(np.array_equal(z, keys.vectors.numpy()))
        teacher.mode = "error"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            d.forward(teacher, image, status, "B")
        self.assertFalse(teacher._trajectory_offset_head.transformer_blocks[0]._forward_hooks)
