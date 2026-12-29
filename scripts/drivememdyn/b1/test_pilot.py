"""Synthetic, CPU only. No cluster, real weights, bank or scorer."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from navsim.agents.drivememdyn.error_bank import export_candidates
from scripts.drivememdyn import replay_temporal as replay
from scripts.drivememdyn.b1 import pilot as p
from scripts.drivememdyn.b1.test_latent import Teacher


def center(i):
    return dict(token=f"{i:016x}", command="forward", prefix=f"trip{i}_veh-1")


class SelectionTest(unittest.TestCase):
    def test_native_first_only_and_both_roles_disjoint(self):
        centers = list(map(center, range(8)))
        # 0 -> A8 (not 2); A8 -> 0; 2 -> 3; 3 already donor; 4 -> used
        # center (not 5); 5 -> 6. No outcomes or plan similarities available.
        pools = [[1, 2], [0], [3], [4], [2, 5], [6], [7], [0]]
        origins = ["pilot", "a8"] + ["remaining"] * 6
        self.assertEqual(p.select_pairs(centers, pools, origins), [(2, 3), (5, 6)])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            p.select_pairs(centers, pools, origins[:5] + ["a8"] * 3)
        for change in (dict(prefix=centers[2]["prefix"]), dict(command="left")):
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                p.select_pairs([dict(c, **change) if i == 3 else c for i, c in enumerate(centers)],
                               pools, origins)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.photos = self.root / "inputs/photos"
        self.teacher = Teacher().eval()
        self.c = center(0)
        self.c.update(frame_ids=["past", self.c["token"]], frame_rows=[0, 1])
        log = self.c["prefix"] + "_001_200"
        self.frame = dict(token=self.c["token"], session_id=self.c["prefix"], log_name=log,
                          camera_paths=[log + "/" + cam + "/frame.jpg" for cam in p.CAMERAS],
                          driving_command=[0, 1, 0, 0], ego_dynamic_state=[3., 1., -2., 4.])
        self.files = {}
        for i, path in enumerate(self.frame["camera_paths"]):
            file = self.photos / path
            file.parent.mkdir(parents=True)
            Image.new("RGB", (1920, 1080), (50 + 50*i,) * 3).save(file)
            self.files["inputs/photos/" + path] = dict(size=file.stat().st_size,
                                                       sha256=p.s1.digest(file.read_bytes()))

    def test_frame_identity_order_status_and_photo_pins(self):
        snapshot = p.PhotoSnapshot(self.photos)
        for change in (dict(token="past"), dict(session_id="other"), dict(driving_command=[1, 0, 0, 0]),
                       dict(ego_dynamic_state=[0, 1, 2, float("nan")]),
                       dict(camera_paths=self.frame["camera_paths"][::-1])):
            with self.assertRaises(ValueError):
                p.current_frame(self.c, dict(self.frame, **change), self.files, snapshot)
        ref = next(iter(self.files.values()))
        ref["size"] += 1
        with self.assertRaisesRegex(ValueError, "Size mismatch"):
            p.current_frame(self.c, self.frame, self.files, snapshot)
        ref.update(size=ref["size"] - 1, sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            p.current_frame(self.c, self.frame, self.files, snapshot)

    def export(self, token, origin):
        pred = self.teacher({})
        expected = dict(export_candidates(pred, token=token, use_imi=True),
                        final_traj=pred["final_traj"][0].tolist(), use_imi=True)
        path = self.root / "attempts/infer" / token / "test/export.json"
        path.parent.mkdir(parents=True)
        pin = p.s1.save(path, expected)
        # No score-side file exists. Only the matching pin may be used.
        files = {"infer/export.json": dict(path=str(path), sha256=pin), "score/export.json": dict(sha256=pin)}
        return dict(token=token, command="forward", origin=origin, files=files,
                    absolute_ids=expected["candidate_ids"], R="not an input")

    def test_export_rejects_mismatched_pin_order_or_payload(self):
        row = self.export(self.c["token"], "pilot")
        with patch.dict(p.ROOTS, pilot=self.root):
            p.reference(row)
            with self.assertRaisesRegex(ValueError, "identity"):
                p.reference(dict(row, absolute_ids=row["absolute_ids"][::-1]))
            with patch.dict(row["files"]["score/export.json"], sha256="0"*64):
                with self.assertRaisesRegex(ValueError, "binding"):
                    p.reference(row)
            Path(row["files"]["infer/export.json"]["path"]).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                p.reference(row)

    def test_plan_replay_storage_and_matches(self):
        centers = list(map(center, range(1180)))
        frames = [None]  # The past row must not be used by the B1 caller.
        origins = ["pilot"]*12 + ["remaining"]*1164 + ["a8"]*4
        rows = [dict(token=c["token"], command=c["command"], origin=o) for c, o in zip(centers, origins)]
        for i, c in enumerate(centers[:4]):
            c.update(frame_ids=["past", c["token"]], frame_rows=[0, i+1])
            log = c["prefix"] + "_001_200"
            paths = [path.replace(self.c["prefix"], c["prefix"]) for path in self.frame["camera_paths"]]
            frames.append(dict(self.frame, token=c["token"], session_id=c["prefix"], log_name=log,
                               camera_paths=paths))
            if i:
                for src, dst in zip(self.frame["camera_paths"], paths):
                    (self.photos / dst).parent.mkdir(parents=True)
                    (self.photos / dst).write_bytes((self.photos / src).read_bytes())
                    self.files["inputs/photos/" + dst] = self.files["inputs/photos/" + src]
            rows[i] = self.export(c["token"], origins[i])
        self.files.update({str(i): None for i in range(29044-len(self.files))})
        index = p.s1.save(self.root / "index.json", dict(files=self.files))
        marker = p.s1.save(self.root / "verified.json", dict(
            status="PASS", query_authorized=False, index_sha256=index, files=29044))
        cache = (None, dict(centers=centers, frames=frames), dict(verified_sha256=p.e10.OLD[1]))
        with patch.object(p.e10, "cache", return_value=cache), patch.object(p.s1, "bank", return_value=rows), \
                patch.object(p.old, "rankings", return_value=[[i ^ 1] for i in range(1180)]), \
                patch.multiple(p.old, PACK=self.root, PACK_MARKER=marker, PACK_INDEX=index), \
                patch.dict(p.ROOTS, pilot=self.root):
            plan, samples, snapshot = p.prepare()
        self.assertEqual([e["center_row"] for e in plan["episodes"]], [0, 1, 2, 3])
        self.assertNotIn("not an input", str((plan, samples)))
        # Replay must decode exactly the bytes already verified, without reopening the JPEG.
        (self.photos / self.frame["camera_paths"][1]).write_bytes(b"replaced after verification")

        def observe(frame):
            def transform(pixels):
                self.assertEqual(pixels[256, [20, 1024, 2000], 0].tolist(), [50, 100, 150])
                return torch.from_numpy(pixels).permute(2, 0, 1).float()
            image, status = replay.observation(frame, snapshot, transform, "cpu")
            self.assertEqual(status.tolist(), [0, 1, 0, 0, 3, 1, -2, 4])
            return image, status

        out, pins = self.root / "run", {}
        out.mkdir()
        plan = p.run.publish(out, pins, "plan.json", plan)
        before = self.teacher.calls
        keys = p.extract(self.teacher, observe, samples)
        self.assertEqual(self.teacher.calls - before, 4)
        with self.assertRaisesRegex(ValueError, "Plan/key order"):
            p.store_and_match(out, pins, plan, keys[::-1])
        keys[0].vectors[:] = keys[1].vectors[7]
        results = p.store_and_match(out, pins, plan, keys)
        self.assertEqual([(r["distinct"], r["max_count"], r["ties"]) for r in results],
                         [(1, 256, 0), (256, 1, 0)])
        self.assertEqual(results, p.read(out / "matches.json", pins["matches.json"]))
        self.assertTrue(np.array_equal(np.load(out / "keys.npy", allow_pickle=False)[0], keys[0].vectors.numpy()))
        for i, result in enumerate(results):
            self.assertEqual([r["current_id"] for r in result["rows"]], list(keys[2*i].ids))
            self.assertEqual(result["rows"][7]["donor_id"], keys[2*i+1].ids[7])
        with patch.object(p.run, "check_revision"):
            pin = p.run.seal(out, "verified.json", "test", pins, "synthetic", "0")
        self.assertEqual(p.read(out / "verified.json", pin)["artifacts"], pins)
        (out / "keys.npy").write_bytes(b"truncated")
        with patch.object(p.run, "check_revision"), self.assertRaisesRegex(ValueError, "SHA mismatch"):
            p.run.seal(out, "second.json", "test", pins, "synthetic", "0")
        self.assertFalse((out / "second.json").exists())
