"""Disk-backed CPU simulation of both GPU processes, never the real R34."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.drivememdyn.b1.test_diagnose import example
from scripts.drivememdyn.b1.test_latent import Teacher
from scripts.drivememdyn.m5 import keys as k


def permuted_export(source, order):
    pool = deepcopy(source)
    for v in (pool["candidate_ids"], pool["trajectories"], pool["selection_scores"],
              *pool["logits"].values()):
        v[:] = [v[i] for i in order]
    pool["selected_local"] = order.index(pool["selected_local"])
    return pool


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.image = torch.zeros(1, 3, 512, 2048)
        self.status = torch.zeros(1, 8)

    def test_all_origins_non_self_inverse_permutation_moves_baseline_and_keys(self):
        pool = example()
        order = list(range(17, 256)) + list(range(17))
        expected = permuted_export(pool, order)
        before = deepcopy(expected)
        scene, z = k.stability.extract(Teacher().eval(), self.image, self.status, expected)
        for origin in ("remaining", "pilot", "a8"):
            with self.subTest(origin=origin):
                aligned, row = k.align(origin, expected, scene, z)
                np.testing.assert_array_equal(aligned, z[order])
                self.assertEqual(row["moved"], 256)
                self.assertEqual(row["original_ids"], pool["candidate_ids"])
                self.assertEqual(row["original_selected_local"], pool["selected_local"])
                self.assertNotEqual(row["original_selected_local"], expected["selected_local"])
                self.assertTrue(row["archive"]["exact"])
                self.assertEqual(row["candidate_ids"], expected["candidate_ids"])
                with self.assertRaisesRegex(ValueError, "Source key order"):
                    k.check_order(row, z)  # Relabeling IDs without moving z is not alignment.
                for bad in (dict(moved=2), dict(original_ids=None),
                            dict(original_selected_local=expected["selected_local"])):
                    with self.assertRaises(ValueError):
                        k.check_order(dict(row, **bad), aligned)
        self.assertEqual(before, expected)
        self.assertEqual(scene["export"], pool)

    def test_aligned_drift_is_measured_by_id_and_not_substituted(self):
        order = list(reversed(range(256)))
        expected = permuted_export(example(), order)
        expected["logits"]["imi"][51] += 1e-6
        expected["selection_scores"][52] -= 1e-6
        scene, z = k.stability.extract(Teacher().eval(), self.image, self.status, expected)
        _, row = k.align("remaining", expected, scene, z)
        for i, diff in ((51, row["archive"]["logits"]["imi"]), (52, row["archive"]["selection_scores"])):
            self.assertEqual(diff["different"], 1)
            self.assertEqual(diff["first"]["id"], expected["candidate_ids"][i])
        self.assertFalse(row["archive"]["exact"])

    def test_permutation_does_not_relax_other_guards(self):
        expected = permuted_export(example(), list(reversed(range(256))))
        scene, z = k.stability.extract(Teacher().eval(), self.image, self.status, expected)
        for field in ("trajectories", "final_traj", "candidate_ids", "duplicate", "baseline_id", "selected_local"):
            bad = deepcopy(expected)
            if field == "candidate_ids":
                bad[field][0] = 8191
            elif field == "duplicate":
                bad["candidate_ids"][0] = bad["candidate_ids"][1]
            elif field in ("baseline_id", "selected_local"):
                bad[field] += 1
            elif field == "trajectories":
                bad[field][0][0][0] += 1.
            else:
                bad[field][0][0] += 1.
            for origin in ("a8", "pilot", "remaining"):
                with self.subTest(field=field, origin=origin), self.assertRaises(ValueError):
                    k.align(origin, bad, scene, z)
        with self.assertRaisesRegex(ValueError, "Unknown export origin"):
            k.align("unknown", expected, scene, z)
        bad = deepcopy(scene)
        bad["export"]["selected_local"] = -1
        with self.assertRaisesRegex(ValueError, "local selection"):
            k.align("remaining", expected, bad, z)
        bad = deepcopy(scene)
        bad["head_replay"]["imi"]["different"] = 1
        with self.assertRaisesRegex(ValueError, "Same-pass head mismatch"):
            k.align("remaining", expected, bad, z)

    def test_two_process_outputs_reuse_and_cpu_reopen(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        old, out = root/"old", root/"core-m5-id-gpu-10.12345678"
        old.mkdir()
        out.mkdir()
        context = dict(job="10", revision="a"*40, dirty=False, other_new_upper_bytes=290000000000)
        pins = dict(k.replay.PINS)
        for manager in (patch.multiple(k, CENTERS=6, RUNTIME=root),
                        patch.multiple(k.replay, PINS=pins, PLAN=old/"plan.json",
                                       STABILITY=old/"stability.json"),
                        patch.object(k.io, "check_revision"), patch.object(k.pilot, "check_teacher"),
                        patch.object(k.torch.cuda, "max_memory_allocated", return_value=0),
                        patch.object(k, "job_context", return_value=(out, context)),
                        redirect_stdout(StringIO())):
            manager.__enter__()
            self.addCleanup(manager.__exit__, None, None, None)
        pool = example()
        samples, eps, original = [], [], []
        # A two-row native swap (second position is synthetic, not inferred from 383265).
        swap = list(range(256))
        swap[206], swap[224] = swap[224], swap[206]
        for i in range(6):
            token = f"{i:016x}" if i < 5 else sorted(k.plan.A8)[0]
            exp = dict(pool, token=token)
            if i < 4:
                origin = "pilot"
                samples.append((i, exp))
                original.append(dict(token=token, center_row=i, photos={},
                                     candidate_ids=exp["candidate_ids"], baseline_id=exp["baseline_id"]))
            elif i == 4:
                origin = "remaining"
                exp = permuted_export(exp, swap)
            else:
                origin = "a8"
                exp = dict(permuted_export(exp, list(reversed(range(256)))), **{f: True for f in k.plan.A8_FLAGS})
            path = root/(token+".json")
            eps.append(dict(token=token, center_row=i, origin=origin,
                            export=dict(path=str(path), sha256=k.s1.save(path, exp))))
        pins["plan"] = k.s1.save(k.replay.PLAN, dict(
            episodes=original, package_sha256=k.old.PACK_MARKER, package_index_sha256=k.old.PACK_INDEX))
        identity = dict(job="382847", plan_sha256=pins["plan"], dirty=False)
        artifacts, previous = {}, None
        for label in k.PASSES:
            files = k.run_stability.measure(old, label, Teacher().eval(),
                lambda i: (self.image, self.status[0] + i), samples, previous)
            previous = [k.read(old / f"{label}_{i}.json", files[f"{label}_{i}.json"]) for i in range(4)]
            artifacts.update(files)
            k.io.publish(old, artifacts, label+".json", dict(
                identity=identity, label=label, forwards=[e["token"] for e in original], artifacts=files))
        pins["stability"] = k.s1.save(k.replay.STABILITY, dict(
            schema="core-b1-stability-v1", query_authorized=False, identity=identity,
            same_inputs=True, heads_exact=72, artifacts=artifacts))
        schedule = dict(episodes=eps)
        extract = k.stability.extract

        def run(label, pid, *args, offset=0):
            teacher = Teacher().eval()

            def observe(ep):
                return self.image, self.status + ep["center_row"] + offset, {}

            def natural_pass(teacher, image, status, expected, **kwargs):
                scene, z = extract(teacher, image, status, expected, **kwargs)
                if label == "P2" and expected["token"] == eps[4]["token"]:
                    # In P2, unlike P1, the native output is already in archive order.
                    scene["export"] = permuted_export(scene["export"], swap)
                    scene["archive"] = k.parity.compare(expected, scene["export"])
                    z = z[swap]
                return scene, z

            with patch.object(k.plan, "build", return_value=schedule), \
                    patch.object(k.stability, "extract", natural_pass), \
                    patch.object(k.sys, "argv", ["keys", label, *args]), \
                    patch.object(k.os, "getpid", return_value=pid), \
                    patch.object(k, "load_teacher", return_value=(teacher, observe, {})):
                k.main()
            self.assertEqual(teacher.calls, 2)

        run("P1", 1)
        pin = k.s1.digest((out/"P1.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            run("P2", 2, "f"*64)
        with self.assertRaisesRegex(ValueError, "identity"):
            run("P2", 1, pin)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            run("P2", 2, pin, offset=1)
        self.assertFalse((out/"verified.json").exists())
        run("P2", 2, pin)
        self.assertFalse((out/"verified.json").exists())
        k.os.link(out/"verified.json.pending", out/"verified.json")
        marker = k.s1.digest((out/"verified.json").read_bytes())
        cpu = dict(context, job="11", other_new_upper_bytes=291000000000)
        passes, bs = k.restore(out, marker, cpu, schedule)
        self.assertEqual(bs, [pool["baseline_id"]]*6)
        self.assertTrue(all(torch.equal(a.vectors, b.vectors) for a, b in zip(*passes)))
        self.assertTrue(torch.equal(passes[0][4].vectors, torch.eye(256)[swap]))
        self.assertTrue(torch.equal(passes[0][-1].vectors, torch.eye(256).flip(0)))
        q, d = [passes[p][4] for p in (0, 1)], [passes[p][5] for p in (0, 1)]
        for queries, donors, b in ((q, d, bs[4]), (d, q, bs[5])):
            pair = k.stability.compare_pair(*queries, *donors, b)
            self.assertEqual(pair["stable_untied"], 256)
            self.assertTrue(all(r["current_id"] == r["choices"]["Q1D1"]["donor_id"] for r in pair["rows"]))
        seal = k.read(out/"verified.json", marker)
        records = [k.read(out/f, seal["artifacts"][f]) for f in ("P1.json", "P2.json")]
        self.assertEqual([r["rows"][4]["moved"] for r in records], [2, 0])
        self.assertIsNone(records[1]["rows"][4]["original_ids"])
        with self.assertRaisesRegex(ValueError, "GPU seal"):
            k.restore(out, marker, dict(cpu, revision="b"*40), schedule)
        with self.assertRaisesRegex(ValueError, "GPU seal"):
            k.restore(out, marker, cpu, dict(episodes=eps[::-1]))
        legacy = out.rename(root/"core-m5-gpu-10.12345678")
        with self.assertRaisesRegex(ValueError, "GPU seal"):
            k.restore(legacy, marker, cpu, schedule)
        legacy.rename(out)
        # Even consistent outer file hashes must not conceal a broken source-key binding.
        bad = deepcopy(records[1])
        bad["rows"][4]["original_keys_sha256"] = records[0]["rows"][4]["original_keys_sha256"]
        raw = json.dumps(bad).encode()
        (out/"P2.json").write_bytes(raw)
        seal["artifacts"]["P2.json"] = k.s1.digest(raw)
        raw = json.dumps(seal).encode()
        (out/"verified.json").write_bytes(raw)
        marker = k.s1.digest(raw)
        with self.assertRaisesRegex(ValueError, "Source key order"):
            k.restore(out, marker, cpu, schedule)
        (out/"P2.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            k.restore(out, marker, cpu, schedule)
