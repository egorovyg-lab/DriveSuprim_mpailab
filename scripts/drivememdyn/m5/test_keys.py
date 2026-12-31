"""Disk-backed CPU simulation of both GPU processes, never the real R34."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.drivememdyn.b1.test_diagnose import example
from scripts.drivememdyn.b1.test_latent import Teacher
from scripts.drivememdyn.m5 import keys as k


def reversed_export(source):
    pool = deepcopy(source)
    for v in (pool["candidate_ids"], pool["trajectories"], pool["selection_scores"],
              *pool["logits"].values()):
        v.reverse()
    pool["selected_local"] = 255 - pool["selected_local"]
    return pool


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.image = torch.zeros(1, 3, 512, 2048)
        self.status = torch.zeros(1, 8)

    def test_only_a8_may_move_rows_and_only_with_matching_actions(self):
        pool = example()
        expected = reversed_export(pool)
        scene, z = k.stability.extract(Teacher().eval(), self.image, self.status, expected)
        aligned, row = k.align("a8", expected, scene, z)
        np.testing.assert_array_equal(aligned, z[::-1])
        self.assertEqual(row["moved"], 256)
        self.assertTrue(row["archive"]["exact"])
        with self.assertRaisesRegex(ValueError, "actions/order"):
            k.align("pilot", expected, scene, z)
        for field in ("trajectories", "final_traj", "candidate_ids", "baseline_id"):
            bad = deepcopy(expected)
            if field == "candidate_ids":
                bad[field][0] = 8191
            elif field == "baseline_id":
                bad[field] += 1
            elif field == "trajectories":
                bad[field][0][0][0] += 1.
            else:
                bad[field][0][0] += 1.
            with self.subTest(field=field), self.assertRaises(ValueError):
                k.align("a8", bad, scene, z)

    def test_two_process_outputs_reuse_and_cpu_reopen(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        old, out = root/"old", root/"core-m5-gpu-10.12345678"
        old.mkdir()
        out.mkdir()
        context = dict(job="10", revision="a"*40, dirty=False, other_new_upper_bytes=290000000000)
        pins = dict(k.replay.PINS)
        for manager in (patch.multiple(k, CENTERS=5, RUNTIME=root),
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
        for i in range(5):
            token = f"{i:016x}" if i < 4 else sorted(k.plan.A8)[0]
            exp = dict(pool, token=token)
            if i < 4:
                samples.append((i, exp))
                original.append(dict(token=token, center_row=i, photos={},
                                     candidate_ids=exp["candidate_ids"], baseline_id=exp["baseline_id"]))
            else:
                exp = dict(reversed_export(exp), **{f: True for f in k.plan.A8_FLAGS})
            path = root/(token+".json")
            eps.append(dict(token=token, center_row=i, origin="pilot" if i < 4 else "a8",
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

        def run(label, pid, *args, offset=0):
            teacher = Teacher().eval()

            def observe(ep):
                return self.image, self.status + ep["center_row"] + offset, {}

            with patch.object(k.plan, "build", return_value=schedule), \
                    patch.object(k.sys, "argv", ["keys", label, *args]), \
                    patch.object(k.os, "getpid", return_value=pid), \
                    patch.object(k, "load_teacher", return_value=(teacher, observe, {})):
                k.main()
            self.assertEqual(teacher.calls, 1)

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
        self.assertEqual(bs, [pool["baseline_id"]]*5)
        self.assertTrue(all(torch.equal(a.vectors, b.vectors) for a, b in zip(*passes)))
        self.assertTrue(torch.equal(passes[0][-1].vectors, torch.eye(256).flip(0)))
        with self.assertRaisesRegex(ValueError, "GPU seal"):
            k.restore(out, marker, dict(cpu, revision="b"*40), schedule)
        with self.assertRaisesRegex(ValueError, "GPU seal"):
            k.restore(out, marker, cpu, dict(episodes=eps[::-1]))
        (out/"P2.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            k.restore(out, marker, cpu, schedule)
