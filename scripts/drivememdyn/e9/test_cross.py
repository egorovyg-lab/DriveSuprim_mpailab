"""Focused CPU synthetic engineering evidence; no data, model, cluster or network."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross


ROOT = Path(__file__).resolve().parents[3]


def pinned_functions(relative, names, namespace):
    """Execute ONLY named, unchanged function ASTs from the accepted Git blob."""
    raw = subprocess.check_output(["git", "-C", str(ROOT), "show", cross.REF_REV + ":" + relative])
    tree = ast.parse(raw)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise AssertionError("Missing pinned function")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"), namespace)
    return namespace


def fixture():
    # Unequal frame axes, overlapping histories within a bank, and equal numeric
    # row IDs across banks exercise the rectangular/non-symmetric distinction.
    new = [dict(token="n0", prefix="shared", command="forward", frame_rows=list(range(11))),
           dict(token="n1", prefix="new1", command="left", frame_rows=list(range(2, 13))),
           dict(token="n2", prefix="new2", command="forward", frame_rows=list(range(4, 15)))]
    old = [dict(token="o0", prefix="shared", command="forward", frame_rows=list(range(1, 12))),
           dict(token="o1", prefix="old1", command="forward", frame_rows=list(range(11))),
           dict(token="o2", prefix="old2", command="left", frame_rows=list(range(3, 14))),
           dict(token="o3", prefix="new2", command="forward", frame_rows=list(range(4, 15)))]
    rng = np.random.default_rng(42)
    raw_new = torch.from_numpy(rng.normal(size=(15, 5, 2, 3)).astype(np.float32))
    raw_old = torch.from_numpy(rng.normal(size=(16, 5, 2, 3)).astype(np.float32))
    raw_new[0, :, 0, 0] = 0  # Zero local patches must not cause row renormalization.
    raw_old[1, :, 0, 0] = 0
    ns = pinned_functions("scripts/drivememdyn/data_astra/h1/similarity.py",
                          ["spatial_rows"], {"torch": torch, "math": __import__("math"),
                                           "normalize": torch.nn.functional.normalize})
    a = ns["spatial_rows"](raw_new).reshape(raw_new.shape).numpy()
    b = ns["spatial_rows"](raw_old).reshape(raw_old.shape).numpy()
    return new, old, a, b, raw_new, raw_old


class CrossTests(unittest.TestCase):
    def test_cross_vs_pinned_h1_and_independent_local_cosine(self):
        new, old, a, b, raw_a, raw_b = fixture()
        pairs = cross.eligible_pairs(new, old)
        self.assertEqual(pairs.tolist(), [[0, 1], [0, 3], [1, 2], [2, 0], [2, 1]])
        reference = []
        for i, j in pairs:
            left = torch.nn.functional.normalize(raw_a[new[i]["frame_rows"]], dim=1, eps=1e-8)
            right = torch.nn.functional.normalize(raw_b[old[j]["frame_rows"]], dim=1, eps=1e-8)
            reference.append((left*right).sum(1).mean((1, 2)).numpy())
        reference = np.asarray(reference)
        # Actual frozen helper body on a concatenated synthetic bank, no old
        # feature forward. Cross output must match this H1 dot-product reference.
        ns = pinned_functions("scripts/drivememdyn/data_astra/h1/gpu_stage.py",
                              ["block_plan", "blocked_cosines"], {"require": cross.require})
        merged = copy.deepcopy(new + old)
        for c in merged[len(new):]:
            c["frame_rows"] = [i+len(a) for i in c["frame_rows"]]
        merged_pairs = pairs.copy()
        merged_pairs[:, 1] += len(new)
        pinned = ns["blocked_cosines"](np.concatenate((a, b)), merged, merged_pairs, 4, "cpu")
        for block_size in (1, 4, 8, 64):
            output = cross.blocked_cosines(a, b, new, old, pairs, block_size, "cpu")
            np.testing.assert_allclose(output, reference, rtol=0, atol=2e-7)
            np.testing.assert_allclose(output, pinned, rtol=0, atol=2e-7)
        # Symmetry of dot products does not change rectangular indexing.
        backward = cross.blocked_cosines(b, a, old, new, cross.eligible_pairs(old, new), 3, "cpu")
        back_pairs = cross.eligible_pairs(old, new).tolist()
        for k, (i, j) in enumerate(pairs):
            np.testing.assert_allclose(backward[back_pairs.index([int(j), int(i)])],
                                       reference[k], rtol=0, atol=2e-7)
        self.assertTrue(torch.is_grad_enabled())  # helper restores caller grad mode

    def test_readonly_mmap_destination_and_slot_coverage(self):
        new, old, a, b, _, _ = fixture()
        pairs = cross.eligible_pairs(new, old)
        groups = cross.block_plan(new, old, pairs, 4)
        slots = np.concatenate([g[2] for g in groups])
        np.testing.assert_array_equal(np.sort(slots), np.arange(len(pairs)*11))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            np.save(root / "a.npy", a)
            np.save(root / "b.npy", b)
            before = cross.digest(root / "b.npy")
            source_a = np.load(root / "a.npy", mmap_mode="r")
            source_b = np.load(root / "b.npy", mmap_mode="r")
            dest = np.lib.format.open_memmap(root / "out.npy", mode="w+", dtype=np.float32,
                                             shape=(len(pairs), 11))
            dest[:] = np.nan
            result = cross.blocked_cosines(source_a, source_b, new, old, pairs, 4, "cpu", dest)
            self.assertIs(result, dest)
            self.assertTrue(np.isfinite(dest).all())
            dest.flush()
            self.assertEqual(cross.digest(root / "b.npy"), before)
            np.testing.assert_array_equal(np.load(root / "out.npy"), dest)
            del result, dest, source_a, source_b

    def test_empty_eligibility_has_no_fake_scores(self):
        new, old, a, b, _, _ = fixture()
        for c in new:
            c["command"] = "right"
        p = cross.eligible_pairs(new, old)
        self.assertEqual(p.shape, (0, 2))
        self.assertEqual(cross.blocked_cosines(a, b, new, old, p, 4, "cpu").shape, (0, 11))

    def test_negative_pairs_and_shapes(self):
        new, old, a, b, _, _ = fixture()
        p = cross.eligible_pairs(new, old)
        for invalid in (p[::-1], p[:-1], np.concatenate((p, p[:1])),
                        np.asarray([[0, 0]], dtype=np.int64), p.astype(np.int32)):
            with self.assertRaises(ValueError):
                cross.blocked_cosines(a, b, new, old, invalid, 4, "cpu")
        for size in (0, 1025, True):
            with self.assertRaises(ValueError):
                cross.block_plan(new, old, p, size)
        for bad in (a.astype(np.float64), a[:, :, :, :1], a[:3]):
            with self.assertRaises(ValueError):
                cross.blocked_cosines(bad, b, new, old, p, 4, "cpu")
        with self.assertRaises(ValueError):
            cross.blocked_cosines(a, b, new, old, p, 4, "cpu", np.zeros((len(p), 1), np.float32))
        old[0]["token"] = new[0]["token"]
        with self.assertRaises(ValueError):
            cross.eligible_pairs(new, old)

    def test_nonfinite_and_non_normalized_scores_stop(self):
        new, old, a, b, _, _ = fixture()
        p = cross.eligible_pairs(new, old)
        for value in (np.nan, np.inf, 100):
            bad = a.copy()
            bad[0] = value
            with self.assertRaises(ValueError):
                cross.blocked_cosines(bad, b, new, old, p, 4, "cpu")
        bad = a.copy()
        bad[0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            cross.feature_invariants(bad)

    def test_saved_cosine_audit_and_frame_collapse(self):
        new, old, a, b, _, _ = fixture()
        pairs = cross.eligible_pairs(new, old)
        scores = np.empty((len(pairs), 11), dtype=np.float32)
        cross.blocked_cosines(a, b, new, old, pairs, 4, "cpu", scores)
        meta = dict(centers=new, old_centers=old)
        arrays = dict(features=a, pairs=pairs, cosines=scores)
        cross.audit_cosines(meta, arrays, b)
        scores[-1, -1] += 0.01
        with self.assertRaisesRegex(ValueError, "cosine mismatch"):
            cross.audit_cosines(meta, arrays, b)
        cross.feature_invariants(a)
        for factor in (0., 0.5):
            bad = a.copy()
            bad[0] *= factor
            with self.assertRaisesRegex(ValueError, "full-norm"):
                cross.feature_invariants(bad)

    def test_external_preflight_pins_equality_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "summary.json"
            cross.save(path, {"count": 1847, "frames": [1, 2]})
            pin = cross.digest(path)
            cross.compare_preflight(path, pin, {"frames": [1, 2], "count": 1847})
            for wrong_pin, wrong_summary in (("0"*64, None), (pin, {"count": 1180})):
                with self.assertRaises(ValueError):
                    cross.compare_preflight(path, wrong_pin, wrong_summary)
            with self.assertRaises(ValueError):
                cross.compare_preflight(Path("relative.json"), pin)
            path.write_bytes(b'{"x":1,"x":2}')
            with self.assertRaises(ValueError):
                cross.compare_preflight(path, cross.digest(path))

    def test_budget_and_owned_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out, cache = root / "e9-cross-test", root / "e9-cache-test"
            out.mkdir()
            cache.mkdir()
            with patch.object(cross.shutil, "disk_usage", return_value=type("D", (), {"free": 10**12})()):
                plan = cross.disk_budget(out, 15000, 1_000_000, 36_000_000_000)
                self.assertLess(plan["planned_total_bytes"], cross.LIMIT)
                with self.assertRaises(ValueError):
                    cross.disk_budget(out, 15000, 1_000_000, 299_000_000_000)
            with patch.dict(os.environ, {"E9_CACHE": str(cache)}):
                (cache / "payload").write_bytes(b"synthetic")
                self.assertGreater(cross.measure_disk(out, 36_000_000_000)["scratch_bytes"], 0)
                with patch.object(cross, "RESERVE", 0):
                    with self.assertRaises(ValueError):
                        cross.measure_disk(out, 36_000_000_000)

    def test_canonical_metadata_and_downstream(self):
        frames = [dict(token="%016x" % i, ego_dynamic_state=[i, 0, 0, 0]) for i in range(11)]
        new = [dict(token=frames[-1]["token"], prefix="new", command="forward",
                    frame_rows=list(range(11)), frame_ids=[f["token"] for f in frames])]
        cross.validate_centers(new, frames)
        old_frames = [dict(token="%016x" % (i+20), ego_dynamic_state=[0, i, 0, 0]) for i in range(11)]
        old = copy.deepcopy(new)
        old[0].update(token=old_frames[-1]["token"], prefix="old",
                      frame_ids=[f["token"] for f in old_frames])
        meta = dict(centers=new, frames=frames)
        old_meta = dict(centers=old, frames=old_frames)
        arrays = dict(pairs=cross.eligible_pairs(new, old), cosines=np.zeros((1, 11), np.float32))
        view = cross.center_inputs(meta, arrays, old_meta, new[0]["token"])
        self.assertEqual(view["donor_tokens"], [old[0]["token"]])
        self.assertEqual(view["visual"].shape, (1, 11))
        self.assertEqual(view["donor_ego"].shape, (1, 11, 4))
        self.assertEqual(view["query_ego"].shape, (11, 4))
        with self.assertRaises(ValueError):
            cross.center_inputs(meta, arrays, old_meta, "unknown")
        malformed = copy.deepcopy(new)
        malformed[0]["frame_rows"].reverse()
        with self.assertRaises(ValueError):
            cross.validate_centers(malformed, frames)

    def test_marker_pin_rejects_unpublished_and_wrong_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                cross.load_cache(out, "0"*64, {}, out, "1"*64)
            marker = dict(status="PASS", schema=cross.SCHEMA, scope=cross.SCOPE,
                          query_authorized=False, manifest_sha256="0"*64)
            cross.save(out / "verified.json", marker)
            with self.assertRaises(ValueError):
                cross.load_cache(out, cross.digest(out / "verified.json"), {}, out, "1"*64)

    def test_complete_retained_payload_cpu_reuse_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out, old_cache = root / "e9-cross-test", root / "old"
            out.mkdir()
            old_cache.mkdir()
            (out / "arrays").mkdir()
            cross.save(old_cache / "verified.json", {"synthetic": True})
            old_pin = cross.digest(old_cache / "verified.json")
            frames = [dict(token="%016x" % i, ego_dynamic_state=[i, 0, 0, 0]) for i in range(11)]
            center = dict(token=frames[-1]["token"], prefix="new", command="forward",
                          frame_rows=list(range(11)), frame_ids=[f["token"] for f in frames])
            old_center = dict(center, token="old", prefix="old")
            old_meta = dict(centers=[old_center])
            cross.save(out / "observations.json", dict(centers=[center], frames=frames,
                                                       old_centers=old_meta["centers"]))
            # Full production layout with zero patches and one unit patch.
            x = np.lib.format.open_memmap(out / "arrays/features.npy", mode="w+", dtype=np.float32,
                                          shape=(11, 512, 16, 64))
            x[:] = 0
            x[:, 0, 0, 0] = 1 / 32
            x.flush()
            del x
            np.save(out / "arrays/pairs.npy", np.asarray([[0, 0]], dtype=np.int64))
            np.save(out / "arrays/cosines.npy", np.zeros((1, 11), dtype=np.float32))
            for name in cross.ARTIFACTS:
                path = out / name
                if not path.exists():
                    cross.save(path, {"engineering_fixture": True})
            manifest = dict(schema=cross.SCHEMA, scope=cross.SCOPE, query_authorized=False,
                            bank_authorized=False, bank_changed=False, centers=1, frames=11,
                            feature_shape=[11, 512, 16, 64], pair_count=1,
                            old_cache=str(old_cache), old_marker_sha256=old_pin,
                            artifacts={n: dict(sha256=cross.digest(out / n), size=(out / n).stat().st_size)
                                       for n in cross.ARTIFACTS})
            cross.save(out / "manifest.json", manifest)
            # Interrupted/unpublished cache must not be accepted.
            with self.assertRaises(ValueError):
                cross.load_cache(out, "0"*64, old_meta, old_cache, old_pin)
            cross.verify_payload(out, manifest, old_meta)
            marker = dict(status="PASS", schema=cross.SCHEMA, scope=cross.SCOPE,
                          query_authorized=False, manifest_sha256=cross.digest(out / "manifest.json"))
            cross.save(out / "verification.pending.json", marker)
            os.link(out / "verification.pending.json", out / "verified.json")
            pin = cross.digest(out / "verified.json")
            checked, meta, arrays = cross.load_cache(out, pin, old_meta, old_cache, old_pin)
            self.assertEqual(len(meta["centers"]), 1)
            self.assertEqual(arrays["features"].shape, (11, 512, 16, 64))
            self.assertFalse(arrays["features"].flags.writeable)
            del arrays
            with self.assertRaises(ValueError):
                cross.load_cache(out, pin, old_meta, old_cache, "0"*64)
            with (out / "arrays/cosines.npy").open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaises(ValueError):
                cross.load_cache(out, pin, old_meta, old_cache, old_pin)

    def test_python39_ast_and_launcher_contract(self):
        for name in ("cross.py", "test_cross.py"):
            raw = (cross.HERE / name).read_bytes()
            self.assertNotIn(b"\r", raw)
            ast.parse(raw, feature_version=(3, 9))
        raw = (cross.HERE / "run_gpu.sbatch").read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode()
        for constraint in ("#SBATCH --cpus-per-task=1", "#SBATCH --nodes=1",
                           "#SBATCH --ntasks=1", "#SBATCH --exclude=cn18",
                           "#SBATCH --gres=gpu:1", "E9_PREFLIGHT_SHA256", "E9_REV"):
            self.assertIn(constraint, text)
        self.assertNotIn("#SBATCH --nodelist", text)
        self.assertNotIn("scontrol", text)
        self.assertNotIn("sbatch ", text.replace("# Only an explicit user sbatch runs this;", ""))
        # Pinned source constraints used by the adapter are real, not presumed.
        source = subprocess.check_output(["git", "-C", str(ROOT), "show",
            cross.REF_REV + ":scripts/drivememdyn/data_astra/h1/gpu_stage.py"]).decode()
        self.assertIn('status.unsqueeze(0)', source)
        self.assertIn('(1, 512, 16, 64)', source)
        self.assertIn('c.backbone_type == "resnet34"', source)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
