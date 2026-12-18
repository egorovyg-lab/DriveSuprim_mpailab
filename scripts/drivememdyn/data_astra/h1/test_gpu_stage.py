"""Local synthetic ENGINEERING evidence; not NAVSIM/CUDA or H1 evidence."""
import copy
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_stage as g
from similarity import aligned_scores, spatial_rows


def synthetic():
    histories, frames, cameras = [], [], []
    for window in range(4):
        # Two segmented logs of the SAME prefix, not merely the same log.
        vehicle = 0 if window < 2 else window
        prefix = "2021.01.01.00.00.00_veh-%02d" % vehicle
        log = prefix + ("_00000_00100" if window != 1 else "_00101_00200")
        ids = ["%016x" % (1000*window+i+1) for i in range(11)]
        for i, token in enumerate(ids):
            paths = [log + "/" + cam + "/" + token + ".jpg"
                     for cam in ("CAM_L0", "CAM_F0", "CAM_R0")]
            frames.append(dict(token=token, log_name=log, session_id=prefix,
                               index=i, timestamp_us=1000000000+10000000*window+500000*i,
                               map_name="map-" + str(window), driving_command=[0, 1, 0, 0]
                               if window < 3 else [1, 0, 0, 0],
                               ego_dynamic_state=[window+i/10, 0., 0., 0.], camera_paths=paths))
            for path in paths:
                cameras.append(dict(path=path, archive="photos.tar.gz", member=path, size=1,
                                    sha256=hashlib.sha256(b"x").hexdigest()))
        histories.append(dict(token=ids[-1], log_name=log, session_id=prefix,
                              timestamp_us=frames[-1]["timestamp_us"], frame_ids=ids))
    return histories, frames, cameras, [h["token"] for h in histories]


class ProjectionTest(unittest.TestCase):
    def test_exact_alignment_and_metadata(self):
        view = g.projection(*synthetic(), expected=None)
        self.assertEqual(len(view["frames"]), 44)
        self.assertEqual(g.eligible_pairs(view["centers"]), [(0, 2), (1, 2)])
        self.assertNotIn("map_name", view["frames"][0])
        for c in view["centers"]:
            self.assertEqual([view["frames"][i]["token"] for i in c["frame_rows"]], c["frame_ids"])
            self.assertEqual(c["frame_ids"][-1], c["token"])
        # Historical commands are NOT used for eligibility.
        data = synthetic()
        data[1][0]["driving_command"] = [0, 0, 0, 1]
        data[1][1]["driving_command"] = [0, 0, 0, 0]
        self.assertEqual(g.eligible_pairs(g.projection(*data, expected=None)["centers"]),
                         [(0, 2), (1, 2)])

    def test_overlap_reuses_unique_frame_rows(self):
        h, f, c, _ = synthetic()
        # Identical window referenced by another center is forbidden, not duplicated.
        h.append(copy.deepcopy(h[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            g.projection(h, f, c, [r["token"] for r in h], expected=None)
        # A real overlapping shifted window reuses ten old frames.
        h, f, c, _ = synthetic()
        old = h[0]
        new = copy.deepcopy(f[10])
        new.update(token="0000000000000064", index=11, timestamp_us=f[10]["timestamp_us"]+500000)
        new["camera_paths"] = [p.replace(f[10]["token"], new["token"]) for p in f[10]["camera_paths"]]
        f.append(new)
        for path in new["camera_paths"]:
            c.append(dict(path=path, archive="photos.tar.gz", member=path, size=1,
                          sha256=hashlib.sha256(b"x").hexdigest()))
        h.append(dict(old, token=new["token"], timestamp_us=new["timestamp_us"],
                      frame_ids=old["frame_ids"][1:]+[new["token"]]))
        view = g.projection(h, f, c, [r["token"] for r in h], expected=None)
        centers = {r["token"]: r for r in view["centers"]}
        self.assertEqual(len(view["frames"]), 45)
        self.assertEqual(len(set(centers[old["token"]]["frame_rows"]) &
                             set(centers[new["token"]]["frame_rows"])), 10)

    def test_breaks_and_leaks_fail_closed(self):
        changes = [
            lambda h, f, c, p: f[3].update(timestamp_us=f[3]["timestamp_us"]+1000000),
            lambda h, f, c, p: h[0]["frame_ids"].reverse(),
            lambda h, f, c, p: f[2].update(index=15),
            lambda h, f, c, p: f[1].update(session_id="other"),
            lambda h, f, c, p: f[1].update(ego_dynamic_state=[float("nan"), 0, 0, 0]),
            lambda h, f, c, p: f[1].update(future_tracks=[]),
            lambda h, f, c, p: h[0].update(score=1),
            lambda h, f, c, p: f[0]["camera_paths"].__setitem__(0, "../CAM_L0/x.jpg"),
            lambda h, f, c, p: c.pop(),
            lambda h, f, c, p: p.pop(),
            lambda h, f, c, p: h[0].update(session_id="foreign"),
            lambda h, f, c, p: f[10].update(driving_command=[0, 0, 0, 1]),
        ]
        for change in changes:
            data = synthetic()
            change(*data)
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                g.projection(*data, expected=None)
        with self.assertRaisesRegex(ValueError, "counts"):
            g.projection(*synthetic())

    def test_input_context_only_opens_pinned_causal_files(self):
        data = synthetic()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            files = {}
            for name, rows in zip(("bank_history", "bank_frames", "bank_cameras"), data[:3]):
                path = root / ("inputs/a7/" + name + ".jsonl")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"".join(g.canonical(r)+b"\n" for r in rows))
                files[path.relative_to(root).as_posix()] = dict(size=path.stat().st_size,
                                                              sha256=g.digest(path))
            for r in data[2]:
                files["inputs/photos/"+r["path"]] = dict(size=r["size"], sha256=r["sha256"])
            path = root / "control/assignment.json"
            path.parent.mkdir()
            g.save(path, dict(pool=data[3]))
            files["control/assignment.json"] = dict(size=path.stat().st_size, sha256=g.digest(path))
            actual_open, opened = Path.open, []

            def guarded_open(path, *args, **kwargs):
                name = str(path)
                self.assertFalse(any(s in name for s in ("offline_only", "query", "scores", "per_episode")))
                opened.append(path.relative_to(root).as_posix())
                return actual_open(path, *args, **kwargs)

            # Existing A8 provenance helper is independently tested by test_a9_gpu_replay.
            with patch.object(g.gpu, "input_context", return_value=dict(files=files)), patch.object(
                    Path, "open", guarded_open):
                view = g.input_context(root, expected=(4, 44, 132))
            self.assertEqual(len(view["centers"]), 4)
            self.assertEqual(set(opened), {"control/assignment.json"} |
                             {"inputs/a7/"+n+".jsonl" for n in ("bank_history", "bank_frames", "bank_cameras")})
            (root / "inputs/a7/bank_history.jsonl").write_bytes(b"corrupt")
            with patch.object(g.gpu, "input_context", return_value=dict(files=files)):
                with self.assertRaisesRegex(ValueError, "Changed package"):
                    g.input_context(root, expected=(4, 44, 132))


class BlockTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.view = g.projection(*synthetic(), expected=None)
        self.centers = self.view["centers"]
        self.pairs = g.eligible_pairs(self.centers)
        self.maps = torch.randn(44, 3, 2, 4)
        self.features = spatial_rows(self.maps).reshape(self.maps.shape).numpy()

    def test_blocks_equal_direct_and_cpu_reweight(self):
        expected = []
        for a, b in self.pairs:
            left = self.maps[self.centers[a]["frame_rows"]]
            right = self.maps[self.centers[b]["frame_rows"]]
            # Independent direct local-cosine formula before spatial averaging.
            value = torch.nn.functional.cosine_similarity(left, right, dim=1, eps=1e-8).mean((1, 2))
            expected.append(value)
        direct = torch.stack(expected)
        for size in (1, 3, 8, 64):
            with self.subTest(block_size=size):
                blocked = g.blocked_cosines(self.features, self.centers, self.pairs, size, "cpu")
                torch.testing.assert_close(torch.from_numpy(blocked), direct, rtol=2e-6, atol=2e-7)
                q = torch.zeros(11, 4)
                donors = torch.ones(len(blocked), 11, 4)
                for weighting in ("uniform", "linear"):
                    a = aligned_scores(torch.from_numpy(blocked), q, donors, 2., 3., weighting)
                    b = aligned_scores(direct, q, donors, 2., 3., weighting)
                    torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-7)

    def test_position_identity_negative_zero_and_time(self):
        centers = [dict(token=str(i), prefix=str(i), command="forward",
                        frame_rows=list(range(i*11, (i+1)*11))) for i in range(4)]
        x = torch.zeros(11, 2, 1, 2)
        x[:, 0, 0, 0] = 2
        x[:, 1, 0, 1] = 3
        maps = torch.cat((x, x*3, x.flip(-1), -x))
        f = spatial_rows(maps).reshape(maps.shape).numpy()
        scores = g.blocked_cosines(f, centers, [(0, 1), (0, 2), (0, 3)], 3, "cpu")
        np.testing.assert_allclose(scores, np.array([[1.]*11, [0.]*11, [-1.]*11]), atol=2e-7)
        f[:] = 0
        self.assertTrue((g.blocked_cosines(f, centers, [(0, 1)], 3, "cpu") == 0).all())
        # Reverse a donor's time order: the algorithm does not shift/search for matches.
        direct = g.blocked_cosines(self.features, self.centers, self.pairs, 7, "cpu")
        centers = copy.deepcopy(self.centers)
        centers[2]["frame_rows"].reverse()
        shifted = g.blocked_cosines(self.features, centers, self.pairs, 7, "cpu")
        self.assertFalse(np.allclose(direct, shifted))

    def test_repeat_and_mmap_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "features.npy"
            np.save(path, self.features, allow_pickle=False)
            mapped = np.load(path, mmap_mode="r", allow_pickle=False)
            a = g.blocked_cosines(mapped, self.centers, self.pairs, 7, "cpu")
            b = g.blocked_cosines(mapped, self.centers, self.pairs, 7, "cpu")
            self.assertTrue(np.array_equal(a, b))
            self.assertFalse(mapped.flags.writeable)
            del mapped

    def test_empty_invalid_and_nonfinite(self):
        self.assertEqual(g.blocked_cosines(self.features, self.centers, [], 4, "cpu").shape, (0, 11))
        for size in (0, 1025):
            with self.assertRaises(ValueError):
                g.block_plan(self.centers, self.pairs, size)
        for pairs in ([(0, 1)], [(0, 3)], [(2, 0)], [(0, 2), (0, 2)], [(0, 99)]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                g.block_plan(self.centers, pairs, 4)
        features = self.features.copy()
        features[0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            g.blocked_cosines(features, self.centers, self.pairs, 4, "cpu")

    def test_normalization_gradient_is_finite_but_stage_detaches(self):
        x = self.maps.clone().requires_grad_()
        rows = spatial_rows(x)
        rows.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad():
            self.assertFalse(spatial_rows(x).requires_grad)


class ArtifactTest(unittest.TestCase):
    def artifact(self, out):
        view = g.projection(*synthetic(), expected=None)
        g.save(out / "observations.json", {k: view[k] for k in ("centers", "frames")})
        for name in ("execution", "resources", "features_runtime", "cosines_runtime"):
            g.save(out / (name+".json"), {})
        (out / "arrays").mkdir()
        maps = torch.randn(len(view["frames"]), 3, 2, 4)
        f = spatial_rows(maps).reshape(maps.shape).numpy()
        pairs = np.array(g.eligible_pairs(view["centers"]), dtype=np.int64)
        v = g.blocked_cosines(f, view["centers"], pairs, 5, "cpu")
        for name, array in (("features", f), ("pairs", pairs), ("cosines", v)):
            np.save(out / ("arrays/"+name+".npy"), array, allow_pickle=False)
        artifacts = {p.relative_to(out).as_posix(): dict(sha256=g.digest(p), size=p.stat().st_size)
                     for p in out.rglob("*") if p.is_file()}
        manifest = dict(schema=g.SCHEMA, scope=g.SCOPE, query_authorized=False, artifacts=artifacts,
                        feature_shape=list(f.shape), pair_count=len(pairs))
        g.save(out / "manifest.json", manifest)
        marker = dict(status="PASS", schema=g.SCHEMA, scope=g.SCOPE, query_authorized=False,
                      manifest_sha256=g.digest(out / "manifest.json"))
        g.save(out / "verified.json", marker)
        return manifest, g.digest(out / "verified.json")

    def test_readonly_cache_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            manifest, pin = self.artifact(out)
            loaded, metadata, arrays = g.load_cache(out, pin)
            self.assertEqual(loaded, manifest)
            self.assertFalse(arrays["features"].flags.writeable)
            a = g.center_inputs(metadata, arrays, metadata["centers"][0]["token"])
            b = g.center_inputs(metadata, arrays, metadata["centers"][2]["token"])
            self.assertEqual(len(a["donor_tokens"]), 1)
            self.assertEqual(len(b["donor_tokens"]), 2)
            self.assertTrue(np.array_equal(a["visual"][0], b["visual"][0]))
            self.assertTrue(np.array_equal(a["query_ego"], b["donor_ego"][0]))
            empty = g.center_inputs(metadata, arrays, metadata["centers"][3]["token"])
            self.assertEqual(empty["visual"].shape, (0, 11))
            self.assertEqual(empty["donor_ego"].shape, (0, 11, 4))
            del arrays
            with self.assertRaisesRegex(ValueError, "Unpinned"):
                g.load_cache(out, "0"*64)
            with (out / "arrays/cosines.npy").open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaisesRegex(ValueError, "corruption"):
                g.load_cache(out, pin)

    def test_missing_marker_and_manifest_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            _, pin = self.artifact(out)
            (out / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Manifest corruption"):
                g.load_cache(out, pin)
            (out / "verified.json").unlink()
            with self.assertRaises(ValueError):
                g.load_cache(out, pin)

    def test_eligibility_checked_even_with_updated_payload_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            manifest, _ = self.artifact(out)
            path = out / "arrays/pairs.npy"
            p = np.load(path, allow_pickle=False)
            p[0] = [0, 1]  # same prefix, different log: MUST NOT be accepted
            np.save(path, p, allow_pickle=False)
            manifest["artifacts"]["arrays/pairs.npy"] = dict(sha256=g.digest(path), size=path.stat().st_size)
            with self.assertRaisesRegex(ValueError, "eligibility"):
                g.verify_payload(out, manifest)


class GuardTest(unittest.TestCase):
    def test_budget_and_allocation(self):
        values = (9652, (512, 16, 64), 320000, 256)
        result = g.budget(*values, 40*2**30, 30*2**30, 48*2**30)
        self.assertEqual(result["feature_bytes"], 9652*2**21)
        for disk, gpu, ram in ((2**30, 30*2**30, 48*2**30),
                               (40*2**30, 2**30, 48*2**30),
                               (40*2**30, 30*2**30, 8*2**30)):
            with self.assertRaises(ValueError):
                g.budget(*values, disk, gpu, ram)
        env = dict(SLURM_JOB_ID="1", SLURM_NNODES="1", SLURM_NTASKS="1",
                   SLURM_CPUS_PER_TASK="4", SLURM_MEM_PER_NODE="49152",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        g.allocation(env, "compute", (3, 9))
        for update in (dict(SLURM_NNODES="2"), dict(SLURM_CPUS_PER_TASK="65"),
                       dict(SLURM_JOB_ID=""), dict(OMP_NUM_THREADS="64")):
            with self.assertRaises(ValueError):
                g.allocation(dict(env, **update), "compute", (3, 9))
        with self.assertRaises(ValueError):
            g.allocation(env, "slurm-master01", (3, 9))
        with self.assertRaises(ValueError):
            g.allocation(env, "compute", (3, 13))


class EntryTest(unittest.TestCase):
    def test_run_marker_last_and_failure_has_no_marker(self):
        from contextlib import ExitStack
        view = g.projection(*synthetic(), expected=None)
        context = dict(view, request=dict(environment=dict(observed=dict(packages={}))), files={})

        def fake_extract(out, context, expected, block_size):
            (out / "arrays").mkdir()
            maps = torch.randn(len(view["frames"]), 3, 2, 4)
            f = spatial_rows(maps).reshape(maps.shape).numpy()
            pairs = np.array(g.eligible_pairs(view["centers"]), dtype=np.int64)
            scores = g.blocked_cosines(f, view["centers"], pairs, block_size, "cpu")
            for name, array in (("features", f), ("pairs", pairs), ("cosines", scores)):
                np.save(out / ("arrays/"+name+".npy"), array, allow_pickle=False)
            for name in ("resources", "features_runtime", "cosines_runtime"):
                g.save(out / (name+".json"), {})

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder).resolve()
            stack.enter_context(patch.object(g, "BASE", root))
            stack.enter_context(patch.object(g, "allocation"))
            # POSIX ownership/permission guard cannot be exercised on Windows.
            if os.name == "nt":
                stack.enter_context(patch.object(g, "output_guard"))
            stack.enter_context(patch.object(g, "source_identity", return_value=dict(revision="synthetic", dirty=False)))
            stack.enter_context(patch.object(g, "input_context", return_value=context))
            stack.enter_context(patch.object(g.gpu, "runtime_pins", return_value={}))
            stack.enter_context(patch.object(g.gpu, "photo_pins"))
            stack.enter_context(patch.object(g.gpu.cpu, "loaded_sources"))
            stack.enter_context(patch.object(g.os, "getuid", return_value=0, create=True))
            stack.enter_context(patch.dict(os.environ, SLURM_JOB_ID="synthetic"))
            stack.enter_context(patch.dict(sys.modules, resource=SimpleNamespace(
                RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=123))))
            out = root / "h1-spatial-success"
            out.mkdir(mode=0o700)
            real_link = os.link

            def last_link(src, dst):
                self.assertEqual(dst, out / "verified.json")
                self.assertTrue((out / "manifest.json").exists())
                g.verify_payload(out, g.decode((out / "manifest.json").read_bytes()))
                real_link(src, dst)

            with patch.object(g, "extraction", side_effect=fake_extract), patch.object(os, "link", last_link):
                g.run(out, 5)
            manifest, _, arrays = g.load_cache(out, g.digest(out / "verified.json"))
            self.assertEqual(manifest["exit_status"], 0)
            del arrays
            self.assertFalse((out / "failure.json").exists())
            out = root / "h1-spatial-fail"
            out.mkdir(mode=0o700)
            with patch.object(g, "extraction", side_effect=ValueError("injected")):
                with self.assertRaisesRegex(ValueError, "injected"):
                    g.run(out, 5)
            self.assertFalse((out / "verified.json").exists())
            self.assertEqual(g.decode((out / "failure.json").read_bytes())["exit_status"], 1)


class ExtractionTest(unittest.TestCase):
    def test_actual_extraction_orchestration_on_cpu_synthetic_backbone(self):
        """Real FP32 normalization/disk/block path, fake teacher and CUDA boundary."""
        from contextlib import ExitStack
        view = g.projection(*synthetic(), expected=None)
        calls = []
        test = self
        config = SimpleNamespace(
            backbone_type="resnet34", training=False, only_ori_input=True,
            n_camera=3, camera_width=2048, camera_height=512,
            inference=SimpleNamespace(model="teacher", save_pickle=False, export_candidates=False,
                use_first_stage_traj_in_infer=False, protocol="navsim_v2"),
            refinement=SimpleNamespace(use_multi_stage=True, num_refinement_stage=1, topks="256"))

        class Teacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._config = config
                self._trajectory_head = SimpleNamespace(vocab=torch.zeros(1))
                self.eval()

            def _backbone(self, image, **kwargs):
                test.assertFalse(torch.is_grad_enabled())
                calls.append(image[0, 0, 0, 0].item())
                # Spatially varying nonzero patch vectors.
                base = torch.arange(512*16*64, dtype=torch.float32).reshape(1, 512, 16, 64)
                return base + image[0, 0, 0, 0]

            def forward(self, features):
                return dict(patch_token=self._backbone(features["camera_feature"][0]))

        teacher = Teacher()
        observed_tokens = []

        def observation(frame, sensors, transform, device):
            observed_tokens.append(frame["token"])
            image = torch.ones(1, 3, 512, 2048) * (int(frame["token"], 16)+1)
            return image, torch.zeros(8)

        replay = SimpleNamespace(load_teacher=lambda *args: (teacher, None), observation=observation)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            out = Path(folder).resolve()
            checkpoint = out / "checkpoint"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            stage = out / "stage"
            stage.mkdir()
            stack.enter_context(patch.dict(sys.modules, replay_temporal=replay,
                                            cv2=SimpleNamespace(setNumThreads=lambda _: None)))
            stack.enter_context(patch.object(g.gpu, "CHECKPOINT", checkpoint))
            stack.enter_context(patch.object(g.gpu, "gpu_gate", return_value=dict(
                name="synthetic-boundary-not-A100", total_memory_bytes=40*2**30)))
            stack.enter_context(patch.object(g.a8, "vocab_digest", return_value=g.a8.TEACHER_SHA))
            stack.enter_context(patch.object(g.gpu, "photo_pins"))
            stack.enter_context(patch.object(g.gpu.cpu, "loaded_sources", return_value={}))
            stack.enter_context(patch.dict(os.environ, SLURM_MEM_PER_NODE="49152"))
            original_device = torch.device
            stack.enter_context(patch.object(torch, "device", side_effect=lambda *a: original_device("cpu")))
            for name, value in (("reset_peak_memory_stats", None), ("empty_cache", None),
                                ("max_memory_allocated", 0), ("mem_get_info", (40*2**30, 40*2**30))):
                stack.enter_context(patch.object(torch.cuda, name, return_value=value))
            g.extraction(stage, view, {}, 8)
            self.assertEqual(observed_tokens, [r["token"] for r in view["frames"]])
            self.assertEqual(len(set(observed_tokens)), len(observed_tokens))
            self.assertEqual(len(calls), len(observed_tokens)+1)  # one full teacher parity
            info = g.decode((stage / "features_runtime.json").read_bytes())
            self.assertTrue(info["backbone_patch_token_equal"])
            self.assertEqual(info["forwards"], len(view["frames"]))
            f = np.load(stage / "arrays/features.npy", mmap_mode="r", allow_pickle=False)
            self.assertEqual(f.shape, (44, 512, 16, 64))
            v = np.load(stage / "arrays/cosines.npy", allow_pickle=False)
            self.assertEqual(v.shape, (2, 11))
            for row, (i, j) in enumerate(g.eligible_pairs(view["centers"])):
                a = torch.from_numpy(np.array(f[view["centers"][i]["frame_rows"]], copy=True)).flatten(1)
                b = torch.from_numpy(np.array(f[view["centers"][j]["frame_rows"]], copy=True)).flatten(1)
                direct = (a*b).sum(1).numpy()
                np.testing.assert_allclose(v[row], direct, rtol=2e-6, atol=2e-7)
            del f


if __name__ == "__main__":
    unittest.main()
