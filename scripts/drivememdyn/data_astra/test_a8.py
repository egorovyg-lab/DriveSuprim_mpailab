"""Synthetic engineering evidence only. No Docker, GPU, actual logs/maps/model/scorer."""
import ast
import copy
import io
import json
import os
import pickle
import sys
import tarfile
import tempfile
import types
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import a8_contract as contract
import a8_run as host
import a8_runtime as runtime
from catalog_tables import canonical, sha


def pool(token):
    plans = [[[float(i), float(t), 0.] for t in range(40)] for i in range(256)]
    return dict(token=token, candidate_ids=list(range(256)), trajectories=plans,
                selected_local=7, baseline_id=7, selection_scores=[1. if i == 7 else 0. for i in range(256)],
                final_traj=plans[7], logits={}, use_imi=True)


def row(key):
    result = dict.fromkeys(contract.METRICS, 1.)
    result["pdm_score"] = 0.25 if key == 7 else (0.75 if key == 8 else 1.)
    if key not in (7, 8):
        result[contract.SAFETY[0]] = 0.5
    return result


def projection(token, n):
    log = "2021.01.01.00.00.00_veh-%d_00000_00100" % n
    sid = log.rsplit("_", 2)[0]
    frames = []
    for i in range(11):
        key = token if i == 10 else "%016x" % (n*100+i)
        frames.append(dict(token=key, log_name=log, session_id=sid, index=i,
                           timestamp_us=i*500000, map_name="map",
                           driving_command=[0., 1., 0., 0.], ego_dynamic_state=[float(i), 0., 0., 0.],
                           camera_paths=[log + "/" + c + "/" + str(i) + ".jpg"
                                         for c in ("CAM_L0", "CAM_F0", "CAM_R0")]))
    return dict(point=dict(token=token, log=log, prefix=sid, index=10, time_us=5000000,
                           cell="map/forward"),
                history=dict(token=token, log_name=log, session_id=sid, timestamp_us=5000000,
                             frame_ids=[f["token"] for f in frames]), frames=frames)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.pool = pool(sorted(contract.TOKENS)[0])
        self.forward = {i: row(i) for i in self.pool["candidate_ids"]}
        self.reverse = dict(reversed(list(self.forward.items())))

    def test_positive_saved_4x256_and_regret(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for token in sorted(contract.TOKENS):
                p = dict(self.pool, token=token)
                result = contract.assemble(p, self.forward, self.reverse, row(7))
                self.assertEqual(result["oracle"]["regret"], 0.75)
                self.assertEqual(result["constrained_oracle"]["regret"], 0.5)
                episode = dict(p, **result, scope="engineering_smoke_not_scientific_protocol",
                               query_authorized=False)
                path = root / (token + ".json")
                contract.save(path, episode)
                contract.verify_episode(contract.read_json(path), p, self.forward, self.reverse, row(7))
                with self.assertRaises(FileExistsError):
                    contract.save(path, episode)

    def test_no_safety_tolerance(self):
        self.forward[8][contract.SAFETY[0]] = 1 - 1e-12
        result = contract.assemble(self.pool, self.forward, self.forward, row(7))
        self.assertEqual(result["constrained_oracle"]["regret"], 0)

    def test_strict_absolute_repeat(self):
        self.reverse = copy.deepcopy(self.forward)
        self.reverse[8]["pdm_score"] += 9e-9
        contract.assemble(self.pool, self.forward, self.reverse, row(7))
        self.reverse[8]["pdm_score"] += 2e-9
        with self.assertRaisesRegex(ValueError, "mismatch"):
            contract.assemble(self.pool, self.forward, self.reverse, row(7))

    def test_missing_extra_rank_and_invalid_metrics(self):
        for mode in ("missing", "extra", "rank", "nan", "bool", "outside"):
            reverse = copy.deepcopy(self.reverse)
            if mode == "missing":
                del reverse[8]
            elif mode == "extra":
                reverse[999] = row(8)
            elif mode == "rank":
                reverse[7], reverse[8] = reverse[8], reverse[7]
            else:
                reverse[8]["pdm_score"] = {"nan": float("nan"), "bool": True, "outside": 1.1}[mode]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                contract.assemble(self.pool, self.forward, reverse, row(7))

    def test_pool_and_saved_corruption(self):
        for mode in ("duplicate", "negative", "shape", "nan", "final", "selection", "token"):
            p = copy.deepcopy(self.pool)
            if mode == "duplicate":
                p["candidate_ids"][0] = 7
            elif mode == "negative":
                p["candidate_ids"][0] = -1
            elif mode == "shape":
                p["trajectories"][0].pop()
            elif mode == "nan":
                p["trajectories"][0][0][0] = float("nan")
            elif mode == "final":
                p["final_traj"] = p["trajectories"][0]
            elif mode == "selection":
                p["selected_local"] = 0
            else:
                p["token"] = "unauthorized"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                contract.pool_check(p, self.pool["token"])
        result = contract.assemble(self.pool, self.forward, self.reverse, row(7))
        episode = dict(self.pool, **result, scope="engineering_smoke_not_scientific_protocol",
                       query_authorized=False)
        episode["constrained_oracle"]["regret"] = 0.7
        with self.assertRaisesRegex(ValueError, "Saved"):
            contract.verify_episode(episode, self.pool, self.forward, self.reverse, row(7))

    def test_gpu_zero_uuid_memory_process_and_no_fallback(self):
        good = "0, GPU-1234-abcd, NVIDIA GeForce GTX 1080, 8119, 8000\n"
        other = "1, GPU-5678-abcd, NVIDIA GeForce GTX 1080, 8119, 8000"
        self.assertEqual(contract.gpu_identity(good+other, "GPU-5678-abcd, 123")["index"], 0)
        cases = [(other, ""), (good.replace("8000", "7400"), ""),
                 (good.replace("1080", "1080 Ti"), ""), (good, "GPU-1234-abcd, 1"),
                 (good.replace("8119", "16384"), ""), (good, "unknown")]
        for devices, processes in cases:
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                contract.gpu_identity(devices, processes)
        with self.assertRaisesRegex(ValueError, "UUID"):
            contract.gpu_identity(good, "", "GPU-ffff")

    def test_causal_input_allowlist_and_camera_substitution(self):
        episode = projection(sorted(contract.TOKENS)[0], 1)
        observations = runtime.causal_frames(episode)
        self.assertEqual(observations[-1]["ego_dynamic_state"][0], 10)
        self.assertNotIn("anns", observations[-1])
        for mode in ("future", "camera", "path", "gap", "session"):
            broken = copy.deepcopy(episode)
            if mode == "future":
                broken["frames"][0]["future_tracks"] = []
            elif mode == "camera":
                broken["frames"][0]["camera_paths"][0] = broken["frames"][0]["camera_paths"][1]
            elif mode == "path":
                broken["frames"][0]["camera_paths"][0] = "../CAM_L0/1.jpg"
            elif mode == "gap":
                broken["frames"][5]["timestamp_us"] += 100000
            else:
                broken["frames"][0]["session_id"] = "protected"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runtime.causal_frames(broken)

    def test_duplicate_json_and_python39_syntax(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "bad.json"
            path.write_text('{"a":1,"a":2}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                contract.read_json(path)
        for path in Path(__file__).parent.glob("a8_*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))


class PhotoPreparation(unittest.TestCase):
    def fixture(self, root, constant=False, wrong_hash=False):
        import numpy as np
        from PIL import Image
        pixels = np.zeros((1080, 1920, 3), dtype=np.uint8)
        if not constant:
            pixels[:, :960, 0] = 192
            pixels[:, 960:, 1] = 64
        image = io.BytesIO()
        Image.fromarray(pixels).save(image, format="JPEG")
        raw = image.getvalue()
        name = "openscene_sensor_trainval_camera_0.tgz"
        dest = root / "drivemem_data/.downloads/drivemem_camera"
        dest.mkdir(parents=True)
        camera = dict(path="log/CAM_L0/image.jpg", archive=name,
                      member="openscene-v1.1/sensor_blobs/trainval/log/CAM_L0/image.jpg",
                      size=len(raw), sha256="0"*64 if wrong_hash else sha(raw))
        with tarfile.open(dest / name, "w:gz") as archive:
            info = tarfile.TarInfo(camera["member"])
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
        stat = (dest / name).stat()
        return dict(cameras={camera["path"]: camera},
                    archives={name: dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)})

    def test_positive_and_sha_zero_gates(self):
        for mode in ("positive", "zero", "sha"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                out = root / "out"
                out.mkdir()
                request = self.fixture(root, mode == "zero", mode == "sha")
                with patch.object(runtime, "EXP", root), redirect_stdout(io.StringIO()):
                    if mode == "positive":
                        runtime.prepare(out, request)
                        self.assertEqual(len(contract.read_json(out / "photos.json")), 1)
                        with self.assertRaises(FileExistsError):
                            runtime.prepare(out, request)
                    else:
                        with self.assertRaises(ValueError):
                            runtime.prepare(out, request)
                        self.assertFalse((out / "photos.json").exists())


def fake_packages():
    modules = {}
    names = ["nuplan.planning.simulation.trajectory.trajectory_sampling",
             "navsim.common.dataclasses", "navsim.planning.metric_caching.metric_cache_processor",
             "navsim.planning.scenario_builder.navsim_scenario", "navsim.evaluate.pdm_score",
             "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer",
             "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator",
             "navsim.traffic_agents_policies.log_replay_traffic_agents"]
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts)+1):
            key = ".".join(parts[:i])
            if key not in modules:
                modules[key] = types.ModuleType(key)
                modules[key].__path__ = []
            if i > 1:
                setattr(modules[".".join(parts[:i-1])], parts[i-1], modules[key])
    modules[names[0]].TrajectorySampling = lambda **kwargs: kwargs
    return modules


class ScoringPipeline(unittest.TestCase):
    def test_full_four_episode_transport_and_reverse(self):
        import cache_smoke
        # Use the actual write_episode implementation; scorer/cache builders are explicit fakes.
        from navsim.agents.drivememdyn import error_bank
        import yaml
        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            root = Path(name)
            out = root / "run"
            out.mkdir()
            (out / "exports").mkdir()
            episodes = [projection(t, n) for n, t in enumerate(sorted(contract.TOKENS), 1)]
            request = dict(episodes=episodes, environment=dict(logs={}))
            exports = {}
            for episode in episodes:
                token, log = episode["point"]["token"], episode["point"]["log"]
                exports[token] = contract.save(out / "exports" / (token+".json"), pool(token))
                raw = pickle.dumps([dict(token="history")]*10+[dict(token=token, log_name=log)])
                path = root / "drivemem_data/navsim_logs/trainval" / (log+".pkl")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                request["environment"]["logs"][log] = sha(raw)
            contract.save(out / "exports.json", exports)
            contract.save(out / "inference.json", dict(synthetic=True))
            configs = root / "navsim/planning/script/config"
            for relative, value in {
                "common/default_common.yaml": dict(proposal_sampling=dict(num_poses=40, interval_length=0.1)),
                "pdm_scoring/scorer/pdm_scorer.yaml": dict(config=dict(human_penalty_filter=True,
                    progress_weight=5., ttc_weight=5., lane_keeping_weight=2.,
                    history_comfort_weight=2., two_frame_extended_comfort_weight=2.))}.items():
                path = configs / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(value))
            calls = []

            def build(out, sampling, row, raw, expected_index):
                self.assertEqual(expected_index, 10)
                path = out / "offline_only" / row["token"] / "metric_cache.pkl"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"synthetic immutable cache")
                return None, types.SimpleNamespace(file_path=path), path.read_bytes(), 0.1, 0.2

            def probe(data, sampling, config, poses):
                self.assertEqual(data, b"synthetic immutable cache")
                self.assertIs(config["human_penalty_filter"], True)
                key = int(poses[0][0])
                calls.append(key)
                return [row(key)[k] for k in contract.METRICS], None

            stack.enter_context(patch.dict(sys.modules, dict(fake_packages(), error_bank=error_bank)))
            stack.enter_context(patch.multiple(runtime, ROOT=root, EXP=root))
            stack.enter_context(patch.object(runtime, "loaded_sources", return_value={}))
            stack.enter_context(patch.object(cache_smoke, "build_one", side_effect=build))
            stack.enter_context(patch.object(cache_smoke, "probe", side_effect=probe))
            stack.enter_context(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            runtime.score(out, request)
            self.assertEqual(len(calls), 2056)
            expected = [7] + list(range(256)) + list(range(255, -1, -1)) + [7]
            for i in range(4):
                self.assertEqual(calls[i*514:(i+1)*514], expected)
            self.assertEqual(contract.read_json(out / "score_complete.json")["links"], 1024)
            for token in contract.TOKENS:
                saved = contract.read_json(out / "episodes" / (token+".json"))
                self.assertEqual(saved["constrained_oracle"]["regret"], 0.5)


class InferencePipeline(unittest.TestCase):
    def test_projection_teacher_lists_export_and_no_offline_reads(self):
        import numpy as np
        import torch
        from PIL import Image
        from scripts.drivememdyn import replay_temporal as replay
        from navsim.agents.drivememdyn import error_bank

        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            root = Path(name)
            (root / "traj_final").mkdir()
            vocab_array = np.arange(8192, dtype=np.float32)[:, None, None] * np.ones((1, 40, 3), dtype=np.float32)
            np.save(root / "traj_final/test_8192_kmeans.npy", vocab_array)
            student = torch.tensor(vocab_array)
            vocab_array[7, 0, 0] += 0.0005
            pin = sha(vocab_array.tobytes())
            stack.enter_context(patch.object(runtime, "TEACHER_SHA", pin))
            stack.enter_context(patch.object(runtime, "STUDENT_SHA", sha(student.numpy().tobytes())))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                runtime.vocab_digest(student, pin)
            out = root / "run"
            out.mkdir()
            episodes = [projection(t, n) for n, t in enumerate(sorted(contract.TOKENS), 1)]
            cameras = {}
            pixels = np.zeros((1080, 1920, 3), dtype=np.uint8)
            pixels[:, :960, 0] = 192
            pixels[:, 960:, 1] = 64
            stream = io.BytesIO()
            Image.fromarray(pixels).save(stream, format="JPEG")
            raw = stream.getvalue()
            for episode in episodes:
                for frame in episode["frames"]:
                    for path in frame["camera_paths"]:
                        target = out / "photos" / path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(raw)
                        cameras[path] = dict(sha256=sha(raw))
            contract.save(out / "photos.json", {p: r["sha256"] for p, r in cameras.items()})
            request = dict(episodes=episodes, cameras=cameras, gpu=dict(uuid="GPU-1234"))
            cfg = types.SimpleNamespace(
                inference=types.SimpleNamespace(save_pickle=False, model="teacher",
                    use_first_stage_traj_in_infer=False, protocol="navsim_v2", export_candidates=False),
                training=False, only_ori_input=True, n_camera=3, camera_width=2048, camera_height=512,
                refinement=types.SimpleNamespace(use_multi_stage=True, num_refinement_stage=1,
                    topks="256", use_imi_learning_in_refinement=True))
            calls = []

            class Teacher(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self._config = cfg
                    self.vocab = torch.nn.Parameter(torch.tensor(vocab_array), requires_grad=False)
                    self._trajectory_head = types.SimpleNamespace(vocab=self.vocab)
                    self.eval()

                def forward(self, features):
                    self_test.assertFalse(torch.is_grad_enabled())
                    images, statuses = features["camera_feature"], features["status_feature"]
                    self_test.assertEqual(statuses[0][0, 4], 10)
                    if len(images) > 1:
                        self_test.assertEqual(len(images), 11)
                        self_test.assertEqual(statuses[-1][0, 4], 0)
                    calls.append(len(images))
                    ids = torch.arange(256)[None]
                    heads = {k: torch.zeros(1, 256) for k in (*error_bank.COMPONENTS, "imi")}
                    heads["ego_progress"][0, 7] = 2.
                    stage = dict(indices_absolute=ids, trajs=self.vocab[ids], layer_results=[heads])
                    return dict(trajectory_vocab=self.vocab, refinement=[stage], final_traj=self.vocab[[7]])

            self_test = self
            teacher = Teacher()

            def transform(array):
                return torch.tensor(np.array(array).transpose(2, 0, 1), dtype=torch.float32)/255

            config_module = types.ModuleType("navsim.agents.drivesuprim.drivesuprim_config")
            config_module.InferConfig = lambda: types.SimpleNamespace(export_candidates=False)
            stack.enter_context(patch.dict(sys.modules, {"replay_temporal": replay, "error_bank": error_bank,
                "navsim.agents.drivesuprim.drivesuprim_config": config_module}))
            stack.enter_context(patch.object(runtime, "ROOT", root))
            stack.enter_context(patch.object(runtime, "loaded_sources", return_value={}))
            stack.enter_context(patch.object(runtime, "gpu_gate", return_value=request["gpu"]))
            stack.enter_context(patch.object(replay, "load_teacher", return_value=(teacher, transform)))
            original_device = torch.device
            stack.enter_context(patch.object(torch, "device", side_effect=lambda *a: original_device("cpu")))
            for method, value in (("device_count", 1), ("reset_peak_memory_stats", None),
                                  ("synchronize", None), ("max_memory_allocated", 0)):
                stack.enter_context(patch.object(torch.cuda, method, return_value=value))
            # There are deliberately no raw source logs or offline caches in this fixture.
            stack.enter_context(redirect_stdout(io.StringIO()))
            state = {runtime.TEACHER_KEY: teacher.vocab,
                     runtime.TEACHER_KEY.replace(".teacher.", ".student."): student}
            with patch.object(torch, "load", return_value={"state_dict": state}), \
                    patch.object(torch.cuda, "is_available", return_value=True):
                runtime.check(out, request)
            self.assertEqual(contract.read_json(out / "check.json")["teacher_sha256"], pin)
            runtime.infer(out, request)
            self.assertEqual(contract.read_json(out / "inference.json")["vocabulary_sha256"], pin)
            self.assertEqual(calls, [11, 1]*4)
            self.assertEqual(set(contract.read_json(out / "exports.json")), contract.TOKENS)
            for token in contract.TOKENS:
                exported = contract.read_json(out / "exports" / (token+".json"))
                contract.pool_check(exported, token)
                self.assertEqual(exported["baseline_id"], 7)
                self.assertTrue(exported["teacher_final_traj_parity"])
            self.assertFalse((out / "offline_only").exists())
            blocked = root / "blocked"
            blocked.mkdir()
            cfg.inference.export_candidates = True
            with self.assertRaisesRegex(ValueError, "configuration"):
                runtime.infer(blocked, request)
            self.assertTrue(cfg.inference.export_candidates)  # never conceal the mismatch by assigning False
            self.assertFalse((blocked / "exports").exists())
            self.assertEqual(calls, [11, 1]*4)


class RuntimeProtection(unittest.TestCase):
    def test_imported_navsim_wrong_path_or_hash_stops(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "navsim/test.py"
            source.parent.mkdir()
            source.write_text("# synthetic\n")
            fake = types.ModuleType("navsim.synthetic_probe")
            fake.__file__ = str(source)
            request = dict(expected={"navsim/test.py": sha(source.read_bytes())}, run_dir=str(root))
            with patch.object(runtime, "ROOT", root), patch.dict(sys.modules, {fake.__name__: fake}):
                # Limit inspection to the intentionally synthetic module.
                with patch.object(runtime, "sys", types.SimpleNamespace(modules={fake.__name__: fake})):
                    self.assertIn(fake.__name__, runtime.loaded_sources(request))
                    request["expected"]["navsim/test.py"] = "0"*64
                    with self.assertRaisesRegex(ValueError, "mismatched"):
                        runtime.loaded_sources(request)
                    fake.__file__ = str(root / "outside.py")
                    (root / "outside.py").write_text("# wrong path")
                    with self.assertRaisesRegex(ValueError, "outside"):
                        runtime.loaded_sources(request)


class HostEntry(unittest.TestCase):
    def test_guard_before_files_or_docker(self):
        with patch.object(sys, "argv", ["a8_run.py"]), \
             patch.object(host.socket, "gethostname", return_value="not-astra"), \
             patch.object(host, "frozen_inputs") as load, \
             patch.object(host.subprocess, "run") as docker:
            with self.assertRaisesRegex(ValueError, "egorov@astra"):
                host.main()
            load.assert_not_called()
            docker.assert_not_called()

    def test_normal_entry_and_fail_closed_transport(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as name, ExitStack() as stack:
                root = Path(name).resolve()
                pinfile = root / "pin.json"
                pinfile.write_bytes(b"synthetic historical input")
                request = dict(environment=dict(image="sha256:synthetic"), gpu={}, a7_pins={})
                inputs = dict(hashes={str(pinfile): sha(pinfile.read_bytes())})
                phases = []

                def git(*args):
                    if args == ("branch", "--show-current"):
                        return "DriveMemDyn-DataAstra"
                    if args == ("status", "--porcelain"):
                        return ""
                    if args == ("rev-parse", "HEAD"):
                        return host.BASE_REVISION
                    raise AssertionError(args)

                def output(args):
                    if args[-2] == "{{.State.Running}}":
                        return "true"
                    if args[-2] == "{{.Image}}":
                        return "sha256:synthetic"
                    if args[-2] == "{{.Id}} {{.State.StartedAt}}":
                        return "synthetic-container timestamp"
                    raise AssertionError(args)

                def transport(command, **kwargs):
                    phase = command[-2]
                    phases.append(phase)
                    self.assertIn("CUDA_VISIBLE_DEVICES="+("GPU-1234" if phase in ("check", "infer") else ""), command)
                    self.assertIn("egorov_drivesuprim", command)
                    out = next(root.glob("dataastra-a8.*"))
                    if fail and phase == "infer":
                        return types.SimpleNamespace(returncode=1)
                    if phase == "infer":
                        (out / "exports").mkdir()
                        manifest = {}
                        for token in contract.TOKENS:
                            manifest[token] = contract.save(out / "exports" / (token+".json"), pool(token))
                        contract.save(out / "exports.json", manifest)
                    if phase == "score":
                        (out / "scores").mkdir()
                        (out / "episodes").mkdir()
                        for token in contract.TOKENS:
                            p = pool(token)
                            scores = {i: row(i) for i in range(256)}
                            values = dict(forward={str(k): v for k, v in scores.items()},
                                          reverse={str(k): v for k, v in reversed(list(scores.items()))},
                                          baseline=row(7), baseline_repeat=row(7))
                            contract.save(out / "scores" / (token+".json"), values)
                            episode = dict(p, **contract.assemble(p, scores, scores, row(7)),
                                           scope="engineering_smoke_not_scientific_protocol",
                                           query_authorized=False)
                            contract.save(out / "episodes" / (token+".json"), episode)
                    return types.SimpleNamespace(returncode=0)

                stack.enter_context(patch.object(sys, "argv", ["a8_run.py"]))
                stack.enter_context(patch.object(host.socket, "gethostname", return_value="astra"))
                stack.enter_context(patch.object(host.getpass, "getuser", return_value="egorov"))
                stack.enter_context(patch.object(host, "BASE", root))
                stack.enter_context(patch.object(host, "git", side_effect=git))
                stack.enter_context(patch.object(host.os, "chdir"))
                stack.enter_context(patch.object(host.os, "umask"))
                # Windows lacks getuid; these mocks simulate the Linux host interface only.
                stack.enter_context(patch.object(host.os, "getuid", return_value=1234, create=True))
                stack.enter_context(patch.object(host.shutil, "disk_usage",
                                                 return_value=types.SimpleNamespace(free=20*1024**3)))
                stack.enter_context(patch.object(host, "frozen_inputs", return_value=(inputs, request)))
                stack.enter_context(patch.object(host, "output", side_effect=output))
                stack.enter_context(patch.object(host, "gpu", return_value=dict(uuid="GPU-1234")))
                stack.enter_context(patch.object(host.subprocess, "check_call", return_value=0))
                stack.enter_context(patch.object(host.subprocess, "run", side_effect=transport))
                stack.enter_context(redirect_stdout(io.StringIO()))
                if fail:
                    with self.assertRaisesRegex(ValueError, "STOP in infer"):
                        host.main()
                    out = next(root.glob("dataastra-a8.*"))
                    self.assertTrue((out / "execution.json.partial").exists())
                    self.assertFalse((out / "verified.json").exists())
                    self.assertEqual(phases, ["check", "prepare", "infer"])
                else:
                    host.main()
                    out = next(root.glob("dataastra-a8.*"))
                    self.assertEqual(contract.read_json(out / "verified.json")["unique_links"], 1024)
                    self.assertEqual(phases, ["check", "prepare", "infer", "score"])


if __name__ == "__main__":
    unittest.main()
