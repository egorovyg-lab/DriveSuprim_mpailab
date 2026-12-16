"""Synthetic engineering evidence only; no CUDA, real data, Slurm or NAVSIM."""
import ast
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import a9_gpu_replay as gpu
from a8_contract import TOKENS, save
from catalog_tables import canonical, sha


def pool(token):
    ids = list(range(256))
    plans = [[[i / 100, j / 10, 0.] for j in range(40)] for i in ids]
    return dict(token=token, candidate_ids=ids, trajectories=plans, selected_local=255,
                baseline_id=255, final_traj=plans[255], selection_scores=[float(i) for i in ids],
                logits={k: [i / 100 for i in ids] for k in (
                    "no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
                    "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
                    "lane_keeping", "history_comfort", "imi")}, use_imi=True,
                teacher_input_parity=True, teacher_final_traj_parity=True)


def permute(value):
    result = copy.deepcopy(value)
    for key in ("candidate_ids", "trajectories", "selection_scores"):
        result[key].reverse()
    result["logits"] = {k: list(reversed(v)) for k, v in value["logits"].items()}
    result["selected_local"] = 0
    return result


def source_fixture(root):
    """Pinned input projection, and poisonous offline/reference payload sentinels."""
    episodes, histories, frames, cameras = [], [], [], {}
    for ordinal, token in enumerate(sorted(TOKENS)):
        log = "prefix" + str(ordinal) + "_00000_00020"
        prefix = "prefix" + str(ordinal)
        point = dict(token=token, keep=True, index=10, log=log, prefix=prefix,
                     cell="city/forward", time_us=5000000)
        fs = []
        for i in range(11):
            fid = token if i == 10 else token + str(i)
            paths = [log + "/" + c + "/" + fid + ".jpg" for c in ("CAM_L0", "CAM_F0", "CAM_R0")]
            fs.append(dict(token=fid, log_name=log, session_id=prefix, index=i,
                           timestamp_us=i * 500000, map_name="city", driving_command=[1, 0, 0, 0],
                           ego_dynamic_state=[0., 0., 0., 0.], camera_paths=paths))
            for path in paths:
                cameras[path] = dict(path=path, size=1, sha256="a" * 64)
        history = dict(token=token, frame_ids=[f["token"] for f in fs], log_name=log,
                       session_id=prefix, timestamp_us=5000000)
        episodes.append(dict(point=point, history=history, frames=fs))
        histories.append(history)
        frames.extend(fs)
    all_tokens = sorted(list(TOKENS) + ["pending%04d" % i for i in range(1176)])
    for token in set(all_tokens) - TOKENS:
        histories.append(dict(token=token))
    request = dict(selection=dict(pool=all_tokens, pilot=[e["point"] for e in episodes]),
                   environment=dict(observed=dict(packages={})), episodes=episodes, cameras=cameras)
    selection_pin = sha(canonical(request["selection"]) + b"\n")
    environment_pin = sha(canonical(request["environment"]) + b"\n")
    files = {}

    def raw(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[name] = dict(size=len(data), sha256=sha(data))

    def data(name, value):
        raw(name, canonical(value) + b"\n")

    data("a8_reference/request.json", request)
    data("a8_reference/execution.json", dict(revision=gpu.cpu.A8_REVISION, dirty=False, exit_status=0))
    for name in ("offline_only/trainval/poison.pkl", "a8_reference/scores/poison.json",
                 "a8_reference/exports/poison.json"):
        raw(name, b"DO NOT OPEN BEFORE OWN EXPORTS")
    marker = dict(query_authorized=False, artifacts={
        n[len("a8_reference/"):]: r["sha256"] for n, r in files.items() if n.startswith("a8_reference/")})
    data("a8_reference/verified.json", marker)
    data("control/assignment.json", dict(pilot=sorted(TOKENS), pool=all_tokens,
         pending=sorted(set(all_tokens)-TOKENS), query_authorized=False, selection_sha256=selection_pin))
    for name, rows in (("bank_history", histories), ("bank_frames", frames),
                       ("bank_cameras", list(cameras.values()))):
        raw("inputs/a7/" + name + ".jsonl", b"".join(canonical(r) + b"\n" for r in rows))
    for name, row in cameras.items():
        files["inputs/photos/" + name] = dict(size=row["size"], sha256=row["sha256"])
    return files, request, selection_pin, environment_pin


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.token = sorted(TOKENS)[0]
        self.own = pool(self.token)

    def test_exact_and_json_roundtrip(self):
        report = gpu.compare_pool(self.own, self.own, self.token)
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["common_count"], 256)
        self.assertEqual(report["selection_scores"]["max_abs_delta"], 0.)
        with tempfile.TemporaryDirectory() as tmp:
            save(Path(tmp) / "report.json", report)

    def test_reordering_is_not_id_mismatch(self):
        report = gpu.compare_pool(permute(self.own), self.own, self.token)
        self.assertFalse(report["order_equal"])
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["trajectory_mismatch_ids"], [])
        self.assertTrue(report["selection_scores"]["ranks_equal"])

    def test_large_finite_logit_delta_is_diagnostic_not_threshold(self):
        own = copy.deepcopy(self.own)
        own["logits"]["imi"] = [-9000.] * 256
        report = gpu.compare_pool(own, self.own, self.token)
        self.assertEqual(report["violations"], [])
        self.assertGreater(report["heads"]["imi"]["max_abs_delta"], 9000)
        self.assertFalse(report["heads"]["imi"]["ranks_equal"])

    def test_set_mismatch_not_partial_acceptance(self):
        own = copy.deepcopy(self.own)
        own["candidate_ids"][0] = 8191
        own["trajectories"][17][0][0] += 1e-14
        report = gpu.compare_pool(own, self.own, self.token)
        self.assertEqual(report["common_count"], 255)
        self.assertEqual(report["trajectory_mismatch_ids"], [17])
        self.assertTrue(report["final_traj_equal"])
        self.assertEqual(report["baseline_id_own"], report["baseline_id_astra"])
        self.assertEqual(report["missing_ids"], [0])
        self.assertIn("absolute_id_set_not_256_of_256", report["violations"])

    def test_nonselected_trajectory_must_be_exact(self):
        own = copy.deepcopy(self.own)
        own["trajectories"][17][0][0] += 1e-14
        report = gpu.compare_pool(own, self.own, self.token)
        self.assertEqual(report["trajectory_mismatch_ids"], [17])
        self.assertTrue(report["violations"])

    def test_baseline_and_final_traj_must_match(self):
        own = copy.deepcopy(self.own)
        own["selection_scores"][0] = 1000.
        own.update(selected_local=0, baseline_id=0, final_traj=own["trajectories"][0])
        report = gpu.compare_pool(own, self.own, self.token)
        self.assertIn("baseline_id_changed", report["violations"])
        self.assertIn("final_traj_changed", report["violations"])

    def test_selection_deltas_and_ranks(self):
        own = copy.deepcopy(self.own)
        own["selection_scores"][0:2] = [1., 0.]
        report = gpu.compare_pool(own, self.own, self.token)
        self.assertEqual(report["selection_scores"]["max_abs_delta"], 1.)
        self.assertEqual(report["selection_scores"]["mean_abs_delta"], 2/256)
        self.assertEqual(report["selection_scores"]["rank_changed_ids"], [0, 1])

    def test_invalid_export_rejections(self):
        changes = [
            lambda x: x["candidate_ids"].__setitem__(0, 1),
            lambda x: x["candidate_ids"].pop(),
            lambda x: x["logits"]["imi"].__setitem__(0, float("nan")),
            lambda x: x["selection_scores"].__setitem__(0, float("inf")),
            lambda x: x["logits"].pop("ego_progress"),
            lambda x: x["logits"].__setitem__("new", [0.] * 256),
            lambda x: x["logits"]["imi"].pop(),
            lambda x: x.__setitem__("final_traj", x["trajectories"][0]),
        ]
        for change in changes:
            with self.subTest(change=change):
                own = copy.deepcopy(self.own)
                change(own)
                with self.assertRaises((ValueError, KeyError)):
                    gpu.compare_pool(own, self.own, self.token)


class InputTests(unittest.TestCase):
    def test_only_causal_inputs_and_provenance_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files, request, selection, environment = source_fixture(root)
            opened = []
            original = gpu.cpu.pinned

            def guarded(package, entries, name):
                self.assertFalse(name.startswith(("offline_only/", "a8_reference/scores/",
                                                  "a8_reference/episodes/", "a8_reference/exports/")), name)
                self.assertNotEqual(name, "a8_reference/verified.json")
                opened.append(name)
                return original(package, entries, name)

            with patch.object(gpu.transfer, "metadata", return_value=files), \
                 patch.object(gpu.transfer, "verify", side_effect=AssertionError("full payload read")), \
                 patch.object(gpu.cpu, "package_context", side_effect=AssertionError("metrics read")), \
                 patch.object(gpu.cpu, "A8_MARKER", files["a8_reference/verified.json"]["sha256"]), \
                 patch.object(gpu.pre, "SELECTION", selection), \
                 patch.object(gpu, "ENVIRONMENT_SHA", environment), \
                 patch.object(gpu.cpu, "pinned", side_effect=guarded):
                context = gpu.input_context(root)
                self.assertEqual(context["episodes"], request["episodes"])
                self.assertEqual(len(context["photos"]), 132)
                self.assertEqual(len(opened), 6)
                # Changed pinned input rejected, even though no offline files exist.
                (root / "inputs/a7/bank_history.jsonl").write_bytes(b"{}\n")
                with self.assertRaisesRegex(ValueError, "Changed package file"):
                    gpu.input_context(root)

    def test_causal_history_time_and_extra_fields_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, request, _, _ = source_fixture(Path(tmp).resolve())
            episode = request["episodes"][0]
            for mutation in ("future", "duplicate", "time", "camera"):
                with self.subTest(mutation=mutation):
                    e = copy.deepcopy(episode)
                    if mutation == "future":
                        e["frames"][0]["future_tracks"] = []
                    elif mutation == "duplicate":
                        e["frames"][0]["token"] = e["frames"][1]["token"]
                    elif mutation == "time":
                        e["frames"][0]["timestamp_us"] = 1000000
                    else:
                        e["frames"][0]["camera_paths"][0] = "wrong/CAM_L0/a.jpg"
                    with self.assertRaises(ValueError):
                        gpu.a8.causal_frames(e)

    def test_gpu_logical_index_not_physical_zero(self):
        calls = []
        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                               get_device_properties=lambda i: calls.append(i) or
                               SimpleNamespace(name="NVIDIA A100-SXM4-80GB", total_memory=80*1024**3))
        torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="11.8"))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5", SLURM_JOB_GPUS="5"):
            result = gpu.gpu_gate(torch)
            self.assertEqual(calls, [0])
            self.assertEqual(result["cuda_visible_devices"], "5")
        for visible, name, count in (("0,1", "A100", 1), ("0", "GTX 1080", 1),
                                      ("-1", "A100", 1), ("0", "A100", 2)):
            cuda.device_count = lambda: count
            cuda.get_device_properties = lambda _: SimpleNamespace(name=name, total_memory=1)
            with self.subTest(visible=visible, name=name, count=count):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible, SLURM_JOB_GPUS="5"):
                    with self.assertRaises(ValueError):
                        gpu.gpu_gate(torch)

    def test_ast_python39(self):
        for name in ("a9_gpu_replay.py", "test_a9_gpu_replay.py"):
            ast.parse((Path(__file__).parent / name).read_text(encoding="utf-8"), feature_version=(3, 9))


class DiskTests(unittest.TestCase):
    def fixture(self, root):
        episodes = [dict(point=dict(token=t), history=dict(frame_ids=[t])) for t in sorted(TOKENS)]
        context = dict(episodes=episodes)
        manifest = {}
        for name in ("exports", "list_exports", "ready_exports", "parity", "ready_inputs"):
            (root / name).mkdir()
        for episode in episodes:
            token = episode["point"]["token"]
            value = pool(token)
            manifest[token] = save(root / "exports" / (token + ".json"), value)
            save(root / "list_exports" / (token + ".json"), value)
            save(root / "ready_exports" / (token + ".json"), value)
            ready = {}
            for name in ("image", "status"):
                path = root / "ready_inputs" / (token + "." + name + ".npy")
                path.write_bytes(b"synthetic-disk-integrity-only")
                ready[name] = dict(path=path.relative_to(root).as_posix(), sha256=gpu.cpu.digest(path),
                                   dtype="float32", shape=[1, 3, 512, 2048] if name == "image" else [1, 8])
            save(root / "parity" / (token + ".json"), dict(
                token=token, input_equal=True, list_report=gpu.local_report(value, value, token),
                ready_report=gpu.local_report(value, value, token),
                history_ids=[token], ready_inputs=ready, astra_ready_tensor_reference_exists=False))
        save(root / "exports.json", manifest)
        return context

    def test_verify_disk_and_reject_tampering(self):
        for kind in ("export", "ready", "list", "extra", "parity", "manifest"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                context = self.fixture(root)
                self.assertEqual(set(gpu.verify_own(root, context)), TOKENS)
                token = sorted(TOKENS)[0]
                target = dict(export=root / "exports" / (token + ".json"),
                              ready=root / "ready_inputs" / (token + ".image.npy"),
                              list=root / "list_exports" / (token + ".json"),
                              extra=root / "exports/extra.json",
                              parity=root / "parity" / (token + ".json"),
                              manifest=root / "exports.json")[kind]
                target.write_bytes(b"{}\n")
                with self.assertRaises((ValueError, KeyError)):
                    gpu.verify_own(root, context)

    def test_comparison_never_reads_metrics_and_retains_failure_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            context = self.fixture(root)
            reads = []

            def read_reference(package, files, name):
                self.assertTrue(name.startswith("a8_reference/exports/"))
                reads.append(name)
                value = pool(Path(name).stem)
                value["trajectories"][0][0][0] += 1e-10
                return value

            context["files"] = {}
            with patch.object(gpu, "read_pinned", side_effect=read_reference):
                report = gpu.comparison(root, context, root)
                self.assertEqual(report["status"], "FAIL")
                self.assertEqual(len(report["violations"]), 4)
                self.assertEqual(len(reads), 4)
                save(root / "comparison.json", report)
                # A missing own export is STOP before any reference read.
                (root / "exports.json").unlink()
                reads.clear()
                with self.assertRaises(ValueError):
                    gpu.comparison(root, context, root)
                self.assertEqual(reads, [])


class InferenceTests(unittest.TestCase):
    def test_real_tensor_cpu_synthetic_three_path_parity_and_no_grad(self):
        import numpy as np
        import torch
        from PIL import Image
        from scripts.drivememdyn import replay_temporal as replay
        from navsim.agents.drivememdyn import error_bank

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            package = root / "package"
            package.mkdir()
            _, request, _, _ = source_fixture(package)
            out = root / "run"
            out.mkdir()
            pixels = np.zeros((1080, 1920, 3), dtype=np.uint8)
            pixels[:, :960, 0] = 192
            pixels[:, 960:, 1] = 64
            stream = io.BytesIO()
            Image.fromarray(pixels).save(stream, format="JPEG")
            raw = stream.getvalue()
            photos = {}
            for path in request["cameras"]:
                target = package / "inputs/photos" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                photos[path] = sha(raw)
            cfg = SimpleNamespace(
                inference=SimpleNamespace(export_candidates=False, save_pickle=False, model="teacher",
                    use_first_stage_traj_in_infer=False, protocol="navsim_v2"),
                training=False, only_ori_input=True, n_camera=3, camera_width=2048, camera_height=512,
                refinement=SimpleNamespace(use_multi_stage=True, num_refinement_stage=1,
                    topks="256", use_imi_learning_in_refinement=True))
            calls = []
            test = self

            class Teacher(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self._config = cfg
                    vocab = torch.arange(8192, dtype=torch.float32)[:, None, None].expand(8192, 40, 3).clone()
                    self.vocab = torch.nn.Parameter(vocab, requires_grad=False)
                    self._trajectory_head = SimpleNamespace(vocab=self.vocab)
                    self.eval()

                def forward(self, features):
                    test.assertFalse(torch.is_grad_enabled())
                    calls.append(len(features["camera_feature"]))
                    ids = torch.arange(256)[None]
                    heads = {k: torch.zeros(1, 256) for k in (*error_bank.COMPONENTS, "imi")}
                    heads["ego_progress"][0, 7] = 2.
                    if len(calls) == 2:
                        heads["ego_progress"][0, 7] += 0.00001
                    if len(calls) == 14:
                        heads["ego_progress"][0, 8] = 3.
                    stage = dict(indices_absolute=ids, trajs=self.vocab[ids], layer_results=[heads])
                    winner = 8 if len(calls) == 14 else 7
                    return dict(trajectory_vocab=self.vocab, refinement=[stage], final_traj=self.vocab[[winner]])

            teacher = Teacher()
            pin = sha(teacher.vocab.detach().numpy().tobytes())
            config_module = SimpleNamespace(InferConfig=lambda: SimpleNamespace(export_candidates=False))
            stack.enter_context(patch.dict(sys.modules, {
                "replay_temporal": replay,
                "navsim.agents.drivesuprim.drivesuprim_config": config_module}))
            stack.enter_context(patch.object(gpu.a8, "TEACHER_SHA", pin))
            stack.enter_context(patch.object(gpu, "PACKAGE", package))
            checkpoint = root / "checkpoint"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            stack.enter_context(patch.object(gpu, "CHECKPOINT", checkpoint))
            stack.enter_context(patch.object(gpu.cpu, "loaded_sources", return_value={}))
            stack.enter_context(patch.object(gpu, "gpu_gate", return_value=dict(logical_index=0, name="synthetic")))

            def transform(array):
                return torch.tensor(np.array(array).transpose(2, 0, 1), dtype=torch.float32) / 255

            stack.enter_context(patch.object(replay, "load_teacher", return_value=(teacher, transform)))
            original_device = torch.device
            stack.enter_context(patch.object(torch, "device", side_effect=lambda *a: original_device("cpu")))
            for name, value in (("reset_peak_memory_stats", None), ("synchronize", None),
                                ("max_memory_allocated", 0)):
                stack.enter_context(patch.object(torch.cuda, name, return_value=value))
            stack.enter_context(redirect_stdout(io.StringIO()))
            context = dict(episodes=request["episodes"], photos=photos)
            gpu.infer(out, context, root, {})
            self.assertEqual(calls, [11, 1, 1] * 4)
            self.assertEqual(set(gpu.verify_own(out, context)), TOKENS)
            first = context["episodes"][0]["point"]["token"]
            parity = gpu.read_json(out / "parity" / (first + ".json"))
            for key in ("list_report", "ready_report"):
                self.assertFalse(parity[key]["exact_export"])
                self.assertEqual(parity[key]["violations"], [])
                self.assertGreater(parity[key]["heads"]["ego_progress"]["max_abs_delta"], 0)
            inference = gpu.read_json(out / "inference.json")
            self.assertEqual(inference["vocabulary_sha256"], pin)
            self.assertFalse(inference["gradients_enabled"])
            self.assertFalse((out / "offline_only").exists())
            failed = root / "failed"
            failed.mkdir()
            with self.assertRaisesRegex(ValueError, "Local list/current"):
                gpu.infer(failed, context, root, {})
            self.assertEqual(calls[12:], [11, 1, 11, 1])
            evidence = failed / "local_failure"
            original = gpu.read_json(evidence / "original.diff.json")
            self.assertGreater(original["heads"]["ego_progress"]["max_abs_delta"], 0)
            self.assertFalse(original["final_traj_equal"])
            self.assertEqual(gpu.read_json(evidence / "left_repeat.json"),
                             gpu.read_json(evidence / "right_repeat.json"))
            self.assertFalse((failed / "exports.json").exists())
            # A corrupted source photo is rejected by final pin verification.
            next((package / "inputs/photos").rglob("*.jpg")).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "JPEG SHA changed"):
                gpu.photo_pins(package, context)


if __name__ == "__main__":
    unittest.main()
