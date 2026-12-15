"""Container phases for A8. Only a fresh, private RUN_DIR is writable by this code.

prepare: bank projection -> verified photos; infer: causal projection/photos only;
score: after GPU process exit, raw authorized logs -> fresh Scene/cache -> local PDM.
"""
import gzip
import importlib.metadata
import json
import os
import pickle
import platform
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from a8_contract import (METRICS, SAFETY, TOKENS, assemble, close, gpu_identity,
                         metrics, pool_check, read_json, save, verify_episode)
from catalog_tables import canonical, require, sha


ROOT = Path("/workspace/DriveSuprim")
EXP = Path("/workspace/exp_v2")
MAPS = Path("/workspace/dataset/maps")
TEACHER_KEY = "agent.model.teacher.model._trajectory_head.vocab"
TEACHER_SHA = "18a101fb60587aa7de811c71e4652f4009e3ddd4a9323148e505c744cfc5f78e"
STUDENT_SHA = "f47c6383650c752be003f091510cbf8558deeebff08cb05a9c7f41e5679ddf77"


def digest(path):
    import a8_preflight
    return a8_preflight.digest(path)


def loaded_sources(request):
    result = {}
    for name, module in list(sys.modules.items()):
        if name == "navsim" or name.startswith("navsim."):
            path = getattr(module, "__file__", None)
            if path is None:
                require(all(Path(p).resolve().is_relative_to(ROOT / "navsim")
                            for p in module.__path__), "Unexpected NAVSIM namespace")
                continue
            path = Path(path).resolve(strict=True)
            require(path.is_relative_to(ROOT / "navsim") and path.suffix == ".py",
                    "Imported NAVSIM outside pinned checkout: " + name)
            relative = path.relative_to(ROOT).as_posix()
            require(relative in request["expected"] and digest(path) == request["expected"][relative],
                    "Unpinned/mismatched imported source: " + relative)
            result[name] = dict(path=str(path), sha256=digest(path))
    for name in ("error_bank", "replay_temporal", "cache_smoke", "a8_contract"):
        module = sys.modules.get(name)
        if module is not None:
            path = Path(module.__file__).resolve(strict=True)
            require(path.parent == Path(request["run_dir"]) / "code"
                    and digest(path) == request["code_hashes"][path.name], "Wrong copied module")
            result[name] = dict(path=str(path), sha256=digest(path))
    return result


def guard(out, phase, request_sha):
    require(sys.version_info[:2] == (3, 9), "Python 3.9 required")
    require(out.parent == EXP and out.name.startswith("dataastra-a8.") and out.resolve() == out
            and out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0,
            "Unsafe output directory")
    require(Path.cwd() == ROOT and os.environ.get("NAVSIM_DEVKIT_ROOT") == str(ROOT)
            and os.environ.get("NUPLAN_MAPS_ROOT") == str(MAPS), "Wrong runtime roots")
    require(os.environ.get("ROBUST_HYDRA_DEBUG") != "true", "Debug writes prohibited")
    require(digest(out / "request.json") == request_sha, "Request transport hash changed")
    request = read_json(out / "request.json")
    require(request["run_dir"] == str(out) and len(request["episodes"]) == 4
            and {e["point"]["token"] for e in request["episodes"]} == TOKENS,
            "Unexpected episode selection")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") ==
            (request["gpu"]["uuid"] if phase in ("check", "infer") else ""), "Wrong GPU visibility")
    for name, pin in request["code_hashes"].items():
        require(digest(out / "code" / name) == pin, "Code transport changed: " + name)
    for name in request["environment"]["expected"]:
        pin = request["expected"][name]
        # All original preflight pins are mandatory, plus every actually imported
        # NAVSIM file in loaded_sources(). Unused unrelated modules are not executed.
        path = ROOT / name
        require(path.is_file() and digest(path) == pin, "Runtime source/vocabulary changed: " + name)
    observed = request["environment"]["observed"]
    for name, pin in observed["hashes"].items():
        if name == "checkpoint":
            path = EXP / "model_ckpt/drivesuprim_r34.ckpt"
        elif name == "map_manifest":
            path = MAPS / "nuplan-maps-v1.0.json"
        elif name in observed["maps"]:
            path = Path(observed["maps"][name])
        else:
            continue  # raw log bytes are ONLY opened in score(), never model input
        require(path.is_file() and digest(path) == pin, "Runtime data pin changed: " + name)
    packages = {name: importlib.metadata.version(name) for name in observed["packages"]}
    require(packages == observed["packages"], "Package versions changed since preflight")
    for name in ("pandas", "scipy", "geopandas", "fiona", "pyproj", "opencv-python",
                 "opencv-python-headless"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    require(digest(out / "code/error_bank.py") == request["environment"]["exporter"],
            "Wrong exporter")
    return request, packages


def prepare(out, request):
    import numpy as np
    from PIL import Image

    dest = out / "photos"
    dest.mkdir()
    wanted = request["cameras"]
    found = set()
    archives = EXP / "drivemem_data/.downloads/drivemem_camera"
    for name in sorted({r["archive"] for r in wanted.values()}):
        require(Path(name).name == name, "Unsafe archive name")
        path, pin = archives / name, request["archives"][name]
        before = path.stat()
        require((before.st_size, before.st_mtime_ns) == (pin["size"], pin["mtime_ns"]),
                "Archive identity changed")
        by_member = {r["member"]: r for r in wanted.values() if r["archive"] == name}
        print("ARCHIVE", name, "needed", len(by_member), flush=True)
        with gzip.open(path, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    row = by_member.get(member.name)
                    if row is None:
                        continue
                    relative = Path(row["path"])
                    require(not relative.is_absolute() and ".." not in relative.parts
                            and len(relative.parts) == 3 and row["path"] not in found
                            and member.isfile() and member.size == row["size"],
                            "Unsafe/duplicate/substituted archive photo")
                    with archive.extractfile(member) as photo:
                        raw = photo.read()
                    require(len(raw) == row["size"] and sha(raw) == row["sha256"],
                            "Photo SHA changed")
                    target = dest / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as target_stream:
                        target_stream.write(raw)
                    with Image.open(target) as image:
                        pixels = np.array(image)
                    require(pixels.shape == (1080, 1920, 3) and pixels.dtype == np.uint8
                            and pixels.any() and pixels.min() != pixels.max(),
                            "Invalid/zero/constant photo")
                    require(digest(target) == row["sha256"], "Saved photo changed")
                    found.add(row["path"])
            # Validate gzip trailer, too; never tar.extract/extractall.
            while stream.read(1024 * 1024):
                pass
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "Archive changed during extraction")
    require(found == set(wanted), "Missing authorized photos; no substitutes allowed")
    save(out / "photos.json", {p: wanted[p]["sha256"] for p in sorted(found)})


def causal_frames(episode):
    """Create replay input using ONLY the explicit bank projection."""
    history, point, frames = episode["history"], episode["point"], episode["frames"]
    require([f["token"] for f in frames] == history["frame_ids"] and len(frames) == 11
            and frames[-1]["token"] == point["token"], "Causal frame IDs changed")
    result = []
    for offset, frame in enumerate(frames):
        require(set(frame) == {"token", "log_name", "session_id", "index", "timestamp_us",
                               "map_name", "driving_command", "ego_dynamic_state", "camera_paths"},
                "Non-observation fields in model projection")
        require(frame["index"] == point["index"]-10+offset
                and frame["log_name"] == point["log"] and frame["session_id"] == point["prefix"]
                and frame["map_name"] == point["cell"].split("/")[0], "Wrong history identity")
        paths = frame["camera_paths"]
        require(len(set(paths)) == len(paths) == 3, "Missing camera triple")
        for cam, path in zip(("CAM_L0", "CAM_F0", "CAM_R0"), paths):
            parts = path.split("/")
            require(len(parts) == 3 and parts[:2] == [point["log"], cam]
                    and all(p not in ("", ".", "..") for p in parts), "Substituted camera")
        result.append(dict(token=frame["token"], timestamp=frame["timestamp_us"],
                           driving_command=frame["driving_command"],
                           ego_dynamic_state=frame["ego_dynamic_state"],
                           cams={c: dict(data_path=p) for c, p in
                                 zip(("CAM_L0", "CAM_F0", "CAM_R0"), paths)}))
    times = [r["timestamp"] for r in result]
    require(times[-1] == point["time_us"] == history["timestamp_us"]
            and all(450000 <= b-a <= 550000 for a, b in zip(times, times[1:])),
            "Noncausal/noncontinuous model history")
    return result


def gpu_gate(request):
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True)
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    return gpu_identity(devices, processes, request["gpu"]["uuid"])


def vocab_digest(tensor, expected):
    import torch
    require(tensor.shape == (8192, 40, 3) and tensor.dtype == torch.float32,
            "Expected FP32 vocabulary [8192,40,3]")
    actual = sha(tensor.detach().cpu().numpy().tobytes(order="C"))
    require(actual == expected, f"Vocabulary SHA256 mismatch: {actual} expected {expected}")
    return actual


def check(out, request):
    # Separate process: release checkpoint RAM and CUDA state before archive reads.
    gate = gpu_gate(request)
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "CUDA unavailable or not isolated")
    state = torch.load(EXP / "model_ckpt/drivesuprim_r34.ckpt", map_location="cpu")["state_dict"]
    save(out / "check.json", dict(gpu=gate, teacher_key=TEACHER_KEY,
                                  teacher_sha256=vocab_digest(state[TEACHER_KEY], TEACHER_SHA),
                                  student_sha256=vocab_digest(state[TEACHER_KEY.replace(".teacher.", ".student.")],
                                                              STUDENT_SHA)))


def infer(out, request):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    import replay_temporal as replay
    import error_bank
    from navsim.agents.drivesuprim.drivesuprim_config import InferConfig

    # Check defaults without assigning False to conceal a mismatched runtime config.
    require(getattr(InferConfig(), "export_candidates", False) is False, "Diagnostic export is enabled")
    loaded_sources(request)
    save(out / "infer_container_gpu_gate.json", gpu_gate(request))
    require(torch.cuda.device_count() == 1, "Exactly one visible GPU required")
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    teacher, transform = replay.load_teacher(
        ROOT / "navsim/planning/script/config/common",
        EXP / "model_ckpt/drivesuprim_r34.ckpt", device)
    loaded_sources(request)
    config = teacher._config
    require(getattr(config.inference, "export_candidates", False) is False
            and config.inference.save_pickle is False
            and config.inference.model == "teacher"
            and config.inference.use_first_stage_traj_in_infer is False
            and getattr(config.inference, "protocol", "navsim_v2") == "navsim_v2"
            and config.training is False and config.only_ori_input is True
            and config.n_camera == 3 and (config.camera_width, config.camera_height) == (2048, 512)
            and config.refinement.use_multi_stage is True
            and config.refinement.num_refinement_stage == 1 and config.refinement.topks == "256",
            "Teacher configuration changed")
    require(all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    vocab_digest(teacher._trajectory_head.vocab, TEACHER_SHA)
    photos = read_json(out / "photos.json")
    require(photos == {p: r["sha256"] for p, r in request["cameras"].items()}, "Photo manifest changed")
    for path, pin in photos.items():
        require(digest(out / "photos" / path) == pin, "Extracted photo changed before inference")
    (out / "exports").mkdir()
    manifests, timings = {}, []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for episode in request["episodes"]:
            token = episode["point"]["token"]
            frames = causal_frames(episode)
            tick = time.monotonic()
            print("INFERENCE", token, flush=True)
            # This is the teacher list convention: images old -> new, status new -> old.
            pairs = [replay.observation(f, out / "photos", transform, device) for f in frames]
            image_list = [p[0] for p in pairs]
            status_list = [p[1].unsqueeze(0) for p in reversed(pairs)]
            reference = teacher(dict(camera_feature=image_list, status_feature=status_list))["final_traj"].clone()
            # Independent current-frame crop assembly. No L1/R1 or zero camera placeholders.
            arrays = []
            for path in episode["frames"][-1]["camera_paths"]:
                with Image.open(out / "photos" / path) as im:
                    arrays.append(np.array(im))
            panorama = cv2.resize(np.concatenate(
                [arrays[0][28:-28, 416:-416], arrays[1][28:-28],
                 arrays[2][28:-28, 416:-416]], axis=1), (2048, 512))
            image = transform(panorama).unsqueeze(0).to(device)
            current = frames[-1]
            status = torch.tensor([*current["driving_command"], *current["ego_dynamic_state"]],
                                  dtype=torch.float32, device=device).unsqueeze(0)
            require(image.shape == (1, 3, 512, 2048) and status.shape == (1, 8)
                    and image.dtype == status.dtype == torch.float32
                    and torch.isfinite(image).all() and torch.isfinite(status).all()
                    and torch.equal(image, image_list[-1]) and torch.equal(status, status_list[0]),
                    "Teacher input parity failed")
            prediction = teacher(dict(camera_feature=[image], status_feature=[status]))
            require(torch.equal(reference, prediction["final_traj"]), "Teacher list/final_traj parity failed")
            # The external npy initializes the model, not the loaded teacher's ID table.
            vocab_digest(prediction["trajectory_vocab"], TEACHER_SHA)
            pool = error_bank.export_candidates(
                prediction, token=token, use_imi=config.refinement.use_imi_learning_in_refinement)
            pool.update(final_traj=prediction["final_traj"][0].tolist(),
                        use_imi=bool(config.refinement.use_imi_learning_in_refinement),
                        teacher_input_parity=True, teacher_final_traj_parity=True)
            pool_check(pool, token)
            manifests[token] = save(out / "exports" / (token + ".json"), pool)
            torch.cuda.synchronize(device)
            timings.append(dict(token=token, elapsed_s=time.monotonic()-tick))
            del prediction, reference, pairs, image_list, status_list, image, status
    save(out / "inference.json", dict(seed=42, dtype="float32", batch_size=1, gpu=request["gpu"],
                                     use_imi=bool(config.refinement.use_imi_learning_in_refinement),
                                     export_candidates=getattr(config.inference, "export_candidates", False),
                                     overrides=dict(training=False, only_ori_input=True,
                                                    checkpoint_path=str(EXP / "model_ckpt/drivesuprim_r34.ckpt")),
                                     teacher_path="agent.model.teacher.model",
                                     vocabulary_key=TEACHER_KEY, vocabulary_sha256=TEACHER_SHA,
                                     input_convention="images oldest-to-current, statuses current-to-oldest",
                                     opencv_version=cv2.__version__,
                                     timings=timings, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
    # No offline source log/cache has been opened; this marker precedes CPU scoring.
    save(out / "exports.json", manifests)


def score(out, request):
    import yaml
    import cache_smoke as cache
    import error_bank
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    import navsim.common.dataclasses
    import navsim.planning.metric_caching.metric_cache_processor
    import navsim.planning.scenario_builder.navsim_scenario
    import navsim.evaluate.pdm_score
    import navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer
    import navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator
    import navsim.traffic_agents_policies.log_replay_traffic_agents

    loaded_sources(request)

    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU scoring only")
    require(tuple(cache.METRICS) == METRICS, "Scorer metric contract changed")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    common = yaml.safe_load((ROOT / "navsim/planning/script/config/common/default_common.yaml").read_bytes())
    require(common["proposal_sampling"]["num_poses"] == 40
            and common["proposal_sampling"]["interval_length"] == 0.1, "Sampling changed")
    options = yaml.safe_load((ROOT / "navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml").read_bytes())
    settings = {k: v for k, v in options["config"].items() if not k.startswith("_")}
    require(settings["human_penalty_filter"] is True, "Baseline human filter must remain True")
    require({k: settings[k] for k in ("progress_weight", "ttc_weight", "lane_keeping_weight",
             "history_comfort_weight", "two_frame_extended_comfort_weight")} ==
            dict(progress_weight=5.0, ttc_weight=5.0, lane_keeping_weight=2.0,
                 history_comfort_weight=2.0, two_frame_extended_comfort_weight=2.0),
            "Baseline scorer weights changed")
    protocol = dict(settings=settings, sampling=[40, 0.1], safety=list(SAFETY), safety_atol=0,
                    repeat_abs_atol=1e-8, traffic_policy="LogReplayTrafficAgents",
                    cache_per_call="deserialize original saved bytes; fresh simulator/scorer",
                    scope="engineering_smoke_not_scientific_protocol")
    protocol_id = save(out / "protocol.json", protocol)
    model_id = digest(out / "inference.json")
    exports = read_json(out / "exports.json")
    require(set(exports) == TOKENS, "Must export all four episodes before offline access")
    for token, pin in exports.items():
        require(digest(out / "exports" / (token + ".json")) == pin, "Export changed before offline")
    for name in ("scores", "episodes"):
        (out / name).mkdir()
    with (out / "score_progress.jsonl").open("xb") as progress:
        for episode in request["episodes"]:
            point, history = episode["point"], episode["history"]
            token = point["token"]
            pool = read_json(out / "exports" / (token + ".json"))
            pool_check(pool, token)
            raw_path = EXP / "drivemem_data/navsim_logs/trainval" / (point["log"] + ".pkl")
            raw = raw_path.read_bytes()
            require(sha(raw) == request["environment"]["logs"][point["log"]], "Source log changed")
            frames = pickle.loads(raw)
            require(len(frames) > point["index"]
                    and frames[point["index"]]["token"] == token
                    and frames[point["index"]]["log_name"] == point["log"]
                    and point["log"].rsplit("_", 2)[0] == history["session_id"],
                    "Offline source/session mismatch")
            row = dict(token=token, log_name=point["log"], session_id=history["session_id"],
                       timestamp_us=point["time_us"], map_name=point["cell"].split("/")[0])
            tick = time.monotonic()
            scenario, new, data, processor_s, scene_s = cache.build_one(
                out, sampling, row, raw, point["index"])
            loaded_sources(request)
            cache_path = Path(new.file_path)
            require(cache_path.is_relative_to(out) and cache_path.read_bytes() == data,
                    "Wrong/new cache roundtrip bytes")
            cache_pin = sha(data)
            del frames, raw, scenario, new

            def evaluate(poses):
                # cache.probe unpickles and constructs all mutable scoring state per call.
                values, _ = cache.probe(data, sampling, settings, poses)
                return metrics(dict(zip(METRICS, values)))

            baseline = evaluate(pool["final_traj"])
            passes = {}
            for direction, order in (("forward", range(256)), ("reverse", range(255, -1, -1))):
                scored = {}
                for count, i in enumerate(order, 1):
                    key = pool["candidate_ids"][i]
                    require(key not in scored, "Duplicate scoring callback")
                    scored[key] = evaluate(pool["trajectories"][i])
                    record = dict(token=token, absolute_id=key, direction=direction, completed=count,
                                  metrics=scored[key], elapsed_s=time.monotonic()-tick)
                    progress.write(canonical(record) + b"\n")
                    progress.flush()
                    if count % 16 == 0:
                        print("SCORE", token, direction, count, "/256", flush=True)
                passes[direction] = scored
            # Separate final_traj call after the reverse pass as well.
            baseline_repeat = evaluate(pool["final_traj"])
            close(baseline, baseline_repeat)
            scored = dict(forward={str(k): v for k, v in passes["forward"].items()},
                          reverse={str(k): v for k, v in passes["reverse"].items()},
                          baseline=baseline, baseline_repeat=baseline_repeat)
            save(out / "scores" / (token + ".json"), scored)
            result = assemble(pool, passes["forward"], passes["reverse"], baseline)
            value = dict(schema="drivememdyn.a8.engineering.v1",
                         scope="engineering_smoke_not_scientific_protocol", query_authorized=False,
                         log_name=row["log_name"], session_id=row["session_id"],
                         timestamp_us=row["timestamp_us"], map_name=row["map_name"],
                         model_id=model_id, protocol_id=protocol_id, log_sha256=sha(raw_path.read_bytes()),
                         cache_sha256=cache_pin, cache_path=str(cache_path), processor_seconds=processor_s,
                         scene_to_disk_seconds=scene_s, elapsed_s=time.monotonic()-tick,
                         **pool, **result)
            error_bank.write_episode(out / "episodes" / (token + ".json"), value)
            saved_scores = read_json(out / "scores" / (token + ".json"))
            verify_episode(read_json(out / "episodes" / (token + ".json")), pool,
                           {int(k): v for k, v in saved_scores["forward"].items()},
                           {int(k): v for k, v in saved_scores["reverse"].items()}, saved_scores["baseline"])
            close(saved_scores["baseline"], saved_scores["baseline_repeat"])
            require(digest(raw_path) == request["environment"]["logs"][point["log"]],
                    "Source log changed during scoring")
            require(digest(cache_path) == cache_pin and digest(out / "exports" / (token + ".json")) ==
                    exports[token], "Cache/export mutated by scorer")
            print("EPISODE PASS", token, "seconds", round(time.monotonic()-tick, 3), flush=True)
    save(out / "score_complete.json", dict(episodes=4, links=1024, calls=4*514, protocol_id=protocol_id))


def main():
    phases = {"check": check, "prepare": prepare, "infer": infer, "score": score}
    require(len(sys.argv) == 4 and sys.argv[2] in phases, "Invalid phase")
    out, phase = Path(sys.argv[1]), sys.argv[2]
    tick = time.monotonic()
    request, packages = guard(out, phase, sys.argv[3])
    sys.path.insert(1, str(ROOT))
    try:
        phases[phase](out, request)
        guard(out, phase, sys.argv[3])
        imports = loaded_sources(request)
        import resource
        save(out / (phase + "_runtime.json"), dict(python=sys.version, packages=packages,
                                                  platform=platform.platform(), cpu_count=os.cpu_count(),
                                                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                                  imported_sources=imports, elapsed_s=time.monotonic()-tick,
                                                  exit_status=0))
    except Exception:
        save(out / (phase + "_failure.json"), dict(error=traceback.format_exc(),
                                                   elapsed_s=time.monotonic()-tick, exit_status=1))
        raise


if __name__ == "__main__":
    main()
