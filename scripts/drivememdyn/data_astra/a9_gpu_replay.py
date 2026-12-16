"""A9.4.3: four fixed causal A8 inputs, one Slurm-visible A100, NO scoring.

infer never opens reference exports, offline logs, caches or metrics. compare is
a separate CPU process, invoked only after all own exports have been committed.
Logit/selection deltas are diagnostics, not a numerically invented tolerance.
"""
import importlib.metadata
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import a8_preflight as pre
import a8_runtime as a8
import a9_replay as cpu
import a9_transfer as transfer
from a8_contract import ENVIRONMENT_SHA, TOKENS, pool_check, read_json, save
from catalog_tables import canonical, require, sha, unique


PACKAGE = transfer.BASE / transfer.NAME
CHECKPOINT = transfer.BASE / "exp_v2/model_ckpt/drivesuprim_r34.ckpt"
SCOPE = "engineering_smoke_not_scientific_protocol"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def read_pinned(root, files, name):
    return read_json(cpu.pinned(root, files, name))


def input_context(package):
    """Only integrity metadata, role control, input tables and A8 input provenance.

    Do NOT call cpu.package_context/transfer.verify: those read offline payloads
    and scored references. The full transfer is verified by A9.3 separately.
    """
    files = transfer.metadata(package)
    # The accepted package index pins these A8 artifacts transitively. Never
    # deserialize A8 verified.json: its summary contains offline metric values.
    require(files["a8_reference/verified.json"]["sha256"] == cpu.A8_MARKER,
            "Unaccepted A8 marker pin in package index")
    request = read_pinned(package, files, "a8_reference/request.json")
    require(sha(canonical(request["selection"]) + b"\n") == pre.SELECTION
            and sha(canonical(request["environment"]) + b"\n") == ENVIRONMENT_SHA,
            "A8 selection/environment pin changed")
    execution = read_pinned(package, files, "a8_reference/execution.json")
    require(execution["revision"] == cpu.A8_REVISION and execution["dirty"] is False
            and execution["exit_status"] == 0, "A8 execution changed")
    assignment = read_pinned(package, files, "control/assignment.json")
    require(assignment["pilot"] == sorted(TOKENS)
            and assignment["pool"] == request["selection"]["pool"]
            and assignment["pending"] == sorted(set(assignment["pool"]) - TOKENS)
            and len(assignment["pending"]) == 1176
            and assignment["query_authorized"] is False
            and assignment["selection_sha256"] == pre.SELECTION, "Assignment changed")

    def table(name, key):
        raw = cpu.pinned(package, files, "inputs/a7/" + name + ".jsonl").read_bytes()
        rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        result = {r[key]: r for r in rows}
        require(len(result) == len(rows), "Duplicate A7 keys: " + name)
        return result

    histories = table("bank_history", "token")
    frames = table("bank_frames", "token")
    cameras = table("bank_cameras", "path")
    require(set(histories) == set(assignment["pool"]) and len(histories) == 1180,
            "A7 center set changed")
    require(len(request["episodes"]) == 4
            and {e["point"]["token"] for e in request["episodes"]} == TOKENS
            and request["selection"]["pilot"] == [e["point"] for e in request["episodes"]],
            "Fixed four A8 points changed")
    episodes, photos = [], {}
    for old in request["episodes"]:
        point = old["point"]
        token = point["token"]
        history = histories[token]
        episode = dict(point=point, history=history,
                       frames=[frames[t] for t in history["frame_ids"]])
        require(episode == old and point["keep"] is True, "A7/A8 input projection changed: " + token)
        a8.causal_frames(episode)
        require(len(set(history["frame_ids"])) == 11, "Duplicate history frame")
        for frame in episode["frames"]:
            require(len(frame["driving_command"]) == len(frame["ego_dynamic_state"]) == 4
                    and all(type(x) in (float, int) and math.isfinite(x)
                            for x in frame["driving_command"] + frame["ego_dynamic_state"]),
                    "Invalid status: " + frame["token"])
            for path in frame["camera_paths"]:
                row = cameras[path]
                require(row == request["cameras"][path], "A7 camera changed: " + path)
                name = "inputs/photos/" + path
                require(files[name]["sha256"] == row["sha256"]
                        and files[name]["size"] == row["size"], "JPEG/A7 index changed")
                photos[path] = row["sha256"]
        episodes.append(episode)
    return dict(files=files, request=request, episodes=episodes, photos=photos)


def runtime_pins(root, context):
    expected = cpu.source_pins(root, context)
    for name, local in (
            ("replay_temporal.py", root / "scripts/drivememdyn/replay_temporal.py"),
            ("error_bank.py", root / "navsim/agents/drivememdyn/error_bank.py"),
            ("a8_runtime.py", Path(__file__).parent / "a8_runtime.py")):
        require(cpu.digest(local) ==
                context["files"]["a8_reference/code/" + name]["sha256"],
                "A8 inference helper changed: " + name)
    require(cpu.digest(CHECKPOINT) ==
            context["request"]["environment"]["observed"]["hashes"]["checkpoint"],
            "Checkpoint pin changed")
    return expected


def photo_pins(package, context):
    for path, pin in context["photos"].items():
        require(cpu.digest(package / "inputs/photos" / path) == pin, "JPEG SHA changed: " + path)


def validate_pool(pool, token):
    pool_check(pool, token)
    heads = pool["logits"]
    expected = {"no_at_fault_collisions", "drivable_area_compliance",
                "driving_direction_compliance", "traffic_light_compliance",
                "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort"}
    require(type(pool["use_imi"]) is bool, "Invalid IMI flag")
    if pool["use_imi"]:
        expected.add("imi")
    require(set(heads) == expected, "Missing/extra logit heads")
    for name, values in dict(heads, selection_scores=pool["selection_scores"]).items():
        require(len(values) == 256 and all(type(x) in (float, int) and math.isfinite(x) for x in values),
                "Invalid finite head [256]: " + name)


def series_delta(left, right, ids):
    """Already aligned by absolute ID. Deterministic tie break only for diagnostics."""
    require(len(left) == len(right) == len(ids) == 256, "Incomplete aligned series")
    require(all(math.isfinite(x) for x in left + right), "Nonfinite delta input")
    deltas = [abs(a-b) for a, b in zip(left, right)]
    require(all(math.isfinite(x) for x in deltas), "Nonfinite absolute delta")
    lr = sorted(range(256), key=lambda i: (-left[i], ids[i]))
    rr = sorted(range(256), key=lambda i: (-right[i], ids[i]))
    ranks_l = {ids[i]: rank for rank, i in enumerate(lr)}
    ranks_r = {ids[i]: rank for rank, i in enumerate(rr)}
    mean = sum(x / 256 for x in deltas)
    require(math.isfinite(mean), "Nonfinite mean delta")
    return dict(max_abs_delta=max(deltas), mean_abs_delta=mean,
                max_delta_absolute_id=ids[max(range(256), key=lambda i: deltas[i])],
                rank_tie_break="absolute_id_ascending", ranks_equal=ranks_l == ranks_r,
                rank_changed_ids=[i for i in ids if ranks_l[i] != ranks_r[i]],
                ranks_own={str(k): v for k, v in ranks_l.items()},
                ranks_astra={str(k): v for k, v in ranks_r.items()})


def compare_pool(own, reference, token):
    validate_pool(own, token)
    validate_pool(reference, token)
    ids, other = own["candidate_ids"], reference["candidate_ids"]
    common = sorted(set(ids) & set(other))
    result = dict(own_count=len(ids), astra_count=len(other), common_count=len(common),
                  missing_ids=sorted(set(other)-set(ids)), extra_ids=sorted(set(ids)-set(other)),
                  order_equal=ids == other, own_order=ids, astra_order=other, violations=[])
    if len(common) != 256:
        result["violations"].append("absolute_id_set_not_256_of_256")
    a, b = {key: i for i, key in enumerate(ids)}, {key: i for i, key in enumerate(other)}
    bad = [i for i in common if own["trajectories"][a[i]] != reference["trajectories"][b[i]]]
    result.update(trajectory_mismatch_ids=bad, baseline_id_own=own["baseline_id"],
                  baseline_id_astra=reference["baseline_id"],
                  final_traj_equal=own["final_traj"] == reference["final_traj"])
    if bad:
        result["violations"].append("trajectory_not_exact_by_absolute_id")
    for name in ("baseline_id", "final_traj", "use_imi"):
        if own[name] != reference[name]:
            result["violations"].append(name + "_changed")
    # Do not present partial-set ranks as full-pool diagnostics.
    if len(common) != 256 or own["use_imi"] != reference["use_imi"]:
        return result
    result["heads"] = {
        name: series_delta([own["logits"][name][a[i]] for i in common],
                           [reference["logits"][name][b[i]] for i in common], common)
        for name in own["logits"]}
    result["selection_scores"] = series_delta([own["selection_scores"][a[i]] for i in common],
                                              [reference["selection_scores"][b[i]] for i in common], common)
    result["candidate_local_ranks"] = {
        str(i): dict(own=a[i], astra=b[i]) for i in common}
    return result


def local_report(current, other, token):
    report = compare_pool(current, other, token)
    report["exact_export"] = current == other
    report["other_sha256"] = sha(canonical(other))
    return report


def diagnose_local(out, token, left, right, repeat_left, repeat_right):
    """Failure-only evidence. Never substitute repeats for the original exports."""
    folder = out / "local_failure"
    folder.mkdir()

    def record(name, pool):
        save(folder / (name + ".json"), {k: v for k, v in pool.items()
                                         if not k.startswith("teacher_")})

    def diff(name, a, b):
        report = compare_pool(a, b, token)
        save(folder / (name + ".diff.json"), report)
        brief = dict(pair=name, equal=a == b, fields=[k for k in a if a[k] != b[k]],
                     common=report["common_count"], order=report["order_equal"],
                     baseline=[a["baseline_id"], b["baseline_id"]],
                     final_equal=report["final_traj_equal"],
                     bad_plans=len(report["trajectory_mismatch_ids"]))
        if "heads" in report:
            brief.update(max_logits={k: v["max_abs_delta"] for k, v in report["heads"].items()},
                         max_selection=report["selection_scores"]["max_abs_delta"])
        print("LOCAL DIFF", token, json.dumps(brief), flush=True)

    record("left", left)
    record("right", right)
    diff("original", left, right)
    a = repeat_left()
    record("left_repeat", a)
    diff("left_repeat", left, a)
    b = repeat_right()
    record("right_repeat", b)
    diff("right_repeat", right, b)
    diff("repeated_pair", a, b)


def gpu_gate(torch):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(visible and visible != "-1" and "," not in visible, "Need one Slurm-visible GPU")
    require(os.environ.get("SLURM_JOB_GPUS"), "Missing Slurm GPU allocation")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    require("A100" in props.name, "Allocated visible CUDA device is not A100: " + props.name)
    return dict(logical_index=0, name=props.name, total_memory_bytes=props.total_memory,
                cuda_visible_devices=visible, slurm_job_gpus=os.environ["SLURM_JOB_GPUS"],
                slurm_step_gpus=os.environ.get("SLURM_STEP_GPUS"), cuda_version=torch.version.cuda)


def infer(out, context, root, expected):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(1, str(root / "scripts/drivememdyn"))
    import replay_temporal as replay
    from navsim.agents.drivememdyn import error_bank
    from navsim.agents.drivesuprim.drivesuprim_config import InferConfig

    require(getattr(InferConfig(), "export_candidates", False) is False, "Diagnostic exports enabled")
    gate = gpu_gate(torch)
    save(out / "gpu.json", gate)
    device = torch.device("cuda", 0)  # logical visible index, never physical GPU0
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    teacher, transform = replay.load_teacher(root / "navsim/planning/script/config/common",
                                             CHECKPOINT, device)
    config = teacher._config
    require(getattr(config.inference, "export_candidates", False) is False
            and config.inference.save_pickle is False and config.inference.model == "teacher"
            and config.inference.use_first_stage_traj_in_infer is False
            and getattr(config.inference, "protocol", "navsim_v2") == "navsim_v2"
            and config.training is False and config.only_ori_input is True
            and config.n_camera == 3 and (config.camera_width, config.camera_height) == (2048, 512)
            and config.refinement.use_multi_stage is True
            and config.refinement.num_refinement_stage == 1 and config.refinement.topks == "256",
            "A8 teacher configuration changed")
    require(all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    vocab_sha = a8.vocab_digest(teacher._trajectory_head.vocab, a8.TEACHER_SHA)
    cpu.loaded_sources(root, expected)
    for folder in ("exports", "list_exports", "ready_exports", "ready_inputs", "parity"):
        (out / folder).mkdir()
    photos = PACKAGE / "inputs/photos"
    # Verify all 11-frame JPEGs before the first forward, not just current images.
    photo_pins(PACKAGE, context)
    for path, pin in context["photos"].items():
        with Image.open(photos / path) as image:
            pixels = np.array(image)
            require(image.mode == "RGB" and pixels.shape == (1080, 1920, 3)
                    and pixels.dtype == np.uint8 and pixels.any() and pixels.min() != pixels.max(),
                    "Invalid/constant JPEG: " + path)
    manifests, timings = {}, []
    torch.cuda.reset_peak_memory_stats(device)

    def export(prediction, token):
        a8.vocab_digest(prediction["trajectory_vocab"], a8.TEACHER_SHA)
        value = error_bank.export_candidates(
            prediction, token=token, use_imi=config.refinement.use_imi_learning_in_refinement)
        value.update(final_traj=prediction["final_traj"][0].tolist(),
                     use_imi=bool(config.refinement.use_imi_learning_in_refinement),
                     teacher_input_parity=True, teacher_final_traj_parity=True)
        validate_pool(value, token)
        return value

    with torch.no_grad():
        for episode in context["episodes"]:  # exact A8 order, seed set once
            token = episode["point"]["token"]
            frames = a8.causal_frames(episode)
            tick = time.monotonic()
            pairs = [replay.observation(f, photos, transform, device) for f in frames]
            image_list = [p[0] for p in pairs]
            status_list = [p[1].unsqueeze(0) for p in reversed(pairs)]
            reference = export(teacher(dict(camera_feature=image_list, status_feature=status_list)), token)
            arrays = []
            for path in episode["frames"][-1]["camera_paths"]:
                with Image.open(photos / path) as image:
                    arrays.append(np.array(image))
            panorama = cv2.resize(np.concatenate(
                [arrays[0][28:-28, 416:-416], arrays[1][28:-28], arrays[2][28:-28, 416:-416]],
                axis=1), (2048, 512))
            image = transform(panorama).unsqueeze(0).to(device)
            status = torch.tensor([*frames[-1]["driving_command"], *frames[-1]["ego_dynamic_state"]],
                                  dtype=torch.float32, device=device).unsqueeze(0)
            require(image.shape == (1, 3, 512, 2048) and status.shape == (1, 8)
                    and image.dtype == status.dtype == torch.float32
                    and torch.isfinite(image).all() and torch.isfinite(status).all()
                    and torch.equal(image, image_list[-1]) and torch.equal(status, status_list[0]),
                    "Local independently assembled input parity failed: " + token)
            own = export(teacher(dict(camera_feature=[image], status_feature=[status])), token)
            def again(images, statuses):
                return export(teacher(dict(camera_feature=images, status_feature=statuses)), token)

            list_report = local_report(own, reference, token)
            if list_report["violations"]:
                diagnose_local(out, token, reference, own,
                               lambda: again(image_list, status_list), lambda: again([image], [status]))
                raise ValueError("Local list/current output parity failed: " + token)
            ready_pins = {}
            for name, tensor in (("image", image), ("status", status)):
                path = out / "ready_inputs" / (token + "." + name + ".npy")
                with path.open("xb") as stream:
                    np.save(stream, tensor.cpu().numpy(), allow_pickle=False)
                loaded = np.load(path, allow_pickle=False)
                value = torch.from_numpy(loaded).to(device)
                require(torch.equal(tensor, value), "Saved ready tensor roundtrip changed")
                ready_pins[name] = dict(path=path.relative_to(out).as_posix(), sha256=cpu.digest(path),
                                        shape=list(loaded.shape), dtype=str(loaded.dtype))
                if name == "image":
                    ready_image = value
                else:
                    ready_status = value
            ready = export(teacher(dict(camera_feature=[ready_image], status_feature=[ready_status])), token)
            ready_report = local_report(own, ready, token)
            if ready_report["violations"]:
                diagnose_local(out, token, own, ready, lambda: again([image], [status]),
                               lambda: again([ready_image], [ready_status]))
                raise ValueError("Local disk-ready input output parity failed: " + token)
            save(out / "list_exports" / (token + ".json"), reference)
            save(out / "ready_exports" / (token + ".json"), ready)
            for label, report in (("list", list_report), ("ready", ready_report)):
                print("LOCAL DECISION PASS", token, label, "exact_export", report["exact_export"],
                      "max_logit", max(h["max_abs_delta"] for h in report["heads"].values()),
                      "max_selection", report["selection_scores"]["max_abs_delta"],
                      "changed_ranks", len(report["selection_scores"]["rank_changed_ids"]), flush=True)
            manifests[token] = save(out / "exports" / (token + ".json"), own)
            torch.cuda.synchronize(device)
            timings.append(dict(token=token, elapsed_s=time.monotonic()-tick))
            save(out / "parity" / (token + ".json"), dict(
                token=token, input_equal=True, list_report=list_report,
                ready_report=ready_report, ready_inputs=ready_pins,
                astra_ready_tensor_reference_exists=False,
                history_ids=episode["history"]["frame_ids"],
                image_order="oldest_to_current", status_order="current_to_oldest"))
            print("OWN EXPORT SAVED", token, flush=True)
            del pairs, image_list, status_list, image, status, ready_image, ready_status
    save(out / "inference.json", dict(seed=42, dtype="float32", batch_size=1, gpu=gate,
         teacher_path="agent.model.teacher.model", vocabulary_key=a8.TEACHER_KEY,
         vocabulary_sha256=vocab_sha, checkpoint_sha256=cpu.digest(CHECKPOINT),
         export_candidates=False, training=False, only_ori_input=True,
         use_imi=bool(config.refinement.use_imi_learning_in_refinement),
         tf32=False, cudnn_benchmark=False, timings=timings, opencv_version=cv2.__version__,
         forwards_per_episode=3, gradients_enabled=False,
         timing_scope="11-frame decode/list forward + independent current forward + disk-ready roundtrip/forward",
         peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
         imported_sources=cpu.loaded_sources(root, expected)))
    save(out / "exports.json", manifests)  # all four saved before any reference export read


def verify_own(out, context):
    manifest = read_json(cpu.regular(out / "exports.json"))
    require(set(manifest) == TOKENS, "Must save all four own exports before comparison")
    result = {}
    for folder in ("exports", "list_exports", "ready_exports", "parity"):
        require({p.name for p in (out / folder).iterdir()} == {t + ".json" for t in TOKENS},
                "Missing/extra own artifact: " + folder)
    ready_names = set()
    for token, pin in manifest.items():
        path = cpu.regular(out / "exports" / (token + ".json"))
        require(cpu.digest(path) == pin, "Own export changed: " + token)
        own = read_json(path)
        validate_pool(own, token)
        parity = read_json(cpu.regular(out / "parity" / (token + ".json")))
        for label in ("list", "ready"):
            other = read_json(cpu.regular(out / (label + "_exports") / (token + ".json")))
            report = local_report(own, other, token)
            require(not report["violations"] and report == parity[label + "_report"],
                    "Saved local decision or diagnostics changed: " + label)
        episode = next(e for e in context["episodes"] if e["point"]["token"] == token)
        require(parity["token"] == token and parity["input_equal"] is True
                and parity["history_ids"] == episode["history"]["frame_ids"]
                and parity["astra_ready_tensor_reference_exists"] is False,
                "Written local parity changed")
        require(set(parity["ready_inputs"]) == {"image", "status"}, "Incomplete ready inputs")
        for name, row in parity["ready_inputs"].items():
            filename = token + "." + name + ".npy"
            require(row["path"] == "ready_inputs/" + filename
                    and row["dtype"] == "float32"
                    and row["shape"] == ([1, 3, 512, 2048] if name == "image" else [1, 8])
                    and cpu.digest(out / row["path"]) == row["sha256"],
                    "Written ready input changed")
            ready_names.add(filename)
        result[token] = own
    require({p.name for p in (out / "ready_inputs").iterdir()} == ready_names, "Extra/missing ready tensors")
    return result


def comparison(out, context, package):
    own = verify_own(out, context)  # disk exports verified BEFORE references
    summary, violations = {}, []
    for token in sorted(TOKENS):
        reference = read_pinned(package, context["files"], "a8_reference/exports/" + token + ".json")
        try:
            summary[token] = compare_pool(own[token], reference, token)
            violations.extend(token + ":" + s for s in summary[token]["violations"])
        except Exception as error:
            summary[token] = dict(error=str(error))
            violations.append(token + ":invalid_export:" + str(error))
    return dict(status="FAIL" if violations else "PASS", violations=violations, summary=summary,
                episodes=4, own_unique_pairs=sum(len(v["candidate_ids"]) for v in own.values()),
                scope=SCOPE, query_authorized=False, scoring=False,
                acceptance="local and Astra: 256/256 absolute IDs, exact ID-to-plan, baseline ID and final_traj; finite heads/scores; exact local inputs",
                diagnostic_only="candidate order and logit/selection ranks and deltas; no numeric threshold",
                astra_ready_tensor_reference_exists=False)


def guard(out, phase):
    require(sys.version_info[:2] == (3, 9), "Python 3.9 required")
    require(os.environ.get("SLURM_JOB_ID")
            and socket.gethostname().split(".")[0] != "slurm-master01", "Slurm compute only")
    require((phase == "infer" and os.environ.get("CUDA_VISIBLE_DEVICES"))
            or (phase == "compare" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""),
            "Wrong phase CUDA visibility")
    require(out.parent == transfer.BASE / "runtime" and out.name.startswith("a9-gpu-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077,
            "Expected private fresh runtime directory")
    if phase == "infer":
        require(not list(out.iterdir()), "Inference run must be empty; never resume")
    root = Path.cwd()
    require(Path(git("rev-parse", "--show-toplevel")) == root
            and git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra")
            and not git("status", "--porcelain", "--untracked-files=all"), "Expected clean source")
    return root


def main():
    require(len(sys.argv) == 3 and sys.argv[1] in ("infer", "compare"),
            "Use a9_gpu_replay.py infer|compare RUN_DIR via run_a9_gpu_replay.sbatch")
    phase, out = sys.argv[1], Path(sys.argv[2])
    root = guard(out, phase)
    os.umask(0o077)
    tick = time.monotonic()
    try:
        if phase == "infer":
            for folder in ("tmp", "private_cache"):
                (out / folder).mkdir()
        os.environ.update(TMPDIR=str(out / "tmp"), XDG_CACHE_HOME=str(out / "private_cache"),
                          MPLCONFIGDIR=str(out / "private_cache/matplotlib"))
        context = input_context(PACKAGE)
        expected = runtime_pins(root, context)
        revision = git("rev-parse", "HEAD")
        own_pins = {str(p): cpu.digest(p) for p in Path(__file__).parent.glob("*.py")}
        if phase == "infer":
            packages = {n: importlib.metadata.version(n)
                        for n in context["request"]["environment"]["observed"]["packages"]}
            require(packages == context["request"]["environment"]["observed"]["packages"],
                    "A8 package versions changed")
            input_names = {"inputs/photos/" + p for p in context["photos"]}
            save(out / "execution.json", dict(revision=revision, dirty=False,
                 command=sys.argv, python=sys.version, platform=platform.platform(),
                 host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"], packages=packages,
                 package_index_sha256=transfer.INDEX, package_marker_sha256=transfer.MARKER,
                 astra_source_profile="astra_diagnostic_export_off", runtime_source_profile="reference",
                 helper_pins=own_pins, input_files={n: r for n, r in context["files"].items()
                 if n.startswith("inputs/a7/") or n in input_names},
                 scoring=False, query_authorized=False))
            infer(out, context, root, expected)
            verify_own(out, context)
        else:
            execution = read_json(cpu.regular(out / "execution.json"))
            require(execution["revision"] == revision and execution["dirty"] is False
                    and execution["helper_pins"] == own_pins
                    and execution["job_id"] == os.environ["SLURM_JOB_ID"],
                    "Inference/comparison provenance changed")
            require(read_json(out / "infer_runtime.json")["exit_status"] == 0, "Inference not completed")
            inference = read_json(cpu.regular(out / "inference.json"))
            require(inference["seed"] == 42 and inference["dtype"] == "float32"
                    and inference["batch_size"] == 1
                    and inference["vocabulary_sha256"] == a8.TEACHER_SHA
                    and inference["vocabulary_key"] == a8.TEACHER_KEY
                    and inference["checkpoint_sha256"] == cpu.digest(CHECKPOINT)
                    and inference["tf32"] is False and inference["cudnn_benchmark"] is False
                    and inference["export_candidates"] is False
                    and inference["training"] is False and inference["only_ori_input"] is True
                    and inference["gradients_enabled"] is False
                    and {t["token"] for t in inference["timings"]} == TOKENS,
                    "Written inference settings changed")
            report = comparison(out, context, PACKAGE)
            save(out / "comparison.json", report)
            require(read_json(out / "comparison.json") == comparison(out, context, PACKAGE),
                    "Written comparison changed")
            require(report["status"] == "PASS", "Strict GPU parity failed: " + str(report["violations"]))
        require(input_context(PACKAGE) == context, "Input metadata changed")
        photo_pins(PACKAGE, context)
        runtime_pins(root, context)
        require(git("rev-parse", "HEAD") == revision
                and not git("status", "--porcelain", "--untracked-files=all")
                and own_pins == {str(p): cpu.digest(p) for p in Path(__file__).parent.glob("*.py")},
                "Source changed during run")
        import resource
        save(out / (phase + "_runtime.json"), dict(exit_status=0, elapsed_s=time.monotonic()-tick,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             imported_sources=cpu.loaded_sources(root, expected)))
        if phase == "compare":
            artifacts = {p.relative_to(out).as_posix(): cpu.digest(p)
                         for p in out.rglob("*") if p.is_file()}
            marker = dict(status="PASS", artifacts=artifacts, scoring=False, scope=SCOPE,
                          query_authorized=False, strict_unique_pairs=1024)
            save(out / "verification.pending.json", marker)
            require(read_json(out / "verification.pending.json") == marker, "Marker roundtrip changed")
            require(all(cpu.digest(out / n) == pin for n, pin in artifacts.items()), "Final artifact changed")
            require(read_json(out / "comparison.json") == comparison(out, context, PACKAGE),
                    "Final comparison changed")
            os.link(out / "verification.pending.json", out / "verified.json")
            require(read_json(out / "verified.json") == marker, "Published marker changed")
            print("VERIFIED_SHA256=" + cpu.digest(out / "verified.json"), flush=True)
            print("A9.4.3 GPU REPLAY PASS (engineering evidence only; NO scoring)", flush=True)
    except Exception:
        save(out / (phase + "_failure.json"), dict(exit_status=1, elapsed_s=time.monotonic()-tick,
                                                  error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
