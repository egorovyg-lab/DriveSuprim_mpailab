"""A9.5 single-A100 causal-only phase. Never opens offline payloads or scores."""
import importlib.metadata
import os
import sys
import time
import uuid
from pathlib import Path

import a9_pilot as pilot
from a8_contract import read_json, save
from catalog_tables import require


def infer(out, context, expected, manifest_pin):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    root = Path.cwd()
    sys.path.insert(1, str(root / "scripts/drivememdyn"))
    import replay_temporal as replay
    from navsim.agents.drivememdyn import error_bank
    from navsim.agents.drivesuprim.drivesuprim_config import InferConfig

    require(getattr(InferConfig(), "export_candidates", False) is False, "Diagnostic export enabled")
    gate = pilot.gpu.gpu_gate(torch)
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    teacher, transform = replay.load_teacher(root / "navsim/planning/script/config/common",
                                            pilot.gpu.CHECKPOINT, device)
    c = teacher._config
    require(getattr(c.inference, "export_candidates", False) is False
            and c.inference.save_pickle is False and c.inference.model == "teacher"
            and c.inference.use_first_stage_traj_in_infer is False
            and getattr(c.inference, "protocol", "navsim_v2") == "navsim_v2"
            and c.training is False and c.only_ori_input is True and c.n_camera == 3
            and (c.camera_width, c.camera_height) == (2048, 512)
            and c.refinement.use_multi_stage is True
            and c.refinement.num_refinement_stage == 1 and c.refinement.topks == "256",
            "A8 teacher configuration changed")
    require(all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    pilot.a8.vocab_digest(teacher._trajectory_head.vocab, pilot.a8.TEACHER_SHA)
    pilot.cpu.loaded_sources(root, expected)
    pilot.gpu.photo_pins(pilot.gpu.PACKAGE, context)
    photos = pilot.gpu.PACKAGE / "inputs/photos"
    # Validate all selected history JPEGs before the first forward.
    for path in context["photos"]:
        with Image.open(photos / path) as image:
            pixels = np.array(image)
            require(image.mode == "RGB" and pixels.shape == (1080, 1920, 3)
                    and pixels.dtype == np.uint8 and pixels.any() and pixels.min() != pixels.max(),
                    "Invalid JPEG: " + path)
    with torch.no_grad():
        for episode in context["episodes"]:
            token = episode["point"]["token"]
            done = pilot.accepted(out, "infer", token, manifest_pin)
            if done is not None:
                pilot.verify_inference(done, token)
                print("REUSE INFERENCE", token, flush=True)
                continue
            dest = pilot.transaction(out, "infer", token, manifest_pin)
            tick = time.monotonic()
            frames = pilot.a8.causal_frames(episode)
            image, status = replay.observation(frames[-1], photos, transform, device)
            status = status.unsqueeze(0)
            require(image.shape == (1, 3, 512, 2048) and status.shape == (1, 8)
                    and image.dtype == status.dtype == torch.float32
                    and torch.isfinite(image).all() and torch.isfinite(status).all(),
                    "Invalid current tensors")
            torch.cuda.reset_peak_memory_stats(device)
            prediction = teacher(dict(camera_feature=[image], status_feature=[status]))
            pilot.a8.vocab_digest(prediction["trajectory_vocab"], pilot.a8.TEACHER_SHA)
            value = error_bank.export_candidates(
                prediction, token=token, use_imi=c.refinement.use_imi_learning_in_refinement)
            value.update(final_traj=prediction["final_traj"][0].tolist(),
                         use_imi=bool(c.refinement.use_imi_learning_in_refinement))
            pilot.validate_pool(value, token)
            torch.cuda.synchronize(device)
            save(dest / "export.json", value)
            save(dest / "inference.json", dict(
                seed=42, dtype="float32", batch_size=1, teacher_sha256=pilot.a8.TEACHER_SHA,
                input_mode="current", gradients_enabled=False, tf32=False, cudnn_benchmark=False,
                gpu=gate, elapsed_s=time.monotonic()-tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                worker=pilot.usage(), input_frame=frames[-1]["token"],
                checkpoint_sha256=pilot.gpu.pre.WEIGHTS,
                vocabulary_key=pilot.a8.TEACHER_KEY))
            pilot.verify_inference(dest, token)
            pilot.commit(out, "infer", token, dest, manifest_pin)
            print("ACCEPTED INFERENCE", token, flush=True)


def main():
    require(len(sys.argv) == 2, "Use a9_pilot_gpu.py RUN_DIR")
    from a9_pilot_cpu import guard, lock, invocation, no_active_workers
    out = Path(sys.argv[1])
    guard(out, gpu=True)
    with lock(out):
        tick = time.monotonic()
        try:
            no_active_workers(out)
            if not (out / "manifest.json").exists():
                require({p.name for p in out.iterdir()} <=
                        {"pilot.lock"} | {"worker-" + str(n) + ".lock" for n in range(4)},
                        "Unowned nonempty pilot directory; use a fresh run")
            context = pilot.input_context(pilot.gpu.PACKAGE)
            expected = pilot.gpu.runtime_pins(Path.cwd(), context)
            packages = {n: importlib.metadata.version(n)
                        for n in context["request"]["environment"]["observed"]["packages"]}
            require(packages == context["request"]["environment"]["observed"]["packages"],
                    "A8 package versions changed")
            manifest = pilot.identity(context, Path.cwd())
            manifest_pin = pilot.bound_manifest(out, manifest, create=True)
            private = out / ("gpu-private-" + uuid.uuid4().hex)
            private.mkdir()
            for name in ("tmp", "cache"):
                (private / name).mkdir()
            os.environ.update(TMPDIR=str(private / "tmp"), XDG_CACHE_HOME=str(private / "cache"),
                              MPLCONFIGDIR=str(private / "cache/matplotlib"))
            tokens = [e["point"]["token"] for e in context["episodes"]]
            pilot.registry(out, "infer", tokens)
            infer(out, context, expected, manifest_pin)
            require(pilot.input_context(pilot.gpu.PACKAGE) == context, "Inputs changed")
            require(pilot.identity(context, Path.cwd()) == manifest, "Source changed")
            pilot.gpu.runtime_pins(Path.cwd(), context)
            pilot.gpu.photo_pins(pilot.gpu.PACKAGE, context)
            pilot.cpu.loaded_sources(Path.cwd(), expected)
            for token in tokens:
                pilot.verify_inference(pilot.accepted(out, "infer", token, manifest_pin), token)
            invocation(out, "infer", tick, 0)
            print("A9.5 INFERENCE PASS: 12 episodes, 3072 pairs; NO scoring", flush=True)
        except BaseException:
            invocation(out, "infer", tick, 1)
            raise


if __name__ == "__main__":
    main()
