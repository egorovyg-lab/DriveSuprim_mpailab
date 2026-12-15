"""Five-log input-only smoke check. No bank, scorer, targets or tuning."""

import hashlib
import os
import pickle
import sys
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

# Frozen from the 2026-12-13 input audit: raw frames, gaps, queries, ready 10/15/20s.
LOGS = [
    ("2021.05.25.14.16.10_veh-35_00083_00485", (804, 0, 79, 79, 79, 79)),
    ("2021.06.28.13.53.26_veh-26_00492_00696", (407, 1, 92, 92, 92, 92)),
    ("2021.08.30.14.54.34_veh-40_00334_00419", (170, 0, 31, 29, 27, 27)),
    ("2021.09.16.16.20.27_veh-08_02435_02525", (180, 0, 39, 33, 29, 27)),
    ("2021.10.06.08.16.17_veh-52_00032_00170", (276, 0, 81, 80, 80, 80)),
]
CHECKPOINT = "73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21"
SPLIT = "46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2"


def observation(frame, sensors, transform, device):
    """Only the current 3-camera teacher crop (drivesuprim_features.py:137–158)."""
    parts = []
    for camera in ("CAM_L0", "CAM_F0", "CAM_R0"):
        rel = Path(frame["cams"][camera]["data_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Bad sensor path: {rel}")
        with Image.open(sensors / rel) as image:
            pixels = np.array(image)
        if pixels.shape != (1080, 1920, 3) or pixels.dtype != np.uint8:
            raise ValueError(f"Unexpected image: {rel}")
        if camera == "CAM_L0" and not pixels.any():
            raise ValueError("Empty left image")
        parts.append(pixels[28:-28] if camera == "CAM_F0" else pixels[28:-28, 416:-416])
    panorama = cv2.resize(np.concatenate(parts, axis=1), (2048, 512))
    command, dynamics = frame["driving_command"], frame["ego_dynamic_state"]
    if len(command) != 4 or len(dynamics) != 4:
        raise ValueError("Expected command[4] and velocity/acceleration[4]")
    status = torch.tensor([*command, *dynamics], dtype=torch.float32, device=device)
    return transform(panorama).unsqueeze(0).to(device), status


def load_teacher(common, path, device):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    cfg = OmegaConf.load(common / "agent/drivesuprim_agent_r34.yaml")
    cfg.checkpoint_path = str(path)
    cfg.config.training = False
    cfg.config.only_ori_input = True
    agent = instantiate(cfg)
    weights = torch.load(path, map_location="cpu")["state_dict"]
    agent.load_state_dict({k.replace("agent.", ""): v for k, v in weights.items()}, strict=True)
    agent.eval()
    return agent.model.teacher.model.to(device), agent.get_feature_builders()[0].teacher_ori_augmentation


@torch.no_grad()
def replay(teacher, transform, frames, sensors, tokens, log, device):
    # A8 reuses observation/load_teacher in a checkout without the replay buffer.
    from navsim.agents.drivememdyn.temporal_memory import TemporalMemoryBuffer

    memory = TemporalMemoryBuffer()
    ready = [0, 0, 0]
    queries = gaps = 0
    previous = None
    checked = False
    elapsed = 0.0
    torch.cuda.synchronize(device)
    peak_start = torch.cuda.memory_allocated(device)
    last_observations = deque(maxlen=41)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for i, frame in enumerate(frames):
        now = int(frame["timestamp"])
        image, status = observation(frame, sensors, transform, device)
        last_observations.append((now, status))
        query = frame["token"] in tokens
        # Compare on the first official query in each log. Only the reference
        # repeats a forward; other frames are encoded once, including non-queries.
        compare = query and not checked
        if compare:
            inputs = {"camera_feature": [image], "status_feature": [status.unsqueeze(0)]}
            reference = teacher(inputs)["final_traj"].clone()
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with memory.capture(teacher._backbone, log, now, status):
            if query:
                output = teacher({"camera_feature": [image], "status_feature": [status.unsqueeze(0)]})
            else:
                teacher._backbone(image, masks=None, return_class_token=False)
        torch.cuda.synchronize(device)
        elapsed += perf_counter() - tick
        if previous is not None and not 450_000 <= now - previous <= 550_000:
            gaps += 1
            if len(memory) != 1:
                raise RuntimeError("History crossed a timestamp discontinuity")
        previous = now
        if query:
            queries += 1
            for j, seconds in enumerate((10, 15, 20)):
                ready[j] += int(memory.ready(seconds))
            if compare:
                if not torch.equal(reference, output["final_traj"]):
                    raise RuntimeError("Passive capture changed teacher final_traj")
                checked = True
            if ready[-1] == 1 and memory.ready():
                snapshot = memory.snapshot()
                times, statuses = zip(*last_observations)
                if (not torch.equal(snapshot.visual_features[-1], output["patch_token"][0])
                        or not torch.equal(snapshot.ego_status, torch.stack(statuses))
                        or snapshot.timestamps != times or len(snapshot.timestamps) != 41):
                    raise RuntimeError("Snapshot misaligned")
                del snapshot
            del output
        if (i + 1) % 100 == 0:
            print(log, "frames:", i + 1, flush=True)
    peak = torch.cuda.max_memory_allocated(device) - peak_start
    print(log, "parity:", checked, "wall_s:", round(perf_counter() - start, 2),
          "mean_forward_and_capture_ms:", round(1000 * elapsed / max(len(frames), 1), 2),
          "peak_above_model_MiB:", round(peak / 2**20, 2), flush=True)
    return (len(frames), gaps, queries, *ready)


def main(rank):
    from omegaconf import OmegaConf

    if rank not in range(4) or torch.cuda.device_count() != 4:
        raise RuntimeError("Expected one of four ranks and four visible GPUs")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    common = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/common"
    split = common / "train_test_split/scene_filter/navtest.yaml"
    if hashlib.sha256(split.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SPLIT:
        raise ValueError("Unexpected navtest.yaml")
    tokens = set(OmegaConf.load(split).tokens)
    dataset = Path(os.environ["OPENSCENE_DATA_ROOT"])
    path = Path(os.environ["NAVSIM_EXP_ROOT"]) / "model_ckpt/drivesuprim_r34.ckpt"
    teacher, transform = load_teacher(common, path, device)
    print("rank", rank, torch.__version__, torch.cuda.get_device_name(device), "seed=42", flush=True)
    for log, expected in LOGS[rank::4]:
        raw = (dataset / "navsim_logs/test" / (log + ".pkl")).read_bytes()
        print(log, "pickle_sha256", hashlib.sha256(raw).hexdigest(), flush=True)
        actual = replay(teacher, transform, pickle.loads(raw), dataset / "sensor_blobs/test",
                        tokens, log, device)
        if actual != expected:
            raise RuntimeError(f"{log}: got {actual}, expected {expected}")
        print("LOG PASS", log, actual, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
