"""Four native A9 replays, two frozen Current pairs. No training or scorer."""
from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.b1 import latent
from scripts.drivememdyn.h2 import e10, old, run
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require


HERE = Path(__file__).resolve().parent
ROOTS = {"pilot": RUNTIME / "a9-pilot-bank.wnRW5Ge4",
         "remaining": RUNTIME / "a9-bulk-bank.pE7ITAXw"}
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")
COMMANDS = {"left": [1, 0, 0, 0], "forward": [0, 1, 0, 0], "right": [0, 0, 1, 0]}
CHECKPOINT = s1.ROOT / "exp_v2/model_ckpt/drivesuprim_r34.ckpt"
VOCAB = "18a101fb60587aa7de811c71e4652f4009e3ddd4a9323148e505c744cfc5f78e"
SOURCES = {"navsim": "41a228d3ce270d0b57fd2d47a8ffc3ebe7d48212",
           "traj_final/test_8192_kmeans.npy": "a86505506bb33df0620deab2d52f37074798897d",
           "scripts/drivememdyn/replay_temporal.py": "3881f527ee5130a87c2e0e1376e5fe411b25cf03",
           "scripts/drivememdyn/b1/latent.py": "fb2e9fa4772710f522a418eca01047237fc3163b"}


def select_pairs(centers, pools, origins):
    """Eligibility already checked on full pools by old.rankings; never backfill."""
    require(len(centers) == len(pools) == len(origins), "Center order")
    used, pairs = set(), []
    for i, pool in enumerate(pools):
        j = pool[0]
        require(type(j) is int and 0 <= j < len(centers), "Current index")
        q, d = centers[i], centers[j]
        require(q["prefix"] != d["prefix"] and q["command"] == d["command"]
                and q["token"] != d["token"], "Ineligible Current donor")
        tokens = {q["token"], d["token"]}
        if used & tokens or origins[i] not in ROOTS or origins[j] not in ROOTS:
            continue
        pairs.append((i, j))
        used.update(tokens)
        if len(pairs) == 2:
            return pairs
    raise ValueError("Need two disjoint native Current pairs")


class PhotoSnapshot:
    """Keep the 12 verified JPEGs in memory, not a second copy on disk."""
    def __init__(self, root):
        self.root = root
        self.data = {}

    def pin(self, path, ref):
        self.data[path] = pinned_bytes(self.root / path, ref["sha256"], ref["size"])

    def __truediv__(self, rel):
        # Frozen replay.observation calls Image.open(sensors / rel).
        return BytesIO(self.data[rel.as_posix()])


def current_frame(center, frame, files, photos):
    log, paths = frame["log_name"], frame["camera_paths"]
    command, dynamics = frame["driving_command"], frame["ego_dynamic_state"]
    require(frame["token"] == center["token"] == center["frame_ids"][-1]
            and frame["session_id"] == center["prefix"] == log.rsplit("_", 2)[0]
            and len(command) == len(dynamics) == 4 and all(map(old.finite, command + dynamics))
            and command == COMMANDS[center["command"]]
            and len(paths) == 3, "Current frame identity/status")
    cams, pins = {}, {}
    for name, path in zip(CAMERAS, paths):
        parts = path.split("/")
        require(len(parts) == 3 and parts[:2] == [log, name]
                and all(p not in ("", ".", "..") for p in parts), "Camera order/path")
        ref = files["inputs/photos/" + path]
        require(type(ref["size"]) is int and ref["size"] > 0, "JPEG size")
        photos.pin(path, ref)
        cams[name] = dict(data_path=path)
        pins[path] = dict(sha256=ref["sha256"], size=ref["size"])
    return dict(cams=cams, driving_command=command, ego_dynamic_state=dynamics), pins


def reference(row):
    files, token = row["files"], row["token"]
    ref = files["infer/export.json"]
    path = Path(ref["path"])
    require(ref["sha256"] == files["score/export.json"]["sha256"]
            and path.parent.parent == ROOTS[row["origin"]] / "attempts/infer" / token
            and path.name == "export.json", "Inference export binding")
    expected = read(path, ref["sha256"])
    require(expected["token"] == token and expected["candidate_ids"] == row["absolute_ids"],
            "A9.7 export identity")
    return expected


def prepare():
    _, meta, source = e10.cache(RUNTIME / e10.OLD[0], e10.OLD[1], "old")
    centers = meta["centers"]
    # Mixed metadata: project origin only for selection; never pass bank rows to match.
    rows = s1.bank(s1.SOURCE / "verified.json", s1.SOURCE / "index.json")
    origins = [r["origin"] for r in rows]
    require(Counter(origins) == {"a8": 4, "pilot": 12, "remaining": 1164}
            and all((c["token"], c["command"]) == (r["token"], r["command"])
                    for c, r in zip(centers, rows)), "A9.7/H1 order")
    pairs = select_pairs(centers, old.rankings(centers), origins)
    seal = read(old.PACK / "verified.json", old.PACK_MARKER)
    require(seal["status"] == "PASS" and seal["query_authorized"] is False
            and seal["index_sha256"] == old.PACK_INDEX, "A9 package seal")
    files = read(old.PACK / "index.json", old.PACK_INDEX)["files"]
    require(len(files) == seal["files"] == 29044, "A9 package size")
    photos = PhotoSnapshot(old.PACK / "inputs/photos")
    episodes, samples = [], []
    for pair in pairs:
        for i in pair:
            c, row = centers[i], rows[i]
            k = c["frame_rows"][-1]
            frame, pins = current_frame(c, meta["frames"][k], files, photos)
            expected = reference(row)
            episodes.append(dict(center_row=i, frame_row=k, token=c["token"], prefix=c["prefix"],
                                 command=c["command"], origin=origins[i], photos=pins,
                                 export=row["files"]["infer/export.json"],
                                 candidate_ids=expected["candidate_ids"], baseline_id=expected["baseline_id"]))
            samples.append((frame, expected))
    plan = dict(episodes=episodes, pairs=[[0, 1], [2, 3]], h1_sha256=source["verified_sha256"],
                current_sha256=old.RANK_PIN, a97_sha256=s1.MARKER, index_sha256=s1.INDEX,
                package_sha256=old.PACK_MARKER, package_index_sha256=old.PACK_INDEX)
    return plan, samples, photos


def check_teacher(teacher):
    c = teacher._config
    r = c.refinement
    require(c.backbone_type == "resnet34" and c.training is False and c.only_ori_input is True
            and c.n_camera == 3 and (c.camera_width, c.camera_height) == (2048, 512)
            and c.inference.model == "teacher" and c.inference.save_pickle is False
            and getattr(c.inference, "export_candidates", False) is False
            and c.inference.use_first_stage_traj_in_infer is False
            and c.inference.protocol == "navsim_v2" and r.use_multi_stage is True
            and r.num_refinement_stage == 1 and r.stage_layers == "3" and r.topks == "256"
            and r.use_mid_output is True and r.use_separate_stage_heads is True
            and r.use_imi_learning_in_refinement is True, "R34 teacher configuration")
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            and not torch.backends.cudnn.benchmark and all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 and p.is_cuda for p in teacher.parameters()),
            "Expected CUDA eval FP32 teacher")
    v = teacher._trajectory_head.vocab
    require(v.shape == (8192, 40, 3) and v.dtype == torch.float32
            and s1.digest(v.detach().cpu().numpy().tobytes(order="C")) == VOCAB, "Teacher vocabulary")


def extract(teacher, observe, samples):
    keys = []
    with torch.no_grad():
        for frame, expected in samples:
            token = expected["token"]
            print("B1 capture", token)
            image, status = observe(frame)
            keys.append(latent.capture(teacher, image, status.unsqueeze(0), token=token, expected=expected))
    return keys


def store_and_match(out, pins, plan, keys):
    episodes = plan["episodes"]
    require(len(episodes) == len(keys) == 4 and plan["pairs"] == [[0, 1], [2, 3]]
            and len({k.token for k in keys}) == 4 and all(
                k.token == e["token"] and list(k.ids) == e["candidate_ids"] and e["baseline_id"] in k.ids
                for k, e in zip(keys, episodes)), "Plan/key order")
    raw = np.stack([k.vectors.numpy() for k in keys])
    stream = BytesIO()
    np.save(stream, raw, allow_pickle=False)
    data = stream.getvalue()
    path = out / "keys.npy"
    with path.open("xb") as f:
        f.write(data)
    pins[path.name] = s1.digest(data)
    saved = np.load(BytesIO(pinned_bytes(path, pins[path.name])), allow_pickle=False)
    require(saved.dtype == np.float32 and saved.shape == (4, 256, 256)
            and np.array_equal(saved, raw), "Key roundtrip")
    restored = [latent.PlanKeys(e["token"], tuple(e["candidate_ids"]), torch.from_numpy(z))
                for e, z in zip(episodes, saved)]
    results = []
    for i, j in plan["pairs"]:
        q, d = restored[i], restored[j]
        matches = latent.match(q, d)
        counts = Counter(m.donor_id for m in matches.values())
        require(tuple(matches) == q.ids and set(counts) <= set(d.ids), "Match coverage")
        rows = [dict(current_id=k, donor_id=m.donor_id, cosine=m.cosine, tied=m.tied)
                for k, m in matches.items()]
        results.append(dict(current=q.token, donor=d.token, distinct=len(counts),
                            max_count=max(counts.values()), ties=sum(m.tied for m in matches.values()),
                            rows=rows))
    return run.publish(out, pins, "matches.json", results)


def main():
    start = time.monotonic()
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["B1_REV"]
    run.check_revision(rev)
    require(all(run.git("rev-parse", "HEAD:" + p) == pin for p, pin in SOURCES.items()),
            "Frozen source mismatch")
    out = Path(os.environ["B1_RUN"])
    require(out.parent == RUNTIME and out.name.startswith("core-b1-" + job + ".")
            and out.resolve(strict=True) == out and not any(out.iterdir()), "Fresh B1 output required")
    require(os.environ["B1_AUDIT_OK"] == "yes" and job.isdigit()
            and all(os.environ[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and all(os.environ[k] not in ("", "-1") and "," not in os.environ[k]
                    for k in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS"))
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single GPU allocation")
    gpu = torch.cuda.get_device_properties(0)
    require("A100" in gpu.name, "Expected A100")
    pins = {}
    plan, samples, photos = prepare()
    plan = run.publish(out, pins, "plan.json", plan)
    print("PLAN_SHA256=" + pins["plan.json"])

    import cv2
    from scripts.drivememdyn import replay_temporal as replay
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda", 0)
    teacher, transform = replay.load_teacher(Path.cwd() / "navsim/planning/script/config/common",
                                             CHECKPOINT, device)
    check_teacher(teacher)
    require(all(Path(m.__file__).resolve().is_relative_to(Path.cwd() / "navsim")
                for name, m in list(sys.modules.items()) if name.startswith("navsim.")
                and getattr(m, "__file__", None)), "Non-local NAVSIM import")

    def observe(frame):
        return replay.observation(frame, photos, transform, device)

    keys = extract(teacher, observe, samples)
    check_teacher(teacher)
    results = store_and_match(out, pins, plan, keys)
    print("current donor distinct/256 max_count/256 ties/256")
    for row in results:
        print(*(row[k] for k in ("current", "donor", "distinct", "max_count", "ties")))
    run.publish(out, pins, "execution.json", dict(
        job=job, revision=rev, dirty=False, host=platform.node(), python=sys.version,
        command=[sys.executable, "-Bu", "-m", "scripts.drivememdyn.b1.pilot"],
        sources=SOURCES, protocol_sha256=s1.digest((HERE / "PROTOCOL.md").read_bytes()),
        torch=str(torch.__version__), numpy=np.__version__, opencv=cv2.__version__, cuda=torch.version.cuda,
        gpu=gpu.name, gpu_bytes=gpu.total_memory, visible=os.environ["CUDA_VISIBLE_DEVICES"],
        allocated=os.environ["SLURM_JOB_GPUS"], peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
        other_new_upper_bytes=int(os.environ["B1_OTHER_NEW_UPPER_BYTES"]), elapsed_s=time.monotonic()-start,
        checkpoint_sha256=replay.CHECKPOINT, vocabulary_sha256=VOCAB, seed=42, batch_size=1,
        teacher="R34 navsim_v2 eval current", refinement="3 layers, 256, IMI", precision="fp32",
        tf32=False, cudnn_benchmark=False, matcher="cpu fp64 cosine", export_parity=len(keys),
        heads_per_episode=9, training=False, rescoring=False, query_authorized=False))
    pin = run.seal(out, "verified.json", "core-b1-native-a9-pilot-v1", pins, rev, job)
    print("VERIFIED_SHA256=" + pin)
    print("CORE B1 PILOT PASS; engineering only")


if __name__ == "__main__":
    main()
