"""H1 input-only feature/cache stage. Entry: run_gpu.sbatch; never opens labels."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import a8_runtime as a8
import a9_gpu_replay as gpu
import a9_transfer as transfer
from catalog_tables import FIELDS, canonical, require, unique

SCHEMA = "h1-spatial-cache-v1"
SCOPE = "causal_bank_features_and_aligned_cosines_only"
COUNTS = (1180, 9652, 28956)
BASE = transfer.BASE / "runtime"


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def digest(path):
    require(path.is_file() and path.resolve(strict=True) == path, "Unsafe/missing file: " + str(path))
    return transfer.digest(path)


def save(path, value):
    raw = canonical(value) + b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(path.read_bytes() == raw, "JSON roundtrip")


def prefix(log):
    match = re.fullmatch(r"(.+_veh-[^_]+)_(\d+)_(\d+)", log)
    require(match is not None and int(match[2]) <= int(match[3]), "Invalid segmented log")
    return match[1]


def projection(histories, frames, cameras, pool, expected=COUNTS):
    """Validate the COMPLETE frozen bank, not a score-selected cohort."""
    for name, rows, key in (("bank_history", histories, "token"),
                            ("bank_frames", frames, "token"),
                            ("bank_cameras", cameras, "path")):
        require(all(isinstance(r, dict) and set(r) == FIELDS[name] for r in rows),
                "Non-observation fields: " + name)
        require(len({r[key] for r in rows}) == len(rows), "Duplicate " + name)
    hs = {r["token"]: r for r in histories}
    fs = {r["token"]: r for r in frames}
    cs = {r["path"]: r for r in cameras}
    require(len(pool) == len(set(pool)) and set(pool) == set(hs), "Center coverage")
    require(expected is None or (len(hs), len(fs), len(cs)) == expected, "Frozen counts changed")
    used, paths, observations, centers = set(), set(), {}, []
    for token in sorted(hs):
        require(re.fullmatch("[0-9a-f]{16}", token) is not None, "Invalid center token")
        h = hs[token]
        ids = h["frame_ids"]
        require(isinstance(ids, list) and len(ids) == len(set(ids)) == 11 and ids[-1] == token,
                "History identity/order")
        require(set(ids) <= set(fs), "Missing history frame")
        rows = [fs[t] for t in ids]
        f = rows[-1]
        require(h["session_id"] == prefix(h["log_name"]), "Prefix mismatch")
        for r in rows:
            require(re.fullmatch("[0-9a-f]{16}", r["token"]) is not None
                    and type(r["index"]) is int and r["index"] >= 0
                    and type(r["timestamp_us"]) is int and r["timestamp_us"] >= 0,
                    "Invalid frame identity")
            for name in ("ego_dynamic_state", "driving_command"):
                require(isinstance(r[name], list) and len(r[name]) == 4
                        and all(type(v) in (float, int) and math.isfinite(v) for v in r[name]),
                        "Invalid finite status")
        require(f["driving_command"] in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]),
                "Unknown/invalid current command")
        label = ("left", "forward", "right")[f["driving_command"].index(1)]
        point = dict(token=token, log=h["log_name"], prefix=h["session_id"], index=f["index"],
                     time_us=h["timestamp_us"], cell=f["map_name"] + "/" + label)
        obs = a8.causal_frames(dict(point=point, history=h, frames=rows))
        require(abs(obs[-1]["timestamp"]-obs[0]["timestamp"]-5000000) <= 100000,
                "History duration changed")
        for r, observation in zip(rows, obs):
            observations[r["token"]] = observation
            for path in r["camera_paths"]:
                require(path in cs, "Missing camera")
                camera = cs[path]
                require(type(camera["size"]) is int and camera["size"] > 0
                        and re.fullmatch("[0-9a-f]{64}", camera["sha256"]) is not None,
                        "Invalid photo pin")
                paths.add(path)
        used.update(ids)
        centers.append(dict(token=token, prefix=h["session_id"], command=label, frame_ids=ids))
    require(used == set(fs) and paths == set(cs), "Missing/extraneous causal rows")
    tokens = sorted(fs)
    lookup = {t: i for i, t in enumerate(tokens)}
    for c in centers:
        c["frame_rows"] = [lookup[t] for t in c["frame_ids"]]
    # No map is persisted as a feature or used for pair eligibility.
    metadata = [{k: fs[t][k] for k in ("token", "log_name", "session_id", "index",
                "timestamp_us", "ego_dynamic_state", "driving_command", "camera_paths")} for t in tokens]
    return dict(centers=centers, frames=metadata, observations=[observations[t] for t in tokens],
                photos={p: cs[p] for p in sorted(paths)})


def input_context(package, expected=COUNTS):
    # This existing helper reads ONLY metadata, role control, A8 input provenance,
    # and the three causal tables. NOT package_context/transfer.verify/audit.authenticate.
    context = gpu.input_context(package)
    files = context["files"]
    tables = []
    for name in ("bank_history", "bank_frames", "bank_cameras"):
        path = gpu.cpu.pinned(package, files, "inputs/a7/" + name + ".jsonl")
        tables.append([decode(line) for line in path.read_bytes().splitlines()])
    assignment = gpu.read_pinned(package, files, "control/assignment.json")
    view = projection(*tables, assignment["pool"], expected=expected)
    for p, r in view["photos"].items():
        require(files["inputs/photos/" + p]["sha256"] == r["sha256"]
                and files["inputs/photos/" + p]["size"] == r["size"], "JPEG/table mismatch")
    context.update(view)
    context["photos"] = {p: r["sha256"] for p, r in view["photos"].items()}
    return context


def eligible_pairs(centers):
    """Stable unordered pairs; symmetric cosine can be reused in both directions."""
    from similarity import eligible_indices
    prefixes = [c["prefix"] for c in centers]
    commands = [c["command"] for c in centers]
    return [(i, j) for i, c in enumerate(centers)
            for j in eligible_indices(c["prefix"], c["command"], prefixes, commands) if i < j]


def block_plan(centers, pairs, block_size):
    """Flat output slot k=pair_row*11+time; ONLY aligned, eligible edges."""
    import numpy as np
    require(type(block_size) is int and 1 <= block_size <= 1024, "Invalid block size")
    require(len(centers) > 0 and all(len(c["frame_rows"]) == 11
            and all(type(i) is int and i >= 0 for i in c["frame_rows"]) for c in centers),
            "Invalid center frame rows")
    rows = np.array([c["frame_rows"] for c in centers], dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(pairs):
        return pairs, []
    require((pairs[:, 0] >= 0).all() and (pairs[:, 0] < pairs[:, 1]).all()
            and (pairs[:, 1] < len(centers)).all(), "Invalid pair indices")
    require(all(centers[int(i)]["prefix"] != centers[int(j)]["prefix"]
                and centers[int(i)]["command"] == centers[int(j)]["command"] for i, j in pairs),
            "Ineligible pair")
    pair_keys = pairs[:, 0]*len(centers)+pairs[:, 1]
    require((pair_keys[1:] > pair_keys[:-1]).all(), "Duplicate/unsorted pairs")
    left = rows[pairs[:, 0]].reshape(-1)
    right = rows[pairs[:, 1]].reshape(-1)
    lo, hi = np.minimum(left, right), np.maximum(left, right)
    nb = (int(rows.max()) + block_size) // block_size
    keys = (lo // block_size) * nb + hi // block_size
    order = np.argsort(keys, kind="stable")
    # Keep one shared order/edge array, not millions of Python tuples.
    sorted_keys = keys[order]
    starts = np.concatenate(([0], np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1,
                             [len(order)]))
    groups = []
    for start, end in zip(starts[:-1], starts[1:]):
        slots = order[start:end]
        key = int(sorted_keys[start])
        groups.append((key // nb, key % nb, slots, lo[slots] % block_size, hi[slots] % block_size))
    return pairs, groups


def blocked_cosines(features, centers, pairs, block_size, device, destination=None, progress=None):
    """FP32 mean local cosine via spatial_rows, without pooling/row renormalization.

    At most two [block_size,C*H*W] GPU blocks; source is read-only mmap.
    Excluded pairs have no output slot (not a zero/NaN masquerading as a score).
    """
    import numpy as np
    import torch
    require(features.ndim == 4 and str(features.dtype) == "float32"
            and min(features.shape) > 0, "Invalid normalized feature shape/type")
    pairs, groups = block_plan(centers, pairs, block_size)
    require(max(i for c in centers for i in c["frame_rows"]) < len(features), "Missing feature row")
    output = np.empty((len(pairs), 11), dtype=np.float32) if destination is None else destination
    require(output.shape == (len(pairs), 11) and str(output.dtype) == "float32", "Output shape")
    flat = output.reshape(-1)
    loaded, left = None, None

    def read(b):
        # A bounded writable copy: do not hand a read-only mmap to torch.
        array = np.array(features[b*block_size:(b+1)*block_size], copy=True)
        tensor = torch.from_numpy(array).to(device).flatten(1)
        require(torch.isfinite(tensor).all(), "Nonfinite stored features")
        return tensor

    with torch.no_grad():
        for count, (bi, bj, slots, ri, rj) in enumerate(groups):
            if loaded != bi:
                del left
                left, loaded = read(bi), bi
            right = left if bi == bj else read(bj)
            scores = left @ right.T
            selected = scores[torch.from_numpy(ri).to(device), torch.from_numpy(rj).to(device)]
            require(torch.isfinite(selected).all() and (selected.abs() <= 1.0001).all(),
                    "Invalid computed cosine")
            flat[slots] = selected.cpu().numpy()
            del right, scores, selected
            if progress is not None:
                progress(count+1, len(groups))
    return output


def budget(frame_count, shape, pair_count, block_size, free_disk, gpu_free, ram_limit):
    feature_bytes = frame_count * math.prod(shape) * 4
    output_bytes = pair_count * (2*8 + 11*4)
    gpu_bytes = 3 * block_size * math.prod(shape) * 4 + 2**30
    # Features can remain resident in OS page cache; bound Python plans + model + scratch.
    ram_bytes = feature_bytes + pair_count*11*160 + 6*2**30
    require(free_disk >= feature_bytes + output_bytes + 2*2**30, "Insufficient disk reserve")
    require(gpu_free >= gpu_bytes, "Insufficient GPU memory")
    require(ram_limit >= ram_bytes, "Insufficient allocation RAM")
    return dict(feature_bytes=feature_bytes, pair_output_bytes=output_bytes,
                gpu_required_bytes=gpu_bytes, ram_required_bytes=ram_bytes,
                shared_free_bytes=free_disk, gpu_free_bytes=gpu_free,
                allocation_ram_bytes=ram_limit, block_size=block_size)


def allocation(env, host, version):
    require(version[:2] == (3, 9), "Python 3.9 required")
    require(env.get("SLURM_JOB_ID") and host.split(".")[0] != "slurm-master01", "Slurm compute only")
    require(env.get("SLURM_NNODES") == env.get("SLURM_NTASKS") == "1", "Single task/node only")
    require(1 <= int(env.get("SLURM_CPUS_PER_TASK", "0")) <= 64, "CPU allocation must be 1..64")
    require(env.get("SLURM_MEM_PER_NODE", "").isdigit(), "Explicit allocation RAM required")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        require(env.get(name) == "1", "One runtime thread required: " + name)


def source_identity():
    require(Path(gpu.git("rev-parse", "--show-toplevel")) == Path.cwd(), "Checkout root required")
    require(gpu.git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra"), "Wrong branch")
    status = gpu.git("status", "--porcelain", "--untracked-files=all")
    require(not status, "Clean checkout required; have parent accept/commit task first")
    sources = list(HERE.glob("*.py")) + list(HERE.glob("*.sbatch")) + list(HERE.glob("*.md"))
    sources += [HERE.parent / n for n in ("a9_gpu_replay.py", "a9_replay.py", "a9_transfer.py",
               "a8_runtime.py", "a8_preflight.py", "a8_contract.py", "catalog_tables.py")]
    sources += [HERE.parent.parent / "replay_temporal.py"]
    return dict(revision=gpu.git("rev-parse", "HEAD"), dirty=False,
                sources={str(p.relative_to(Path.cwd())): digest(p) for p in sources})


def extraction(out, context, expected, block_size):
    import cv2
    import numpy as np
    import torch
    from similarity import spatial_rows
    sys.path.insert(1, str(HERE.parent.parent))
    import replay_temporal as replay
    gate = gpu.gpu_gate(torch)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda", 0)
    teacher, transform = replay.load_teacher(Path.cwd() / "navsim/planning/script/config/common",
                                             gpu.CHECKPOINT, device)
    c = teacher._config
    require(c.backbone_type == "resnet34" and c.training is False and c.only_ori_input is True
            and c.n_camera == 3 and (c.camera_width, c.camera_height) == (2048, 512)
            and c.inference.model == "teacher" and c.inference.save_pickle is False
            and getattr(c.inference, "export_candidates", False) is False
            and c.inference.use_first_stage_traj_in_infer is False
            and getattr(c.inference, "protocol", "navsim_v2") == "navsim_v2"
            and c.refinement.use_multi_stage is True
            and c.refinement.num_refinement_stage == 1 and c.refinement.topks == "256",
            "Frozen teacher configuration changed")
    require(all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    a8.vocab_digest(teacher._trajectory_head.vocab, a8.TEACHER_SHA)
    gpu.cpu.loaded_sources(Path.cwd(), expected)
    # Hash all authorized JPEGs before the first forward. No offline payload read.
    gpu.photo_pins(gpu.PACKAGE, context)
    pairs = eligible_pairs(context["centers"])
    print("H1 INPUT centers=%d frames=%d photos=%d eligible_pairs=%d device=%s" %
          (len(context["centers"]), len(context["frames"]), len(context["photos"]),
           len(pairs), gate["name"]), flush=True)
    (out / "arrays").mkdir()
    features = None
    tick = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for i, frame in enumerate(context["observations"]):
            image, status = replay.observation(frame, gpu.PACKAGE / "inputs/photos", transform, device)
            require(image.shape == (1, 3, 512, 2048) and image.dtype == torch.float32
                    and torch.isfinite(image).all() and torch.isfinite(status).all(), "Invalid input")
            maps = teacher._backbone(image, masks=None, return_class_token=False)
            require(maps.shape == (1, 512, 16, 64) and maps.dtype == torch.float32
                    and not maps.requires_grad, "R34 patch_token shape/dtype/gradient changed")
            if i == 0:
                reference = teacher(dict(camera_feature=[image], status_feature=[status.unsqueeze(0)]))
                require(torch.equal(maps, reference["patch_token"]), "Backbone/patch_token parity failed")
                del reference
                gpu_free = torch.cuda.mem_get_info(device)[0]
                resources = budget(len(context["frames"]), tuple(maps.shape[1:]), len(pairs),
                                   block_size, shutil.disk_usage(out).free, gpu_free,
                                   int(os.environ["SLURM_MEM_PER_NODE"])*2**20)
                save(out / "resources.json", resources)
                features = np.lib.format.open_memmap(out / "arrays/features.npy", mode="w+",
                           dtype=np.float32, shape=(len(context["frames"]), *maps.shape[1:]))
            features[i] = spatial_rows(maps).reshape(maps.shape[1:]).cpu().numpy()
            del maps, image, status
            if (i+1) % 100 == 0 or i+1 == len(context["frames"]):
                print("FEATURES", i+1, len(context["frames"]), "elapsed_s", time.monotonic()-tick, flush=True)
    features.flush()
    del features, teacher, transform
    torch.cuda.empty_cache()
    save(out / "features_runtime.json", dict(gpu=gate, seed=42, batch_size=1, dtype="float32",
         tf32=False, cudnn_benchmark=False, gradients_enabled=False, backbone_patch_token_equal=True,
         checkpoint_sha256=digest(gpu.CHECKPOINT), teacher_vocabulary_sha256=a8.TEACHER_SHA,
         forwards=len(context["frames"]), full_teacher_parity_forwards=1,
         elapsed_s=time.monotonic()-tick, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
    pair_array = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    with (out / "arrays/pairs.npy").open("xb") as stream:
        np.save(stream, pair_array, allow_pickle=False)
    features = np.load(out / "arrays/features.npy", mmap_mode="r", allow_pickle=False)
    output = np.lib.format.open_memmap(out / "arrays/cosines.npy", mode="w+", dtype=np.float32,
                                      shape=(len(pairs), 11))
    torch.cuda.reset_peak_memory_stats(device)
    tick = time.monotonic()

    def progress(i, total):
        if i % 20 == 0 or i == total:
            print("COSINE_BLOCKS", i, total, "elapsed_s", time.monotonic()-tick, flush=True)

    blocked_cosines(features, context["centers"], pairs, block_size, device, output, progress)
    output.flush()
    del output, features
    save(out / "cosines_runtime.json", dict(elapsed_s=time.monotonic()-tick,
         peak_allocated_bytes=torch.cuda.max_memory_allocated(device), pairs=len(pairs),
         aligned_frames=11, tf32=False, dtype="float32", block_size=block_size))
    for name in ("features_runtime", "cosines_runtime"):
        stats = decode((out / (name + ".json")).read_bytes())
        print(name, "elapsed_s=%.2f peak_allocated_MiB=%.2f" %
              (stats["elapsed_s"], stats["peak_allocated_bytes"] / 2**20), flush=True)


def verify_payload(out, manifest):
    """Read-only reusable CPU verification. No source package or ML model access."""
    import numpy as np
    names = {"arrays/features.npy", "arrays/pairs.npy", "arrays/cosines.npy",
             "observations.json", "execution.json", "resources.json",
             "features_runtime.json", "cosines_runtime.json"}
    require(manifest["schema"] == SCHEMA and manifest["scope"] == SCOPE
            and manifest["query_authorized"] is False and set(manifest["artifacts"]) == names,
            "Wrong cache scope/schema")
    entries = list(out.rglob("*"))
    require(all(not p.is_symlink() for p in entries), "Symlink in cache")
    require({p.relative_to(out).as_posix() for p in entries if p.is_dir()} == {"arrays"}
            and {p.relative_to(out).as_posix() for p in entries if p.is_file()} <=
            names | {"manifest.json", "verification.pending.json", "verified.json"},
            "Unexpected cache payload")
    for name, pin in manifest["artifacts"].items():
        require(digest(out / name) == pin["sha256"] and (out / name).stat().st_size == pin["size"],
                "Cache corruption: " + name)
    metadata = decode((out / "observations.json").read_bytes())
    centers, frames = metadata["centers"], metadata["frames"]
    require([c["token"] for c in centers] == sorted({c["token"] for c in centers})
            and [f["token"] for f in frames] == sorted({f["token"] for f in frames}),
            "Noncanonical cache order")
    for c in centers:
        require(len(c["frame_rows"]) == 11
                and all(type(i) is int and 0 <= i < len(frames) for i in c["frame_rows"])
                and [frames[i]["token"] for i in c["frame_rows"]] == c["frame_ids"]
                and c["frame_ids"][-1] == c["token"], "Cache frame alignment")
    arrays = {n: np.load(out / ("arrays/" + n + ".npy"), mmap_mode="r", allow_pickle=False)
              for n in ("features", "pairs", "cosines")}
    x, p, v = (arrays[n] for n in ("features", "pairs", "cosines"))
    require(x.ndim == 4 and x.shape[0] == len(frames) and str(x.dtype) == "float32"
            and list(x.shape) == manifest["feature_shape"]
            and str(p.dtype) == "int64" and p.shape == (manifest["pair_count"], 2)
            and v.shape == (len(p), 11) and str(v.dtype) == "float32", "Cache array schema")
    expected = np.array(eligible_pairs(centers), dtype=np.int64).reshape(-1, 2)
    require(np.array_equal(p, expected), "Cache pair eligibility/order changed")
    for start in range(0, len(x), 16):
        block = x[start:start+16]
        require(np.isfinite(block).all(), "Nonfinite stored spatial features")
        norm2 = (block.astype(np.float64)**2).sum(axis=1)
        # Numerical normalization invariant, NOT a scientific similarity threshold.
        require((norm2 <= (1.00002 / (x.shape[2]*x.shape[3]))).all(), "Feature normalization")
    require(np.isfinite(v).all() and (np.abs(v) <= 1.0001).all(), "Invalid stored cosine")
    return metadata, arrays


def load_cache(out, marker_sha256):
    require(digest(out / "verified.json") == marker_sha256, "Unpinned cache marker")
    marker = decode((out / "verified.json").read_bytes())
    require(marker["status"] == "PASS" and marker["schema"] == SCHEMA
            and marker["scope"] == SCOPE and marker["query_authorized"] is False, "Unaccepted cache")
    require(digest(out / "manifest.json") == marker["manifest_sha256"], "Manifest corruption")
    manifest = decode((out / "manifest.json").read_bytes())
    return manifest, *verify_payload(out, manifest)


def center_inputs(metadata, arrays, token):
    """CPU view for downstream aligned_scores; no scales, weights or thresholds chosen.

    Inputs must come from load_cache with a caller-pinned verified marker.
    Rows returned in stable donor-token order; pair storage is symmetric.
    """
    import numpy as np
    centers, frames = metadata["centers"], metadata["frames"]
    matches = [i for i, c in enumerate(centers) if c["token"] == token]
    require(len(matches) == 1, "Unknown/duplicate center token")
    i = matches[0]
    p = arrays["pairs"]
    slots = np.flatnonzero((p[:, 0] == i) | (p[:, 1] == i))
    donors = [int(p[k, 1] if p[k, 0] == i else p[k, 0]) for k in slots]
    order = sorted(range(len(donors)), key=lambda k: centers[donors[k]]["token"])
    slots = slots[order]
    donors = [donors[k] for k in order]
    ego = np.array([r["ego_dynamic_state"] for r in frames], dtype=np.float32)
    donor_rows = np.array([centers[j]["frame_rows"] for j in donors], dtype=np.int64).reshape(-1, 11)
    return dict(donor_tokens=[centers[j]["token"] for j in donors],
                visual=np.array(arrays["cosines"][slots], copy=True),
                query_ego=ego[centers[i]["frame_rows"]], donor_ego=ego[donor_rows])


def output_guard(out):
    require(out.parent == BASE and out.name.startswith("h1-spatial-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private output required")


def run(out, block_size):
    allocation(os.environ, socket.gethostname(), sys.version_info)
    output_guard(out)
    os.umask(0o077)
    require(type(block_size) is int and 1 <= block_size <= 1024, "Invalid block size")
    identity = source_identity()
    start = time.monotonic()
    try:
        context = input_context(gpu.PACKAGE)
        expected = gpu.runtime_pins(Path.cwd(), context)
        packages = {n: importlib.metadata.version(n)
                    for n in context["request"]["environment"]["observed"]["packages"]}
        require(packages == context["request"]["environment"]["observed"]["packages"], "Package versions changed")
        save(out / "execution.json", dict(identity, command=sys.argv, python=sys.version,
             platform=platform.platform(), host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
             packages=packages, package_index_sha256=transfer.INDEX, package_marker_sha256=transfer.MARKER,
             input_pins={n: r for n, r in context["files"].items()
                         if n in {"inputs/a7/bank_history.jsonl", "inputs/a7/bank_frames.jsonl",
                                  "inputs/a7/bank_cameras.jsonl", "control/assignment.json",
                                  "a8_reference/request.json", "a8_reference/execution.json"}},
             allocation={k: os.environ.get(k) for k in ("SLURM_NNODES", "SLURM_NTASKS",
                         "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES")},
             query_authorized=False, scoring=False, training=False, scientific_thresholds=None))
        save(out / "observations.json", dict(centers=context["centers"], frames=context["frames"],
             temporal_order="oldest_to_current", ego_order=["vx", "vy", "ax", "ay"],
             feature_layout="N,C,H,W; L2 along C eps=1e-8, divided by sqrt(H*W)",
             pair_order="i<j, stable token order; symmetric; same current command, other whole prefix",
             cosine_layout="pair_row,time_offset; strictly aligned -10..0, no shifts",
             limitations=["No proof of physical independence across prefixes.",
                          "No future/scorer inputs; causal origin of precomputed ego is not proven."]))
        extraction(out, context, expected, block_size)
        require(input_context(gpu.PACKAGE) == context, "Causal metadata changed during run")
        gpu.photo_pins(gpu.PACKAGE, context)
        gpu.runtime_pins(Path.cwd(), context)
        gpu.cpu.loaded_sources(Path.cwd(), expected)
        require(source_identity() == identity, "Source changed during run")
        import resource
        # mmap.flush and np.save complete before explicit payload durability barrier.
        for path in out.rglob("*"):
            if path.is_file():
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
        artifacts = {p.relative_to(out).as_posix(): dict(sha256=digest(p), size=p.stat().st_size)
                     for p in out.rglob("*") if p.is_file()}
        import numpy as np
        features = np.load(out / "arrays/features.npy", mmap_mode="r", allow_pickle=False)
        manifest = dict(schema=SCHEMA, scope=SCOPE, artifacts=artifacts, query_authorized=False,
                        feature_shape=list(features.shape), pair_count=len(eligible_pairs(context["centers"])),
                        centers=len(context["centers"]), frames=len(context["frames"]), exit_status=0,
                        elapsed_before_verification_s=time.monotonic()-start,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        del features
        save(out / "manifest.json", manifest)
        verify_payload(out, manifest)
        require(source_identity() == identity, "Source changed during verification")
        marker = dict(status="PASS", schema=SCHEMA, scope=SCOPE, query_authorized=False,
                      manifest_sha256=digest(out / "manifest.json"))
        save(out / "verification.pending.json", marker)
        # Atomic no-clobber publication LAST; interrupted attempts are never accepted.
        os.link(out / "verification.pending.json", out / "verified.json")
        if os.name == "posix":
            fd = os.open(str(out), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        require(decode((out / "verified.json").read_bytes()) == marker, "Published marker changed")
        pin = digest(out / "verified.json")
        print("VERIFIED_SHA256=" + pin, flush=True)
        print("H1 GPU ENGINEERING CACHE PASS; NO H1 claim, scoring or tuning", flush=True)
    except BaseException:
        if not (out / "verified.json").exists():
            save(out / "failure.json", dict(exit_status=1, elapsed_s=time.monotonic()-start,
                                          error=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("out", type=Path)
    extract.add_argument("--block-size", type=int, default=256)
    verify = sub.add_parser("verify")
    verify.add_argument("out", type=Path)
    verify.add_argument("--marker-sha256", required=True)
    args = parser.parse_args()
    if args.phase == "extract":
        run(args.out, args.block_size)
    else:
        load_cache(args.out, args.marker_sha256)
        print("H1 CACHE INTEGRITY PASS; CPU only", flush=True)


if __name__ == "__main__":
    main()
