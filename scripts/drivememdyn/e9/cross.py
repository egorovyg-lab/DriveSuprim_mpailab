"""E9.2-3: retain every E5 H1 map; compute ONLY eligible new x frozen-old cosines.

No labels, query, ranking, fitting or old-map extraction. Production entry is
run_gpu.sbatch. CPU consumers must pin verified.json and use load_cache().
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REF_REV = "7f1d938bac8140ab028ac540ecf9c8d1157efa20"
SCHEMA = "core-e9-h1-cross-v1"
SCOPE = "all_e5_history5_maps_and_eligible_new_old_aligned_cosines_only"
LIMIT = 300_000_000_000
RESERVE = 4_000_000_000
ARTIFACTS = {"arrays/features.npy", "arrays/pairs.npy", "arrays/cosines.npy",
             "observations.json", "execution.json", "preflight.json", "resources.json",
             "features_runtime.json", "cosines_runtime.json"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def digest(path):
    require(path.is_file() and path.resolve(strict=True) == path, "Unsafe file: " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def read(path, pin=None):
    observed = digest(path)
    require(pin is None or observed == pin, "SHA mismatch: " + str(path))
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def save(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def compare_preflight(path, pin, summary=None):
    require(path.is_absolute() and re.fullmatch("[0-9a-f]{64}", pin) is not None,
            "Absolute E9_PREFLIGHT and full SHA256 required")
    value = read(path, pin)
    require(isinstance(value, dict), "Preflight summary must be an object")
    require(summary is None or value == summary, "External/recomputed E9 preflight differs")
    return value


def validate_centers(centers, frames):
    require(len(centers) > 0 and len(frames) > 0, "Empty metadata")
    for rows in (centers, frames):
        require([r["token"] for r in rows] == sorted({r["token"] for r in rows}),
                "Noncanonical/duplicate token order")
    for c in centers:
        ids, rows = c["frame_ids"], c["frame_rows"]
        require(c["command"] in ("left", "forward", "right")
                and isinstance(c["prefix"], str) and c["prefix"]
                and len(ids) == len(set(ids)) == len(rows) == 11
                and all(type(i) is int and 0 <= i < len(frames) for i in rows)
                and [frames[i]["token"] for i in rows] == ids and ids[-1] == c["token"],
                "Center/frame alignment")


def eligible_pairs(new, old):
    """Canonical rectangular indices (new_center_row, old_center_row), NOT i<j."""
    import numpy as np
    require(not {c["token"] for c in new} & {c["token"] for c in old}, "Overlapping center sets")
    return np.asarray([(i, j) for i, c in enumerate(new) for j, d in enumerate(old)
                       if c["command"] == d["command"] and c["prefix"] != d["prefix"]],
                      dtype=np.int64).reshape(-1, 2)


def block_plan(new, old, pairs, block_size):
    """One flat slot per pair/time; rectangular blocks never swap frame axes."""
    import numpy as np
    require(type(block_size) is int and 1 <= block_size <= 1024, "Invalid block size")
    for centers in (new, old):
        require(len(centers) > 0 and all(len(c["frame_rows"]) == 11
                and all(type(i) is int and i >= 0 for i in c["frame_rows"]) for c in centers),
                "Invalid center frame rows")
    require(str(pairs.dtype) == "int64" and pairs.ndim == 2 and pairs.shape[1] == 2,
            "Invalid pair shape/type")
    require(np.array_equal(pairs, eligible_pairs(new, old)), "Incomplete/ineligible/noncanonical pairs")
    if not len(pairs):
        return []
    left = np.asarray([c["frame_rows"] for c in new], dtype=np.int64)[pairs[:, 0]].reshape(-1)
    right = np.asarray([c["frame_rows"] for c in old], dtype=np.int64)[pairs[:, 1]].reshape(-1)
    nb = (max(i for c in old for i in c["frame_rows"]) + block_size) // block_size
    keys = (left // block_size) * nb + right // block_size
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.concatenate(([0], np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1,
                             [len(order)]))
    groups = []
    for start, end in zip(starts[:-1], starts[1:]):
        slots = order[start:end]
        key = int(sorted_keys[start])
        groups.append((key // nb, key % nb, slots,
                       left[slots] % block_size, right[slots] % block_size))
    return groups


def blocked_cosines(new_features, old_features, new, old, pairs, block_size, device,
                    destination=None, progress=None):
    """Same H1 FP32 spatial-row dot product, only across the two banks.

    Inputs are already C-normalized and divided by sqrt(HW); NEVER flatten-normalize,
    pool, shift, or recompute old features. Bounded copies from read-only mmaps.
    """
    import numpy as np
    import torch
    for x, centers in ((new_features, new), (old_features, old)):
        require(x.ndim == 4 and str(x.dtype) == "float32" and min(x.shape) > 0
                and max(i for c in centers for i in c["frame_rows"]) < len(x),
                "Invalid feature array or missing row")
    require(new_features.shape[1:] == old_features.shape[1:], "Feature layout mismatch")
    groups = block_plan(new, old, pairs, block_size)
    output = np.empty((len(pairs), 11), dtype=np.float32) if destination is None else destination
    require(output.shape == (len(pairs), 11) and str(output.dtype) == "float32", "Output shape/type")
    flat = output.reshape(-1)
    loaded, left = None, None

    def block(features, b):
        array = np.array(features[b*block_size:(b+1)*block_size], copy=True)
        tensor = torch.from_numpy(array).to(device).flatten(1)
        require(torch.isfinite(tensor).all(), "Nonfinite stored features")
        return tensor

    with torch.no_grad():
        for count, (bi, bj, slots, ri, rj) in enumerate(groups):
            if loaded != bi:
                del left
                left, loaded = block(new_features, bi), bi
            right = block(old_features, bj)
            scores = left @ right.T
            selected = scores[torch.from_numpy(ri).to(device), torch.from_numpy(rj).to(device)]
            require(torch.isfinite(selected).all() and (selected.abs() <= 1.0001).all(),
                    "Invalid cross cosine")
            flat[slots] = selected.cpu().numpy()
            del right, scores, selected
            if progress is not None:
                progress(count+1, len(groups))
    return output


def source_identity(core, ref):
    rev = os.environ.get("E9_REV", "")
    require(re.fullmatch("[0-9a-f]{40}", rev) is not None
            and core == Path(git(core, "rev-parse", "--show-toplevel"))
            and git(core, "rev-parse", "HEAD") == rev
            and not git(core, "status", "--porcelain", "--untracked-files=all"),
            "Clean accepted E9_REV Core root required")
    require(ref.is_absolute() and ref.resolve(strict=True) == ref
            and git(ref, "rev-parse", "HEAD") == REF_REV
            and not git(ref, "branch", "--show-current")
            and not git(ref, "status", "--porcelain", "--untracked-files=all"),
            "Clean detached 7f1d938 reference required")
    return dict(revision=rev, dirty=False, reference_revision=REF_REV, reference_path=str(ref),
                sources={p.name: digest(p) for p in HERE.iterdir() if p.is_file()
                         and p.suffix in (".py", ".sbatch", ".md")})


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve(strict=True) == path, "Foreign helper module")
    return module


def allocation(stage):
    stage.allocation(os.environ, socket.gethostname(), sys.version_info)
    require(os.environ.get("SLURM_CPUS_PER_TASK") == "1"
            and socket.gethostname().split(".")[0] != "cn18", "Need 1 CPU, exclude cn18")
    require(os.environ.get("E9_AUDIT_OK") == "yes", "Current no-concurrent-writer/disk audit required")
    other = os.environ.get("E9_OTHER_NEW_UPPER_BYTES", "")
    require(other.isdigit() and int(other) >= 36_000_000_000,
            "Audited OTHER new data upper bound >=36 GB required")
    return int(other)


def disk_budget(out, frame_count, pair_count, other):
    """All maps persist. Account other data + complete output + scratch reserve."""
    feature = frame_count * 512 * 16 * 64 * 4
    cross = pair_count * (2*8 + 11*4)
    planned = other + feature + cross + RESERVE
    require(planned <= LIMIT, "Aggregate 300 GB admission failed")
    require(shutil.disk_usage(out).free >= feature + cross + RESERVE, "Insufficient physical disk")
    return dict(other_new_upper_bytes=other, feature_bytes=feature, cross_array_bytes=cross,
                scratch_and_metadata_reserve_bytes=RESERVE, planned_total_bytes=planned,
                global_limit_bytes=LIMIT)


def measure_disk(out, other):
    """Sampled owned persistent/scratch accounting, not an operating-system quota."""
    cache = Path(os.environ["E9_CACHE"])
    require(cache.parent == out.parent and cache.name.startswith("e9-cache-")
            and cache.resolve(strict=True) == cache, "Unsafe E9 scratch directory")

    def size(root):
        total = 0
        for p in [root] + list(root.rglob("*")):
            require(not p.is_symlink(), "Symlink in owned E9 tree")
            s = p.stat()
            total += max(s.st_size, getattr(s, "st_blocks", 0)*512)
        return total

    persistent, scratch = size(out), size(cache)
    require(scratch <= RESERVE, "E9 scratch reserve exceeded")
    require(other + persistent + scratch <= LIMIT, "Aggregate 300 GB exceeded")
    return dict(persistent_bytes=persistent, scratch_bytes=scratch,
                total_with_other_upper_bytes=other+persistent+scratch)


def extract_maps(out, stage, context, expected, core, ref, resources):
    import cv2
    import numpy as np
    import torch
    similarity = load_module("e9_pinned_similarity", ref / "scripts/drivememdyn/data_astra/h1/similarity.py")
    replay_path = ref / "scripts/drivememdyn/replay_temporal.py"
    require(digest(replay_path) == context["files"]["a8_reference/code/replay_temporal.py"]["sha256"],
            "Pinned replay changed")
    replay = load_module("e9_pinned_replay", replay_path)
    gate = stage.gpu.gpu_gate(torch)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda", 0)
    teacher, transform = replay.load_teacher(core / "navsim/planning/script/config/common",
                                             stage.gpu.CHECKPOINT, device)
    c = teacher._config
    require(c.backbone_type == "resnet34" and c.training is False and c.only_ori_input is True
            and c.n_camera == 3 and (c.camera_width, c.camera_height) == (2048, 512)
            and c.inference.model == "teacher" and c.inference.save_pickle is False
            and getattr(c.inference, "export_candidates", False) is False
            and c.inference.use_first_stage_traj_in_infer is False
            and getattr(c.inference, "protocol", "navsim_v2") == "navsim_v2"
            and c.refinement.use_multi_stage is True
            and c.refinement.num_refinement_stage == 1 and c.refinement.topks == "256",
            "Frozen H1 teacher config changed")
    require(all(not m.training for m in teacher.modules())
            and all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    stage.a8.vocab_digest(teacher._trajectory_head.vocab, stage.a8.TEACHER_SHA)
    stage.gpu.cpu.loaded_sources(core, expected)
    # prepare() checked E5 JPEGs; recheck immediately before the first forward.
    import preflight
    stage.gpu.photo_pins(preflight.E5, context)
    features = np.lib.format.open_memmap(out / "arrays/features.npy", mode="w+",
               dtype=np.float32, shape=(len(context["frames"]), 512, 16, 64))
    tick = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for i, observation in enumerate(context["observations"]):
            image, status = replay.observation(observation, preflight.E5 / "inputs/photos", transform, device)
            require(image.shape == (1, 3, 512, 2048) and status.shape == (8,)
                    and image.dtype == status.dtype == torch.float32
                    and torch.isfinite(image).all() and torch.isfinite(status).all(), "Invalid input")
            maps = teacher._backbone(image, masks=None, return_class_token=False)
            require(maps.shape == (1, 512, 16, 64) and maps.dtype == torch.float32
                    and not maps.requires_grad, "R34 patch_token shape/dtype/gradient changed")
            if i == 0:
                reference = teacher(dict(camera_feature=[image], status_feature=[status.unsqueeze(0)]))
                require(torch.equal(maps, reference["patch_token"]), "Backbone/patch_token parity failed")
                del reference
                require(torch.cuda.mem_get_info(device)[0] >= resources["gpu_required_bytes"],
                        "Insufficient GPU memory after teacher/parity")
            features[i] = similarity.spatial_rows(maps).reshape(maps.shape[1:]).cpu().numpy()
            del maps, image, status
            if (i+1) % 100 == 0 or i+1 == len(context["frames"]):
                measure_disk(out, resources["other_new_upper_bytes"])
                print("E9 FEATURES", i+1, len(context["frames"]), "elapsed_s", time.monotonic()-tick, flush=True)
    features.flush()
    del features, teacher, transform
    torch.cuda.empty_cache()
    save(out / "features_runtime.json", dict(gpu=gate, seed=42, batch_size=1, dtype="float32",
         tf32=False, cudnn_benchmark=False, gradients_enabled=False, backbone_patch_token_equal=True,
         checkpoint_sha256=digest(stage.gpu.CHECKPOINT), teacher_vocabulary_sha256=stage.a8.TEACHER_SHA,
         forwards=len(context["frames"]), full_teacher_parity_forwards=1, old_feature_forwards=0,
         elapsed_s=time.monotonic()-tick, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))


def feature_invariants(features):
    import numpy as np
    for start in range(0, len(features), 16):
        block = features[start:start+16]
        require(np.isfinite(block).all(), "Nonfinite retained features")
        norm2 = (block.astype(np.float64)**2).sum(axis=1)
        require((norm2 <= 1.00002 / (features.shape[2]*features.shape[3])).all(),
                "H1 feature normalization")
        # Engineering collapse guard, not a lower bound on individual patches:
        # zero and sub-epsilon patches are allowed by the pinned H1 helper.
        require((norm2.max(axis=(1, 2)) >= 0.99998 / (features.shape[2]*features.shape[3])).all(),
                "No full-norm patch in retained frame")


def audit_cosines(meta, arrays, old_features):
    """Independent FP64 dot checks on saved maps, including both endpoints."""
    import numpy as np
    n = len(arrays["pairs"])
    require(n > 0, "Empty E9 cross cache")
    for k in sorted({i * (n - 1) // 16 for i in range(17)}):
        i, j = arrays["pairs"][k]
        left = meta["centers"][i]["frame_rows"]
        right = meta["old_centers"][j]["frame_rows"]
        for t, (a, b) in enumerate(zip(left, right)):
            expected = (arrays["features"][a].astype(np.float64) * old_features[b]).sum()
            require(abs(expected - arrays["cosines"][k, t]) <= 2e-5,
                    "Saved cross cosine mismatch at pair %d time %d" % (k, t))


def verify_payload(out, manifest, old_meta):
    """CPU integrity/coverage verification. No source package, teacher or labels."""
    import numpy as np
    require(manifest["schema"] == SCHEMA and manifest["scope"] == SCOPE
            and manifest["query_authorized"] is False and manifest["bank_authorized"] is False
            and manifest["bank_changed"] is False and set(manifest["artifacts"]) == ARTIFACTS,
            "Wrong cache scope/schema")
    entries = list(out.rglob("*"))
    require(all(not p.is_symlink() for p in entries), "Symlink in cache")
    require({p.relative_to(out).as_posix() for p in entries if p.is_dir()} == {"arrays"}
            and {p.relative_to(out).as_posix() for p in entries if p.is_file()} <=
            ARTIFACTS | {"manifest.json", "verification.pending.json", "verified.json"},
            "Unexpected cache payload")
    for name, pin in manifest["artifacts"].items():
        require(digest(out / name) == pin["sha256"] and (out / name).stat().st_size == pin["size"],
                "Cache corruption: " + name)
    meta = read(out / "observations.json")
    validate_centers(meta["centers"], meta["frames"])
    require(meta["old_centers"] == old_meta["centers"], "Frozen old center order changed")
    require(len(meta["centers"]) == manifest["centers"] and len(meta["frames"]) == manifest["frames"]
            and len({i for c in meta["centers"] for i in c["frame_rows"]}) == len(meta["frames"]),
            "New center/frame coverage changed")
    arrays = {n: np.load(out / ("arrays/" + n + ".npy"), mmap_mode="r", allow_pickle=False)
              for n in ("features", "pairs", "cosines")}
    x, p, v = (arrays[n] for n in ("features", "pairs", "cosines"))
    require(x.shape == (len(meta["frames"]), 512, 16, 64) and str(x.dtype) == "float32"
            and list(x.shape) == manifest["feature_shape"]
            and p.shape == (manifest["pair_count"], 2) and str(p.dtype) == "int64"
            and v.shape == (len(p), 11) and str(v.dtype) == "float32", "Array schema")
    require(np.array_equal(p, eligible_pairs(meta["centers"], old_meta["centers"])), "Pair coverage/order")
    feature_invariants(x)
    require(np.isfinite(v).all() and (np.abs(v) <= 1.0001).all(), "Invalid stored cross cosine")
    return meta, arrays


def load_cache(out, marker_sha256, old_meta, old_cache, old_marker_sha256):
    """Caller first loads the frozen old cache via stage.load_cache(old_cache, old_pin).

    No old features are copied. E9 features must remain in the eventual enlarged bank;
    cross pairs alone do NOT supply enlarged-bank new-new edges or train-fold scales.
    """
    marker = read(out / "verified.json", marker_sha256)
    require(marker["status"] == "PASS" and marker["schema"] == SCHEMA
            and marker["scope"] == SCOPE and marker["query_authorized"] is False, "Unaccepted E9 cache")
    manifest = read(out / "manifest.json", marker["manifest_sha256"])
    require(manifest["old_cache"] == str(old_cache) and manifest["old_marker_sha256"] == old_marker_sha256
            and digest(old_cache / "verified.json") == old_marker_sha256, "Frozen cache identity mismatch")
    return manifest, *verify_payload(out, manifest, old_meta)


def center_inputs(metadata, arrays, old_meta, token):
    """CPU ranking ingredients for one NEW center against frozen OLD centers.

    No weights/scales/thresholds fitted here. Stable old donor-token order.
    This is not a query-authorizing API and not a complete enlarged-bank ranking.
    """
    import numpy as np
    centers = metadata["centers"]
    matches = [i for i, c in enumerate(centers) if c["token"] == token]
    require(len(matches) == 1, "Unknown/duplicate new center")
    i = matches[0]
    slots = np.flatnonzero(arrays["pairs"][:, 0] == i)
    donors = arrays["pairs"][slots, 1]
    old_ego = np.asarray([f["ego_dynamic_state"] for f in old_meta["frames"]], dtype=np.float32)
    new_ego = np.asarray([f["ego_dynamic_state"] for f in metadata["frames"]], dtype=np.float32)
    rows = np.asarray([old_meta["centers"][int(j)]["frame_rows"] for j in donors],
                      dtype=np.int64).reshape(-1, 11)
    return dict(donor_tokens=[old_meta["centers"][int(j)]["token"] for j in donors],
                visual=np.array(arrays["cosines"][slots], copy=True),
                query_ego=new_ego[centers[i]["frame_rows"]], donor_ego=old_ego[rows])


def run(out, block_size):
    import preflight
    import numpy as np
    import torch
    import resource
    core, ref = Path.cwd(), Path(os.environ["E7_REFERENCE"])
    identity = source_identity(core, ref)
    external_path = Path(os.environ["E9_PREFLIGHT"])
    external_pin = os.environ["E9_PREFLIGHT_SHA256"]
    compare_preflight(external_path, external_pin)
    require(out.parent == preflight.BASE and out.name.startswith("e9-cross-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private E9 runtime output required")
    os.umask(0o077)
    tick = time.monotonic()
    try:
        stage, old_meta, old_arrays, context, summary = preflight.prepare()
        compare_preflight(external_path, external_pin, summary)  # BEFORE any extraction/output arrays
        require(Path(stage.__file__).resolve(strict=True) ==
                ref / "scripts/drivememdyn/data_astra/h1/gpu_stage.py", "Foreign H1 stage")
        other = allocation(stage)
        validate_centers(old_meta["centers"], old_meta["frames"])
        validate_centers(context["centers"], context["frames"])
        require(len(context["centers"]) == 1847 and len(old_meta["centers"]) == 1180
                and len(context["observations"]) == len(context["frames"]), "E9 population changed")
        require(all(o["token"] == f["token"] for o, f in
                    zip(context["observations"], context["frames"])), "Observation/frame order changed")
        require(len({i for c in context["centers"] for i in c["frame_rows"]}) == len(context["frames"]),
                "Unused/omitted E5 feature row")
        pairs = eligible_pairs(context["centers"], old_meta["centers"])
        resources = disk_budget(out, len(context["frames"]), len(pairs), other)
        # Genuine ref replay pin, Core source pins; NEVER gpu.runtime_pins(Core).
        stage.gpu.runtime_pins(ref, context)
        expected = stage.gpu.cpu.source_pins(core, context)
        packages = {n: importlib.metadata.version(n)
                    for n in context["request"]["environment"]["observed"]["packages"]}
        require(packages == context["request"]["environment"]["observed"]["packages"], "Package versions changed")
        gate = stage.gpu.gpu_gate(torch)
        resources.update(stage.budget(len(context["frames"]), (512, 16, 64), len(pairs),
                         block_size, shutil.disk_usage(out).free, gate["total_memory_bytes"],
                         int(os.environ["SLURM_MEM_PER_NODE"])*2**20))
        require(source_identity(core, ref) == identity, "Source changed during preflight")
        save(out / "preflight.json", summary)
        save(out / "resources.json", resources)
        save(out / "execution.json", dict(identity, command=sys.argv, python=sys.version,
             platform=platform.platform(), host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
             packages=packages, preflight_path=str(external_path), preflight_sha256=external_pin,
             old_cache=str(preflight.CACHE), old_marker_sha256=preflight.CACHE_SHA,
             allocation={k: os.environ.get(k) for k in ("SLURM_NNODES", "SLURM_NTASKS",
                         "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES")},
             query_authorized=False, bank_changed=False, bank_authorized=False,
             scoring=False, training=False, scientific_thresholds=None))
        save(out / "observations.json", dict(centers=context["centers"], frames=context["frames"],
             old_centers=old_meta["centers"], temporal_order="oldest_to_current",
             ego_order=["vx", "vy", "ax", "ay"], feature_layout="N,C,H,W; H1 spatial_rows",
             pair_order="new_center_row,old_center_row; lexical new token then old token",
             cosine_layout="pair_row,time_offset; aligned -10..0, no shifts",
             eligibility="same current command, different whole prefix; no map filter",
             mandatory_retention="ALL new feature rows retained for later enlarged bank",
             limitations=["No new-new edges or fold scales; not a complete enlarged-bank ranking.",
                          "No proof of physical independence across prefixes or causal ego origin."]))
        (out / "arrays").mkdir()
        extract_maps(out, stage, context, expected, core, ref, resources)
        with (out / "arrays/pairs.npy").open("xb") as stream:
            np.save(stream, pairs, allow_pickle=False)
        features = np.load(out / "arrays/features.npy", mmap_mode="r", allow_pickle=False)
        output = np.lib.format.open_memmap(out / "arrays/cosines.npy", mode="w+", dtype=np.float32,
                                          shape=(len(pairs), 11))
        torch.cuda.reset_peak_memory_stats(0)
        cross_tick = time.monotonic()

        def progress(i, total):
            if i % 20 == 0 or i == total:
                measure_disk(out, other)
                print("E9 CROSS_BLOCKS", i, total, "elapsed_s", time.monotonic()-cross_tick, flush=True)

        blocked_cosines(features, old_arrays["features"], context["centers"], old_meta["centers"],
                        pairs, block_size, torch.device("cuda", 0), output, progress)
        output.flush()
        del output, features
        save(out / "cosines_runtime.json", dict(elapsed_s=time.monotonic()-cross_tick, pairs=len(pairs),
             aligned_frames=11, tf32=False, dtype="float32", block_size=block_size,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(0), old_feature_forwards=0,
             final_owned_disk=measure_disk(out, other)))
        # Revalidate original pins/context after extraction, before marker-last publication.
        stage2, old2, arrays2, context2, summary2 = preflight.prepare()
        require(Path(stage2.__file__).resolve(strict=True) == Path(stage.__file__).resolve(strict=True)
                and old2 == old_meta and context2 == context and summary2 == summary,
                "Inputs/preflight changed during run")
        del arrays2
        compare_preflight(external_path, external_pin, summary2)
        stage.gpu.runtime_pins(ref, context)
        stage.gpu.cpu.loaded_sources(core, expected)
        require(source_identity(core, ref) == identity, "Source changed during run")
        for path in out.rglob("*"):
            if path.is_file():
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
        artifacts = {name: dict(sha256=digest(out / name), size=(out / name).stat().st_size)
                     for name in sorted(ARTIFACTS)}
        manifest = dict(schema=SCHEMA, scope=SCOPE, artifacts=artifacts, query_authorized=False,
                        bank_authorized=False, bank_changed=False, old_cache=str(preflight.CACHE),
                        old_marker_sha256=preflight.CACHE_SHA,
                        feature_shape=[len(context["frames"]), 512, 16, 64], pair_count=len(pairs),
                        centers=1847, frames=len(context["frames"]), old_centers=1180, exit_status=0,
                        elapsed_before_verification_s=time.monotonic()-tick,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(out / "manifest.json", manifest)
        meta, stored = verify_payload(out, manifest, old_meta)
        audit_cosines(meta, stored, old_arrays["features"])
        print("E9 FP64 CROSS AUDIT PASS", flush=True)
        require(source_identity(core, ref) == identity, "Source changed during verification")
        marker = dict(status="PASS", schema=SCHEMA, scope=SCOPE, query_authorized=False,
                      manifest_sha256=digest(out / "manifest.json"))
        save(out / "verification.pending.json", marker)
        os.link(out / "verification.pending.json", out / "verified.json")
        fd = os.open(str(out), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        print("VERIFIED_SHA256=" + digest(out / "verified.json"), flush=True)
        print("E9 CROSS PASS; all new maps retained; NO ranking, labels, query or training", flush=True)
    except BaseException:
        if not (out / "verified.json").exists() and not (out / "failure.json").exists():
            save(out / "failure.json", dict(exit_status=1, elapsed_s=time.monotonic()-tick,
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
        import preflight
        stage, old_meta, old_arrays, context, summary = preflight.prepare()
        _, meta, stored = load_cache(args.out, args.marker_sha256, old_meta, preflight.CACHE, preflight.CACHE_SHA)
        audit_cosines(meta, stored, old_arrays["features"])
        print("E9 CACHE INTEGRITY PASS; CPU only", flush=True)


if __name__ == "__main__":
    main()
