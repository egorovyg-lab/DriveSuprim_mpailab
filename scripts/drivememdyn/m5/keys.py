"""M5 GPU producer and CPU reader. No score files, training or rescoring."""
from io import BytesIO
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

from scripts.drivememdyn import replay_temporal as teacher_io, solution_space as s1
from scripts.drivememdyn.b1 import diagnose, latent, parity, pilot, run_stability, stability
from scripts.drivememdyn.h2 import e10, old, run as io
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require
from scripts.drivememdyn.m5 import plan
from scripts.drivememdyn.mvp import replay


SERIES = "core-m5-id"
SCHEMA = "core-m5-keys-v2"
PASSES = ("P1", "P2")
CENTERS = 1180
FROZEN = {**run_stability.SOURCES, **{"scripts/drivememdyn/" + name: pin for name, pin in {
    "b1": "06b144a88d72c12e0efdb4595be8e8e3f0442c03",
    "h3": "382de2bcc82122b322e8ec102405b6cbb21af402",
    "mvp": "af41141c0c565f840dd879c4983f22e19288d84e",
    "m5/plan.py": "9c29a18987908fee0b51699a7fdc4336fbf7be12"}.items()}}


def job_context(stage):
    env = os.environ
    job, rev = env["SLURM_JOB_ID"], env["M5_REV"]
    out = Path(env["M5_RUN"])
    io.check_revision(rev)
    require(all(io.git("rev-parse", "HEAD:" + p) == pin for p, pin in FROZEN.items()),
            "Frozen implementation drift")
    require(job.isdigit() and env["M5_AUDIT_OK"] == "yes" and env["PYTHONHASHSEED"] == "42"
            and all(env[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and 36_000_000_000 <= int(env["M5_OTHER_NEW_UPPER_BYTES"]) <= 296_000_000_000
            and out.parent == RUNTIME and out.name.startswith(f"{SERIES}-{stage}-{job}.")
            and out.resolve(strict=True) == out, "Expected audited M5 allocation")
    return out, dict(job=job, revision=rev, dirty=False, frozen=FROZEN,
                     protocol_sha256=s1.digest(Path(__file__).with_name("PROTOCOL.md").read_bytes()),
                     other_new_upper_bytes=int(env["M5_OTHER_NEW_UPPER_BYTES"]))


def archived(label):
    """Only these four positions bypass the model. The sealed B1 keys are not refit."""
    original = read(replay.PLAN, replay.PINS["plan"])
    run = read(replay.STABILITY, replay.PINS["stability"])
    identity = run["identity"]
    require(run["schema"] == "core-b1-stability-v1" and run["query_authorized"] is False
            and identity["job"] == "382847" and identity["plan_sha256"] == replay.PINS["plan"]
            and identity["dirty"] is False and run["same_inputs"] is True and run["heads_exact"] == 72
            and original["package_sha256"] == old.PACK_MARKER
            and original["package_index_sha256"] == old.PACK_INDEX, "B1 reuse provenance")
    record, scenes, keys = run_stability.restore(
        replay.STABILITY.parent, label, run["artifacts"][label + ".json"], original, identity)
    require(all(run["artifacts"][k] == v for k, v in record["artifacts"].items()), "B1 file links")
    return {e["center_row"]: (e, scene, key.vectors.numpy())
            for e, scene, key in zip(original["episodes"], scenes, keys)}


def observation_source():
    _, meta, _ = e10.cache(RUNTIME / e10.OLD[0], replay.PINS["h1"], "old")
    marker = read(old.PACK / "verified.json", old.PACK_MARKER)
    files = read(old.PACK / "index.json", old.PACK_INDEX)["files"]
    require(marker["status"] == "PASS" and marker["query_authorized"] is False
            and marker["index_sha256"] == old.PACK_INDEX
            and marker["files"] == len(files) == 29044, "Old input package")

    def observe(ep, transform, device):
        c = meta["centers"][ep["center_row"]]
        require(all(ep[k] == c[k] for k in ("token", "command", "prefix")), "Input identity")
        # Bound the snapshot to this frame's three JPEGs, not the entire bank.
        photos = pilot.PhotoSnapshot(old.PACK / "inputs/photos")
        frame, pins = pilot.current_frame(c, meta["frames"][c["frame_rows"][-1]], files, photos)
        image, status = teacher_io.observation(frame, photos, transform, device)
        return image, status.unsqueeze(0), pins
    return observe


def check_order(row, vectors):
    """Undo the archive permutation and verify this pass's natural key bytes."""
    original, moved = row["original_ids"], row["moved"]
    require(type(moved) is int and (original is None) == (moved == 0), "Missing or redundant source order")
    source = row["candidate_ids"] if original is None else original
    diff, _, (_, inverse) = parity.alignment(source, row["candidate_ids"])
    b = row["original_selected_local"]
    require(diff["same_set"] and moved == diff["different_positions"]
            and type(b) is int and 0 <= b < 256 and source[b] == row["baseline_id"]
            and inverse[b] == row["archive"]["scalars"]["selected_local"]["left"],
            "Source ID order or selection mismatch")
    natural = vectors[inverse] if moved else vectors
    require(s1.digest(natural.tobytes(order="C")) == row["original_keys_sha256"],
            "Source key order mismatch")


def align(origin, expected, scene, raw):
    """Canonicalize outputs only. Never change the refinement input or rerank."""
    require(origin == "a8" or origin in plan.NATIVE, "Unknown export origin")
    actual = scene["export"]
    ids, b = actual["candidate_ids"], actual["selected_local"]
    target = expected["candidate_ids"]
    diff, _, (_, order) = parity.alignment(target, ids)
    require(diff["same_set"] and type(b) is int and 0 <= b < 256 and ids[b] == actual["baseline_id"],
            "Changed action set or inconsistent local selection")
    source_pin = s1.digest(raw.tobytes(order="C"))
    aligned = actual
    if not diff["same_order"]:
        aligned = dict(actual, selected_local=order.index(b),
                       logits={k: [v[j] for j in order] for k, v in actual["logits"].items()})
        for field in ("candidate_ids", "trajectories", "selection_scores"):
            aligned[field] = [actual[field][j] for j in order]
        raw = raw[order]
    archive = scene["archive"] if aligned is actual else parity.compare(expected, aligned)
    stability.check_scene(dict(scene, archive=archive))
    require(aligned["token"] == expected["token"] and aligned["candidate_ids"] == target
            and aligned["baseline_id"] == expected["baseline_id"], "Wrong archive identity")
    latent._check(latent.PlanKeys(expected["token"], tuple(target), torch.from_numpy(raw)))
    row = dict(token=expected["token"], candidate_ids=target, baseline_id=expected["baseline_id"],
               inputs=scene["inputs"], moved=diff["different_positions"],
               original_ids=ids if not diff["same_order"] else None,
               original_selected_local=b, original_keys_sha256=source_pin,
               archive=archive, head_replay=scene["head_replay"])
    check_order(row, raw)
    return raw, row


def capture(episodes, saved, teacher, observe, prior):
    data = np.empty((len(episodes), 256, 256), dtype=np.float32)
    rows = []
    for i, ep in enumerate(episodes):
        label = "P1" if prior is None else "P2"
        print("EXTRACT", label, i, ep["token"], ep["origin"], flush=True)
        expected = plan.load_export(ep)
        image, status, photos = observe(ep)
        previous = None if prior is None else prior["rows"][i]["inputs"]
        if i in saved:
            old_ep, scene, raw = saved[i]
            require(old_ep["token"] == ep["token"] and old_ep["photos"] == photos
                    and scene["inputs"] == diagnose.signature(dict(image=image, status=status)),
                    "B1 inputs changed")
        else:
            scene, raw = stability.extract(teacher, image, status, expected, prior_inputs=previous)
        try:
            raw, row = align(ep["origin"], expected, scene, raw)
        except Exception:
            r = scene["archive"]
            print("PARITY_STOP", label, i, ep["token"], "ids", r["ids"],
                  "fields", [name for name, same in r["ordered"].items() if not same],
                  "scalars", r["scalars"], "traj", r["trajectories"], "final", r["final_traj"],
                  "heads", scene["head_replay"], flush=True)
            raise
        require(previous is None or row["inputs"] == previous, "Repeat input mismatch")
        data[i] = raw
        rows.append(dict(row, photos=photos, reused=i in saved))
    return data, rows


def load_teacher():
    import cv2
    import PIL
    require(all(os.environ[k] not in ("", "-1") and "," not in os.environ[k]
                for k in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS"))
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single GPU required")
    gpu = torch.cuda.get_device_properties(0)
    require("A100" in gpu.name, "Expected A100")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda", 0)
    teacher, transform = teacher_io.load_teacher(Path.cwd() / "navsim/planning/script/config/common",
                                                pilot.CHECKPOINT, device)
    pilot.check_teacher(teacher)
    require(all(Path(m.__file__).resolve().is_relative_to(Path.cwd() / "navsim")
                for name, m in list(sys.modules.items()) if name.startswith("navsim.")
                and getattr(m, "__file__", None)), "Non-local NAVSIM import")
    env = dict(host=platform.node(), python=sys.version, torch=str(torch.__version__),
               numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__,
               gpu=gpu.name, gpu_bytes=gpu.total_memory, visible=os.environ["CUDA_VISIBLE_DEVICES"],
               allocated=os.environ["SLURM_JOB_GPUS"], cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), seed=42, batch_size=1, pythonhashseed=42,
               checkpoint_sha256=teacher_io.CHECKPOINT, vocabulary_sha256=pilot.VOCAB,
               teacher="R34 current eval 3 layers IMI", precision="fp32", tf32=False,
               cudnn_benchmark=False, training=False, rescoring=False, query_authorized=False)
    source = observation_source()
    return teacher, lambda ep: source(ep, transform, device), env


def identity(context, plan_pin):
    return dict(context, plan_sha256=plan_pin, package_sha256=old.PACK_MARKER,
                package_index_sha256=old.PACK_INDEX, stability_sha256=replay.PINS["stability"])


def stage_marker(out, schema, pins, context):
    """Only launch.sh may link verified.json, after logs and allocated checks."""
    io.check_revision(context["revision"])
    require({p.name for p in out.iterdir()} == set(pins), "Unexpected output files")
    for name, pin in pins.items():
        pinned_bytes(out / name, pin)
    marker = dict(status="PASS", schema=schema, job=context["job"], revision=context["revision"],
                  query_authorized=False, artifacts=pins)
    pending = out / "verified.json.pending"
    pin = s1.save(pending, marker)
    require(read(pending, pin) == marker, "Marker roundtrip")
    print("PENDING_SHA256=" + pin)


def main():
    start = time.monotonic()
    label, *previous = sys.argv[1:]
    require(label in PASSES and len(previous) == PASSES.index(label), "Use gpu.sbatch")
    out, context = job_context("gpu")
    pins, prior = {}, None
    schedule = plan.build()
    if not previous:
        require(not any(out.iterdir()), "Expected fresh M5 GPU directory")
        io.publish(out, pins, "plan.json", schedule)
    else:
        pins["P1.json"] = e10.sha(previous[0])
        prior = read(out / "P1.json", previous[0])
        pins.update({"plan.json": prior["identity"]["plan_sha256"], "P1.npy": prior["keys_sha256"]})
        require(prior["label"] == "P1" and prior["pid"] != os.getpid()
                and read(out / "plan.json", pins["plan.json"]) == schedule
                and {p.name for p in out.iterdir()} == set(pins), "P1 identity or files")
        pinned_bytes(out / "P1.npy", pins["P1.npy"])
    source = identity(context, pins["plan.json"])
    saved = archived(label)
    require(len(saved) == 4, "Expected four reused rows")
    teacher, observe, env = load_teacher()
    require(prior is None or (prior["identity"] == source and prior["environment"] == env),
            "Isolation/environment mismatch")
    data, rows = capture(schedule["episodes"], saved, teacher, observe, prior)
    pilot.check_teacher(teacher)
    require(len(rows) == CENTERS and sum(r["reused"] for r in rows) == 4, "Forward coverage")
    with (out / (label + ".npy")).open("xb") as f:
        np.save(f, data, allow_pickle=False)
    pin = pins[label + ".npy"] = s1.digest((out / (label + ".npy")).read_bytes())
    restored = np.load(BytesIO(pinned_bytes(out / (label + ".npy"), pin)), allow_pickle=False)
    require(restored.dtype == np.float32 and np.array_equal(data, restored), "Key roundtrip")
    record = dict(label=label, identity=source, pid=os.getpid(), environment=env, rows=rows,
                  keys_sha256=pin, forwards=CENTERS-4, reused=4, elapsed_s=time.monotonic()-start,
                  command=[sys.executable, "-Bu", "-m", "scripts.drivememdyn.m5.keys", *sys.argv[1:]],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    io.check_revision(context["revision"])
    io.publish(out, pins, label + ".json", record)
    print(label + "_SHA256=" + pins[label + ".json"])
    print(label, "FORWARDS", CENTERS-4, "REUSED", 4, "HEADS_EXACT", (CENTERS-4)*9,
          "REALIGNED", sum(r["moved"] > 0 for r in rows),
          "MOVED_ROWS", sum(r["moved"] for r in rows),
          "ARCHIVE_EXACT_AFTER_ALIGNMENT", sum(r["archive"]["exact"] for r in rows))
    if previous:
        stage_marker(out, SCHEMA, pins, context)


def restore(root, marker_pin, context, schedule):
    """CPU stage: a user-supplied external pin, same revision, independently rebuilt edges."""
    require(root.parent == RUNTIME and root.resolve(strict=True) == root, "Unsafe GPU path")
    marker = read(root / "verified.json", marker_pin)
    pins = marker["artifacts"]
    require(marker["status"] == "PASS" and marker["schema"] == SCHEMA
            and marker["query_authorized"] is False and marker["revision"] == context["revision"]
            and marker["job"].isdigit() and root.name.startswith(SERIES + "-gpu-" + marker["job"] + ".")
            and set(pins) == {"plan.json", "P1.json", "P2.json", "P1.npy", "P2.npy"}
            and read(root / "plan.json", pins["plan.json"]) == schedule, "GPU seal or plan mismatch")
    original = read(replay.PLAN, replay.PINS["plan"])
    reused = {e["center_row"] for e in original["episodes"]}
    first, result = None, []
    for label in PASSES:
        record = read(root / (label + ".json"), pins[label + ".json"])
        expected = dict(context, job=marker["job"],
                        other_new_upper_bytes=record["identity"]["other_new_upper_bytes"])
        pin = pins[label + ".npy"]
        require(record["identity"] == identity(expected, pins["plan.json"]) and record["label"] == label
                and record["keys_sha256"] == pin and record["forwards"] == CENTERS-4 and record["reused"] == 4
                and len(record["rows"]) == len(schedule["episodes"]) == CENTERS, "Pass binding")
        if first is not None:
            require(first["pid"] != record["pid"] and first["identity"] == record["identity"]
                    and first["environment"] == record["environment"], "Pass isolation")
        else:
            first = record
        data = np.load(BytesIO(pinned_bytes(root / (label + ".npy"), pin)), allow_pickle=False)
        require(data.dtype == np.float32 and data.shape == (CENTERS, 256, 256), "Key layout")
        keys = []
        for i, (ep, r, a) in enumerate(zip(schedule["episodes"], record["rows"], first["rows"])):
            require(ep["token"] == r["token"] and r["reused"] is (i in reused)
                    and all(a[k] == r[k] for k in ("token", "inputs", "candidate_ids", "baseline_id", "photos")),
                    "Scene binding")
            stability.check_scene(r)
            check_order(r, data[i])
            key = latent.PlanKeys(ep["token"], tuple(r["candidate_ids"]), torch.from_numpy(data[i]))
            latent._check(key)
            keys.append(key)
        result.append(keys)
    return result, [r["baseline_id"] for r in first["rows"]]


if __name__ == "__main__":
    main()
