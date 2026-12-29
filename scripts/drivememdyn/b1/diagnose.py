"""Job 382014, first scene only. Run AB then BA in fresh processes via run_abba.sbatch.

Both conditions consume the very same B1 tensors; the reconstructed A9 input is
for diagnostics only. No ranking, scoring, head replay or pilot acceptance here.
"""
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

from scripts.drivememdyn import replay_temporal as replay, solution_space as s1
from scripts.drivememdyn.b1 import latent, parity, pilot
from scripts.drivememdyn.h2 import e10, old, run
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require


TOKEN = "002805b94834552a"
PLAN = RUNTIME / "core-b1-382014.EiQB9c85/plan.json"
PLAN_SHA = "8f1482ab0c9e6b9c3f4f565b450d06fc288dec06b1f8c1499a621aeac78d67d9"
SOURCES = {**pilot.SOURCES, "scripts/drivememdyn/b1/pilot.py": "e9a298d2f06bcb8b5fa9eace4d0d9494d79697d4"}
ORDERS = ("AB", "BA")
LABELS = [order + "_" + mode for order in ORDERS for mode in order]


def archive(episode):
    # Project only identity and infer references from the mixed A9.7 index.
    seal = read(s1.SOURCE / "verified.json", s1.MARKER)
    require(seal["status"] == "PASS" and seal["query_authorized"] is False
            and seal["artifacts"]["index.json"] == s1.INDEX, "A9.7 seal")
    index = read(s1.SOURCE / "index.json", s1.INDEX)
    row = index["rows"][0]
    export, info = (row["files"]["infer/" + name + ".json"] for name in ("export", "inference"))
    path = Path(export["path"])
    require(index["query_authorized"] is False and row["token"] == TOKEN and row["origin"] == "remaining"
            and export == episode["export"] and path.name == "export.json"
            and path.parent.parent == pilot.ROOTS["remaining"] / "attempts/infer" / TOKEN
            and Path(info["path"]) == path.with_name("inference.json"), "A9.6 attempt binding")
    pool, meta = read(path, export["sha256"]), read(Path(info["path"]), info["sha256"])
    require(pool["token"] == TOKEN and pool["use_imi"] is True
            and pool["candidate_ids"] == episode["candidate_ids"] == row["absolute_ids"]
            and pool["candidate_ids"][pool["selected_local"]] == pool["baseline_id"]
            == episode["baseline_id"] == 7090, "A9.6 export identity")
    config = dict(input_frame=TOKEN, input_mode="current", seed=42, batch_size=1, dtype="float32",
                  gradients_enabled=False, tf32=False, cudnn_benchmark=False,
                  checkpoint_sha256=replay.CHECKPOINT, teacher_sha256=pilot.VOCAB)
    require(all(latent._same_json(meta[k], v) for k, v in config.items())
            and meta["gpu"]["name"] == "NVIDIA A100-SXM4-80GB"
            and meta["gpu"]["cuda_version"] == "11.8", "A9.6 inference configuration")
    return pool, dict(export=export, inference=info, config=config, gpu=meta["gpu"]["name"], cuda="11.8")


def prepare():
    plan = read(PLAN, PLAN_SHA)
    e = plan["episodes"][0]
    require(e["token"] == TOKEN and e["center_row"] == 0 and e["origin"] == "remaining"
            and plan["h1_sha256"] == e10.OLD[1] and plan["a97_sha256"] == s1.MARKER
            and plan["index_sha256"] == s1.INDEX and plan["package_sha256"] == old.PACK_MARKER
            and plan["package_index_sha256"] == old.PACK_INDEX, "Not the first 382014 scene")
    pool, source = archive(e)
    _, meta, _ = e10.cache(RUNTIME / e10.OLD[0], e10.OLD[1], "old")
    center = meta["centers"][0]
    require(center["token"] == TOKEN and center["frame_rows"][-1] == e["frame_row"], "H1 center")
    seal = read(old.PACK / "verified.json", old.PACK_MARKER)
    require(seal["status"] == "PASS" and seal["query_authorized"] is False
            and seal["index_sha256"] == old.PACK_INDEX, "A9 package seal")
    files = read(old.PACK / "index.json", old.PACK_INDEX)["files"]
    photos = pilot.PhotoSnapshot(old.PACK / "inputs/photos")
    frame, pins = pilot.current_frame(center, meta["frames"][e["frame_row"]], files, photos)
    require(pins == e["photos"], "382014 JPEG pins")

    # Current-frame projection of fcd96db:a8_runtime.causal_frames, independently
    # from A7 rather than reusing the H1 status or passing the snapshot twice.
    name = "inputs/a7/bank_frames.jsonl"
    raw = pinned_bytes(old.PACK / name, files[name]["sha256"], files[name]["size"])
    rows = (json.loads(line, object_pairs_hook=e10.unique) for line in raw.splitlines())
    original, = (r for r in rows if r["token"] == TOKEN)
    paths = original["camera_paths"]
    require(paths == [frame["cams"][key]["data_path"] for key in pilot.CAMERAS], "A7 camera paths")
    native = dict(token=TOKEN, timestamp=original["timestamp_us"],
                  cams={k: dict(data_path=v) for k, v in zip(pilot.CAMERAS, paths)},
                  driving_command=original["driving_command"], ego_dynamic_state=original["ego_dynamic_state"])
    source.update(plan_sha256=PLAN_SHA, a7_sha256=files[name]["sha256"], photos=pins, h1_sha256=e10.OLD[1],
                  package_index_sha256=old.PACK_INDEX, a97_index_sha256=s1.INDEX)
    return pool, source, frame, native, photos


@torch.no_grad()
def forward(teacher, image, status, mode):
    """Mirror pinned latent.capture only through export, with no parity gate here."""
    require(mode in ("A", "B") and all(not m.training for m in teacher.modules()), "Mode/eval")
    latent._fp32(image, (1, 3, 512, 2048))
    latent._fp32(status, (1, 8))
    refine = teacher._trajectory_offset_head
    require(len(refine.transformer_blocks) == len(refine.multi_stage_heads) == 1, "Refinement stages")
    captured = []

    def observe(module, args, output):
        if captured or not isinstance(output, list) or len(output) != 3:
            raise ValueError("Unexpected refinement decoder calls or layers")
        captured.append(output[-1].detach().clone())

    handle = refine.transformer_blocks[0].register_forward_hook(observe) if mode == "B" else None
    try:
        pred = teacher(dict(camera_feature=[image], status_feature=[status]))
    finally:
        if handle is not None:
            handle.remove()
    require(len(pred["refinement"]) == 1 and len(captured) == int(mode == "B"), "Refinement capture")
    if captured:
        latent._fp32(captured[0], (1, 256, 256))
    pool = latent.export_candidates(pred, token=TOKEN, use_imi=True)
    pool.update(final_traj=pred["final_traj"][0].tolist(), use_imi=True)
    return pool, captured[0][0].cpu().numpy() if captured else None


def signature(inputs):
    return {k: dict(sha256=s1.digest(v.detach().cpu().numpy().tobytes(order="C")),
                    shape=list(v.shape), stride=list(v.stride()), dtype=str(v.dtype))
            for k, v in inputs.items()}


@torch.no_grad()
def measure(out, order, teacher, transform, device, frame, native, photos):
    require(order in ORDERS, "Invalid process order")
    image, status = replay.observation(frame, photos, transform, device)
    inputs = dict(image=image, status=status.unsqueeze(0))
    before = signature(inputs)
    pins = {}
    for mode in order:
        name = order + "_" + mode
        print("FORWARD", name, TOKEN)
        pool, z = forward(teacher, **inputs, mode=mode)
        run.publish(out, pins, name + ".json", pool)
        if z is not None:
            stream = BytesIO()
            np.save(stream, z, allow_pickle=False)
            data = stream.getvalue()
            with (out / (name + ".npy")).open("xb") as f:
                f.write(data)
            pins[name + ".npy"] = s1.digest(data)
        require(signature(inputs) == before, "Teacher changed the input")
        print("SAVED", name, pins[name + ".json"], "selected", pool["baseline_id"])

    # Do not warm up CUDA with the alternate decoder path before the two forwards.
    # Bracket the historical path-based read with checks against the pinned bytes.
    def verify_files():
        for path, data in photos.data.items():
            pinned_bytes(photos.root / path, s1.digest(data), len(data))

    verify_files()
    image, status = replay.observation(native, photos.root, transform, device)
    verify_files()
    other = dict(image=image, status=status.unsqueeze(0))
    diffs = {}
    for k, v in other.items():
        latent._fp32(v, tuple(inputs[k].shape))
        diffs[k] = parity.delta(v.cpu().numpy(), inputs[k].cpu().numpy())
    return dict(order=order, pid=os.getpid(), artifacts=pins, b1=before, a9=signature(other),
                a9_vs_b1=diffs, forwards=list(order))


def load_order(out, order, pin, job, rev):
    record = read(out / (order + ".json"), pin)
    names = {order + "_" + m + ".json" for m in order} | {order + "_B.npy"}
    require(record["order"] == order and record["forwards"] == list(order)
            and record["job"] == job and record["revision"] == rev
            and set(record["artifacts"]) == names, "Process identity or artifacts")
    for name, digest in record["artifacts"].items():
        pinned_bytes(out / name, digest)
    return record


def finish(out, archive_pool, order_pins, rev, job):
    ab, ba = (load_order(out, order, order_pins[order + ".json"], job, rev) for order in ORDERS)
    require(ab["pid"] != ba["pid"] and ab["environment"] == ba["environment"]
            and ab["source"] == ba["source"], "Process isolation, environment or provenance")
    pins = {**order_pins, **ab["artifacts"], **ba["artifacts"]}
    inputs = {r["order"]: r["a9_vs_b1"] for r in (ab, ba)}
    same = {key: ab[key] == ba[key] for key in ("a9", "b1")}
    pools = {k: read(out / (k + ".json"), pins[k + ".json"]) for k in LABELS}
    pools["A9"] = archive_pool
    hidden = [np.load(BytesIO(pinned_bytes(out / name, pins[name])), allow_pickle=False)
              for name in ("AB_B.npy", "BA_B.npy")]
    comparisons = {}
    pairs = [("AB_A", "BA_A"), ("AB_B", "BA_B"), ("AB_A", "AB_B"), ("BA_B", "BA_A")]
    for left, right in pairs + [("A9", name) for name in LABELS]:
        z = hidden if (left, right) == ("AB_B", "BA_B") else None
        comparisons[left + ":" + right] = parity.compare(pools[left], pools[right], z)
    report = dict(schema="core-b1-abba-diagnostic-v1", job=job, revision=rev, token=TOKEN,
                  artifacts=pins, inputs=inputs, same_inputs_across_processes=same,
                  comparisons=comparisons, archive_exact=sum(comparisons["A9:" + k]["exact"] for k in LABELS),
                  forwards=4, pilot_accepted=False, query_authorized=False)
    run.check_revision(rev)
    digest = s1.save(out / "diagnostic.json", report)
    require(read(out / "diagnostic.json", digest) == report, "Report roundtrip")
    print("A9/B1 INPUTS", inputs, "AB/BA IDENTICAL", same)
    print("pair JSON_exact common_IDs moved_positions selected_left selected_right nonexact_fields")
    for key, r in comparisons.items():
        chosen = r["scalars"]["baseline_id"]
        print(key, r["exact"], r["ids"]["common"], r["ids"]["different_positions"],
              chosen["left"], chosen["right"], [k for k, ok in r["ordered"].items() if not ok])
        fields = {k: r[k] for k in ("trajectories", "selection_scores", "final_traj")}
        fields.update(r["logits"])
        changed = [f"{k}={v['different']}/{v['total']}:{v['max_abs']:.6g}"
                   for k, v in fields.items() if v["different"]]
        if changed:
            print("  different/total:max_abs", *changed)
    print("B:B hidden by common ID", comparisons["AB_B:BA_B"]["hidden"])
    print("ARCHIVE_EXACT", report["archive_exact"], "/ 4; diagnostic only, NOT B1 acceptance")
    print("DIAGNOSTIC_SHA256=" + digest)
    return report


def main():
    start = time.monotonic()
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["B1_ABBA_REV"]
    order, *previous = sys.argv[1:]
    require(order in ORDERS and len(previous) == ORDERS.index(order), "Use run_abba.sbatch")
    run.check_revision(rev)
    require(all(run.git("rev-parse", "HEAD:" + p) == pin for p, pin in SOURCES.items()), "Frozen sources")
    out = Path(os.environ["B1_ABBA_RUN"])
    require(out.parent == RUNTIME and out.name.startswith("core-b1-abba-" + job + ".")
            and out.resolve(strict=True) == out, "Unsafe diagnostic output")
    pins = {}
    if order == "AB":
        require(not any(out.iterdir()), "Expected fresh diagnostic output")
    else:
        pins["AB.json"] = previous[0]
        ab = load_order(out, "AB", previous[0], job, rev)
        require({f.name for f in out.iterdir()} == {"AB.json", *ab["artifacts"]}, "Unexpected files")
    require(os.environ["B1_ABBA_AUDIT_OK"] == "yes" and job.isdigit() and os.environ["PYTHONHASHSEED"] == "42"
            and all(os.environ[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and all(os.environ[k] not in ("", "-1") and "," not in os.environ[k]
                    for k in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS"))
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single GPU allocation")
    gpu = torch.cuda.get_device_properties(0)
    require("A100" in gpu.name, "Expected A100")
    pool, source, frame, native, photos = prepare()

    import cv2
    import PIL
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda", 0)
    teacher, transform = replay.load_teacher(Path.cwd() / "navsim/planning/script/config/common",
                                             pilot.CHECKPOINT, device)
    pilot.check_teacher(teacher)
    require(all(Path(m.__file__).resolve().is_relative_to(Path.cwd() / "navsim")
                for name, m in list(sys.modules.items()) if name.startswith("navsim.")
                and getattr(m, "__file__", None)), "Non-local NAVSIM import")
    record = measure(out, order, teacher, transform, device, frame, native, photos)
    pilot.check_teacher(teacher)
    environment = dict(host=platform.node(), python=sys.version, torch=str(torch.__version__),
                       numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__,
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       gpu=gpu.name, gpu_bytes=gpu.total_memory, visible=os.environ["CUDA_VISIBLE_DEVICES"],
                       allocated=os.environ["SLURM_JOB_GPUS"], seed=42, pythonhashseed=42, batch_size=1,
                       checkpoint_sha256=replay.CHECKPOINT, vocabulary_sha256=pilot.VOCAB,
                       teacher="R34 navsim_v2 eval current", refinement="3 layers, 256, IMI",
                       precision="fp32", tf32=False, cudnn_benchmark=False, training=False, rescoring=False)
    record.update(job=job, revision=rev, dirty=False, sources=SOURCES, source=source, environment=environment,
                  command=[sys.executable, "-Bu", "-m", "scripts.drivememdyn.b1.diagnose", *sys.argv[1:]],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device), elapsed_s=time.monotonic()-start,
                  other_new_upper_bytes=int(os.environ["B1_ABBA_OTHER_NEW_UPPER_BYTES"]))
    run.check_revision(rev)
    run.publish(out, pins, order + ".json", record)
    print(order + "_SHA256=" + pins[order + ".json"])
    if order == "BA":
        finish(out, pool, pins, rev, job)


if __name__ == "__main__":
    main()
