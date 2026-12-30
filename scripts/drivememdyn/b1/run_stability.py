"""Two fresh processes, four fixed A9 episodes each, no training or rescoring."""
from io import BytesIO
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

from scripts.drivememdyn import replay_temporal as replay, solution_space as s1
from scripts.drivememdyn.b1 import diagnose, latent, parity, pilot, stability
from scripts.drivememdyn.h2 import run
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require


PASSES = ("P1", "P2")
SOURCES = {**diagnose.SOURCES,
           "scripts/drivememdyn/b1/diagnose.py": "acad324f20b24c2ce3b2566e12db344fb66dcf49",
           "scripts/drivememdyn/b1/parity.py": "e5f602d28fc6a1bf51630653609f9af781eef8bc",
           "scripts/drivememdyn/h2": "197da90b41028cec9d114e6af084026031a667ec",
           "scripts/drivememdyn/solution_space.py": "77b71ae9bf24eb1b74777104a870f2ad227571a5"}


def prepare():
    frozen = read(diagnose.PLAN, diagnose.PLAN_SHA)
    plan, samples, photos = pilot.prepare()
    require(latent._same_json(plan, frozen) and len(samples) == len(plan["episodes"]) == 4
            and all(e["token"] == pool["token"] and e["candidate_ids"] == pool["candidate_ids"]
                    and e["baseline_id"] == pool["baseline_id"] for e, (_, pool) in zip(plan["episodes"], samples)),
            "Not the four frozen episodes of 382014")
    return plan, samples, photos


def measure(out, label, teacher, observe, samples, previous=None):
    require(label in PASSES and len(samples) == 4 and (previous is None) == (label == "P1"),
            "Invalid extraction pass")
    pins = {}
    for i, (frame, expected) in enumerate(samples):
        prefix = f"{label}_{i}"
        print("BEGIN", prefix, expected["token"])
        image, status = observe(frame)
        prior_inputs = previous[i]["inputs"] if previous is not None else None
        scene, raw = stability.extract(teacher, image, status.unsqueeze(0), expected, prior_inputs=prior_inputs)
        print("FORWARD", prefix, expected["token"])
        # Preserve evidence even when a discrete invariant or a replayed head fails.
        stream = BytesIO()
        np.save(stream, raw, allow_pickle=False)
        name, data = prefix + ".npy", stream.getvalue()
        with (out / name).open("xb") as f:
            f.write(data)
        pins[name] = s1.digest(data)
        scene.update(label=label, index=i, keys_sha256=pins[name])
        run.publish(out, pins, prefix + ".json", scene)
        print("SAVED", prefix, pins[prefix + ".json"], pins[name])
        r = scene["archive"]
        print("A9", prefix, "exact", r["exact"], "selected", scene["export"]["baseline_id"],
              "nonexact", [k for k, same in r["ordered"].items() if not same],
              "scores", r["selection_scores"]["different"], "/256 max", r["selection_scores"]["max_abs"],
              "logits_max", max(v["max_abs"] for v in r["logits"].values()) if r["ids"]["common"] else None)
        stability.check_scene(scene)
        latent._check(latent.PlanKeys(expected["token"], tuple(scene["export"]["candidate_ids"]),
                                      torch.from_numpy(raw)))
        print("HEADS", prefix, "9/9 exact")
    return pins


def restore(out, label, pin, plan, identity):
    record = read(out / (label + ".json"), pin)
    names = {f"{label}_{i}.{ext}" for i in range(4) for ext in ("json", "npy")}
    pins = record["artifacts"]
    require(record["identity"] == identity and record["label"] == label and set(pins) == names
            and record["forwards"] == [e["token"] for e in plan["episodes"]], "Pass identity or artifacts")
    scenes, keys = [], []
    for i, episode in enumerate(plan["episodes"]):
        name = f"{label}_{i}"
        scene = read(out / (name + ".json"), pins[name + ".json"])
        pool = scene["export"]
        digest = pins[name + ".npy"]
        require(scene["label"] == label and scene["index"] == i and scene["keys_sha256"] == digest
                and pool["token"] == episode["token"] and pool["candidate_ids"] == episode["candidate_ids"]
                and pool["baseline_id"] == episode["baseline_id"], "Wrong episode or keys")
        stability.check_scene(scene)
        raw = np.load(BytesIO(pinned_bytes(out / (name + ".npy"), digest)), allow_pickle=False)
        key = latent.PlanKeys(pool["token"], tuple(pool["candidate_ids"]), torch.from_numpy(raw))
        latent._check(key)
        keys.append(key)
        scenes.append(scene)
    return record, scenes, keys


def finish(out, plan, identity, pins):
    pins = dict(pins)
    (p1, a, x), (p2, b, y) = (restore(out, label, pins[label + ".json"], plan, identity)
                              for label in PASSES)
    require(p1["pid"] != p2["pid"] and p1["environment"] == p2["environment"], "Process isolation/environment")
    require(all(l["inputs"] == r["inputs"] for l, r in zip(a, b)), "Different repeat inputs")
    pins.update(p1["artifacts"])
    pins.update(p2["artifacts"])
    require({p.name for p in out.iterdir()} == set(pins), "Unexpected files")
    repeats = [parity.compare(l["export"], r["export"], (u.vectors.numpy(), v.vectors.numpy()))
               for l, r, u, v in zip(a, b, x, y)]
    for key, repeat in zip(x, repeats):
        print("REPEAT", key.token, "hidden", repeat["hidden"], "scores", repeat["selection_scores"])
    result = stability.compare_plan(plan, x, y)
    for pair in result["pairs"]:
        print("PAIR", pair["current"], pair["donor"], "stable", pair["stable_ids"], "/256",
              "stable_untied", pair["stable_untied"], "any_tie", pair["any_tie"])
        for label in stability.COMBINATIONS:
            print(label, pair["combinations"][label])
        baseline, = [r for r in pair["rows"] if r["current_id"] == pair["baseline_id"]]
        print("BASELINE", baseline["current_id"], "donor IDs",
              {k: v["donor_id"] for k, v in baseline["choices"].items()})
    exact = sum(s["archive"]["exact"] for s in a + b)
    report = dict(schema="core-b1-stability-v1", identity=identity, artifacts=pins,
                  forwards=8, archive_exact=exact, heads_exact=72, same_inputs=True,
                  repeats=repeats, matching=result, pilot_accepted=False, query_authorized=False)
    run.check_revision(identity["revision"])
    digest = s1.save(out / "stability.json", report)
    require(read(out / "stability.json", digest) == report, "Report roundtrip")
    print("ARCHIVE_EXACT", exact, "/8; HEADS_EXACT 72/72; STABLE_IDS", result["stable_ids"],
          "/512; STABLE_UNTIED", result["stable_untied"], "/512; diagnostic only, NOT B1 acceptance")
    print("STABILITY_SHA256=" + digest)
    return report


def main():
    start = time.monotonic()
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["B1_STABILITY_REV"]
    label, *previous = sys.argv[1:]
    require(label in PASSES and len(previous) == PASSES.index(label), "Use run_stability.sbatch")
    run.check_revision(rev)
    require(all(run.git("rev-parse", "HEAD:" + p) == pin for p, pin in SOURCES.items()), "Frozen sources")
    out = Path(os.environ["B1_STABILITY_RUN"])
    require(out.parent == RUNTIME and out.name.startswith("core-b1-stability-" + job + ".")
            and out.resolve(strict=True) == out, "Unsafe stability output")
    require(os.environ["B1_STABILITY_AUDIT_OK"] == "yes" and job.isdigit() and os.environ["PYTHONHASHSEED"] == "42"
            and all(os.environ[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and all(os.environ[k] not in ("", "-1") and "," not in os.environ[k]
                    for k in ("CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS"))
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single GPU allocation")
    gpu = torch.cuda.get_device_properties(0)
    require("A100" in gpu.name, "Expected A100")
    identity = dict(job=job, revision=rev, dirty=False, sources=SOURCES, plan_sha256=diagnose.PLAN_SHA,
                    other_new_upper_bytes=int(os.environ["B1_STABILITY_OTHER_NEW_UPPER_BYTES"]))
    pins, prior = {}, None
    plan, samples, photos = prepare()
    if previous:
        pins["P1.json"] = previous[0]
        first, prior, _ = restore(out, "P1", previous[0], plan, identity)
        require({f.name for f in out.iterdir()} == {"P1.json", *first["artifacts"]}, "Unexpected P1 files")
    else:
        require(not any(out.iterdir()), "Expected fresh output")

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
    environment = dict(host=platform.node(), python=sys.version, torch=str(torch.__version__),
                       numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__,
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       gpu=gpu.name, gpu_bytes=gpu.total_memory, visible=os.environ["CUDA_VISIBLE_DEVICES"],
                       allocated=os.environ["SLURM_JOB_GPUS"], seed=42, pythonhashseed=42, batch_size=1,
                       checkpoint_sha256=replay.CHECKPOINT, vocabulary_sha256=pilot.VOCAB,
                       teacher="R34 navsim_v2 eval current", refinement="3 layers, 256, IMI",
                       precision="fp32", tf32=False, cudnn_benchmark=False, training=False,
                       rescoring=False, matcher="CPU FP64 cosine, first exact maximum in export order")
    if previous:
        require(first["pid"] != os.getpid() and first["environment"] == environment, "Process isolation/environment")

    def observe(frame):
        return replay.observation(frame, photos, transform, device)

    artifacts = measure(out, label, teacher, observe, samples, prior)
    pilot.check_teacher(teacher)
    record = dict(label=label, pid=os.getpid(), identity=identity, environment=environment,
                  command=[sys.executable, "-Bu", "-m", "scripts.drivememdyn.b1.run_stability", *sys.argv[1:]],
                  forwards=[pool["token"] for _, pool in samples], artifacts=artifacts,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device), elapsed_s=time.monotonic()-start)
    run.check_revision(rev)
    run.publish(out, pins, label + ".json", record)
    print(label + "_SHA256=" + pins[label + ".json"])
    if previous:
        finish(out, plan, identity, pins)


if __name__ == "__main__":
    main()
