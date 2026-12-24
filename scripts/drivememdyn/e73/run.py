"""E7.3 remaining E5 history_5. No submission/network; reuse frozen E7/A9."""
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import re
import resource
import signal
import socket
import stat
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e7"))
import pilot as e7
import accounting

SCHEMA = "core-e7.3-e5-remaining-v1"
PILOT = e7.RUNTIME / "e7-pilot.dm9cGUYa"
PILOT_REV = "c997eaa2094f41d53ee339d2c51939dfee67288b"
PILOT_SHA = "cfc1704e34c97f21d6c76a6abaec7a639b8ce0df62a36d54533b14bba6d167ad"
PILOT_MANIFEST = "b52e212f1172777cb0d238ee880b6e6f21a6cc09d32dc528b0b647431758c659"
COUNT = 1835
MAX_WORKERS = 64
require = e7.require


def partition(pool, pilot, excluded):
    for values in (pool, pilot, excluded):
        require(len(values) == len(set(values)) and
                all(re.fullmatch("[0-9a-f]{16}", t) for t in values), "Invalid/duplicate ID")
    require(len(pool) == 1847 and len(pilot) == 12 and len(excluded) == 1180
            and set(pilot) <= set(pool) and not set(pool) & set(excluded),
            "Wrong/disallowed E5 partition")
    remaining = sorted(set(pool) - set(pilot))
    require(len(remaining) == COUNT, "Wrong remainder")
    return dict(pool=sorted(pool), pilot=sorted(pilot), remaining=remaining,
                excluded_a97=sorted(excluded))


def contexts(pilot, root, ref):
    """Only indexed causal tables/ID controls, NEVER offline labels or pilot scores."""
    small, old_control, runtime = e7.causal_context(pilot)
    saved = e7.read(PILOT / "manifest.json", PILOT_MANIFEST)
    require(saved["revision"] == PILOT_REV and saved["dirty"] is False,
            "Unknown pilot revision")
    # Pin the complete historical helper set, including launchers and docs.
    prefix = "scripts/drivememdyn/e7/"
    names = e7.git(root, "ls-tree", "--name-only", PILOT_REV + ":" + prefix.rstrip("/")).splitlines()
    require(set(saved["helpers"]) == set(names), "Historical pilot helper set changed")
    for name, pin in saved["helpers"].items():
        blob = subprocess.check_output(["git", "-C", str(root), "show", PILOT_REV + ":" + prefix + name])
        require(__import__("hashlib").sha256(blob).hexdigest() == pin, "Pilot helper pin changed")
    current = e7.identity(small, old_control, root, ref)
    current["revision"] = PILOT_REV
    require(current == saved and e7.read(PILOT / "control.json") == old_control,
            "Historical pilot causal identity changed")
    histories = e7.table(e7.E5, small["files"], "inputs/history_5.jsonl", "token")
    frames = e7.table(e7.E5, small["files"], "inputs/frames.jsonl", "token")
    groups = partition(list(histories), [e["point"]["token"] for e in small["episodes"]],
                       old_control["excluded"])
    episodes = []
    for token in groups["remaining"]:
        h = histories[token]
        fs = [frames[t] for t in h["frame_ids"]]
        f, command = fs[-1], fs[-1]["driving_command"]
        point = dict(token=token, log=h["log_name"], prefix=h["session_id"], index=f["index"],
                     time_us=h["timestamp_us"], keep=True,
                     cell=f["map_name"] + "/" + ("left", "forward", "right", "unknown")[command.index(1)])
        episode = dict(point=point, history=h, frames=fs)
        pilot.a8.causal_frames(episode)  # all fields also validated in e7.select above
        require(pilot.cpu.relative(point["log"]).name == point["log"], "Unsafe log")
        episodes.append(episode)
    photos = {path: small["files"]["inputs/photos/" + path]["sha256"]
              for e in episodes for f in e["frames"] for path in f["camera_paths"]}
    context = dict(files=small["files"], episodes=episodes, photos=photos)
    control = dict(schema=SCHEMA, groups=groups, pilot_path=str(PILOT),
                   pilot_revision=PILOT_REV, pilot_verified_sha256=PILOT_SHA,
                   pilot_manifest_sha256=PILOT_MANIFEST, e5_index=old_control["e5_index"],
                   e5_marker=old_control["e5_marker"], a97_index=e7.A97_INDEX,
                   a97_marker=e7.A97_MARKER, effective_protocol_id=e7.EFFECTIVE,
                   selection_rule="sorted E5 history_5 minus sealed E7.2 IDs; exclude all A9.7",
                   bank_changed=False, bank_authorized=False, query_authorized=False)
    return context, control, runtime, small, old_control


def identity(context, control, root, ref):
    value = e7.identity(context, control, root, ref)
    return dict(value, schema=SCHEMA,
                bulk_helpers={p.name: e7.digest(p) for p in HERE.iterdir() if p.is_file()},
                pilot_verified_sha256=PILOT_SHA, pilot_manifest_sha256=PILOT_MANIFEST)


def source_fence(manifest, root, ref):
    require(e7.git(root, "rev-parse", "HEAD") == manifest["revision"]
            and not e7.git(root, "status", "--porcelain", "--untracked-files=all")
            and e7.git(ref, "rev-parse", "HEAD") == e7.REF_REV
            and e7.git(ref, "branch", "--show-current") == ""
            and not e7.git(ref, "status", "--porcelain", "--untracked-files=all"),
            "Source changed before publication")
    for directory, pins in ((HERE, manifest["bulk_helpers"]),
                            (HERE.parent / "e7", manifest["helpers"])):
        require({p.name for p in directory.iterdir() if p.is_file()} == set(pins),
                "Helper coverage changed")
        require(all(e7.digest(directory / n) == h for n, h in pins.items()), "Helper bytes changed")
    require(e7.digest(HERE.parent / "e6_transfer.py") == manifest["e6_helper_sha256"],
            "E6 helper changed")


def sealed_pilot(pilot, old, small, control, runtime):
    """CPU-only reuse acceptance; no computation or mutation of the 12 episodes."""
    saved = e7.read(PILOT / "verified.json", PILOT_SHA)
    require(saved["schema"] == e7.SCHEMA and saved["status"] == "PASS"
            and saved["manifest_sha256"] == PILOT_MANIFEST
            and all(saved[k] is False for k in ("bank_changed", "bank_authorized", "query_authorized")),
            "Pilot seal changed")
    e7.budget.validate_disk(saved["disk"])
    require(saved["disk"]["capacity_bound"]["ledger"]["phase"] == "score", "Pilot phase changed")
    records = e7.budget.tree(PILOT)
    names = {Path(n).relative_to(PILOT).as_posix() for n, s in records.items()
             if stat.S_ISREG(s.st_mode)}
    locks = {"e7.lock"} | {"worker-" + str(i) + ".lock" for i in range(4)}
    require(set(saved["artifacts"]) == names - locks - {"verified.json"}
            and locks <= names and all(records[str(PILOT / n)].st_size == 0 for n in locks),
            "Pilot file coverage changed")
    require(saved["directories"] == sorted(Path(n).relative_to(PILOT).as_posix()
            for n, s in records.items() if stat.S_ISDIR(s.st_mode)), "Pilot directory coverage")
    for name, pin in saved["artifacts"].items():
        require(pilot.cpu.relative(name).as_posix() == name and e7.digest(PILOT / name) == pin,
                "Pilot artifact changed")
    e7.verify_old_ids(control)
    full = e7.cpu_context(pilot, old, small, runtime, PILOT_MANIFEST)
    report = e7.read(PILOT / "report.json", saved["report_sha256"])
    require(report == e7.verify_scores(PILOT, full, PILOT_MANIFEST, pilot), "Pilot scores changed")
    require(e7.digest(PILOT / "verified.json") == PILOT_SHA, "Pilot seal changed during read")
    return report


def check_score(out, episode, pin, context, pilot):
    token = episode["point"]["token"]
    inf = pilot.accepted(out, "infer", token, pin)
    require(inf is not None, "Missing inference: " + token)
    pool = pilot.verify_inference(inf, token)
    score = pilot.accepted(out, "score", token, pin)
    if score is None:
        return None
    require(e7.read(score / "scoring_adapter.json") == context["adapter"], "Adapter changed")
    return pilot.verify_score(score, episode, pool,
        context["log_sha256"][episode["point"]["log"] + ".pkl"], e7.digest(inf / "inference.json"))


class ObservedPilot:
    """Inject accounting at existing transaction boundaries, never patch modules."""
    def __init__(self, pilot, guard, manifest, root, ref):
        self.pilot, self.guard = pilot, guard
        self.manifest, self.root, self.ref = manifest, root, ref

    def __getattr__(self, name):
        return getattr(self.pilot, name)

    def commit(self, out, stage, token, dest, pin):
        self.guard.sample([dest], force=True)
        source_fence(self.manifest, self.root, self.ref)
        value = self.pilot.commit(out, stage, token, dest, pin)
        self.guard.completed(dest)
        return value


def worker(out, number, context, runtime, pin, expected, manifest, tasks, results,
           builders, tmp, factory=None):
    """A9 bulk demand queue and four cache-build slots; score path stays E7."""
    accounting.private(tmp, "worker-" + str(number))
    logpath = out / ("worker-" + str(number) + "-" + uuid.uuid4().hex + ".log")
    with logpath.open("xb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        with e7.lock(out / ("worker-" + str(number) + ".lock")):
            ref = Path(manifest["reference_path"])
            pilot, old = e7.reference(ref) if factory is None else factory[0:2]
            build, probe = old.production_functions(context, expected) if factory is None else factory[2](context, expected)
            while True:
                index = tasks.get()
                if index is None:
                    return
                episode = context["episodes"][index]
                token = episode["point"]["token"]
                require(check_score(out, episode, pin, context, pilot) is None, "Duplicate queue token")
                inf = pilot.accepted(out, "infer", token, pin)
                pool = pilot.verify_inference(inf, token)
                dest = pilot.transaction(out, "score", token, pin)
                results.put(dict(event="start", index=index, dest=str(dest)))
                pilot.contract.save(dest / "scoring_adapter.json", context["adapter"])
                builders.acquire()  # raw log read happens inside score_episode
                held = [True]
                def bounded_build(*args):
                    try:
                        return build(*args)
                    finally:
                        builders.release()
                        held[0] = False
                try:
                    report = pilot.score_episode(dest, e7.E5, context, episode, pool,
                        bounded_build, probe, e7.digest(inf / "inference.json"))
                finally:
                    if held[0]:
                        builders.release()
                if factory is None:
                    pilot.cpu.source_pins(Path.cwd(), runtime)
                    pilot.cpu.loaded_sources(Path.cwd(), expected)
                    pilot.cpu.map_pins(pilot.cpu.MAPS, runtime)
                    source_fence(manifest, Path.cwd(), ref)
                pilot.commit(out, "score", token, dest, pin)
                results.put(dict(event="done", index=index, dest=str(dest), token=token,
                                 elapsed_s=report["elapsed_s"], pid=os.getpid()))


def coordinate(out, context, runtime, pin, expected, manifest, indices, workers,
               guard, factory=None, stagger=0.25):
    require(1 <= workers <= MAX_WORKERS and len(indices) == len(set(indices))
            and all(0 <= i < len(context["episodes"]) for i in indices), "Invalid queue")
    if not indices:
        return []
    require("torch" not in sys.modules and "numpy" not in sys.modules,
            "Fork coordinator must precede numerical imports")
    ctx = multiprocessing.get_context("fork")
    tasks, results = ctx.Queue(), ctx.Queue()
    builders = ctx.BoundedSemaphore(min(4, workers))
    children, reports, active = [], [], {}
    indices_set, seen = set(indices), set()
    try:
        for n in range(min(workers, len(indices))):
            require(not any(p.exitcode not in (None, 0) for p in children),
                    "Worker failed during initialization")
            child = ctx.Process(target=worker, args=(out, n, context, runtime, pin, expected,
                manifest, tasks, results, builders, guard.tmp, factory))
            child.start()
            children.append(child)
            time.sleep(stagger)
        for i in indices:
            tasks.put(i)
        for _ in children:
            tasks.put(None)
        while len(seen) < len(indices):
            try:
                event = results.get(timeout=0.5)
                i, dest = event["index"], Path(event["dest"])
                require(i in indices_set and i not in seen and dest.is_relative_to(out / "attempts/score"),
                        "Foreign/duplicate worker event")
                if event["event"] == "start":
                    require(i not in active, "Duplicate start")
                    active[i] = dest
                else:
                    require(event["event"] == "done" and active.pop(i, None) == dest
                            and event["token"] == context["episodes"][i]["point"]["token"],
                            "Wrong completion")
                    guard.completed(dest, active.values())
                    seen.add(i)
                    reports.append(event)
                    print("ACCEPTED SCORE %d/%d %s %.3fs" %
                          (len(seen), len(indices), event["token"], event["elapsed_s"]), flush=True)
            except queue.Empty:
                require(not all(p.exitcode is not None for p in children), "Workers exited early")
            require(not any(p.exitcode not in (None, 0) for p in children), "Worker failed")
            guard.sample(active.values())
        for child in children:
            child.join()
        require(all(p.exitcode == 0 for p in children), "Worker exit failure")
        return reports
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(timeout=15)
            if child.is_alive():
                child.kill()
                child.join()
        tasks.cancel_join_thread()
        tasks.close()
        results.close()
        results.join_thread()


def report(out, context, pin, pilot):
    tokens = [e["point"]["token"] for e in context["episodes"]]
    require(len(tokens) == len(set(tokens)) == COUNT, "Wrong final coverage")
    for stage in ("infer", "score"):
        pilot.registry(out, stage, tokens)
    rows = [check_score(out, e, pin, context, pilot) for e in context["episodes"]]
    require(all(r is not None for r in rows) and sum(r["calls"] for r in rows) == COUNT*514
            and sum(r["unique_pairs"] for r in rows) == COUNT*256, "Incomplete final scores")
    return dict(schema=SCHEMA, status="PASS", episodes=COUNT, unique_pairs=COUNT*256,
                calls=COUNT*514, reused_pilot_episodes=12, combined_episodes=1847,
                combined_unique_pairs=1847*256, combined_calls=1847*514,
                pilot_path=str(PILOT), pilot_verified_sha256=PILOT_SHA,
                manifest_sha256=pin, adapter=context["adapter"], summary=rows,
                safety=list(pilot.contract.SAFETY), safety_atol=0, absolute_atol=1e-8, rtol=0,
                threads_per_worker=1, bank_changed=False, bank_authorized=False,
                query_authorized=False, engineering_evidence_only=True)


def inventory(out):
    records = e7.budget.tree(out)
    files = {Path(n).relative_to(out).as_posix(): e7.digest(Path(n))
             for n, s in records.items() if stat.S_ISREG(s.st_mode)
             and Path(n) != out / "verified.json" and not Path(n).name.endswith(".lock")}
    directories = sorted(Path(n).relative_to(out).as_posix() for n, s in records.items()
                         if stat.S_ISDIR(s.st_mode))
    locks = sorted(Path(n).relative_to(out).as_posix() for n, s in records.items()
                   if stat.S_ISREG(s.st_mode) and Path(n).name.endswith(".lock"))
    require(all(records[str(out / n)].st_size == 0 for n in locks), "Nonempty locks")
    return files, directories, locks


def gpu_completion(out, pin, tokens, packages):
    value = e7.read(out / "gpu_complete.json")
    require(set(value) == {"schema", "manifest_sha256", "accepted_markers",
                           "elapsed_s", "job_id", "packages", "disk", "usage"}
            and isinstance(value["job_id"], str) and value["job_id"]
            and set(value["usage"]) == set(e7.usage())
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                    for v in [value["elapsed_s"], *value["usage"].values()]),
            "GPU completion fields")
    accounting.validate(value["disk"], e7, "infer")
    require(value["schema"] == SCHEMA and value["manifest_sha256"] == pin
            and value["packages"] == packages
            and value["accepted_markers"] == {t: e7.digest(out / "accepted/infer" / (t + ".json"))
                                              for t in tokens}, "GPU completion changed")
    return value


def guard_runtime(out, phase):
    require(sys.version_info[:2] == (3, 9) and os.environ.get("SLURM_JOB_ID")
            and socket.gethostname().split(".")[0] != "slurm-master01", "Slurm Python3.9 compute only")
    require(os.environ.get("SLURM_NNODES") == os.environ.get("SLURM_NTASKS") == "1",
            "One node/task only")
    require(all(os.environ.get(k) == "1" for k in e7.THREADS), "Single-thread workers required")
    require(out.parent == e7.RUNTIME and out.name.startswith("e7-bulk-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0,
            "Need private exact e7-bulk-* runtime path")
    require(os.environ.get("E7_LOCK_FD") == "9"
            and os.fstat(9).st_ino == (e7.RUNTIME / "e7-phase.lock").stat().st_ino
            and os.fstat(9).st_dev == (e7.RUNTIME / "e7-phase.lock").stat().st_dev,
            "Use launcher/global inherited lock")
    if phase == "infer":
        require(os.environ.get("SLURM_JOB_GPUS") and os.environ.get("CUDA_VISIBLE_DEVICES")
                and os.environ.get("SLURM_CPUS_PER_TASK") == "1", "One GPU/one CPU required")
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                and not os.environ.get("SLURM_JOB_GPUS")
                and all(os.environ.get(k, "0") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE"))
                and os.environ.get("SLURM_CPUS_PER_TASK") in ("32", "64"), "CPU only, 32/64 CPUs")


def main():
    require(len(sys.argv) == 3 and sys.argv[1] in ("infer", "score", "verify"),
            "Use run.py infer|score|verify RUN_DIR via launcher")
    phase, out = sys.argv[1], Path(sys.argv[2])
    guard_runtime(out, phase)
    root, ref = Path.cwd(), Path(os.environ["E7_REFERENCE"])
    require(e7.git(root, "rev-parse", "--show-toplevel") == str(root)
            and e7.git(root, "rev-parse", "HEAD") == os.environ["E73_REV"]
            and not e7.git(root, "status", "--porcelain", "--untracked-files=all"), "Clean pinned Core required")
    pilot, old = e7.reference(ref)
    # Fail before any write, even on an accidental re-submission of a sealed run.
    sealed = os.path.lexists(out / "verified.json")
    require(phase == "verify" or not sealed, "Sealed run: use read-only verify")
    require(phase != "infer" or not os.path.lexists(out / "gpu_complete.json"),
            "GPU already complete: do not infer again")
    require(phase != "verify" or (sealed and re.fullmatch("[0-9a-f]{64}",
            os.environ.get("E73_EXPECT_VERIFIED_SHA256", ""))), "External seal SHA required")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_FSIZE, (accounting.FILE_LIMIT, accounting.FILE_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Interrupted: " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    # All locks already exist after successful infer. Verification never creates files.
    require(phase != "verify" or (out / "e73.lock").is_file(), "Missing sealed lock")
    with e7.lock(out / "e73.lock"):
        for n in range(MAX_WORKERS):
            require(phase != "verify" or (out / ("worker-%d.lock" % n)).is_file(), "Missing worker lock")
            with e7.lock(out / ("worker-%d.lock" % n)):
                pass
        context, control, runtime, small, old_control = contexts(pilot, root, ref)
        manifest = identity(context, control, root, ref)
        if phase == "infer" and not (out / "manifest.json").exists():
            require({p.name for p in out.iterdir()} <= {"e73.lock", "control.json"} |
                    {"worker-%d.lock" % n for n in range(MAX_WORKERS)}, "Unowned nonempty output")
            if not (out / "control.json").exists():
                pilot.save_atomic(out / "control.json", control)
        require(e7.read(out / "control.json") == control, "Prepared control changed")
        pin = pilot.bound_manifest(out, manifest, create=phase == "infer")
        tokens = [e["point"]["token"] for e in context["episodes"]]
        packages = {n: importlib.metadata.version(n)
                    for n in runtime["request"]["environment"]["observed"]["packages"]}
        require(packages == runtime["request"]["environment"]["observed"]["packages"], "Packages changed")
        for stage in ("infer", "score"):
            pilot.registry(out, stage, tokens)
        require(phase != "infer" or not (out / "accepted/score").exists(),
                "GPU run cannot already contain CPU acceptance")
        # Fail closed on ANY accepted corruption before model loading/new probes.
        for token in tokens:
            inf = pilot.accepted(out, "infer", token, pin)
            if inf is not None:
                pilot.verify_inference(inf, token)
        maps, full = None, None
        if phase != "infer":
            gpu = gpu_completion(out, pin, tokens, packages)
            if phase == "score":
                require(e7.digest(out / "gpu_complete.json") == os.environ.get("E73_GPU_SHA256"),
                        "Need externally accepted GPU completion SHA")
            sealed_pilot(pilot, old, small, old_control, runtime)
            expected = pilot.cpu.source_pins(root, runtime)
            maps = pilot.cpu.map_pins(pilot.cpu.MAPS, runtime)
            full = e7.cpu_context(pilot, old, context, runtime, pin)
            # Use bulk schema in the adapter; preserve exactly the effective protocol.
            full["adapter"] = dict(full["adapter"], schema=SCHEMA)
            indices = [i for i, episode in enumerate(full["episodes"])
                       if check_score(out, episode, pin, full, pilot) is None]
            if phase == "verify":
                saved = e7.read(out / "verified.json", os.environ["E73_EXPECT_VERIFIED_SHA256"])
                require(not indices and saved["schema"] == SCHEMA and saved["status"] == "PASS"
                        and all(saved[k] is False for k in ("bank_changed", "bank_authorized", "query_authorized")),
                        "Invalid seal")
                require((saved["artifacts"], saved["directories"], saved["locks"]) == inventory(out),
                        "Sealed artifact coverage/bytes changed")
                accounting.validate(saved["disk"], e7, "score")
                require(saved["manifest_sha256"] == pin and saved["report_sha256"] == e7.digest(out / "report.json")
                        and e7.read(out / "report.json") == report(out, full, pin, pilot), "Sealed report changed")
                source_fence(manifest, root, ref)
                pilot.cpu.loaded_sources(root, expected)
                require(pilot.cpu.map_pins(pilot.cpu.MAPS, runtime) == maps, "Maps changed")
                require(e7.digest(out / "verified.json") == os.environ["E73_EXPECT_VERIFIED_SHA256"],
                        "Seal changed during verification")
                print("E73 SEALED VERIFY PASS " + os.environ["E73_EXPECT_VERIFIED_SHA256"], flush=True)
                return
        else:
            # No A9.7/pilot scores, raw logs, maps or scorer access in GPU phase.
            expected = e7.runtime_pins(root, ref, runtime, pilot)
        tick = time.monotonic()
        disk = accounting.Guard(out, phase, e7, pilot.save_atomic)
        try:
            accounting.private(disk.tmp, "coordinator")
            if phase == "infer":
                observer = ObservedPilot(pilot, disk, manifest, root, ref)
                e7.infer(out, context, runtime, pin, expected, observer)
                for token in tokens:
                    pilot.verify_inference(pilot.accepted(out, "infer", token, pin), token)
                pilot.gpu.photo_pins(e7.E5, context)
                e7.runtime_pins(root, ref, runtime, pilot)
            else:
                coordinate(out, full, runtime, pin, expected, manifest, indices,
                           int(os.environ["SLURM_CPUS_PER_TASK"]), disk)
                require(pilot.cpu.source_pins(root, runtime) == expected, "Source pins changed")
                require(pilot.cpu.map_pins(pilot.cpu.MAPS, runtime) == maps, "Maps changed")
                final_report = report(out, full, pin, pilot)
            require(contexts(pilot, root, ref) == (context, control, runtime, small, old_control),
                    "Causal inputs changed")
            require(identity(context, control, root, ref) == manifest, "Run identity changed")
            pilot.cpu.loaded_sources(root, expected)
            source_fence(manifest, root, ref)
            disk.finish()
            e7.invocation(out, phase, tick, 0, pilot, disk.report(), packages=packages)
            if phase == "infer":
                pilot.save_atomic(out / "gpu_complete.json", dict(
                    schema=SCHEMA, manifest_sha256=pin, packages=packages, disk=disk.report(),
                    accepted_markers={t: e7.digest(out / "accepted/infer" / (t + ".json")) for t in tokens},
                    elapsed_s=time.monotonic()-tick, job_id=os.environ["SLURM_JOB_ID"], usage=e7.usage()))
                print("E73 GPU PASS %d / %d; NO scoring" % (len(tokens), len(tokens)*256), flush=True)
                print("GPU_SHA256=" + e7.digest(out / "gpu_complete.json"), flush=True)
            else:
                sealed_pilot(pilot, old, small, old_control, runtime)
                if not (out / "report.json").exists():
                    pilot.save_atomic(out / "report.json", final_report)
                require(e7.read(out / "report.json") == final_report, "Existing report changed")
                require(e7.read(out / "report.json") == report(out, full, pin, pilot), "Final report changed")
                artifacts, directories, locks = inventory(out)
                # Last file. No invocations, logs or writes inside run after this seal.
                pilot.save_atomic(out / "verified.json", dict(schema=SCHEMA, status="PASS",
                    manifest_sha256=pin, report_sha256=e7.digest(out / "report.json"),
                    artifacts=artifacts, directories=directories, locks=locks, disk=disk.report(),
                    bank_changed=False, bank_authorized=False, query_authorized=False))
                print("VERIFIED_SHA256=" + e7.digest(out / "verified.json"), flush=True)
                print("E73 PASS %d / %d / %d; REUSED 12; bank/query=false" %
                      (final_report["episodes"], final_report["unique_pairs"], final_report["calls"]), flush=True)
            print("RUN_DIR=" + str(out), flush=True)
            print("CONTROL_SHA256=" + e7.digest(out / "control.json"), flush=True)
            print("MANIFEST_SHA256=" + pin, flush=True)
            print("E73 FINAL SIZE run_bytes=%d cleanup_residual_bytes=0" %
                  disk.measured(out), flush=True)
        except BaseException:
            # coordinate() always reaps children before this cleanup. Never delete
            # persistent partial attempts; only accepted markers decide resume.
            try:
                disk.finish()
            finally:
                if not os.path.lexists(out / "verified.json"):
                    e7.invocation(out, phase, tick, 1, pilot, disk.report())
            raise


if __name__ == "__main__":
    main()
