"""E7.2: bounded E5 compatibility pilot, not a quality experiment.

The immutable A9 implementation is imported from an explicitly pinned detached
checkout. No dependency source or scorer is patched. Only this entry point runs.
"""
import contextlib
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import budget

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = Path("/scratch/pr0201/drivememdyn")
RUNTIME = BASE / "runtime"
E5 = BASE / "dataastra-e5-pack.xo5vi3_5"
REF_REV = "7f1d938bac8140ab028ac540ecf9c8d1157efa20"
A97 = RUNTIME / "a9-consolidated-TyZ0T4q4"
A97_INDEX = "70b141b4bbafea2e8d204316a4f140f1b4bd335b641692123945a7e5e67ec4cd"
A97_MARKER = "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662"
EFFECTIVE = "e233ef12c3eed637b7d963d4f5650c11e4b3b475321a5bc1432a50db994801e7"
SCHEMA = "core-e7.2-e5-pilot-v2"
LIMIT = 300_000_000_000
E6_RESERVE = 16_000_000_000
FILE_LIMIT = 64_000_000
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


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
    if pin is not None:
        require(digest(path) == pin, "SHA mismatch: " + str(path))
    else:
        digest(path)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def reference(root):
    require(root.resolve(strict=True) == root and
            git(root, "rev-parse", "HEAD") == REF_REV and
            git(root, "branch", "--show-current") == "" and
            not git(root, "status", "--porcelain", "--untracked-files=all"),
            "Need clean pinned DETACHED reference checkout")
    sys.path.insert(0, str(root / "scripts/drivememdyn/data_astra"))
    import a9_pilot
    import a9_pilot_cpu
    require(Path(a9_pilot.__file__).resolve().parent ==
            root / "scripts/drivememdyn/data_astra", "Foreign reference import")
    return a9_pilot, a9_pilot_cpu


def runtime_pins(core, ref, runtime, pilot):
    """Keep both genuine pin checks; replay is the accepted reference blob."""
    pilot.gpu.runtime_pins(ref, runtime)
    expected = pilot.cpu.source_pins(core, runtime)
    name = "navsim/agents/drivememdyn/error_bank.py"
    pin = runtime["files"]["a8_reference/code/error_bank.py"]["sha256"]
    require(digest(core / name) == digest(ref / name) == pin, "error_bank mismatch")
    return expected


def load_replay(ref, runtime, pilot):
    path = ref / "scripts/drivememdyn/replay_temporal.py"
    require(digest(path) == runtime["files"]["a8_reference/code/replay_temporal.py"]["sha256"],
            "Pinned replay changed")
    spec = importlib.util.spec_from_file_location("e7_pinned_replay", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve(strict=True) == path, "Foreign replay import")
    return module


def pinned(root, files, name):
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in name
            and p.as_posix() == name and name in files, "Unsafe/unindexed path")
    path = root / p
    require(digest(path) == files[name]["sha256"]
            and path.stat().st_size == files[name]["size"], "Pinned bytes changed: " + name)
    return path


def table(root, files, name, key):
    rows = [json.loads(line, object_pairs_hook=unique)
            for line in pinned(root, files, name).read_bytes().splitlines()]
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), "Duplicate table ID")
    return result


def select(histories, frames, assignment, excluded, a8):
    """Controls are used only here; outputs contain strictly causal observations."""
    groups = assignment["groups"]
    require(all(g["role"] == "candidate_only" and g["origin"] in ("training_history", "unknown")
                for g in groups.values()), "Unauthorized role/origin")
    require(not set(histories) & set(excluded), "E5 overlaps old 1180")
    buckets = {}
    for token, h in histories.items():
        require(set(h) == {"token", "log_name", "session_id", "timestamp_us", "frame_ids"}
                and re.fullmatch("[0-9a-f]{16}", token) and h["token"] == token,
                "Noncausal history fields/identity")
        sid = h["session_id"]
        require(sid in groups and h["log_name"].rsplit("_", 2)[0] == sid, "Group/log mismatch")
        fs = [frames[t] for t in h["frame_ids"]]
        f = fs[-1]
        command = f["driving_command"]
        require(len(command) == 4 and command.count(1) == 1 and command.count(0) == 3,
                "Invalid command")
        point = dict(token=token, log=h["log_name"], prefix=sid, index=f["index"],
                     time_us=h["timestamp_us"],
                     cell=f["map_name"] + "/" + ("left", "forward", "right", "unknown")[command.index(1)],
                     keep=True)
        episode = dict(point=point, history=h, frames=fs)
        require(len(set(h["frame_ids"])) == 11 and not set(h["frame_ids"]) & set(excluded),
                "Repeated/excluded history frame")
        a8.causal_frames(episode)
        require(all(len(f["driving_command"]) == len(f["ego_dynamic_state"]) == 4
                    and all(type(v) in (float, int) and math.isfinite(v)
                            for v in f["driving_command"] + f["ego_dynamic_state"]) for f in fs),
                "Nonfinite causal observation")
        buckets.setdefault(sid, []).append(episode)
    require(set(buckets) == set(groups) and all(len(buckets[s]) == groups[s]["count"]
                                               for s in groups), "Group counts mismatch")
    chosen, controls = [], []
    for origin, count in (("training_history", 4), ("unknown", 8)):
        names = sorted(s for s in groups if groups[s]["origin"] == origin)
        require(len(names) >= count, "Insufficient groups")
        for sid in names[:count]:
            episode = min(buckets[sid], key=lambda e: (e["point"]["time_us"], e["point"]["token"]))
            chosen.append(episode)
            controls.append(dict(token=episode["point"]["token"], group=sid,
                                 origin=origin, role="candidate_only"))
    require(len(chosen) == len({e["point"]["prefix"] for e in chosen}) == 12,
            "Need 12 distinct groups")
    return chosen, controls


def causal_context(pilot):
    # e6.metadata reads only integrity metadata, not offline_only contents.
    sys.path.insert(0, str(HERE.parent))
    import e6_transfer as e6
    files = e6.metadata(E5)
    for name in ("control/assignment.json", "control/provenance.json"):
        pinned(E5, files, name)
    e6.controls(E5)
    runtime = pilot.gpu.input_context(pilot.gpu.PACKAGE)
    old_assignment = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, runtime["files"], "control/assignment.json")
    excluded = old_assignment["pool"]
    require(len(excluded) == len(set(excluded)) == 1180, "Invalid old control pool")
    histories = table(E5, files, "inputs/history_5.jsonl", "token")
    frames = table(E5, files, "inputs/frames.jsonl", "token")
    require(len(histories) == 1847 and
            hashlib.sha256(pilot.cpu.canonical(sorted(histories))).hexdigest() ==
            "194d92fdd2f7e83b927b17fccc2af7788b756ce9871db07f651a547323148b0b",
            "E5 centre set changed")
    assignment = read(E5 / "control/assignment.json")
    episodes, controls = select(histories, frames, assignment, excluded, pilot.a8)
    photos = {path: files["inputs/photos/" + path]["sha256"]
              for e in episodes for f in e["frames"] for path in f["camera_paths"]}
    context = dict(files=files, episodes=episodes, photos=photos)
    control = dict(schema=SCHEMA, selection=controls, excluded=sorted(excluded),
                   selection_rule="lexical first 4 training_history + 8 unknown groups; min(timestamp_us,token) per group",
                   e5_index=e6.INDEX, e5_marker=e6.MARKER,
                   a9_index=pilot.transfer.INDEX, a9_marker=pilot.transfer.MARKER,
                   a97_index=A97_INDEX, a97_marker=A97_MARKER,
                   bank_changed=False, bank_authorized=False, query_authorized=False)
    return context, control, runtime


def identity(context, control, root, ref):
    require(not git(root, "status", "--porcelain", "--untracked-files=all"), "Dirty Core source")
    return dict(schema=SCHEMA, revision=git(root, "rev-parse", "HEAD"), dirty=False,
                reference_revision=REF_REV, reference_path=str(ref),
                helpers={p.name: digest(p) for p in HERE.iterdir() if p.is_file()},
                e6_helper_sha256=digest(HERE.parent / "e6_transfer.py"),
                e5_index=control["e5_index"], e5_marker=control["e5_marker"],
                control=control, episodes=context["episodes"], photos=context["photos"],
                protocol_id="fixed-" + EFFECTIVE, seed=42, dtype="float32", batch_size=1,
                bank_changed=False, bank_authorized=False, query_authorized=False)


def verify_old_ids(control):
    # CPU-only: never expose A9.7 rows or outcomes to the GPU process.
    marker = read(A97 / "verified.json", A97_MARKER)
    require(marker["status"] == "PASS" and marker["query_authorized"] is False
            and marker["artifacts"]["index.json"] == A97_INDEX, "Unaccepted A9.7")
    index = read(A97 / "index.json", A97_INDEX)
    rows = index["rows"]
    require(index["query_authorized"] is False and len(rows) == 1180
            and sorted(r["token"] for r in rows) == control["excluded"], "A9.7 exclusion mismatch")


def bytes_used(path, transient=False):
    records = budget.tree(path, transient=transient)
    import stat
    return budget.size(records), sum(stat.S_ISREG(s.st_mode) for s in records.values())


class DiskGuard:
    """Sampled watchdog plus a large admission reserve; not a filesystem quota."""
    def __init__(self, out, other):
        self.out, self.other = out, other
        self.envelope = budget.admit(RUNTIME)
        self.before = budget.persistent_snapshot(RUNTIME)
        self.tmp_root, self.tmp_identity = budget.create_phase(self.envelope)
        self.peak = 0
        self.peak_persistent = self.peak_tmpfs = 0
        self.final_persistent = self.final_tmpfs = 0
        self.private_paths = {}
        self.cleanup = {"status": "pending", "residual_bytes": None}
        self.finished = False
        self.measure_lock = threading.Lock()
        self.samples = 0
        self.error = None
        self.event = threading.Event()
        self.thread = None

    def sample(self):
        with self.measure_lock:
            return self._sample()

    def _sample(self):
        paths = list(RUNTIME.glob("e7-*"))
        used = sum(bytes_used(p, transient=True)[0] for p in paths)
        temporary = budget.tree(self.tmp_root, transient=True)
        tmp_bytes = budget.size(temporary)
        require(tmp_bytes <= budget.reserve(self.envelope["tmpfs"]), "STOP: private tmpfs over reserve")
        self.peak = max(used + tmp_bytes, self.peak)
        self.peak_persistent = max(used, self.peak_persistent)
        self.peak_tmpfs = max(tmp_bytes, self.peak_tmpfs)
        self.final_persistent, self.final_tmpfs = used, tmp_bytes
        import stat
        self.private_paths = {
            n: budget.size({p: s for p, s in temporary.items()
                            if p == n or Path(n) in Path(p).parents})
            for n, s in temporary.items()
            if Path(n).parent == self.tmp_root and stat.S_ISDIR(s.st_mode)}
        self.samples += 1
        require(used <= self.envelope["existing_persistent_bytes"] + budget.PERSISTENT_BOUND,
                "STOP: persistent envelope exceeded")
        require(os.statvfs(self.out).f_favail > 10000 and
                __import__("shutil").disk_usage(self.out).free > FILE_LIMIT,
                "STOP: free disk/inodes")
        return used

    def run(self):
        while not self.event.wait(0.25):
            try:
                self.sample()
            except BaseException as error:
                self.error = str(error)
                # Main coordinator catches this; children are terminated/reaped.
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.finish(exc[0])

    def finish(self, failure=None):
        if self.finished:
            return
        self.finished = True
        self.event.set()
        self.thread.join()
        try:
            self.sample()  # after reap: final paired bytes and child paths
            require(budget.tmpfs(os.environ["E7_TMPFS"]) == self.envelope["tmpfs"], "tmpfs mount/capacity changed")
            budget.check_delta(self.before, budget.persistent_snapshot(RUNTIME))
            if failure is None:
                budget.cleanup_phase(self.tmp_root, self.tmp_identity)
                self.cleanup = {"status": "removed", "residual_bytes": 0}
                print("E7 TMPFS CLEANUP PASS root=" + str(self.tmp_root)
                      + " before_bytes=" + str(self.final_tmpfs) + " residual_bytes=0", flush=True)
            else:
                self.cleanup = {"status": "retained", "residual_bytes": self.final_tmpfs}
                print("E7 TMPFS CLEANUP RETAINED root=" + str(self.tmp_root), flush=True)
        except BaseException:
            self.cleanup = {"status": "uncertain", "residual_bytes": None}
            print("E7 TMPFS CLEANUP UNCERTAIN root=" + str(self.tmp_root), flush=True)
            raise

    def report(self):
        return dict(sample_interval_s=0.25, sampled_peak_bytes=self.peak,
                    samples=self.samples, e6_reserved_bytes=E6_RESERVE,
                    other_new_bytes=self.other, global_limit_bytes=LIMIT,
                    accounting=budget.ACCOUNTING,
                    capacity_bound=self.envelope,
                    sampled_peak_persistent_bytes=self.peak_persistent,
                    sampled_peak_tmpfs_bytes=self.peak_tmpfs,
                    final_persistent_bytes=self.final_persistent, final_tmpfs_bytes=self.final_tmpfs,
                    tmpfs_phase_root=str(self.tmp_root), tmpfs_private_paths=self.private_paths,
                    cleanup=self.cleanup,
                    error=self.error)


class WorkerDisk:
    """Workers never admit/snapshot/walk global persistent output."""
    def __init__(self, out, other):
        self.root, _, self.envelope = budget.phase_root()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def sample(self):
        return 0

    def report(self):
        return dict(scope="worker; paired telemetry is coordinator-owned",
                    tmpfs_phase_root=str(self.root))


def final_sizes(out, disk):
    evidence = disk.report()
    print("E7 FINAL SIZE run_dir=" + str(out)
          + " run_bytes=" + str(bytes_used(out)[0])
          + " phase_tmpfs_root=" + evidence["tmpfs_phase_root"]
          + " residual_bytes=" + str(evidence["cleanup"]["residual_bytes"]), flush=True)


def usage():
    return dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                children_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                user_cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime,
                system_cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_stime)


@contextlib.contextmanager
def lock(path):
    import fcntl
    require(not path.is_symlink(), "Unsafe lock")
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def invocation(out, phase, tick, status, pilot, disk, **extra):
    pilot.save_atomic(out / ("invocation-" + phase + "-" + uuid.uuid4().hex + ".json"),
                      dict(schema=SCHEMA, phase=phase, elapsed_s=time.monotonic()-tick,
                           started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                               time.gmtime(time.time() - (time.monotonic()-tick))),
                           finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           exit_status=status, job_id=os.environ.get("SLURM_JOB_ID"),
                           host=socket.gethostname(), command=sys.argv, python=sys.version,
                           allocation={k: os.environ.get(k) for k in
                                       ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                                        "SLURM_JOB_GPUS", "SLURM_GPUS", "CUDA_VISIBLE_DEVICES")},
                           platform=platform.platform(), usage=usage(), disk=disk,
                           error=traceback.format_exc() if status else None, **extra))


def cpu_context(pilot, old, context, runtime, manifest_pin):
    raw = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, runtime["files"], "a8_reference/protocol.json")
    require(pilot.cpu.digest(pilot.gpu.PACKAGE / "a8_reference/protocol.json") == pilot.cpu.PROTOCOL,
            "Raw protocol changed")
    effective = old.effective_protocol(raw)
    require(pilot.cpu.sha(pilot.cpu.canonical(effective) + b"\n") == EFFECTIVE, "TTC fix changed")
    logs = {e["point"]["log"] + ".pkl":
            context["files"]["offline_only/trainval/" + e["point"]["log"] + ".pkl"]["sha256"]
            for e in context["episodes"]}
    adapter = dict(schema=SCHEMA, manifest_sha256=manifest_pin, raw_protocol_id=pilot.cpu.PROTOCOL,
                   effective_protocol=effective, effective_protocol_id=EFFECTIVE)
    return dict(context, request=runtime["request"], protocol=raw, log_sha256=logs, adapter=adapter)


def verify_scores(out, context, pin, pilot):
    summaries = []
    tokens = [e["point"]["token"] for e in context["episodes"]]
    for stage in ("infer", "score"):
        pilot.registry(out, stage, tokens)
    for e in context["episodes"]:
        token = e["point"]["token"]
        infer = pilot.accepted(out, "infer", token, pin)
        score = pilot.accepted(out, "score", token, pin)
        require(infer is not None and score is not None, "Incomplete E7")
        require(read(score / "scoring_adapter.json") == context["adapter"], "Adapter changed")
        pool = pilot.verify_inference(infer, token)
        summaries.append(pilot.verify_score(score, e, pool, context["log_sha256"][e["point"]["log"] + ".pkl"],
                                            digest(infer / "inference.json")))
    require(sum(s["unique_pairs"] for s in summaries) == 3072 and
            sum(s["calls"] for s in summaries) == 6168, "Wrong pair/call counts")
    return dict(schema=SCHEMA, status="PASS", episodes=12, groups=12, unique_pairs=3072,
                calls=6168, workers=4, threads_per_worker=1,
                safety=list(pilot.contract.SAFETY), safety_atol=0,
                absolute_atol=1e-8, rtol=0, adapter=context["adapter"],
                manifest_sha256=pin, summary=summaries, reusable_for="E7.3",
                bank_changed=False, bank_authorized=False, query_authorized=False,
                engineering_evidence_only=True)


def sealed_verify(out, expected_sha, context, control, runtime, root, ref, pilot, old):
    require(re.fullmatch("[0-9a-f]{64}", expected_sha or ""), "External expected SHA required")
    saved = read(out / "verified.json", expected_sha)
    require(set(saved) == {"schema", "status", "report_sha256", "manifest_sha256", "artifacts",
                           "directories", "disk", "query_authorized", "bank_authorized", "bank_changed"}
            and saved["schema"] == SCHEMA and saved["status"] == "PASS"
            and all(saved[k] is False for k in ("query_authorized", "bank_authorized", "bank_changed")),
            "Final marker fields changed")
    budget.validate_disk(saved["disk"])
    require(saved["disk"]["capacity_bound"]["ledger"]["phase"] == "score", "Seal phase changed")
    records = budget.tree(out)
    import stat
    names = {Path(n).relative_to(out).as_posix() for n, s in records.items()
             if stat.S_ISREG(s.st_mode)}
    locks = {"e7.lock"} | {"worker-" + str(i) + ".lock" for i in range(4)}
    require(set(saved["artifacts"]) == names - locks - {"verified.json"},
            "Final artifact coverage changed")
    require(locks <= names and all(records[str(out / n)].st_size == 0 for n in locks), "Sealed locks changed")
    directories = sorted(Path(n).relative_to(out).as_posix() for n, s in records.items()
                         if stat.S_ISDIR(s.st_mode))
    require(saved["directories"] == directories, "Final directory coverage changed")
    for name, pin in saved["artifacts"].items():
        require(pilot.cpu.relative(name).as_posix() == name and digest(out / name) == pin,
                "Sealed artifact changed")
    manifest = identity(context, control, root, ref)
    pin = pilot.bound_manifest(out, manifest)
    require(saved["manifest_sha256"] == pin and read(out / "control.json") == control,
            "Sealed manifest/control changed")
    verify_old_ids(control)
    full = cpu_context(pilot, old, context, runtime, pin)
    report = read(out / "report.json", saved["report_sha256"])
    require(report == verify_scores(out, full, pin, pilot), "Sealed report changed")
    expected = runtime_pins(root, ref, runtime, pilot)
    pilot.cpu.map_pins(pilot.cpu.MAPS, runtime)
    pilot.cpu.loaded_sources(root, expected)
    require(digest(out / "verified.json") == expected_sha, "Seal changed while verifying")
    return saved


def score_worker(out, number, context, runtime, pin, expected, pilot, old):
    budget.private("worker-" + str(number))
    build, probe = old.production_functions(context, expected)
    for e in context["episodes"][number::4]:
        token = e["point"]["token"]
        inf = pilot.accepted(out, "infer", token, pin)
        require(inf is not None, "Missing inference")
        pool = pilot.verify_inference(inf, token)
        model_id = digest(inf / "inference.json")
        done = pilot.accepted(out, "score", token, pin)
        if done is not None:
            require(read(done / "scoring_adapter.json") == context["adapter"], "Adapter changed")
            pilot.verify_score(done, e, pool, context["log_sha256"][e["point"]["log"] + ".pkl"], model_id)
            print("REUSE SCORE", token, flush=True)
            continue
        dest = pilot.transaction(out, "score", token, pin)
        pilot.contract.save(dest / "scoring_adapter.json", context["adapter"])
        pilot.score_episode(dest, E5, context, e, pool, build, probe, model_id)
        pilot.cpu.source_pins(Path.cwd(), runtime)
        pilot.cpu.map_pins(pilot.cpu.MAPS, runtime)
        manifest = read(out / "manifest.json", pin)
        ref = Path(manifest["reference_path"])
        require(identity(context, manifest["control"], Path.cwd(), ref) == manifest and
                git(ref, "rev-parse", "HEAD") == REF_REV and
                not git(ref, "status", "--porcelain", "--untracked-files=all"),
                "Source changed before episode publication")
        pilot.commit(out, "score", token, dest, pin)
        print("ACCEPTED SCORE", token, flush=True)


def infer(out, context, runtime, pin, expected, pilot):
    """Same current-frame path/settings as pinned a9_pilot_gpu.infer; no offline reads."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    replay = load_replay(Path(os.environ["E7_REFERENCE"]), runtime, pilot)
    from navsim.agents.drivememdyn import error_bank
    from navsim.agents.drivesuprim.drivesuprim_config import InferConfig

    require(getattr(InferConfig(), "export_candidates", False) is False, "Diagnostic exports enabled")
    gate = pilot.gpu.gpu_gate(torch)
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    teacher, transform = replay.load_teacher(Path.cwd() / "navsim/planning/script/config/common",
                                            pilot.gpu.CHECKPOINT, device)
    c = teacher._config
    require(getattr(c.inference, "export_candidates", False) is False and
            c.inference.save_pickle is False and c.inference.model == "teacher" and
            c.inference.use_first_stage_traj_in_infer is False and
            getattr(c.inference, "protocol", "navsim_v2") == "navsim_v2" and
            c.training is False and c.only_ori_input is True and c.n_camera == 3 and
            (c.camera_width, c.camera_height) == (2048, 512) and
            c.refinement.use_multi_stage is True and c.refinement.num_refinement_stage == 1 and
            c.refinement.topks == "256", "R34 teacher/refinement changed")
    require(all(not m.training for m in teacher.modules()) and
            all(p.dtype == torch.float32 for p in teacher.parameters()), "Expected eval FP32 teacher")
    pilot.a8.vocab_digest(teacher._trajectory_head.vocab, pilot.a8.TEACHER_SHA)
    pilot.cpu.loaded_sources(Path.cwd(), expected)
    photos = E5 / "inputs/photos"
    pilot.gpu.photo_pins(E5, context)
    for path in context["photos"]:
        with Image.open(photos / path) as image:
            pixels = np.array(image)
            require(image.mode == "RGB" and pixels.shape == (1080, 1920, 3) and
                    pixels.dtype == np.uint8 and pixels.any() and pixels.min() != pixels.max(),
                    "Invalid JPEG")
    with torch.no_grad():
        for episode in context["episodes"]:
            token = episode["point"]["token"]
            done = pilot.accepted(out, "infer", token, pin)
            if done is not None:
                pilot.verify_inference(done, token)
                print("REUSE INFERENCE", token, flush=True)
                continue
            dest = pilot.transaction(out, "infer", token, pin)
            tick = time.monotonic()
            frames = pilot.a8.causal_frames(episode)
            image, status = replay.observation(frames[-1], photos, transform, device)
            status = status.unsqueeze(0)
            require(image.shape == (1, 3, 512, 2048) and status.shape == (1, 8) and
                    image.dtype == status.dtype == torch.float32 and
                    torch.isfinite(image).all() and torch.isfinite(status).all(), "Invalid current tensors")
            torch.cuda.reset_peak_memory_stats(device)
            prediction = teacher(dict(camera_feature=[image], status_feature=[status]))
            pilot.a8.vocab_digest(prediction["trajectory_vocab"], pilot.a8.TEACHER_SHA)
            pool = error_bank.export_candidates(
                prediction, token=token, use_imi=c.refinement.use_imi_learning_in_refinement)
            pool.update(final_traj=prediction["final_traj"][0].tolist(),
                        use_imi=bool(c.refinement.use_imi_learning_in_refinement))
            pilot.validate_pool(pool, token)
            torch.cuda.synchronize(device)
            pilot.contract.save(dest / "export.json", pool)
            pilot.contract.save(dest / "inference.json", dict(
                seed=42, dtype="float32", batch_size=1, teacher_sha256=pilot.a8.TEACHER_SHA,
                input_mode="current", gradients_enabled=False, tf32=False, cudnn_benchmark=False,
                gpu=gate, elapsed_s=time.monotonic()-tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                worker=usage(), input_frame=frames[-1]["token"],
                checkpoint_sha256=pilot.gpu.pre.WEIGHTS, vocabulary_key=pilot.a8.TEACHER_KEY))
            pilot.verify_inference(dest, token)
            pilot.cpu.loaded_sources(Path.cwd(), expected)
            pilot.commit(out, "infer", token, dest, pin)
            print("ACCEPTED INFERENCE", token, flush=True)


def spawn(out):
    children, streams = [], []
    try:
        for n in range(4):
            stream = (out / ("worker-" + str(n) + "-" + uuid.uuid4().hex + ".log")).open("xb")
            streams.append(stream)
            children.append(subprocess.Popen(
                [sys.executable, "-Bu", str(HERE / "pilot.py"), "worker", str(out), str(n)],
                stdout=stream, stderr=subprocess.STDOUT,
                pass_fds=(9,) if os.environ.get("E7_LOCK_FD") == "9" else ()))
        pending = set(children)
        while pending:
            for child in list(pending):
                status = child.poll()
                if status is not None:
                    require(status == 0, "Worker failed immediately: " + str(status))
                    pending.remove(child)
            if pending:
                # Condition wait, not sequential p.wait(): any failed child wins.
                threading.Event().wait(0.02)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for stream in streams:
            stream.close()


def main():
    require(len(sys.argv) in (3, 4) and sys.argv[1] in ("prepare", "infer", "score", "verify", "worker"),
            "prepare|infer|score|verify RUN_DIR (worker is internal)")
    phase, out = sys.argv[1], Path(sys.argv[2])
    require(sys.version_info[:2] == (3, 9) and os.environ.get("SLURM_JOB_ID") and
            socket.gethostname().split(".")[0] != "slurm-master01", "Python3.9 Slurm compute only")
    require(out.parent == RUNTIME and out.name.startswith("e7-") and
            out.resolve(strict=True) == out and out.is_dir() and
            out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0,
            "Need private e7-* runtime directory")
    require(all(os.environ.get(n) == "1" for n in THREADS), "Threads must be one")
    if phase != "infer":
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not os.environ.get("SLURM_JOB_GPUS")
                and all(os.environ.get(k, "0") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE")),
                "CPU phase cannot hold GPUs")
    else:
        require(os.environ.get("SLURM_JOB_GPUS") and os.environ.get("CUDA_VISIBLE_DEVICES"),
                "Need Slurm GPU allocation")
    require(os.environ.get("SLURM_CPUS_PER_TASK") == ("4" if phase in ("score", "verify", "worker") else "1"),
            "Wrong CPU allocation")
    root = Path.cwd()
    require(git(root, "rev-parse", "--show-toplevel") == str(root) and
            git(root, "rev-parse", "HEAD") == os.environ["E7_REV"] and
            not git(root, "status", "--porcelain", "--untracked-files=all"), "Need clean pinned Core")
    ref = Path(os.environ["E7_REFERENCE"])
    require(os.environ.get("E7_LOCK_FD") == "9" and
            os.fstat(9).st_ino == (RUNTIME / "e7-phase.lock").stat().st_ino and
            os.fstat(9).st_dev == (RUNTIME / "e7-phase.lock").stat().st_dev,
            "Use the launcher with inherited global phase lock")
    pilot, old = reference(ref)
    # These branches precede EVERY per-run lock, invocation and tmp creation.
    if phase == "verify":
        require(re.fullmatch("[0-9a-f]{64}", os.environ.get("E7_EXPECT_VERIFIED_SHA256", "")),
                "External expected SHA required before verification")
        context, control, runtime = causal_context(pilot)
        sealed_verify(out, os.environ.get("E7_EXPECT_VERIFIED_SHA256"), context, control,
                      runtime, root, ref, pilot, old)
        print("E7 SEALED VERIFY PASS " + os.environ["E7_EXPECT_VERIFIED_SHA256"], flush=True)
        return
    require(not ((out / "verified.json").exists() or (out / "verified.json").is_symlink()),
            "Sealed run: score/prepare/infer rejected")
    require(phase != "infer" or not ((out / "gpu_complete.json").exists()
                                    or (out / "gpu_complete.json").is_symlink()),
            "GPU already complete: reject before inference")
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Interrupted / budget STOP: " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    audit = budget.ledger()
    other = audit["other_new_upper_bytes"]
    require(other >= 0, "Need nonnegative explicit budget ledger")
    internal = phase == "worker"
    if internal:
        require(len(sys.argv) == 4 and sys.argv[3] in ("0", "1", "2", "3") and
                os.environ.get("E7_PARENT") == str(os.getppid()), "Internal worker only")
    name = "worker-" + sys.argv[3] + ".lock" if internal else "e7.lock"
    with lock(out / name):
        tick = time.monotonic()
        disk = WorkerDisk(out, other) if internal else DiskGuard(out, other)
        try:
            with disk:
                if not internal:
                    budget.private("coordinator")
                if not internal:
                    for n in range(4):
                        with lock(out / ("worker-" + str(n) + ".lock")):
                            pass
                if phase == "prepare" and not (out / "manifest.json").exists():
                    require({p.name for p in out.iterdir()} <=
                            {"e7.lock"} | {"worker-" + str(n) + ".lock" for n in range(4)},
                            "Unowned nonempty output; use fresh private run")
                context, control, runtime = causal_context(pilot)
                manifest = identity(context, control, root, ref)
                if phase == "prepare":
                    verify_old_ids(control)
                    pilot.save_atomic(out / "control.json", control) if not (out / "control.json").exists() else None
                    require(read(out / "control.json") == control, "Control changed")
                else:
                    require(read(out / "control.json") == control, "Missing/changed prepared control")
                pin = pilot.bound_manifest(out, manifest, create=phase == "prepare")
                if phase == "prepare":
                    disk.finish()
                    invocation(out, phase, tick, 0, pilot, disk.report())
                    final_sizes(out, disk)
                    print("E7 PREPARE PASS; CONTROL_SHA256=" + digest(out / "control.json"), flush=True)
                    return
                tokens = [e["point"]["token"] for e in context["episodes"]]
                pilot.registry(out, "infer", tokens)
                if phase != "infer" and not internal:
                    pilot.registry(out, "score", tokens)
                # Check all accepted inference bytes before even loading R34,
                # not only when the inference loop reaches a later episode.
                for token in tokens:
                    prior = pilot.accepted(out, "infer", token, pin)
                    if prior is not None:
                        pilot.verify_inference(prior, token)
                packages = {n: importlib.metadata.version(n)
                            for n in runtime["request"]["environment"]["observed"]["packages"]}
                require(packages == runtime["request"]["environment"]["observed"]["packages"],
                        "A8 package versions changed")
                if phase == "infer":
                    expected = runtime_pins(root, ref, runtime, pilot)
                    infer(out, context, runtime, pin, expected, pilot)
                    for e in context["episodes"]:
                        token = e["point"]["token"]
                        pilot.verify_inference(pilot.accepted(out, "infer", token, pin), token)
                    pilot.gpu.photo_pins(E5, context)
                    runtime_pins(root, ref, runtime, pilot)
                else:
                    verify_old_ids(control)
                    completion = read(out / "gpu_complete.json")
                    require(set(completion) == {"schema", "manifest_sha256", "accepted_markers",
                                                "elapsed_s", "job_id", "packages", "disk", "usage"}
                            and type(completion["elapsed_s"]) in (int, float)
                            and math.isfinite(completion["elapsed_s"]) and completion["elapsed_s"] >= 0
                            and isinstance(completion["job_id"], str) and completion["job_id"]
                            and set(completion["usage"]) == set(usage())
                            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                                    for v in completion["usage"].values()), "GPU completion fields")
                    budget.validate_disk(completion["disk"])
                    require(completion["disk"]["capacity_bound"]["ledger"]["phase"] == "infer",
                            "GPU completion ledger phase changed")
                    expected_infer = {e["point"]["token"]:
                                      digest(out / "accepted/infer" / (e["point"]["token"] + ".json"))
                                      for e in context["episodes"]}
                    require(completion["schema"] == SCHEMA and completion["manifest_sha256"] == pin
                            and completion["accepted_markers"] == expected_infer
                            and completion["packages"] == packages, "GPU incomplete/changed")
                    expected = pilot.cpu.source_pins(root, runtime)
                    maps = pilot.cpu.map_pins(pilot.cpu.MAPS, runtime)
                    full = cpu_context(pilot, old, context, runtime, pin)
                    for e in context["episodes"]:
                        t = e["point"]["token"]
                        inf = pilot.accepted(out, "infer", t, pin)
                        require(inf is not None, "All exports required before CPU work")
                        pilot.verify_inference(inf, t)
                    if internal:
                        score_worker(out, int(sys.argv[3]), full, runtime, pin, expected, pilot, old)
                    else:
                        # Detect accepted corruption before launching any new probes.
                        for e in context["episodes"]:
                            t = e["point"]["token"]
                            done = pilot.accepted(out, "score", t, pin)
                            if done is not None:
                                inf = pilot.accepted(out, "infer", t, pin)
                                require(read(done / "scoring_adapter.json") == full["adapter"], "Adapter changed")
                                pilot.verify_score(done, e, pilot.verify_inference(inf, t),
                                                   full["log_sha256"][e["point"]["log"] + ".pkl"],
                                                   digest(inf / "inference.json"))
                        if phase == "score" and not (out / "verified.json").exists():
                            os.environ["E7_PARENT"] = str(os.getpid())
                            spawn(out)
                        report = verify_scores(out, full, pin, pilot)
                        pilot.cpu.source_pins(root, runtime)
                        require(pilot.cpu.map_pins(pilot.cpu.MAPS, runtime) == maps, "Maps changed")
                        report_path = out / "report.json"
                        if not report_path.exists():
                            pilot.save_atomic(report_path, report)
                        require(read(report_path) == report, "Report changed")
                require(causal_context(pilot) == (context, control, runtime) and
                        identity(context, control, root, ref) == manifest, "Inputs/source changed")
                require(git(ref, "rev-parse", "HEAD") == REF_REV and
                        not git(ref, "status", "--porcelain", "--untracked-files=all"), "Reference changed")
                pilot.cpu.loaded_sources(root, expected)
                disk.sample()
            invocation(out, phase, tick, 0, pilot, disk.report(), packages=packages)
            if phase == "infer" and not (out / "gpu_complete.json").exists():
                pilot.save_atomic(out / "gpu_complete.json", dict(
                    schema=SCHEMA, manifest_sha256=pin,
                    accepted_markers={e["point"]["token"]:
                                      digest(out / "accepted/infer" / (e["point"]["token"] + ".json"))
                                      for e in context["episodes"]},
                    elapsed_s=time.monotonic()-tick, job_id=os.environ["SLURM_JOB_ID"],
                    packages=packages, disk=disk.report(), usage=usage()))
            if phase == "score":
                marker = out / "verified.json"
                if marker.exists():
                    raise ValueError("Unexpected seal appeared during score; refusing mutation")
                else:
                    require(phase == "score", "No completed score run")
                    # Final marker is the LAST new file. No post-marker invocation.
                    artifacts = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                                 if p.is_file() and not p.name.endswith(".lock")}
                    require(all(digest(out / n) == h for n, h in artifacts.items()),
                            "Artifacts changed before final marker")
                    require(read(out / "report.json") == verify_scores(out, full, pin, pilot),
                            "Final disk reconstruction changed")
                    pilot.save_atomic(marker, dict(
                        schema=SCHEMA, status="PASS", report_sha256=digest(out / "report.json"),
                        manifest_sha256=pin, artifacts=artifacts, disk=disk.report(),
                        directories=sorted(["."] + [p.relative_to(out).as_posix()
                                           for p in out.rglob("*") if p.is_dir()]),
                        query_authorized=False, bank_authorized=False, bank_changed=False))
                print("VERIFIED_SHA256=" + digest(marker), flush=True)
                print("E7.2 PASS 12 / 3072 / 6168 (engineering evidence only)", flush=True)
            elif phase == "infer":
                print("E7 GPU PASS: 12 exports; NO scoring", flush=True)
            if not internal:
                final_sizes(out, disk)
        except BaseException:
            if not ((out / "verified.json").exists() or (out / "verified.json").is_symlink()):
                invocation(out, phase, tick, 1, pilot, disk.report())
            raise


if __name__ == "__main__":
    main()
