"""E7.3 sampled planning guard, not a kernel quota.

Global persistent trees are walked only at admission and after all writers reap.
During work only active attempts/private tmpfs are sampled; completed attempts
are added once. A conservative 5 GB allowance covers bounded logs/metadata.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import time
import uuid

LIMIT = 300_000_000_000
E6 = 16_000_000_000
PERSISTENT = 32_000_000_000
OVERHEAD = 5_000_000_000
FILE_LIMIT = 64_000_000
INTERVAL = 10.0
SCHEMA = "e73-budget-v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def roots(runtime):
    return sorted(Path(runtime).glob("e7-*"))


def temporary_mount(root, job):
    """Reserve actual finite job memory+swap, NOT the pilot's 40 GB cap."""
    root = Path(root)
    check(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir(),
          "Unsafe tmpfs root")
    kind = subprocess.check_output(["stat", "-f", "-c", "%T", "--", str(root)],
                                   text=True).strip()
    fs = os.statvfs(root)
    check(kind == "tmpfs" and fs.f_blocks * fs.f_frsize > 0, "Need existing tmpfs")
    membership = Path("/proc/self/cgroup").read_text()
    paths = [Path(s[3:]) for s in membership.splitlines() if s.startswith("0::/")]
    name = "job_" + job
    check(re.fullmatch("[0-9]+", job) and len(paths) == 1
          and paths[0].parts.count(name) == 1 and ".." not in paths[0].parts,
          "Expected Slurm cgroup v2 job")
    parts = paths[0].parts
    directory = Path("/sys/fs/cgroup").joinpath(*parts[1:parts.index(name)+1])
    limits = {}
    for key in ("memory.max", "memory.swap.max"):
        raw = (directory / key).read_text().strip()
        check(raw.isdecimal(), "Need finite actual job limit: " + key)
        limits[key] = int(raw)
    check(limits["memory.max"] > 0, "Invalid job memory limit")
    capacity = fs.f_blocks * fs.f_frsize
    reserve = min(capacity, sum(limits.values()))
    return dict(path=str(root), device=root.stat().st_dev, host=socket.gethostname(),
                capacity_bytes=capacity, job=job, job_limits=limits,
                reserve_bytes=reserve)


def plan(other, existing, mount):
    total = E6 + other + existing + PERSISTENT + mount["reserve_bytes"]
    check(type(other) is int and other >= 0 and type(existing) is int and existing >= 0,
          "Invalid new-data ledger")
    check(total <= LIMIT, "STOP: planned aggregate new data exceeds 300 GB")
    return dict(schema=SCHEMA, other_new_upper_bytes=other,
                e6_reserved_bytes=E6, existing_persistent_bytes=existing,
                persistent_increment_target_bytes=PERSISTENT,
                tmpfs=mount, planned_total_bytes=total, target_bytes=LIMIT,
                concurrent_writers=False, prior_tmpfs_accounted=True,
                accounting="max(allocated,apparent); sampled, not a quota")


def private(root, kind):
    check(re.fullmatch(r"coordinator|worker-([0-9]|[1-5][0-9]|6[0-3])", kind),
          "Invalid private child")
    info = root.lstat()
    check(root.is_absolute() and root.resolve(strict=True) == root
          and root.name.startswith("e73-phase-") and stat.S_ISDIR(info.st_mode)
          and info.st_uid == os.getuid() and info.st_mode & 0o777 == 0o700,
          "Unsafe inherited phase tmpfs")
    child = root / kind
    child.mkdir(mode=0o700)
    for name in ("tmp", "home", "cache", "config", "data"):
        (child / name).mkdir(mode=0o700)
    values = dict(HOME=child / "home", TMPDIR=child / "tmp", TMP=child / "tmp",
                  TEMP=child / "tmp", XDG_CACHE_HOME=child / "cache",
                  XDG_CONFIG_HOME=child / "config", XDG_DATA_HOME=child / "data",
                  MPLCONFIGDIR=child / "cache/matplotlib", TORCH_HOME=child / "cache/torch",
                  HF_HOME=child / "cache/huggingface", CUDA_CACHE_PATH=child / "cache/cuda",
                  NUMBA_CACHE_DIR=child / "cache/numba", JOBLIB_TEMP_FOLDER=child / "tmp",
                  TORCHINDUCTOR_CACHE_DIR=child / "cache/inductor",
                  TRITON_CACHE_DIR=child / "cache/triton",
                  TORCH_EXTENSIONS_DIR=child / "cache/extensions",
                  HF_DATASETS_CACHE=child / "cache/huggingface/datasets",
                  TRANSFORMERS_CACHE=child / "cache/huggingface/transformers",
                  PYTHON_EGG_CACHE=child / "cache/eggs")
    os.environ.update({k: str(v) for k, v in values.items()})
    tempfile.tempdir = str(child / "tmp")
    return child


class Guard:
    def __init__(self, out, phase, base, save):
        self.out, self.base, self.save = out, base, save
        self.runtime = out.parent
        check(os.environ.get("E73_AUDIT_OK") == "yes",
              "Need explicit current ledger/concurrency/prior tmpfs attestation")
        other = int(os.environ["E73_OTHER_NEW_UPPER_BYTES"])
        self.mount = temporary_mount(os.environ.get("E73_TMPFS", "/dev/shm"),
                                     os.environ["SLURM_JOB_ID"])
        # Same-node leftovers are a STOP; cross-node leftovers belong in the ledger.
        for prefix in ("e7-phase-*", "e73-phase-*"):
            check(not any(p.lstat().st_uid == os.getuid()
                          for p in Path(self.mount["path"]).glob(prefix)),
                  "STOP: prior owned tmpfs remains; audit it, do not delete blindly")
        self.initial = self.persistent()
        self.envelope = plan(other, self.initial, self.mount)
        fs = os.statvfs(self.runtime)
        check(fs.f_favail > 100000 and fs.f_bavail * fs.f_frsize >= PERSISTENT,
              "STOP: persistent free bytes/inodes")
        self.ledger_path = out / ("ledger-" + phase + "-" + uuid.uuid4().hex + ".json")
        save(self.ledger_path, dict(self.envelope, phase=phase,
             recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        self.ledger_pin = base.digest(self.ledger_path)
        self.tmp = Path(tempfile.mkdtemp(prefix="e73-phase-", dir=self.mount["path"]))
        info = self.tmp.lstat()
        self.tmp_id = (info.st_dev, info.st_ino, info.st_uid)
        self.added = 0
        self.seen = set()
        self.samples = 0
        self.peak_persistent_upper = self.initial
        self.peak_tmp = self.peak_paired_upper = 0
        self.last = 0.
        self.final_persistent = None
        self.cleanup = dict(status="pending", residual_bytes=None)
        self.finished = False

    def persistent(self):
        return sum(self.base.budget.size(self.base.budget.tree(p)) for p in roots(self.runtime))

    def measured(self, path, transient=False):
        return self.base.budget.size(self.base.budget.tree(path, transient=transient))

    def completed(self, dest, active=()):
        check(dest not in self.seen and dest.is_relative_to(self.out / "attempts"),
              "Duplicate/foreign accounting transaction")
        self.seen.add(dest)
        self.added += self.measured(dest)
        self.sample(active, force=True)

    def sample(self, active=(), force=False):
        now = time.monotonic()
        if not force and now - self.last < INTERVAL:
            return
        self.last = now
        active_bytes = sum(self.measured(p, transient=True) for p in active)
        # Initial includes prior attempts (accepted or interrupted); count neither twice.
        upper = self.initial + self.added + active_bytes + OVERHEAD
        tmp_bytes = self.measured(self.tmp, transient=True)
        self.samples += 1
        self.peak_persistent_upper = max(self.peak_persistent_upper, upper)
        self.peak_tmp = max(self.peak_tmp, tmp_bytes)
        self.peak_paired_upper = max(self.peak_paired_upper, upper + tmp_bytes)
        check(upper <= self.initial + PERSISTENT, "STOP: persistent increment target")
        check(tmp_bytes <= self.mount["reserve_bytes"], "STOP: tmpfs reserve")
        fs = os.statvfs(self.runtime)
        check(fs.f_favail > 10000 and fs.f_bavail * fs.f_frsize > FILE_LIMIT,
              "STOP: free persistent bytes/inodes")

    def finish(self):
        if self.finished:
            return
        self.sample(force=True)
        self.final_persistent = self.persistent()  # only after workers are reaped
        check(self.final_persistent <= self.initial + PERSISTENT,
              "STOP: final persistent increment target")
        check(temporary_mount(self.mount["path"], self.mount["job"]) == self.mount,
              "STOP: tmpfs/cgroup capacity changed during phase")
        info = self.tmp.lstat()
        check((info.st_dev, info.st_ino, info.st_uid) == self.tmp_id
              and self.tmp.resolve(strict=True) == self.tmp
              and self.tmp.parent == Path(self.mount["path"])
              and self.tmp.name.startswith("e73-phase-")
              and stat.S_ISDIR(info.st_mode) and info.st_mode & 0o777 == 0o700,
              "STOP: uncertain tmpfs cleanup ownership")
        check(shutil.rmtree.avoids_symlink_attacks, "Safe rmtree unavailable")
        shutil.rmtree(self.tmp)
        check(not os.path.lexists(self.tmp), "STOP: tmpfs cleanup residual")
        self.cleanup = dict(status="removed", residual_bytes=0)
        self.finished = True
        print("E73 TMPFS CLEANUP PASS root=%s residual_bytes=0" % self.tmp, flush=True)

    def report(self):
        return dict(schema=SCHEMA, envelope=self.envelope, ledger_path=str(self.ledger_path),
                    ledger_sha256=self.ledger_pin, sample_interval_s=INTERVAL, samples=self.samples,
                    sampled_peak_persistent_upper_bytes=self.peak_persistent_upper,
                    sampled_peak_tmpfs_bytes=self.peak_tmp,
                    sampled_peak_paired_upper_bytes=self.peak_paired_upper,
                    final_persistent_bytes=self.final_persistent,
                    tmpfs_phase_root=str(self.tmp), cleanup=self.cleanup)


def validate(value, base, phase):
    check(value["schema"] == SCHEMA and value["samples"] > 0
          and value["sample_interval_s"] == INTERVAL
          and value["cleanup"] == dict(status="removed", residual_bytes=0),
          "Incomplete disk evidence")
    env = value["envelope"]
    check(env == plan(env["other_new_upper_bytes"], env["existing_persistent_bytes"], env["tmpfs"]),
          "Budget arithmetic changed")
    mount = env["tmpfs"]
    limits = mount["job_limits"]
    check(set(limits) == {"memory.max", "memory.swap.max"}
          and all(type(v) is int and v >= 0 for v in limits.values())
          and limits["memory.max"] > 0
          and mount["reserve_bytes"] == min(mount["capacity_bytes"], sum(limits.values())),
          "Invalid job/tmpfs capacity")
    check(0 <= value["sampled_peak_tmpfs_bytes"] <= mount["reserve_bytes"]
          and 0 <= value["final_persistent_bytes"]
          <= env["existing_persistent_bytes"] + PERSISTENT
          and value["sampled_peak_paired_upper_bytes"] <= env["existing_persistent_bytes"]
          + PERSISTENT + mount["reserve_bytes"], "Disk evidence exceeds envelope")
    path = Path(value["ledger_path"])
    obj = base.read(path, value["ledger_sha256"])
    check({k: v for k, v in obj.items() if k not in ("phase", "recorded_utc")} == env
          and obj["phase"] == phase, "Ledger changed")
