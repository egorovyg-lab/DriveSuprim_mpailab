"""Finite E7 disk envelope. No mounts, quota changes, or system configuration."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import socket
import re
import shutil

LIMIT = 300_000_000_000
E6 = 16_000_000_000
FILE_LIMIT = 64_000_000
TMP_RESERVE = 40_000_000_000
# Source-audited ceiling: CPU phase <= 160 regular-file names / 160 dirs,
# including atomic pending names, worker logs, invocations and failure paths.
# Use 512 of each; hard links are deliberately counted twice.
MAX_FILES = MAX_DIRS = 512
BLOCK_ALLOWANCE = 1024 * 1024
PERSISTENT_BOUND = MAX_FILES * (FILE_LIMIT + BLOCK_ALLOWANCE) + MAX_DIRS * BLOCK_ALLOWANCE
ACCOUNTING = "max(allocated,apparent), paired persistent+shared phase tmpfs samples; not exact peak"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def tree(path, transient=False):
    """One lstat per entry; inaccessible persistent bytes are never omitted."""
    path = Path(path)
    records = {}
    def failed(error):
        if transient and isinstance(error, FileNotFoundError):
            return
        raise error
    try:
        initial = path.lstat()
    except FileNotFoundError:
        if transient:
            return records
        raise
    check(stat.S_ISDIR(initial.st_mode) or stat.S_ISREG(initial.st_mode), "Unsafe accounting root")
    records[str(path)] = initial
    if stat.S_ISREG(initial.st_mode):
        return records
    for folder, dirs, names in os.walk(path, followlinks=False, onerror=failed):
        for entry in [Path(folder) / n for n in dirs + names]:
            try:
                info = entry.lstat()
            except FileNotFoundError:
                if transient:
                    continue
                raise
            check(stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode), "Unsafe accounting entry")
            check(entry.name not in dirs or stat.S_ISDIR(info.st_mode), "Unsafe accounting directory")
            records[str(entry)] = info
    return records


def size(records):
    return sum(max(s.st_size, s.st_blocks * 512) for s in records.values())


def job_limits(membership, job, base=Path("/sys/fs/cgroup")):
    check(re.fullmatch(r"[0-9]+", job), "Missing Slurm job identity")
    paths = [Path(s[3:]) for s in membership.splitlines() if s.startswith("0::/")]
    name = "job_" + job
    check(len(paths) == 1 and ".." not in paths[0].parts and paths[0].parts.count(name) == 1,
          "Not in the expected Slurm v2 job")
    parts = paths[0].parts
    directory = base.joinpath(*parts[1:parts.index(name)+1])
    limits = {"job": job}
    for key in ("memory.max", "memory.swap.max"):
        raw = (directory / key).read_text().strip()
        check(raw.isdecimal(), "No finite job limit: " + key)
        limits[key] = int(raw)
    check(0 < limits["memory.max"] and
          limits["memory.max"] + limits["memory.swap.max"] <= TMP_RESERVE,
          "Job memory + swap exceeds temporary reserve")
    return limits


def tmpfs(root):
    root = Path(root)
    check(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir(), "Bad tmpfs root")
    kind = subprocess.check_output(["stat", "-f", "-c", "%T", "--", str(root)], text=True).strip()
    fs = os.statvfs(root)
    capacity = fs.f_blocks * fs.f_frsize
    check(kind == "tmpfs" and capacity > 0, "STOP: tmpfs type/capacity")
    if capacity > LIMIT:
        check(root == Path("/dev/shm"), "Only /dev/shm supports shared-mount admission")
        limits = job_limits(Path("/proc/self/cgroup").read_text(), os.environ["SLURM_JOB_ID"])
        return dict(path=str(root), device=root.stat().st_dev, host=socket.gethostname(),
                    type=kind, capacity_bytes=capacity, job_limits=limits)
    return dict(path=str(root), device=root.stat().st_dev, host=socket.gethostname(),
                type=kind, capacity_bytes=capacity)


def reserve(mount):
    if "job_limits" not in mount:
        return mount["capacity_bytes"]
    limits = mount["job_limits"]
    check(mount["path"] == "/dev/shm" and mount["capacity_bytes"] > LIMIT
          and set(limits) == {"job", "memory.max", "memory.swap.max"}
          and re.fullmatch(r"[0-9]+", limits["job"])
          and all(type(limits[k]) is int and limits[k] >= 0 for k in ("memory.max", "memory.swap.max"))
          and 0 < limits["memory.max"] <= TMP_RESERVE - limits["memory.swap.max"],
          "Invalid shared tmpfs job evidence")
    return TMP_RESERVE


def ledger():
    path = Path(os.environ["E7_LEDGER"])
    check(path.resolve(strict=True) == path and path.is_file(), "Unsafe budget ledger")
    raw = path.read_bytes()
    pin = os.environ["E7_LEDGER_SHA256"]
    check(hashlib.sha256(raw).hexdigest() == pin, "Ledger SHA mismatch")
    obj = json.loads(raw)
    check(set(obj) == {"schema", "phase", "recorded_utc", "other_new_upper_bytes",
                       "concurrent_writers", "prior_tmpfs_accounted"}
          and obj["schema"] == "e7-new-data-ledger-v1" and obj["concurrent_writers"] is False
          and obj["prior_tmpfs_accounted"] is True and obj["phase"] == os.environ["E7_PHASE"]
          and type(obj["other_new_upper_bytes"]) is int and obj["other_new_upper_bytes"] >= 0
          and obj["recorded_utc"], "Unaccepted ledger")
    return dict(path=str(path), sha256=pin, **obj)


def admit(runtime):
    audit = ledger()
    mount = tmpfs(os.environ["E7_TMPFS"])
    records = {}
    for path in Path(runtime).glob("e7-*"):
        records.update(tree(path))
    existing = size(records)
    bound = audit["other_new_upper_bytes"] + E6 + existing + PERSISTENT_BOUND + reserve(mount)
    check(bound <= LIMIT, "STOP: planned new data exceeds 300 GB")
    fs = os.statvfs(runtime)
    check(fs.f_frsize <= BLOCK_ALLOWANCE and fs.f_bsize <= BLOCK_ALLOWANCE
          and fs.f_favail >= MAX_FILES + MAX_DIRS + 10000
          and fs.f_bavail * fs.f_frsize >= PERSISTENT_BOUND, "Persistent blocks/inodes/free space")
    return dict(ledger=audit, tmpfs=mount, existing_persistent_bytes=existing,
                persistent_phase_bound_bytes=PERSISTENT_BOUND,
                global_capacity_bound_bytes=bound, global_limit_bytes=LIMIT,
                file_limit_bytes=FILE_LIMIT, max_new_file_names=MAX_FILES,
                max_new_directories=MAX_DIRS, block_allowance_bytes=BLOCK_ALLOWANCE)


def create_phase(envelope):
    mount = tmpfs(os.environ["E7_TMPFS"])
    check(mount == envelope["tmpfs"], "Phase mount changed")
    root = Path(tempfile.mkdtemp(prefix="e7-phase-", dir=mount["path"]))
    info = root.lstat()
    identity = dict(device=info.st_dev, inode=info.st_ino, owner=info.st_uid)
    os.environ.update(E7_PHASE_TMPFS=str(root), E7_PHASE_TMPFS_ID=json.dumps(identity),
                      E7_PHASE_ENVELOPE=json.dumps(envelope))
    phase_root()
    return root, identity


def phase_root():
    root = Path(os.environ["E7_PHASE_TMPFS"])
    identity = json.loads(os.environ["E7_PHASE_TMPFS_ID"])
    info = root.lstat()
    envelope = json.loads(os.environ["E7_PHASE_ENVELOPE"])
    check(root.is_absolute() and root.resolve(strict=True) == root
          and root.parent == Path(envelope["tmpfs"]["path"]) and root.name.startswith("e7-phase-")
          and stat.S_ISDIR(info.st_mode) and info.st_mode & 0o777 == 0o700
          and info.st_uid == os.getuid() == identity["owner"]
          and info.st_dev == identity["device"] == envelope["tmpfs"]["device"]
          and info.st_ino == identity["inode"], "Foreign/unsafe shared phase tmpfs")
    return root, identity, envelope


def private(kind):
    root, _, _ = phase_root()
    check(re.fullmatch("coordinator|worker-[0-3]", kind), "Unexpected private tmpfs child")
    root = root / kind
    root.mkdir(mode=0o700)  # exactly one child per process, no second private
    info = root.lstat()
    check(info.st_uid == os.getuid() and info.st_dev == root.parent.stat().st_dev
          and stat.S_ISDIR(info.st_mode) and info.st_mode & 0o777 == 0o700, "Private tmpfs permissions")
    for name in ("tmp", "home", "cache", "config", "data"):
        (root / name).mkdir(mode=0o700)
    values = dict(HOME=root / "home", TMPDIR=root / "tmp", TMP=root / "tmp", TEMP=root / "tmp",
                  XDG_CACHE_HOME=root / "cache", XDG_CONFIG_HOME=root / "config",
                  XDG_DATA_HOME=root / "data", MPLCONFIGDIR=root / "cache/matplotlib",
                  TORCH_HOME=root / "cache/torch", HF_HOME=root / "cache/huggingface",
                  TORCHINDUCTOR_CACHE_DIR=root / "cache/inductor",
                  TRITON_CACHE_DIR=root / "cache/triton", TORCH_EXTENSIONS_DIR=root / "cache/extensions",
                  HF_DATASETS_CACHE=root / "cache/huggingface/datasets",
                  TRANSFORMERS_CACHE=root / "cache/huggingface/transformers",
                  PYTHON_EGG_CACHE=root / "cache/eggs",
                  CUDA_CACHE_PATH=root / "cache/cuda", NUMBA_CACHE_DIR=root / "cache/numba",
                  JOBLIB_TEMP_FOLDER=root / "tmp")
    os.environ.update({k: str(v) for k, v in values.items()})
    tempfile.tempdir = str(root / "tmp")
    return root


def cleanup_phase(root, identity):
    """Only our newly-created root; never mount root, sibling, or inherited root."""
    actual, token, _ = phase_root()
    check(actual == root and token == identity, "Cleanup ownership changed")
    check(shutil.rmtree.avoids_symlink_attacks, "Safe descriptor-based rmtree unavailable")
    shutil.rmtree(root)
    check(not os.path.lexists(root), "Phase root remains after cleanup")


def persistent_snapshot(runtime):
    result = {}
    for path in Path(runtime).glob("e7-*"):
        result.update(tree(path))
    return result


def check_delta(before, after):
    new = {n: s for n, s in after.items() if n not in before}
    check(sum(stat.S_ISREG(s.st_mode) for s in new.values()) <= MAX_FILES
          and sum(stat.S_ISDIR(s.st_mode) for s in new.values()) <= MAX_DIRS,
          "Persistent source-audited name ceiling violated")
    check(all(s.st_size <= FILE_LIMIT for s in new.values() if stat.S_ISREG(s.st_mode)),
          "Persistent file size ceiling violated")


def validate_disk(value):
    check(set(value) == {"sample_interval_s", "sampled_peak_bytes", "sampled_peak_persistent_bytes",
                        "sampled_peak_tmpfs_bytes", "samples", "e6_reserved_bytes",
                        "other_new_bytes", "global_limit_bytes", "accounting", "capacity_bound",
                        "final_persistent_bytes", "final_tmpfs_bytes", "tmpfs_phase_root",
                        "tmpfs_private_paths", "cleanup", "error"} and value["error"] is None,
          "Disk evidence fields")
    cap = value["capacity_bound"]
    check(set(cap) == {"ledger", "tmpfs", "existing_persistent_bytes", "persistent_phase_bound_bytes",
                      "global_capacity_bound_bytes", "global_limit_bytes", "file_limit_bytes",
                      "max_new_file_names", "max_new_directories", "block_allowance_bytes"},
          "Capacity evidence fields")
    audit, mount = cap["ledger"], cap["tmpfs"]
    check(set(audit) == {"schema", "phase", "recorded_utc", "other_new_upper_bytes", "concurrent_writers",
                         "prior_tmpfs_accounted", "path", "sha256"}
          and audit["schema"] == "e7-new-data-ledger-v1" and audit["concurrent_writers"] is False
          and audit["prior_tmpfs_accounted"] is True
          and audit["phase"] in ("prepare", "infer", "score", "verify")
          and isinstance(audit["recorded_utc"], str) and audit["recorded_utc"]
          and Path(audit["path"]).is_absolute() and re.fullmatch("[0-9a-f]{64}", audit["sha256"])
          and type(audit["other_new_upper_bytes"]) is int and audit["other_new_upper_bytes"] >= 0
          and set(mount) - {"job_limits"} == {"path", "device", "host", "type", "capacity_bytes"}
          and Path(mount["path"]).is_absolute() and type(mount["device"]) is int
          and isinstance(mount["host"], str) and mount["host"]
          and mount["type"] == "tmpfs" and type(mount["capacity_bytes"]) is int
          and mount["capacity_bytes"] > 0, "Disk ledger/tmpfs")
    check(cap["persistent_phase_bound_bytes"] == PERSISTENT_BOUND
          and cap["global_limit_bytes"] == LIMIT and cap["file_limit_bytes"] == FILE_LIMIT
          and cap["max_new_file_names"] == MAX_FILES and cap["max_new_directories"] == MAX_DIRS
          and cap["block_allowance_bytes"] == BLOCK_ALLOWANCE
          and type(cap["existing_persistent_bytes"]) is int and cap["existing_persistent_bytes"] >= 0,
          "Capacity constants")
    expected = audit["other_new_upper_bytes"] + E6 + cap["existing_persistent_bytes"] + PERSISTENT_BOUND + reserve(mount)
    check(cap["global_capacity_bound_bytes"] == expected <= LIMIT
          and value["e6_reserved_bytes"] == E6 and value["global_limit_bytes"] == LIMIT
          and value["other_new_bytes"] == audit["other_new_upper_bytes"]
          and value["accounting"] == ACCOUNTING
          and value["sample_interval_s"] == 0.25 and type(value["samples"]) is int and value["samples"] > 0
          and all(type(value[k]) is int and 0 <= value[k] <= cap["existing_persistent_bytes"] + PERSISTENT_BOUND
                  for k in ("sampled_peak_persistent_bytes", "final_persistent_bytes"))
          and all(type(value[k]) is int and 0 <= value[k] <= reserve(mount)
                  for k in ("sampled_peak_tmpfs_bytes", "final_tmpfs_bytes"))
          and type(value["sampled_peak_bytes"]) is int
          and max(value["sampled_peak_persistent_bytes"], value["sampled_peak_tmpfs_bytes"]) <= value["sampled_peak_bytes"]
          <= value["sampled_peak_persistent_bytes"] + value["sampled_peak_tmpfs_bytes"]
          and value["final_persistent_bytes"] <= value["sampled_peak_persistent_bytes"]
          and value["final_tmpfs_bytes"] <= value["sampled_peak_tmpfs_bytes"]
          and value["final_persistent_bytes"] + value["final_tmpfs_bytes"] <= value["sampled_peak_bytes"]
          and Path(value["tmpfs_phase_root"]).parent == Path(mount["path"])
          and Path(value["tmpfs_phase_root"]).name.startswith("e7-phase-")
          and all(Path(n).parent == Path(value["tmpfs_phase_root"]) and type(s) is int and 0 <= s <= value["final_tmpfs_bytes"]
                  for n, s in value["tmpfs_private_paths"].items())
          and sum(value["tmpfs_private_paths"].values()) <= value["final_tmpfs_bytes"]
          and value["cleanup"] == {"status": "removed", "residual_bytes": 0},
          "Capacity arithmetic/telemetry")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--persistent-kib"]:
        print((PERSISTENT_BOUND + 1023) // 1024)
    else:
        print(json.dumps(admit(Path(sys.argv[1])), sort_keys=True))
