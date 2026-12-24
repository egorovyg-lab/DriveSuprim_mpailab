"""MSU270 login: pinned E5 pull only. No model, cache, pickle loading or bank writes."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import subprocess
import sys
import tempfile


BASE = Path("/scratch/pr0201/drivememdyn")
NAME = "dataastra-e5-pack.xo5vi3_5"
SOURCE = "egorov@93.180.62.99:/auto/ws/diffusiondrive_workspace/exp_v2/" + NAME + "/"
INDEX = "df711900465445a6456634483a225a84e29a5d899fbbc1c5b0d5c624fc93ba39"
MARKER = "58996125e3845930df1571117222a3f6176c0206e4d8b19c79d168cf828a765e"
META = {"index.json": INDEX, "verified.json": MARKER}
COUNT, SIZE = 64793, 14221210081
ORIGINS = {"training_history": 473, "unknown": 1374}
FIXED = {"control/assignment.json", "control/provenance.json", "offline_only/checks.jsonl",
         "inputs/frames.jsonl", "inputs/history_5.jsonl", "inputs/history_10_paired.jsonl",
         "inputs/history_10_independent.jsonl"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pull(names, dest):
    if names:
        # A9.3 route, nonrecursive; never request a directory or an archive.
        cmd = ["rsync", "--from0", "--files-from=-", "--ignore-existing", "--stats",
               "--rsync-path=/usr/bin/rsync", "-e", "ssh -p 27434 -o StrictHostKeyChecking=yes",
               "--", SOURCE, str(dest) + "/"]
        subprocess.run(cmd, input=b"".join(n.encode() + b"\0" for n in names), check=True)


def metadata(root):
    for name, pin in META.items():
        p = root / name
        check(not p.is_symlink() and p.is_file() and digest(p) == pin, "Bad " + name)
    m = json.loads((root / "verified.json").read_bytes())
    index = json.loads((root / "index.json").read_bytes())
    files = index["files"]
    check(index["schema"] == "dataastra-a9-pack-index-v1"
          and m["schema"] == "dataastra-e5-candidates-v1" and m["status"] == "PASS"
          and all(m[k] is False for k in ("bank_changed", "bank_authorized", "query_authorized"))
          and m["index_sha256"] == INDEX and m["files"] == len(files) == COUNT
          and m["summary"]["payload_bytes"] == sum(r["size"] for r in files.values()) == SIZE
          and m["summary"]["origins"] == ORIGINS and FIXED <= files.keys(), "E5 scope")
    images = logs = 0
    for name, row in files.items():
        p = PurePosixPath(name)
        check(p.as_posix() == name and not p.is_absolute() and ".." not in p.parts
              and "\0" not in name and "\\" not in name and type(row["size"]) is int
              and row["size"] > 0 and re.fullmatch("[0-9a-f]{64}", row["sha256"]), name)
        if name.startswith("inputs/photos/") and p.suffix.lower() in (".jpg", ".jpeg"):
            images += 1
        elif name.startswith("offline_only/trainval/") and p.suffix == ".pkl":
            logs += 1
        else:
            check(name in FIXED, "Unexpected file: " + name)
    check((images, logs) == (64695, 91), "E5 composition")
    return files


def inspect(dest, files):
    dirs = {str(p) for name in files for p in PurePosixPath(name).parents}
    missing = set(files)
    allocated = 0

    def fail(error):
        raise error

    for root, folders, names in os.walk(dest, onerror=fail):
        allocated += Path(root).stat().st_blocks * 512
        for leaf in folders + names:
            path = Path(root) / leaf
            name = path.relative_to(dest).as_posix()
            check(not path.is_symlink(), "Symlink: " + name)
            if path.is_dir():
                check(name in dirs, "Unexpected directory: " + name)
                continue
            check(path.is_file() and (name in files or name in META), "Unexpected: " + name)
            allocated += path.stat().st_blocks * 512
            if name in META:
                check(digest(path) == META[name], "Metadata differs: " + name)
            else:
                row = files[name]
                check(path.stat().st_size == row["size"] and digest(path) == row["sha256"],
                      "Corrupt; not overwriting: " + name)
                missing.remove(name)
    return sorted(missing), allocated


def controls(dest):
    a = json.loads((dest / "control/assignment.json").read_bytes())
    groups = list(a["groups"].values())
    check(len(groups) == 69 and a["totals"] == ORIGINS and
          all(g["role"] == "candidate_only" and g["origin"] in ORIGINS for g in groups)
          and all(sum(g["count"] for g in groups if g["origin"] == k) == n
                  for k, n in ORIGINS.items()), "Assignment mismatch")
    p = json.loads((dest / "control/provenance.json").read_bytes())
    check(p["source_sha256"] == "6312da63cc935f505f61d5b616c5f1d0cdde77e6ef21e0ade7bb1e4a30dc318d"
          and p["v1_index"] == "89fae09cadb6c9c0dafd14fc365ca306a97c0dc77c1e335d04fed7cb3beb99dd",
          "Provenance mismatch")


def run(mode, dest, tmp):
    sealed = (dest / "verified.json").exists()
    if sealed or mode == "verify":
        files = metadata(dest)
    else:
        pull(sorted(META), tmp)
        files = metadata(tmp)
    missing, used = inspect(dest, files)
    if not sealed:
        needed = sum(files[n]["size"] for n in missing)
        # E6 only: reserve overhead separately; no concurrent E7 outputs.
        free = os.statvfs(dest)
        print("PLAN existing", COUNT-len(missing), "missing", len(missing),
              "payload_bytes_needed", needed, "allocated_bytes", used, flush=True)
        check(used + needed + 10**9 < 300_000_000_000 and free.f_favail >= len(missing)+10000
              and shutil.disk_usage(dest).free >= needed + 10**9, "Space/inodes")
        if mode == "plan":
            return
        check(mode == "copy", "No marker")
        pull(missing, dest)
        missing, used = inspect(dest, files)
    check(not missing and used + 10**9 < 300_000_000_000, "Incomplete or over budget")
    controls(dest)
    if not sealed:
        for name, pin in META.items():
            check(digest(tmp / name) == pin, "Staged metadata changed")
            if not (dest / name).exists():
                os.link(tmp / name, dest / name)
        metadata(dest)
        used += sum((dest / n).stat().st_blocks * 512 for n in META)
    print("E6 PASS", dest, "payload", COUNT, SIZE, "total_files", COUNT+2,
          "allocated_upper_bytes", used, "candidate_only bank=false query=false",
          "index", INDEX, "verified", MARKER)


def main():
    import fcntl
    check(len(sys.argv) == 2 and sys.argv[1] in ("plan", "copy", "verify"), "plan | copy | verify")
    check(socket.gethostname().split(".")[0] == "slurm-master01"
          and subprocess.check_output(["id", "-un"], text=True).strip() == "pr0201"
          and BASE.resolve(strict=True) == BASE, "Wrong login or path")
    os.umask(0o077)
    dest = BASE / NAME
    fd = os.open(BASE / ("." + NAME + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1] != "verify":
            dest.mkdir(mode=0o700, exist_ok=True)
        check(dest.is_dir() and dest.resolve(strict=True) == dest and dest.stat().st_uid == os.getuid()
              and not dest.stat().st_mode & 0o077, "Unsafe destination")
        with tempfile.TemporaryDirectory(prefix=".e6-", dir=BASE) as tmp:
            run(sys.argv[1], dest, Path(tmp))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
