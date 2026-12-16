"""MSU270 login only: plan | copy (also resume) | verify. No Slurm or model calls."""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath


HOME = Path("/scratch/pr0201")
BASE = HOME / "drivememdyn"
NAME = "dataastra-a9-pack.d9c6gsv0"
SOURCE = "egorov@93.180.62.99:/auto/ws/diffusiondrive_workspace/exp_v2/" + NAME + "/"
INDEX = "89fae09cadb6c9c0dafd14fc365ca306a97c0dc77c1e335d04fed7cb3beb99dd"
MARKER = "8614090a0e777e467828d3b3bbd03be3777cf61f14cc7886b01ac779d6364fd1"
META = {"index.json": INDEX, "verified.json": MARKER}
COUNT, SIZE = 29044, 6617636709


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def matches(path, row):
    return (path.is_file() and path.resolve(strict=True) == path
            and path.stat().st_size == row["size"] and digest(path) == row["sha256"])


def pull(names, dest):
    if not names:
        return
    # No recursion. Input is either two constants or paths from the SHA-pinned index.
    cmd = ["rsync", "--from0", "--files-from=-", "--ignore-existing", "--stats",
           "--rsync-path=/usr/bin/rsync", "-e", "ssh -p 27434 -o StrictHostKeyChecking=yes",
           "--", SOURCE, str(dest) + "/"]
    subprocess.run(cmd, input=b"".join(n.encode("utf-8") + b"\0" for n in names), check=True)


def metadata(root):
    for name, pin in META.items():
        path = root / name
        check(path.is_file() and path.resolve(strict=True) == path, "Missing/unsafe " + name)
        check(digest(path) == pin, "Wrong SHA256: " + name)
    marker = json.loads((root / "verified.json").read_bytes())
    files = json.loads((root / "index.json").read_bytes())["files"]
    check(marker["status"] == "PASS" and marker["query_authorized"] is False
          and marker["index_sha256"] == INDEX and marker["files"] == len(files) == COUNT
          and sum(r["size"] for r in files.values()) == SIZE, "Wrong package scope")
    for name in files:
        p = PurePosixPath(name)
        check(p.as_posix() == name and not p.is_absolute() and ".." not in p.parts
              and "\0" not in name and "\\" not in name
              and name.startswith(("inputs/", "control/", "offline_only/", "a8_reference/")),
              "Unexpected index path")
    return files


def local_source(name, row):
    for prefix, subdir in (("inputs/photos/", "sensor_blobs/trainval"),
                           ("offline_only/trainval/", "navsim_logs/trainval")):
        if name.startswith(prefix):
            for root in (BASE / "exp_v2/drivemem_data", BASE / "dataset",
                         HOME / "drex_runtime/data/astra_trainval_raw_v1"):
                p = root / subdir / name[len(prefix):]
                if matches(p, row):
                    return p
    return None


def inspect_tree(dest, files):
    for path in dest.rglob("*"):
        name = path.relative_to(dest).as_posix()
        check(not path.is_symlink() and (path.is_dir() or
              (path.is_file() and (name in files or name in META))), "Unexpected path: " + name)
        if name in META:
            check(digest(path) == META[name], "Existing metadata changed: " + name)


def verify(dest, files):
    inspect_tree(dest, files)
    for name, row in files.items():
        check(matches(dest / name, row), "Missing or corrupt: " + name)


def publish(src, dest, tmp, row):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as stage:
        path = Path(stage) / "copy"
        shutil.copyfile(src, path)
        check(matches(path, row), "Local copy changed: " + str(src))
        os.link(path, dest)  # Atomic, fails if dest exists. Never links to the original.


def run(mode, dest, tmp):
    if mode == "verify" or (dest / "verified.json").exists():
        verify(dest, metadata(dest))
    else:
        pull(sorted(META), tmp)
        files = metadata(tmp)
        inspect_tree(dest, files)
        local, remote = {}, []
        for name, row in sorted(files.items()):
            target = dest / name
            if target.exists():
                check(matches(target, row), "Existing file differs; not overwriting: " + name)
                continue
            src = local_source(name, row)
            if src is None:
                remote.append(name)
            else:
                local[name] = src
        needed = sum(files[n]["size"] for n in list(local) + remote)
        print(json.dumps(dict(existing=COUNT-len(local)-len(remote), local_copies=len(local),
                              remote_files=len(remote), remote_payload_bytes=sum(files[n]["size"] for n in remote),
                              new_payload_bytes=needed, shared_free_bytes=shutil.disk_usage(BASE).free)), flush=True)
        if mode == "plan":
            print("A9.3 PLAN ONLY; check user quota before copy")
            return
        check(shutil.disk_usage(BASE).free >= needed + 2**30, "Low shared free space")
        for name, src in local.items():
            publish(src, dest / name, tmp, files[name])
        pull(remote, dest)
        verify(dest, files)
        for name, pin in META.items():  # verified.json is last, never published on partial copy.
            if not (dest / name).exists():
                publish(tmp / name, dest / name, tmp,
                        {"size": (tmp / name).stat().st_size, "sha256": pin})
        metadata(dest)
    print("A9.3 TRANSFER VERIFIED", dest, COUNT, SIZE, "INDEX_SHA256=" + INDEX,
          "VERIFIED_SHA256=" + MARKER, flush=True)


def main():
    check(len(sys.argv) == 2 and sys.argv[1] in ("plan", "copy", "verify"),
          "Use plan | copy | verify")
    check(socket.gethostname().split(".")[0] == "slurm-master01" and Path.home() == HOME
          and subprocess.check_output(["id", "-un"], text=True).strip() == "pr0201"
          and BASE.resolve(strict=True) == BASE, "Expected pr0201 on MSU270 login")
    import fcntl
    os.umask(0o077)
    dest = BASE / NAME
    if sys.argv[1] != "verify":
        dest.mkdir(exist_ok=True, mode=0o700)
    check(dest.is_dir() and dest.resolve(strict=True) == dest and dest.stat().st_uid == os.getuid()
          and not dest.stat().st_mode & 0o077, "Unsafe target directory")
    fd = os.open(BASE / ("." + NAME + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("DEST=" + str(dest), flush=True)
        if sys.argv[1] == "verify":
            run("verify", dest, None)
        else:
            with tempfile.TemporaryDirectory(prefix=".a93-", dir=BASE) as tmp:
                run(sys.argv[1], dest, Path(tmp))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
