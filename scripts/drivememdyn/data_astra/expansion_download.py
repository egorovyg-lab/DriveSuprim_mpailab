"""Astra E3.4: sequential, resumable plan150 camera download. Never extract."""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path


IDS = (4, 9, 18, 23, 26, 31, 43, 45, 47, 51, 54, 64, 70, 76, 86, 88, 90, 91,
       98, 113, 132, 134, 139, 141, 148, 150, 155, 168, 171, 172, 197)
REV = "a76f840b65e972bc45e56c2adced897498e9a026"
REPO = "datasets/OpenDriveLab/OpenScene/"
FOLDER = REV + "/openscene-v1.1/openscene_sensor_trainval_camera"
TREE = "https://huggingface.co/api/" + REPO + "tree/" + FOLDER
BASE = "https://huggingface.co/" + REPO + "resolve/" + FOLDER + "/"
PIN = "301cfb0b1f1a68bd178322961db7148084dbfde093e17f14500ca21f04c7ae4e"
PILOT = "25b75bb22310688211acdc64239c7c9e9e3d0a63056309f0e9eda7d06ff9a2f1"
ROOT = Path("/auto/ws/diffusiondrive_workspace/exp_v2/dataastra-e3-cameras")
TOTAL = 149496339943
RESERVE = 32 * 2**30
CURL = ["curl", "-q", "--fail", "--location", "--proto", "=https", "--proto-redir",
        "=https", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "180"]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def manifest():
    raw = subprocess.check_output(CURL + ["-sS", "--max-time", "90", TREE])
    plan = {}
    for row in json.loads(raw):
        match = re.fullmatch(r"openscene_sensor_trainval_camera_(\d+)\.tgz", Path(row["path"]).name)
        if match and int(match[1]) in IDS:
            i = int(match[1])
            check(i not in plan, "Duplicate archive ID")
            plan[i] = [row["size"], row["lfs"]["oid"]]
    check(hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == PIN,
          "Unexpected OpenScene sizes or SHA256 list")
    check(sum(v[0] for v in plan.values()) == TOTAL <= 150_000_000_000, "Budget mismatch")
    return plan


def length(path):
    check(not path.is_symlink(), f"Symlink: {path}")
    if not path.exists():
        return None
    st = path.stat()
    check(path.is_file() and st.st_nlink == 1 and st.st_uid == os.getuid(), f"Unsafe file: {path}")
    return st.st_size


def run(plan):
    queue = []
    for i in IDS:
        size, sha = plan[i]
        path = ROOT / f"openscene_sensor_trainval_camera_{i}.tgz"
        part = path.with_suffix(".tgz.partial")
        n, offset = length(path), length(part)
        if n is not None:
            check(offset is None and n == size and digest(path) == sha, f"Existing file conflict: {path}")
            print("VERIFIED EXISTING", i, n, flush=True)
            continue
        check(i != 4, "Missing verified pilot; do not download again")
        check((offset or 0) <= size, f"Oversize partial: {part}")
        queue.append((i, path, part, size, sha, offset))
    remaining = sum(size - (offset or 0) for _, _, _, size, _, offset in queue)
    print(f"PLAN files={len(queue)} remaining_bytes={remaining} total_bytes={TOTAL}", flush=True)
    for j, (i, path, part, size, sha, offset) in enumerate(queue, 1):
        free = shutil.disk_usage(ROOT).free
        check(free >= remaining + RESERVE, f"Insufficient free space: {free}")
        check(length(path) is None and length(part) == offset, f"Target changed: {path}")
        print(f"[{j}/{len(queue)}] ID={i} bytes={size} resume={offset or 0} free={free}", flush=True)
        if offset != size:
            subprocess.run(CURL + ["--continue-at", "-", "--max-filesize", str(size),
                                   "--output", str(part), BASE + path.name], check=True)
        check(length(part) == size and digest(part) == sha, f"Size or SHA256 mismatch: {part}")
        os.link(part, path)
        part.unlink()
        remaining -= size - (offset or 0)
        print("VERIFIED", i, sha, flush=True)
    check(remaining == 0, "Incomplete plan")
    print(f"E3.4 PASS files={len(IDS)} bytes={TOTAL} manifest={PIN}", flush=True)


def main():
    import fcntl
    check(len(sys.argv) == 1 and socket.gethostname().split(".")[0] == "astra"
          and Path.home() == Path("/home/egorov") and ROOT.resolve(strict=True) == ROOT
          and ROOT.is_dir() and ROOT.stat().st_uid == os.getuid()
          and not ROOT.stat().st_mode & 0o077, "Expected private E3.1 directory on Astra")
    os.umask(0o077)
    check(digest(Path.home() / "dataastra-e33.tTw4YRfA/pilot.json") == PILOT, "E3.3 report changed")
    with os.fdopen(os.open(ROOT / ".download-4.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                          0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(manifest())


if __name__ == "__main__":
    main()
