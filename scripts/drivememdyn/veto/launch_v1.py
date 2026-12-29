"""Local --emit only prints an operator command. No SSH, publication or server checkout."""
import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


REV = "80e4fa76a3069544b9f42ab83ee3acf007d1d5fe"
BASE = Path("/scratch/pr0201/drivememdyn")
RT = BASE / "runtime"
OUT = RT / "veto-v1-80e4fa7-once01"
PYTHON = RT / "envs/drivesuprim39/bin/python"
FILES = {
    "scripts/drivememdyn/solution_space.py": "b70483651b5510f375a9ca90e4625687283c7a10d85cdb39e80696635cd40839",
    "scripts/drivememdyn/veto/id_coverage.py": "be88da96e116363af2fac2e339e9d62435303a8964942db1b5e2e141677b45e3",
    "cpu_v1.py": "3b1c4d8699fd46b4a1f4e159af854538092bf501337a2df65df5f1f7e271765d",
}
MARKERS = {
    "a9-consolidated-TyZ0T4q4": "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662",
    "h1-rank-audit-367493.Kyh8bfro": "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b",
}


def need(ok, reason):
    if not ok:
        raise SystemExit("VETO STOP: " + reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def quota(text):
    rows = [s.split() for s in text.splitlines() if s.split()[:1] == ["/scratch"]]
    need(len(rows) == 1 and len(rows[0]) >= 8, "unknown lfs quota format")
    row = rows[0]
    need(all(row[k].isdecimal() for k in (1, 2, 3, 5, 6, 7)), "quota flags or unknown values")
    used, soft, hard, files, fs, fh = (int(row[k]) for k in (1, 2, 3, 5, 6, 7))
    need(soft and min(soft, hard or soft) - used >= 65536, "need 64 MiB quota headroom")
    need(all(not limit or limit - files >= 64 for limit in (fs, fh)), "inode quota")
    return soft - used


def inspect_locks():
    import fcntl
    for folder in (BASE, RT):
        for path in folder.iterdir():
            if not path.name.endswith(".lock"):
                continue
            info = path.lstat()
            need(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid(), "nonregular/foreign lock")
            # Probe only existing locks. Never create or hold another lane's lock.
            with path.open("rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError:
                    raise SystemExit("VETO STOP: busy/unavailable " + path.name) from None


def user_checks():
    # Login identity is checked separately. Name lookup by ps failed on MSU270
    # even after id -un succeeded; never use a login name or $USER as a selector.
    uid = os.geteuid()
    need(uid == os.getuid() and uid > 0, "expected matching non-root real and effective UID")
    user = str(uid)

    def query(*cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        except OSError as exc:
            raise SystemExit(f"VETO STOP: {cmd[0]} UID probe errno={exc.errno}") from None
        # A diagnostic on stderr is not evidence that the queue is empty.
        need(p.returncode == 0 and not p.stderr.strip(),
             f"{cmd[0]} UID probe exit={p.returncode} stderr={bool(p.stderr.strip())}")
        return p.stdout

    free = quota(query("lfs", "quota", "-u", user, "/scratch"))
    # Show process names, not command lines or private paths. Only the operator
    # can account for other hosts, reservations and non-cooperating writers.
    procs = query("ps", "-u", user, "-o", "pid=,comm=")
    own = str(os.getpid())
    need(any(s.split()[:1] == [own] for s in procs.splitlines()), "ps did not find launcher PID")
    transfers = {"rsync", "sftp-server", "scp", "rclone", "wget", "curl", "cp", "tar"}
    need(not any(s.split()[-1] in transfers for s in procs.splitlines() if s.strip()),
         "possible unscheduled transfer on login")
    jobs = query("squeue", "-h", "-u", user, "-o", "%i %T")
    need(not jobs.strip(), "account jobs pending/active: " + jobs.strip())
    return free, procs


def admission():
    need(RT.resolve(strict=True) == RT and os.access(PYTHON, os.X_OK), "runtime")
    need(not os.path.lexists(OUT), "one-shot directory already exists; no retry")
    for folder, pin in MARKERS.items():
        p = RT / folder / "verified.json"
        need(p.resolve(strict=True) == p and p.is_file() and p.stat().st_size < 65536
             and sha(p.read_bytes()) == pin, "marker " + folder)
    inspect_locks()
    fs = os.statvfs(RT)
    need(fs.f_bavail * fs.f_frsize >= (64 << 20) and fs.f_favail >= 64, "filesystem reserve")
    free, procs = user_checks()
    print("VETO quota soft free KiB:", free, "queue empty; existing project lock probes OK")
    return procs


def store(name, data):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    need(p.read_bytes() == data, "readback " + name)


def launch(release, payload):
    need(subprocess.check_output(["id", "-un"], text=True).strip() == "pr0201"
         and os.uname().nodename.split(".")[0] == "slurm-master01"
         and not os.getenv("SLURM_JOB_ID"), "use pr0201 login shell")
    need(len(release) == 40 and all(c in "0123456789abcdef" for c in release), "release")
    data = {n: base64.b64decode("".join(payload[n].split()), validate=True) for n in FILES}
    need({n: sha(b) for n, b in data.items()} == FILES, "damaged source payload")
    os.umask(0o077)
    os.environ["LC_ALL"] = "C"
    for k in list(os.environ):
        if k.startswith(("SRUN_", "SQUEUE_", "SBATCH_")) or (k.startswith("SLURM_") and k != "SLURM_CONF"):
            del os.environ[k]
    procs = admission()
    print("Login processes (inspect locally):\n" + procs)
    print("Inspect the list and ALL hosts: no project writers, locks or reserved jobs incl. MainResearchMVP.")
    print("One Veto job: 1 CPU, 2 GiB, 10 min plus up to 60 s allocation wait.")
    print("Only if the window is yours, type VETO-ONCE within 90 s; otherwise Enter:", flush=True)
    start = time.monotonic()
    with open("/dev/tty", "r") as tty:
        need(tty.readline().strip() == "VETO-ONCE" and time.monotonic()-start < 90, "not confirmed")
    again = admission()
    previous = {s.strip() for s in procs.splitlines()}
    need(all(s.strip() in previous or s.split()[-1] == "ps" for s in again.splitlines() if s.strip()),
         "new login process; check window")
    OUT.mkdir(mode=0o700)  # fixed, exclusive claim before staging or a single srun
    print("VETO_DIR=" + str(OUT), flush=True)
    data["scripts/__init__.py"] = b""
    for name, raw in data.items():
        store(name, raw)
    for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB", "BLIS"):
        os.environ[k + "_NUM_THREADS"] = "1"
    os.environ.update(VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="", TMPDIR=str(OUT))
    cmd = ["srun", "--immediate=60", "--partition=batch", "--job-name=veto-v1",
           "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=2048", "--time=00:10:00",
           str(PYTHON), "-IBu", str(OUT / "cpu_v1.py")]
    manifest = dict(code_revision=REV, release=release, files={n: sha(b) for n, b in data.items()},
                    command_before_pin=cmd,
                    dirty_tracked=False, window_confirmed=True, markers=MARKERS)
    raw = json.dumps(manifest, sort_keys=True).encode()
    store("launch.json", raw)
    rc = subprocess.run(cmd + [sha(raw)], cwd=OUT, stdin=subprocess.DEVNULL).returncode
    print("VETO_SRUN_EXIT=" + str(rc), flush=True)
    need(rc == 0, "srun; do not retry")
    report = (OUT / "result.json").read_bytes()
    info = json.loads(report)["execution"]
    need(info["launch_sha256"] == sha(raw) and info["job"] == (OUT / "started").read_text().strip(),
         "result binding")
    store("completed.json", json.dumps(dict(job=info["job"], srun_exit=rc, sha256=sha(report))).encode())
    print("VETO COMPLETE job=" + info["job"] + " sha256=" + sha(report))


def emit():
    def git(*args):
        return subprocess.check_output(["git", *args])
    need(git("symbolic-ref", "HEAD").strip() == b"refs/heads/DriveMemDyn-Veto"
         and Path.cwd().name == "dyn-veto" and not git("status", "--porcelain", "-uno"),
         "clean tracked Veto root required")
    git("merge-base", "--is-ancestor", REV, "HEAD")
    release = git("rev-parse", "HEAD").strip().decode()
    folder = "scripts/drivememdyn/veto/"
    body = git("show", release + ":" + folder + "launch_v1.py").decode("ascii")
    body = body.split("\ndef emit():", 1)[0]
    # Data only: the exact committed modules. Keep terminal lines short.
    body += "\nlaunch(\"" + release + "\", {\n"
    for name, pin in FILES.items():
        ref = release + ":" + folder + name if name == "cpu_v1.py" else REV + ":" + name
        b = git("show", ref)
        need(sha(b) == pin, "unreviewed " + name)
        body += '"' + name + '": """\n' + base64.encodebytes(b).decode("ascii") + '""",\n'
    body += "})\n"
    # Bash builtin feeds stdin; no temporary launcher, credentials or SSH.
    print("(\nset -euo pipefail\nulimit -c 0\nbuiltin printf '%s' '" +
          body.replace("'", "'\"'\"'") + "' | /usr/bin/python3 -IBS -\n)")


if __name__ == "__main__":
    need(sys.argv[1:] == ["--emit"], "local --emit only")
    emit()
