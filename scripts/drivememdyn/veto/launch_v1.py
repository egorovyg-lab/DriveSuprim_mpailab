"""One operator-confirmed second-donor job. Local --emit only prints the login command."""
import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


REV = "fb03fe6ad90fc270e02585e01da0b5fa964ac52f"
BASE = Path("/scratch/pr0201/drivememdyn")
RT = BASE / "runtime"
OUT = RT / "veto-v1-confirm-once01"
PYTHON = RT / "envs/drivesuprim39/bin/python"
JOB_NAME = "veto-conf"
FILES = {
    "scripts/drivememdyn/solution_space.py": "b70483651b5510f375a9ca90e4625687283c7a10d85cdb39e80696635cd40839",
    "scripts/drivememdyn/veto/id_coverage.py": "be88da96e116363af2fac2e339e9d62435303a8964942db1b5e2e141677b45e3",
    "scripts/drivememdyn/veto/pair_transfer.py": "4628016539d28646ab7ba28e5b00c73fff79ee8c08efa3d6daf995858791abec",
    "scripts/drivememdyn/veto/pair_bank.py": "5daee3291850b6be9321573ffc14ce4223de02ee37bd001a1592b92c28cb44e9",
    "scripts/drivememdyn/veto/risk_transfer.py": "866f2076ade7942435a31198858661307c1bec16ef64763adafb0b6266ad4c4d",
    "scripts/drivememdyn/veto/confirmation.py": "aeb9e67aac48125fab8dffef0bc7b2f78b1c3c45c6d2a97c70866e5bdc904839",
    "cpu_v1.py": "9522d2b60ffe33f4bc617012c7294163c3f278343c707d96fa0c0a9c64739a99",
}
RISK_RESULT = "f08edf90586b5f4f46a5146a59922332a12b79b92866d85804ef9b8830a32bc1"
RISK_LAUNCH = "b6d12b18895319db63d529c2d9ea4523b27ccaf8566c26934eff049115e07b65"
RISK_AUDIT = (1180, 29, 551, 378, 25, 0, 30, 5, 3)  # confirmation._audit
A97 = "a9-consolidated-TyZ0T4q4"
H11 = "h1-rank-audit-367493.Kyh8bfro"
INDEX = "70b141b4bbafea2e8d204316a4f140f1b4bd335b641692123945a7e5e67ec4cd"
MARKERS = {
    A97: "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662",
    H11: "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b",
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


def user_id():
    # Login identity is checked separately. Name lookup by ps failed on MSU270
    # even after id -un succeeded; never use a login name or $USER as a selector.
    uid = os.geteuid()
    need(uid == os.getuid() and uid > 0, "expected matching non-root real and effective UID")
    return str(uid)


def query(*cmd):
    probe = "sacct" if cmd[0] == "sacct" else cmd[0] + " UID probe"
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    except OSError as exc:
        raise SystemExit(f"VETO STOP: {probe} errno={exc.errno}") from None
    need(p.returncode == 0 and not p.stderr.strip(),
         f"{probe} exit={p.returncode} stderr={bool(p.stderr.strip())}")
    return p.stdout


def user_checks():
    user = user_id()
    free = quota(query("lfs", "quota", "-u", user, "/scratch"))
    # Show process names, not command lines or private paths. Only the operator
    # can account for other hosts, reservations and non-cooperating writers.
    procs = query("ps", "-u", user, "-o", "pid=,comm=")
    own = str(os.getpid())
    need(any(s.split()[:1] == [own] for s in procs.splitlines()), "ps did not find launcher PID")
    transfers = {"rsync", "sftp-server", "scp", "rclone", "wget", "curl", "cp", "tar"}
    need(not any(s.split()[-1] in transfers for s in procs.splitlines() if s.strip()),
         "possible unscheduled transfer on login")
    jobs = query("squeue", "-h", "-u", user, "-o", "%i %T %j")
    for row in jobs.splitlines():
        fields = row.strip().split(None, 2)
        need(len(fields) == 3 and fields[0][0].isdigit() and fields[1].isupper(),
             "unknown squeue format")
        need(fields[2] != JOB_NAME, "duplicate Veto job: " + fields[0])
    print("VETO other Slurm jobs:", len(jobs.splitlines()), "(scheduling left to Slurm)")
    return free, procs


def storage_checks():
    need(RT.resolve(strict=True) == RT and os.access(PYTHON, os.X_OK), "runtime")
    for folder, pin in MARKERS.items():
        p = RT / folder / "verified.json"
        need(p.resolve(strict=True) == p and p.is_file() and p.stat().st_size < 65536
             and sha(p.read_bytes()) == pin, "marker " + folder)
    inspect_locks()
    fs = os.statvfs(RT)
    need(fs.f_bavail * fs.f_frsize >= (64 << 20) and fs.f_favail >= 64, "filesystem reserve")


def admission():
    need(not os.path.lexists(OUT), "one-shot directory already exists; no retry")
    storage_checks()
    free, procs = user_checks()
    print("VETO quota soft free KiB:", free, "no Veto duplicate; existing project lock probes OK")
    return procs


def check_risk_receipt():
    """Compare the reviewed reference to the original Veto result before spending the attempt."""
    path = RT / "veto-v1-risk-once01" / "result.json"
    need(path.resolve() == path and path.is_file() and 0 < path.stat().st_size <= 1 << 20,
         "382957 receipt unavailable")
    raw = path.read_bytes()
    need(sha(raw) == RISK_RESULT, "382957 result SHA")
    result = json.loads(raw)
    info, t = result["execution"], result["transfer"]
    need(info["job"] == "382957" and info["launch_sha256"] == RISK_LAUNCH
         and t["schema"] == "veto-risk-transfer-v1", "382957 identity")
    r = t["risk"]
    need((t["centers"], len(t["by_prefix"]), t["supported"], t["good_supported"],
          r["target_flags"], r["target_high_overlap"], r["precision"]["current_count"],
          r["current"]["tp"], r["current"]["same_component_hits"]) == RISK_AUDIT
         and t["classes"]["D"]["current"]["good_changed"] == 3, "382957 audit constants")
    print("VETO REFERENCE OK job=382957 sha256=" + RISK_RESULT)
    return info["launch"]["inputs"]


def input_metadata():
    """Before any claim: verify eight pins, stat only the indexed export/score records."""
    left = 64 << 20

    def checked(folder, name, pin):
        nonlocal left
        path = RT / folder / name
        need(path.resolve() == path and path.is_file(), "missing or linked " + name)
        size = path.stat().st_size
        need(0 < size <= left, "metadata size " + name)
        with path.open("rb") as f:
            data = f.read(size + 1)
        need(len(data) == size and sha(data) == pin, "metadata SHA " + name)
        left -= size
        return data

    artifacts = {}
    for folder, pin in MARKERS.items():
        marker = json.loads(checked(folder, "verified.json", pin))
        need(marker["status"] == "PASS" and marker["query_authorized"] is False, "source scope")
        artifacts[folder] = marker["artifacts"]
    need(artifacts[A97]["index.json"] == INDEX, "A9.7 index pin")
    index = json.loads(checked(A97, "index.json", INDEX))
    need(index["query_authorized"] is False and len(index["rows"]) == 1180, "A9.7 scope")
    for name in ("execution.json", "centers.jsonl", "full-current-offsets.npy",
                 "full-current-donors.npy", "full-current-scores.npy"):
        checked(H11, name, artifacts[H11][name])

    totals = dict(export_bytes=0, score_bytes=0)
    for i, row in enumerate(index["rows"]):
        need(row["origin"] in ("a8", "pilot", "remaining"), "unknown origin")
        for kind, field in (("export", "export_bytes"), ("scores", "score_bytes")):
            key = kind if row["origin"] == "a8" else "score/" + kind + ".json"
            path = Path(row["files"][key]["path"])
            tag = f"{kind} metadata row {i}"
            need(BASE in path.parents and ".." not in path.parts, tag)
            try:
                st = path.lstat()
            except OSError as exc:
                raise SystemExit(f"VETO STOP: {tag} errno={exc.errno}") from None
            need(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= 16 << 20 and os.access(path, os.R_OK), tag)
            totals[field] += st.st_size
    print("VETO INPUTS OK sha256=8 exports=1180 scores=1180 (metadata only)", totals)
    return totals


def store(name, data):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    need(p.read_bytes() == data, "readback " + name)


def check_login():
    need(subprocess.check_output(["id", "-un"], text=True).strip() == "pr0201"
         and os.uname().nodename.split(".")[0] == "slurm-master01"
         and not os.getenv("SLURM_JOB_ID"), "use pr0201 login shell")


def launch(release, payload, source):
    check_login()
    need(len(release) == 40 and all(c in "0123456789abcdef" for c in release), "release")
    data = {n: base64.b64decode("".join(payload[n].split()), validate=True) for n in FILES}
    need({n: sha(b) for n, b in data.items()} == FILES, "damaged source payload")
    os.umask(0o077)
    os.environ["LC_ALL"] = "C"
    for k in list(os.environ):
        if k.startswith(("SRUN_", "SQUEUE_", "SBATCH_")) or (k.startswith("SLURM_") and k != "SLURM_CONF"):
            del os.environ[k]
    procs = admission()
    previous_sizes = check_risk_receipt()
    inputs = input_metadata()
    need(inputs == previous_sizes, "indexed file sizes differ from 382957")
    print("Login processes (inspect locally):\n" + procs)
    print("Check ALL hosts and reservations: no writes to pinned inputs including scores, Python or Veto output.")
    print("One Veto confirmation job: 1 CPU, 2 GiB, 10 min after allocation. No automatic retry.")
    print("Only if safe through completion, type VETO-CONFIRM-ONCE within 90 s; otherwise Enter:", flush=True)
    start = time.monotonic()
    with open("/dev/tty", "r") as tty:
        need(tty.readline().strip() == "VETO-CONFIRM-ONCE" and time.monotonic()-start < 90, "not confirmed")
    again = admission()
    previous = {s.strip() for s in procs.splitlines()}
    need(all(s.strip() in previous or s.split()[-1] == "ps" for s in again.splitlines() if s.strip()),
         "new login process; check writers")
    OUT.mkdir(mode=0o700)  # fixed, exclusive claim before staging or a single sbatch
    print("VETO_DIR=" + str(OUT), flush=True)
    data["scripts/__init__.py"] = b""
    data["launch_v1.py"] = source
    for name, raw in data.items():
        store(name, raw)
    for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB", "BLIS"):
        os.environ[k + "_NUM_THREADS"] = "1"
    os.environ.update(VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="", TMPDIR=str(OUT))
    cmd = ["sbatch", "--parsable", "--no-requeue", "--partition=batch", "--job-name=" + JOB_NAME,
           "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=2048", "--time=00:10:00",
           "--chdir=" + str(OUT), "--output=" + str(OUT / "veto-%j.log"), "--open-mode=append"]
    manifest = dict(code_revision=REV, release=release, files={n: sha(b) for n, b in data.items()},
                    sbatch=cmd, command_before_pin=cpu_command(), uid=user_id(),
                    dirty_tracked=False, operator_confirmed=True, markers=MARKERS, inputs=inputs,
                    reference_sha256=RISK_RESULT, reference_launch_sha256=RISK_LAUNCH)
    raw = json.dumps(manifest, sort_keys=True).encode()
    store("launch.json", raw)
    pin = sha(raw)
    print("VETO_LAUNCH_SHA256=" + pin, flush=True)
    # Slurm receives the pins at submission, not from scratch after the queue wait.
    script = ("#!/bin/bash\nset -euo pipefail\numask 077\nulimit -c 0\n"
              f'echo "{sha(source)}  launch_v1.py" | sha256sum --check --status - || '
              '{ echo "VETO STOP: launcher pin"; exit 1; }\n'
              f'exec "{PYTHON}" -IBu ./launch_v1.py --batch {pin}\n')
    p = subprocess.run(cmd, input=script, text=True, stdout=subprocess.PIPE, cwd=OUT)
    print("VETO_SBATCH_EXIT=" + str(p.returncode), flush=True)
    need(p.returncode == 0, "sbatch failed; do not retry")
    job, sep, cluster = p.stdout.strip().partition(";")
    need(job.isascii() and job.isdecimal() and int(job) > 0 and
         (not sep or (cluster and ";" not in cluster and not any(c.isspace() for c in cluster))),
         "unclear submission ID; inspect Slurm, do not retry")
    print("VETO_SUBMITTED=" + job, flush=True)
    store("submitted.json", json.dumps(dict(job=job, launch_sha256=pin)).encode())
    print("VETO_LOG=" + str(OUT / ("veto-" + job + ".log")))


def cpu_command():
    return [str(PYTHON), "-IBu", str(OUT / "cpu_v1.py")]


def run_batch(pin):
    """Runs once on the allocated node; no submission or lookup of the login terminal."""
    os.umask(0o077)
    job = os.environ.get("SLURM_JOB_ID", "")
    need(job.isascii() and job.isdecimal() and int(job) > 0 and os.environ.get("SLURM_JOB_NAME") == JOB_NAME
         and os.environ.get("SLURM_RESTART_COUNT", "0") == "0"
         and os.uname().nodename.split(".")[0] != "slurm-master01", "unexpected batch job")
    need(Path.cwd() == OUT == Path(__file__).resolve().parent
         and OUT.stat().st_uid == os.geteuid(), "batch directory")
    need(not any(os.path.lexists(OUT / n) for n in ("started", "result.json", "completed.json")),
         "existing CPU attempt; do not retry")
    raw = (OUT / "launch.json").read_bytes()
    need(sha(raw) == pin, "batch manifest pin")
    manifest = json.loads(raw)
    need(manifest["uid"] == user_id() and manifest["command_before_pin"] == cpu_command(),
         "batch identity or command")
    # A queue wait can invalidate the login checks. Do not execute a changed CPU entry point.
    for name, digest in manifest["files"].items():
        path = OUT / name
        need(path.resolve(strict=True) == path and sha(path.read_bytes()) == digest, "staged " + name)
    storage_checks()
    quota(query("lfs", "quota", "-u", user_id(), "/scratch"))
    rc = subprocess.run(cpu_command() + [pin], cwd=OUT, stdin=subprocess.DEVNULL).returncode
    print("VETO_CPU_EXIT=" + str(rc), flush=True)
    need(rc == 0, "CPU task failed; do not retry")
    data = (OUT / "result.json").read_bytes()
    info = json.loads(data)["execution"]
    need(info["launch_sha256"] == pin and info["job"] == job == (OUT / "started").read_text().strip(),
         "result binding")
    store("completed.json", json.dumps(dict(job=job, cpu_exit=rc, sha256=sha(data))).encode())
    print("VETO COMPLETE job=" + job + " sha256=" + sha(data))


def aggregate_lines(result):
    """Release aggregate numbers only. The private prefix keys order the anonymous rows."""
    t, info = result["transfer"], result["execution"]
    groups, raw = t["by_prefix"], t["raw"]
    arms = ("B", "A", "E", "U_B")
    need(t["schema"] == "veto-confirmation-v1" and t["parity_job"] == 382957
         and t["directed_pairs"] == 638204
         and t["a97_marker"] == MARKERS[A97] and t["a97_index"] == INDEX and t["h11_marker"] == MARKERS[H11]
         and t["score_bytes"] == info["launch"]["inputs"]["score_bytes"] and t["score_files"] == 1180
         and t["cohorts"] == dict(legacy=14, fixed=1166, good=716)
         and t["rules"]["good_baseline_pdm_gte"] == .95 and t["rules"]["flag_any_lt"] == 1
         and set(raw) == set(arms) | {"C", "U_C+"}
         and (t["centers"], len(groups), t["supported"], t["good_supported"], t["target_flags"],
              t["target_high_overlap"], raw["A"]["n"], raw["A"]["tp"], t["first_component_hits"]) == RISK_AUDIT
         and raw["A"]["high"] >= 3, "confirmation result scope")
    need(all(sum(g[k] for g in groups.values()) == t[k] for k in ("centers", "supported", "target_flags"))
         and all(0 <= g["target_flags"] <= g["supported"] <= g["centers"] for g in groups.values())
         and sum(g["variable"] for g in groups.values()) == t["primary"]["variable"]
         and all(abs(sum(g["raw"][k][f] for g in groups.values()) - raw[k][f]) < 1e-9
                 for k in arms for f in ("n", "tp", "high")), "confirmation group scope")

    def compact(data):
        return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))

    meta = {k: t[k] for k in ("schema", "parity_job", "cohorts", "score_bytes", "score_files", "rules",
                              "centers", "supported", "good_supported", "target_flags", "target_high_overlap",
                              "first_component_hits", "decision")}
    meta.update(python=info["python"].split()[0], numpy=info["numpy"])
    lines = ["VETO_META " + compact(meta)]
    for key in ("raw", "losses", "primary", "descriptive", "concentration"):
        lines.append("VETO_" + key.upper() + " " + compact(t[key]))
    lines.append("VETO_PREFIX columns: n supported target_flags variable B tp_B H_B A tp_A H_A "
                 "E tp_E H_E U_B tp_U_B H_U_B omit_variable omit_m omit_tp_vs_A omit_tp_vs_E "
                 "omit_tp_vs_U_B omit_H_vs_A omit_H_vs_E omit_H_vs_U_B omit_same omit_status")
    for _, g in sorted(groups.items()):
        o = g["omit_B"]
        need(all(abs(g["raw"][k]["n"] + o["mass"][k] - raw[k]["n"]) < 1e-9 for k in arms)
             and o["m"] == min(o["mass"].values())
             and g["variable"] + o["variable"] == t["primary"]["variable"]
             and set(o["gaps"]) == (set(arms[1:]) if o["m"] else set()), "omission scope")
        values = [g["centers"], g["supported"], g["target_flags"], g["variable"]]
        values.extend(g["raw"][k][f] for k in arms for f in ("n", "tp", "high"))
        values.extend((o["variable"], o["m"]))
        values.extend(o["gaps"][k][f] if o["m"] else None for f in ("tp", "high") for k in arms[1:])
        need(all(v is None or type(v) in (int, float) for v in values)
             and o["status"] in ("positive", "not_superior", "constant_E", "no_donor_contrast", "empty")
             and all(v in {x + "=" + y for x in arms for y in arms} for v in o["same"]), "omission fields")
        fields = ["NA" if v is None else str(v) for v in values]
        lines.append("P " + " ".join(fields + [",".join(o["same"]) or "-", o["status"]]))
    return lines


def report():
    """One read-only check after submission. A fast batch can start before the receipt exists."""
    check_login()
    need(Path.cwd() == OUT == Path(__file__).resolve().parent, "report directory")
    receipt = json.loads((OUT / "submitted.json").read_bytes())
    job = receipt["job"]
    raw = (OUT / "launch.json").read_bytes()
    manifest = json.loads(raw)
    need(job.isascii() and job.isdecimal() and int(job) > 0 and manifest["uid"] == user_id()
         and receipt["launch_sha256"] == sha(raw) and manifest["code_revision"] == REV
         and manifest["reference_sha256"] == RISK_RESULT and manifest["reference_launch_sha256"] == RISK_LAUNCH
         and manifest["markers"] == MARKERS and manifest["files"] == {
             **FILES, "scripts/__init__.py": sha(b""), "launch_v1.py": sha(Path(__file__).read_bytes())},
         "receipt binding")
    row = query("sacct", "-X", "-n", "-P", "-j", job, "--format=JobID,JobName,State,ExitCode,Elapsed").strip()
    fields = row.split("|")
    need(len(row.splitlines()) == 1 and len(fields) == 5 and fields[:2] == [job, JOB_NAME],
         "missing or ambiguous accounting record; do not resubmit")
    print("VETO_SLURM=" + row, flush=True)
    if fields[2] in ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING"):
        print("VETO NOT FINISHED; do not resubmit")
        return
    need(fields[2:4] == ["COMPLETED", "0:0"], "no successful completion; do not resubmit")
    data = (OUT / "result.json").read_bytes()
    result = json.loads(data)
    info = result["execution"]
    digest = sha(data)
    done = json.loads((OUT / "completed.json").read_bytes())
    need(done == dict(job=job, cpu_exit=0, sha256=digest)
         and job == info["job"] == (OUT / "started").read_text().strip()
         and info["launch_sha256"] == sha(raw) and info["launch"] == manifest, "result binding")
    # Bind the private result to the logged CPU digest before formatting any aggregates.
    log = (OUT / ("veto-" + job + ".log")).read_text().splitlines()
    lines = [s for s in log if s.startswith(("VETO_", "VETO COMPLETE ", "P "))]
    need(lines == ["VETO_JOB=" + job, "VETO_RESULT_SHA256=" + digest, "VETO_CPU_EXIT=0",
                   f"VETO COMPLETE job={job} sha256={digest}"], "incomplete or inconsistent log")
    aggregates = aggregate_lines(result)
    print("VETO_LAUNCH_SHA256=" + sha(raw))
    print(lines[0], *aggregates, *lines[1:], sep="\n")


def emit():
    def git(*args):
        return subprocess.check_output(["git", *args])
    need(git("symbolic-ref", "HEAD").strip() == b"refs/heads/DriveMemDyn-Veto"
         and Path.cwd().name == "dyn-veto" and not git("status", "--porcelain", "-uno"),
         "clean tracked Veto root required")
    git("merge-base", "--is-ancestor", REV, "HEAD")
    release = git("rev-parse", "HEAD").strip().decode()
    folder = "scripts/drivememdyn/veto/"
    source = git("show", release + ":" + folder + "launch_v1.py")
    body = 'import base64, hashlib\nsource=base64.b64decode("""\n' + base64.encodebytes(source).decode("ascii")
    body += '""")\nif hashlib.sha256(source).hexdigest() != "' + sha(source) + '":\n'
    body += '    raise SystemExit("VETO STOP: damaged launcher")\nm={"__name__":"veto_v1"}\nexec(source,m)\n'
    # Data only: the exact committed modules. Keep terminal lines short.
    body += 'm["launch"]("' + release + '", {\n'
    for name, pin in FILES.items():
        ref = release + ":" + folder + name if name == "cpu_v1.py" else REV + ":" + name
        b = git("show", ref)
        need(sha(b) == pin, "unreviewed " + name)
        body += '"' + name + '": """\n' + base64.encodebytes(b).decode("ascii") + '""",\n'
    body += "}, source)\n"
    # Bash builtin feeds stdin; no temporary launcher, credentials or SSH.
    print("(\nset -euo pipefail\nulimit -c 0\nbuiltin printf '%s' '" +
          body.replace("'", "'\"'\"'") + "' | /usr/bin/python3 -IBS -\n)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--batch":
        run_batch(sys.argv[2])
    elif sys.argv[1:] == ["--report"]:
        report()
    else:
        need(sys.argv[1:] == ["--emit"], "use local --emit, the submitted script or login --report")
        emit()
