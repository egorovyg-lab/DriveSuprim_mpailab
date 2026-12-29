"""One private CPU allocation. Only the reviewed census performs the analysis."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def main():
    start = time.monotonic()
    os.umask(0o077)
    env = os.environ
    job = env["SLURM_JOB_ID"]
    require(job.isdecimal() and platform.node().split(".")[0] != "slurm-master01"
            and all(env[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and env.get("SLURM_MEM_PER_NODE") in ("2048", "2G")
            and not env.get("SLURM_JOB_GPUS") and not env.get("SLURM_STEP_GPUS")
            and all(env.get(k, "") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE")),
            "expected one CPU task, 2048 MiB, no GPU")
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = Path.cwd()
    require(out == Path(__file__).resolve().parent and out.name == "veto-v1-80e4fa7-once01",
            "unexpected output")
    meta = (out / "launch.json").read_bytes()
    require(hashlib.sha256(meta).hexdigest() == sys.argv[1], "launch pin")
    manifest = json.loads(meta)
    for name, pin in manifest["files"].items():
        path = out / name
        require(path.resolve() == path and hashlib.sha256(path.read_bytes()).hexdigest() == pin,
                "source mismatch: " + name)
    # Even a repeated scheduler step may enter the census only once.
    with (out / "started").open("x") as f:
        f.write(job + "\n")
    print("VETO_JOB=" + job, "host=" + platform.node(), flush=True)
    sys.path.insert(0, str(out))
    from scripts.drivememdyn.veto import id_coverage as v
    for mod in (v, v.s1):
        require(Path(mod.__file__).resolve() == out / (mod.__name__.replace(".", "/") + ".py"),
                "foreign import")
    result = v.census()
    info = dict(job=job, host=platform.node(), python=sys.version, executable=sys.executable,
                numpy=v.np.__version__, launch_sha256=sys.argv[1], launch=manifest,
                cpus=1, gpu=False, scoring=False, inference=False, query_authorized=False,
                seed=None, selection="Current 50/50 first vs uniform expectation; same command, other prefix",
                elapsed_before_save_s=time.monotonic()-start)
    raw = json.dumps(dict(execution=info, coverage=result), allow_nan=False, sort_keys=True).encode()
    require(len(raw) <= 1 << 20, "result size")
    with (out / "result.json").open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require((out / "result.json").read_bytes() == raw, "result readback")
    print("VETO_TOTALS", json.dumps(result["all_centers"], sort_keys=True))
    # Prefix names stay in the private result. No candidate records leave the job.
    print("VETO_PREFIX columns: n no_donor rank1_current rank1_uniform joint_current joint_uniform")
    for _, g in sorted(result["by_prefix"].items()):
        print("P", g["centers"], g["without_donor"],
              *(g[method][key] for key in ("rank1", "first_and_other")
                for method in ("current", "uniform_expected")))
    print("VETO_RESULT_SHA256=" + hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
