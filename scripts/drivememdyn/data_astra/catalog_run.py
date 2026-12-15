"""Host entry point. Run only on egorov@astra, from a clean DataAstra checkout.

The existing container is used as a read-only Python environment. Only stdout
crosses back to a new private host directory; no container files are created.
"""
import getpass
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

from catalog_inputs import load_inputs
from catalog_tables import canonical, persist, require, sha, unique


ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).resolve().parent
MODULES = ("audit_metadata", "audit_camera_archives", "audit_stride",
           "catalog_tables", "catalog_build")
LOADER = """
import json, sys, types, platform, resource, time
bundle = json.load(sys.stdin)
for name, source in bundle["modules"]:
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, name + ".py", "exec"), vars(module))
start = time.monotonic()
result = sys.modules["catalog_build"].build(bundle["inputs"])
import yaml, numpy
result["report"]["runtime"] = dict(
    python=sys.version, platform=platform.platform(), yaml=yaml.__version__,
    numpy=numpy.__version__, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    elapsed_s=time.monotonic()-start)
json.dump(result, sys.stdout, sort_keys=True, allow_nan=False)
"""


def git(*args):
    return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True).strip()


def main():
    require(len(sys.argv) == 1, "No arguments or input/path overrides permitted")
    require(socket.gethostname().split(".")[0] == "astra" and getpass.getuser() == "egorov",
            "Expected egorov@astra")
    os.chdir(str(ROOT))
    require(git("branch", "--show-current") == "DriveMemDyn-DataAstra"
            and not git("status", "--porcelain"), "Expected clean DataAstra checkout")
    revision = git("rev-parse", "HEAD")
    os.umask(0o077)
    out = Path(tempfile.mkdtemp(prefix="dataastra-a7.", dir=str(Path.home())))
    print("RUN_DIR=" + str(out), flush=True)
    start = time.monotonic()
    evidence = dict(revision=revision, dirty=False, host_python=sys.version,
                    host_platform=platform.platform(),
                    command=["bash", "scripts/drivememdyn/data_astra/run_catalog.sh"],
                    exit_status=None)
    try:
        require(shutil.disk_usage(str(out)).free >= 10 * 1024**3, "Need 10 GiB free before A7")
        # All permission, pin and provenance checks precede any archive/log read.
        inputs = load_inputs()
        modules = [(name, (SOURCE / (name + ".py")).read_text(encoding="utf-8")) for name in MODULES]
        source_paths = [SOURCE / (name + ".py") for name in MODULES] + [
            SOURCE / "catalog_inputs.py", SOURCE / "catalog_run.py", SOURCE / "run_catalog.sh",
            SOURCE / "audit_groups.py", SOURCE / "freeze_groups.py",
            ROOT / "navsim/common/dataclasses.py"]
        evidence["sources"] = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in source_paths}
        (out / "revision").write_text(revision + "\n", encoding="utf-8")
        (out / "inputs.json").write_bytes(canonical(inputs["hashes"]) + b"\n")
        evidence["image_id"] = subprocess.check_output(
            ["docker", "container", "inspect", "--format", "{{.Image}}", "egorov_drivesuprim"],
            text=True).strip()
        command = ["docker", "exec", "-i", "-e", "OPENBLAS_NUM_THREADS=1",
                   "-e", "MKL_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
                   "-e", "CUDA_VISIBLE_DEVICES=", "-e", "PYTHONHASHSEED=0",
                   "egorov_drivesuprim", "/opt/conda/envs/drivesuprim/bin/python", "-Bu", "-c", LOADER]
        evidence["container_command"] = command
        payload = out / "transport.json.partial"
        with payload.open("xb") as stdout, (out / "progress.log").open("xb") as stderr:
            result = subprocess.run(command, input=canonical(dict(modules=modules, inputs=inputs)),
                                    stdout=stdout, stderr=stderr)
        evidence["container_exit_status"] = result.returncode
        require(result.returncode == 0, "Container build failed; inspect progress.log and partial files")
        # Check revision/source stability before publishing anything as accepted.
        require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"),
                "Checkout changed during A7")
        require(all(sha((ROOT / p).read_bytes()) == digest for p, digest in evidence["sources"].items()),
                "Source changed during A7")
        for path, digest in inputs["hashes"].items():
            require(sha(Path(path).read_bytes()) == digest, "Pinned input changed during A7: " + path)
        with payload.open("r", encoding="utf-8") as stream:
            built = json.load(stream, object_pairs_hook=unique)
        require(set(built) == {"tables", "report"}, "Unexpected container output")
        evidence["elapsed_s"] = time.monotonic() - start
        evidence["exit_status"] = 0
        built["report"]["execution"] = evidence
        manifest = persist(out, built["tables"], inputs["points"], inputs["groups"],
                           set(inputs["donors"]), built["report"])
        payload.unlink()
        print(json.dumps(manifest["counts"], sort_keys=True))
        failures = [r for r in built["tables"]["offline_checks"] if not r["passed"]]
        print(json.dumps(dict(
            sizes=built["report"].get("sizes", {}),
            offline_rejected=len(failures),
            offline_reasons=Counter(reason for row in failures for reason in row["reasons"]),
            container_peak_rss_kib=built["report"].get("runtime", {}).get("peak_rss_kib"),
            elapsed_s=round(time.monotonic() - start, 2),
            status=manifest["status"]), sort_keys=True, indent=2))
        print("CONTENT_SHA256=" + manifest["content_sha256"])
        print("MANIFEST_SHA256=" + sha((out / "manifest.json").read_bytes()))
        print("A7 CATALOG CONSISTENCY PASS (inventory only; memory/query/next stage NOT authorized)")
        if not manifest["status"]["offline_inputs_checked"]:
            print("OFFLINE INPUT REJECTIONS: see report.json; no fallback or donor replacement")
    except Exception:
        evidence["exit_status"] = 1
        evidence["elapsed_s"] = time.monotonic() - start
        evidence["error"] = traceback.format_exc()
        (out / "execution.json.partial").write_bytes(canonical(evidence) + b"\n")
        raise


if __name__ == "__main__":
    main()
