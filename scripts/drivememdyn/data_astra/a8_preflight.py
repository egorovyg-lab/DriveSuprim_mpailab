"""A8.1-2: pin the offline pool and inspect the existing Astra container, no inference."""
import getpass
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


ROOT = Path("/workspace/DriveSuprim")
EXP = Path("/workspace/exp_v2")
MAPS = Path("/workspace/dataset/maps")
VOCAB = "traj_final/test_8192_kmeans.npy"
WEIGHTS = "73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21"
A7 = "d37516b69cfa4dbe26d606107a38d36bf731df657633d4450609e4fa20a85a2b"
CONTENT = "c2992e3fd2f3d599da15cf29f2879fa78e573865851ea54de9641b8cdbbf67f7"
SELECTION = "4a03655e958bde4456683bf19233674892c8750685b7c29541d777093250c0df"
# Exact paired Astra diagnostic patch: optional metadata writes after final_traj.
# No per-file exceptions. Inference must keep inference.export_candidates disabled.
R34_FILES = ("navsim/agents/drivesuprim/drivesuprim_config.py",
             "navsim/agents/drivesuprim/drivesuprim_model.py")
REFERENCE = ("cf3585774ce104bbda849fcbb432cc56f431351dc6cf30cfcd1c700398b19609",
             "1ac942cce6366071710af498b0faab882e24bb5ecabe13a435cc8ea0411bee98")
DIAGNOSTIC = ("c877a12749bc3cf21d9706edf4f2e9c9295bbb1ca04c07f3b6c3a0ed72be849f",
              "55a85debf942c79d403579066ae5ab9587a2cb658d938a0640a4e890209dc288")
CITIES = {"us-ma-boston": 214, "sg-one-north": 219, "us-nv-las-vegas-strip": 657,
          "us-pa-pittsburgh-hazelwood": 90}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select(inputs, offline):
    donors = set(inputs["donors"])
    check(len(offline) == len(donors) == 1182 and {r["token"] for r in offline} == donors,
          "Offline join changed")
    rejected = {r["token"]: r["reasons"] for r in offline if r["passed"] is not True}
    check(rejected == {t: ["noncontinuous_time"] for t in ("61b6d275cfb45852", "c4e5391675975c60")},
          "Unexpected offline exclusions")
    pool, commands, cities, chosen = sorted(donors - rejected.keys()), Counter(), Counter(), {}
    for token in pool:
        p = inputs["points"][token]
        check(p["keep"] is True and inputs["groups"][p["prefix"]]["role"] == "bank",
              "Unauthorized A8 position")
        city, command = p["cell"].split("/")
        commands[command] += 1
        cities[city] += 1
        last = inputs["metadata"]["logs"][p["log"]]["counts"]["frames"] - 1
        margin = min(p["index"] - 10, last - p["index"] - 10)
        check(margin >= 0, "Invalid source bounds")
        chosen[city] = min((margin, token), chosen.get(city, (margin, token)))
    check(cities == CITIES and commands == {"forward": 755, "left": 285, "right": 140},
          "A8 pool changed")
    pilot = [dict(inputs["points"][token], margin_frames=margin)
             for city, (margin, token) in sorted(chosen.items())]
    return dict(schema="dataastra-a8-selection-v1", a7_manifest=A7, a7_content=CONTENT,
                rule="bank AND keep AND offline_checks.passed; min(edge_margin, token) per map",
                query_authorized=False, pool=pool, rejected=rejected, pilot=pilot)


def source_profile(expected, actual):
    check(tuple(expected[k] for k in R34_FILES) == REFERENCE, "R34 reference changed")
    pair = tuple(actual.get(k) for k in R34_FILES)
    if pair == DIAGNOSTIC:
        return "astra_diagnostic_export_off", dict(zip(R34_FILES, DIAGNOSTIC))
    return ("reference" if pair == REFERENCE else "unrecognized"), dict(zip(R34_FILES, REFERENCE))


def probe(request):
    from importlib import metadata
    versions = {}
    for package in ("torch", "torchvision", "numpy", "hydra-core", "omegaconf", "timm", "pytorch-lightning",
                    "nuplan-devkit", "PyYAML", "Pillow", "shapely"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    files = {name: ROOT / name for name in request["expected"]}
    files.update(checkpoint=EXP / "model_ckpt/drivesuprim_r34.ckpt",
                 map_manifest=MAPS / "nuplan-maps-v1.0.json")
    for log in request["logs"]:
        files[log] = EXP / "drivemem_data/navsim_logs/trainval" / (log + ".pkl")
    for city in CITIES:
        maps = sorted((MAPS / city).glob("*/map.gpkg"))
        if len(maps) == 1:
            files[city] = maps[0]
    actual = {name: digest(path) if path.is_file() else None for name, path in files.items()}
    expected = dict(request["expected"], checkpoint=WEIGHTS, **request["logs"])
    profile, pins = source_profile(expected, actual)
    expected.update(pins)
    issues = [name for name, pin in expected.items() if actual.get(name) != pin]
    issues.extend(k for k in (*CITIES, "map_manifest") if not actual.get(k))
    for key, path in (("NAVSIM_DEVKIT_ROOT", ROOT), ("NUPLAN_MAPS_ROOT", MAPS)):
        if os.environ.get(key) != str(path):
            issues.append(key)
    if sys.version_info[:2] != (3, 9):
        issues.append("python")
    issues.extend(k for k, v in versions.items() if not v)
    archives = EXP / "drivemem_data/.downloads/drivemem_camera"
    for name, stat in request["archives"].items():
        path = archives / name
        if not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns) != (
                stat["size"], stat["mtime_ns"]):
            issues.append(name)
    return dict(python=platform.python_version(), packages=versions, hashes=actual,
                r34_source_profile=profile, required_export_candidates=False,
                maps={k: str(files.get(k, "")) for k in CITIES}, issues=sorted(issues),
                exp_free_bytes=shutil.disk_usage(EXP).free,
                gpu_devices=sorted(p.name for p in Path("/dev").glob("nvidia[0-9]*")))


def main():
    from catalog_inputs import load_inputs
    from catalog_tables import canonical, unique, verify_saved
    from catalog_run import git, SOURCE
    check(len(sys.argv) == 1 and socket.gethostname().split(".")[0] == "astra"
          and getpass.getuser() == "egorov", "Expected egorov@astra, no arguments")
    os.chdir(SOURCE.parents[2])
    check(git("branch", "--show-current") == "DriveMemDyn-DataAstra"
          and not git("status", "--porcelain"), "Expected clean DataAstra checkout")
    revision = git("rev-parse", "HEAD")
    base = Path.home() / "dataastra-a7.pglltlnu"
    check(digest(base / "manifest.json") == A7, "Wrong A7 manifest")
    inputs = load_inputs()
    manifest = verify_saved(base, inputs["points"], inputs["groups"], inputs["donors"])
    check(manifest["content_sha256"] == CONTENT, "A7 content changed")
    report = json.loads((base / "report.json").read_bytes(), object_pairs_hook=unique)
    check(digest(base / "report.json") == manifest["report"]["sha256"], "Report changed")
    raw = (base / "offline_checks.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == manifest["tables"]["offline_checks"]["sha256"],
          "Offline checks changed")
    selection = select(inputs, [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()])
    check(hashlib.sha256(canonical(selection) + b"\n").hexdigest() == SELECTION,
          "Frozen A8 selection changed")
    logs = {p["log"]: report["log_sha256"][p["log"] + ".pkl"] for p in selection["pilot"]}
    # Same 15 NAVSIM dependencies as the pinned A5.3 launcher, plus R34 and vocabulary.
    launcher = (SOURCE / "run_cache_smoke.sh").read_text(encoding="utf-8")
    paths = launcher.split("\nfiles=(\n")[1].split("\n)\n")[0].split()
    check(len(paths) == 15 and all(p.startswith("navsim/") for p in paths), "A5 pins changed")
    paths.extend(git("ls-files", "navsim/agents/drivesuprim/*.py").splitlines())
    paths.extend([VOCAB, "navsim/planning/script/config/common/agent/drivesuprim_agent_r34.yaml"])
    request = dict(expected={p: digest(Path(p)) for p in paths}, logs=logs,
                   archives=inputs["archives"]["archives"])
    os.umask(0o077)
    out = Path(tempfile.mkdtemp(prefix="dataastra-a8-preflight.", dir=str(Path.home())))
    print("RUN_DIR=" + str(out), flush=True)
    (out / "selection.json").write_bytes(canonical(selection) + b"\n")
    print("REVISION=" + revision, "POOL=", len(selection["pool"]))
    print("SELECTION_SHA256=" + digest(out / "selection.json"))
    print(json.dumps(selection["pilot"], indent=2), flush=True)
    container = "egorov_drivesuprim"
    image = subprocess.check_output(["docker", "container", "inspect", "--format", "{{.Image}}",
                                     container], text=True).strip()
    command = ["docker", "exec", "-i", "-w", str(ROOT), "-e", "CUDA_VISIBLE_DEVICES=",
               container, "/opt/conda/envs/drivesuprim/bin/python", "-B", "-c",
               "import sys; ns={'__name__':'a8_probe'}; exec(sys.argv[1],ns); "
               "import json; print(json.dumps(ns['probe'](json.load(sys.stdin))))",
               Path(__file__).read_text(encoding="utf-8")]
    observed = json.loads(subprocess.check_output(command, input=canonical(request)))
    check(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"), "Checkout changed")
    evidence = dict(revision=revision, image=image, observed=observed, expected=request["expected"],
                    logs=logs, exporter=digest(Path("navsim/agents/drivememdyn/error_bank.py")),
                    selection_sha256=digest(out / "selection.json"))
    (out / "environment.json").write_bytes(canonical(evidence) + b"\n")
    print(json.dumps({k: v for k, v in observed.items() if k != "hashes"}, indent=2))
    print("checkpoint:", observed["hashes"]["checkpoint"], "vocab:", observed["hashes"][VOCAB])
    print("ENVIRONMENT_SHA256=" + digest(out / "environment.json"))
    check(not observed["issues"], "Resolve preflight issues before inference")
    print("A8 PREFLIGHT PASS (files and selection only; no model, cache, scorer or GPU run)")


if __name__ == "__main__":
    main()
