"""Host-only A8.3-7 entry point. Never starts/stops a container or changes old data."""
import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import a8_preflight as pre
from a8_contract import (ENVIRONMENT_SHA, PREFLIGHT, TOKENS, gpu_identity, read_json,
                         close, save, verify_episode)
from catalog_inputs import load_inputs
from catalog_run import ROOT, SOURCE, git
from catalog_tables import canonical, require, sha, unique, verify_saved


BASE = Path("/auto/ws/diffusiondrive_workspace/exp_v2")
CONTAINER = "egorov_drivesuprim"
PYTHON = "/opt/conda/envs/drivesuprim/bin/python"
BASE_REVISION = "4ff59d433ecac3a4bc0c179a69244388d25232b8"


def output(args):
    return subprocess.check_output(args, text=True).strip()


def gpu(expected=None):
    devices = output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
                      "--format=csv,noheader,nounits"])
    processes = output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                        "--format=csv,noheader,nounits"])
    return gpu_identity(devices, processes, expected)


def frozen_inputs():
    frozen = Path.home() / PREFLIGHT
    require(pre.digest(frozen / "environment.json") == ENVIRONMENT_SHA, "Wrong accepted environment")
    require(pre.digest(frozen / "selection.json") == pre.SELECTION, "Wrong accepted selection")
    environment, selection = read_json(frozen / "environment.json"), read_json(frozen / "selection.json")
    require(environment["observed"]["issues"] == []
            and environment["observed"]["r34_source_profile"] == "astra_diagnostic_export_off",
            "Accepted diagnostic preflight required")
    require(environment["selection_sha256"] == pre.SELECTION
            and environment["exporter"] == pre.digest(ROOT / "navsim/agents/drivememdyn/error_bank.py"),
            "Exporter/selection pin changed")
    require(all(pre.digest(ROOT / name) == pin for name, pin in environment["expected"].items()),
            "Host reference sources changed")
    inputs = load_inputs()
    a7 = Path.home() / "dataastra-a7.pglltlnu"
    require(pre.digest(a7 / "manifest.json") == pre.A7, "Wrong A7 manifest")
    manifest = verify_saved(a7, inputs["points"], inputs["groups"], inputs["donors"])
    require(manifest["content_sha256"] == pre.CONTENT, "Wrong A7 content")
    def table(name):
        raw = (a7 / (name + ".jsonl")).read_bytes()
        require(sha(raw) == manifest["tables"][name]["sha256"], "Table changed: " + name)
        return [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]

    offline = table("offline_checks")
    require(pre.select(inputs, offline) == selection, "Recomputed selection changed")
    require({p["token"] for p in selection["pilot"]} == TOKENS and len(selection["pilot"]) == 4,
            "Four fixed tokens required")

    histories = {r["token"]: r for r in table("bank_history")}
    frames = {r["token"]: r for r in table("bank_frames")}
    cameras = {r["path"]: r for r in table("bank_cameras")}
    episodes, selected_cameras = [], {}
    for point in selection["pilot"]:
        h = histories[point["token"]]
        fs = [frames[t] for t in h["frame_ids"]]
        require(len(fs) == 11 and fs[-1]["token"] == point["token"]
                and h["session_id"] == point["prefix"], "Invalid causal projection")
        for f in fs:
            for path in f["camera_paths"]:
                selected_cameras[path] = cameras[path]
        episodes.append(dict(point=point, history=h, frames=fs))
    # Pin every imported NAVSIM source too, not only the 26 preflight sources.
    expected = {p: pre.digest(ROOT / p) for p in git("ls-files", "navsim").splitlines()
                if p.endswith(".py")}
    expected.update(environment["expected"])
    profile, pair = pre.source_profile(environment["expected"], environment["observed"]["hashes"])
    require(profile == "astra_diagnostic_export_off", "Unapproved source profile")
    expected.update(pair)
    a7_pins = {str(a7 / "manifest.json"): pre.A7,
               str(a7 / "report.json"): manifest["report"]["sha256"]}
    a7_pins.update({str(a7 / desc["file"]): desc["sha256"]
                    for desc in manifest["tables"].values()})
    return inputs, dict(environment=environment, selection=selection, episodes=episodes,
                        cameras=selected_cameras, expected=expected,
                        archives=inputs["archives"]["archives"],
                        a7_manifest=pre.A7, a7_content=pre.CONTENT, a7_pins=a7_pins)


def main():
    require(len(sys.argv) == 1 and socket.gethostname().split(".")[0] == "astra"
            and getpass.getuser() == "egorov", "Expected egorov@astra, no arguments")
    os.chdir(str(ROOT))
    require(git("branch", "--show-current") == "DriveMemDyn-DataAstra"
            and not git("status", "--porcelain"), "Expected clean DataAstra checkout")
    subprocess.check_call(["git", "merge-base", "--is-ancestor", BASE_REVISION, "HEAD"])
    revision = git("rev-parse", "HEAD")
    os.umask(0o077)
    require(BASE.resolve(strict=True) == BASE, "Unexpected/symlink exp root")
    out = Path(tempfile.mkdtemp(prefix="dataastra-a8.", dir=str(BASE)))
    print("RUN_DIR=" + str(out), flush=True)
    start = time.monotonic()
    execution = dict(revision=revision, dirty=False, host_python=sys.version, commands=[],
                     scope="engineering_smoke_not_scientific_protocol", exit_status=None)
    try:
        require(shutil.disk_usage(out).free >= 10 * 1024**3, "Need 10 GiB free")
        inputs, request = frozen_inputs()
        execution["input_pins"] = inputs["hashes"]
        require(output(["docker", "container", "inspect", "--format", "{{.State.Running}}", CONTAINER])
                == "true", "Existing container must already be running")
        image = output(["docker", "container", "inspect", "--format", "{{.Image}}", CONTAINER])
        require(image == request["environment"]["image"], "Container image changed")
        execution["image"] = image
        instance_command = ["docker", "container", "inspect", "--format",
                            "{{.Id}} {{.State.StartedAt}}", CONTAINER]
        instance = output(instance_command)
        require(bool(instance), "Missing container instance identity")
        execution["container_instance"] = instance
        code = out / "code"
        code.mkdir()
        sources = [SOURCE / n for n in ("a8_run.py", "run_a8.sh", "a8_contract.py", "a8_runtime.py",
                                       "catalog_tables.py", "a8_preflight.py", "cache_smoke.py")]
        sources += [ROOT / "scripts/drivememdyn/replay_temporal.py",
                    ROOT / "navsim/agents/drivememdyn/error_bank.py"]
        sources += [SOURCE / n for n in ("catalog_inputs.py", "catalog_run.py", "catalog_build.py",
                                        "audit_groups.py", "freeze_groups.py", "run_cache_smoke.sh")]
        execution["sources"] = {p.relative_to(ROOT).as_posix(): pre.digest(p) for p in sources}
        for path in sources:
            with (code / path.name).open("xb") as stream:
                stream.write(path.read_bytes())
        request["code_hashes"] = {p.name: pre.digest(p) for p in code.iterdir()}
        dest = Path("/workspace/exp_v2") / out.name
        request["run_dir"] = str(dest)
        request["revision"] = revision
        request["gpu"] = gpu()
        execution["initial_gpu"] = request["gpu"]
        save(out / "request.json", request)
        group = out.stat().st_gid
        common = ["docker", "exec", "-i", "-u", "%d:%d" % (os.getuid(), group),
                  "-w", "/workspace/DriveSuprim"]
        for key, value in dict(HOME=str(dest), TMPDIR=str(dest / "tmp"),
                               XDG_CACHE_HOME=str(dest / "private_cache"),
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1").items():
            common += ["-e", key + "=" + value]
        (out / "tmp").mkdir()
        (out / "private_cache").mkdir()
        request_sha = pre.digest(out / "request.json")
        for phase in ("check", "prepare", "infer", "score"):
            require(output(["docker", "container", "inspect", "--format", "{{.Image}}", CONTAINER])
                    == image, "Container changed between phases")
            require(output(instance_command) == instance, "Container restarted/replaced between phases")
            require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"),
                    "Checkout changed between phases")
            require(pre.digest(out / "request.json") == request_sha, "Request changed")
            if phase in ("infer", "score"):
                observation = gpu(request["gpu"]["uuid"])
                save(out / (phase + "_host_gpu_gate.json"), observation)
            visible = request["gpu"]["uuid"] if phase in ("check", "infer") else ""
            command = common + ["-e", "CUDA_VISIBLE_DEVICES=" + visible, CONTAINER, PYTHON,
                                "-Bu", str(dest / "code/a8_runtime.py"), str(dest), phase, request_sha]
            execution["commands"].append(command)
            print("A8 PHASE", phase, flush=True)
            tick = time.monotonic()
            with (out / (phase + ".log")).open("xb") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            execution[phase] = dict(exit_status=result.returncode, elapsed_s=time.monotonic()-tick)
            if result.returncode:
                with (out / (phase + ".log")).open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 6000))
                    print(log.read().decode("utf-8", errors="replace"), flush=True)
            require(result.returncode == 0, "STOP in " + phase + "; see " + phase + ".log")
            print("A8 PHASE PASS", phase, "seconds", round(time.monotonic()-tick, 3), flush=True)
        manifest = read_json(out / "exports.json")
        require(set(manifest) == TOKENS, "Missing exports")
        links, summaries = set(), {}
        for token in sorted(TOKENS):
            pool = read_json(out / "exports" / (token + ".json"))
            require(pre.digest(out / "exports" / (token + ".json")) == manifest[token], "Export changed")
            scoring = read_json(out / "scores" / (token + ".json"))
            fwd = {int(k): v for k, v in scoring["forward"].items()}
            rev = {int(k): v for k, v in scoring["reverse"].items()}
            close(scoring["baseline"], scoring["baseline_repeat"])
            require(pool["token"] == token, "Export token/file mismatch")
            result = verify_episode(read_json(out / "episodes" / (token + ".json")),
                                    pool, fwd, rev, scoring["baseline"])
            summaries[token] = dict(baseline_id=pool["baseline_id"],
                                    baseline_local_pdm=result["baseline_metrics"]["pdm_score"],
                                    admissible=sum(result["admissible"]), oracle=result["oracle"],
                                    constrained_oracle=result["constrained_oracle"],
                                    max_repeat_delta=result["max_repeat_delta"])
            links.update((token, i) for i in pool["candidate_ids"])
        require(len(links) == 1024, "Expected 4x256 unique links")
        require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"),
                "Checkout changed")
        require(all(pre.digest(ROOT / p) == pin for p, pin in execution["sources"].items()),
                "Source changed during run")
        require(all(pre.digest(Path(p)) == pin for p, pin in inputs["hashes"].items()),
                "Historical input changed during run")
        require(all(pre.digest(Path(p)) == pin for p, pin in request["a7_pins"].items()),
                "A7 table/manifest changed during run")
        for token in TOKENS:
            require(pre.digest(out / "exports" / (token + ".json")) == manifest[token],
                    "Export changed after saved verification")
        execution["exit_status"] = 0
        execution["elapsed_s"] = time.monotonic() - start
        save(out / "execution.json", execution)
        # Only this host marker means acceptance, never a partial file or a runtime exit.
        artifacts = {p.relative_to(out).as_posix(): pre.digest(p) for p in sorted(out.rglob("*"))
                     if p.is_file()}
        marker = out / "verified.json.partial"
        pin = save(marker, dict(scope=execution["scope"], query_authorized=False,
                                unique_links=1024, artifacts=artifacts, summary=summaries,
                                selection_sha256=pre.SELECTION, environment_sha256=ENVIRONMENT_SHA))
        marker.rename(out / "verified.json")
        print(json.dumps(summaries, sort_keys=True, indent=2))
        print("VERIFIED_SHA256=" + pin)
        print("A8 ENGINEERING SMOKE PASS (4x256; not a scientific protocol or query authorization)")
    except Exception:
        execution["exit_status"] = 1
        execution["elapsed_s"] = time.monotonic()-start
        execution["error"] = traceback.format_exc()
        save(out / "execution.json.partial", execution)
        print("A8 STOP; artifacts retained:", out, flush=True)
        raise


if __name__ == "__main__":
    main()
