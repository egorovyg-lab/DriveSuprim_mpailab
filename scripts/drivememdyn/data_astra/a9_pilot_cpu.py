"""A9.5 CPU-only Slurm coordinator: four pilot workers or two recovery workers."""
import contextlib
import importlib.metadata
import os
import platform
import socket
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import a9_pilot as pilot
from a8_contract import METRICS, SAFETY, read_json, save
from catalog_tables import canonical, require, sha

LEGACY = "46d152bec3ce90cbc491f04bcf9c131710233258"
LEGACY_BLOBS = {
    "a9_pilot_cpu.py": "52c78ea8b76dee7bacd34a095394ec3625b1d10661ce50f2bbb52ae019e83bf3",
    "test_a9_pilot.py": "f621e04cce8e8e067e5bf01ad20e58190ef0fe6666b03ce23dab99c2dc9587ad",
}
RECOVERY = "a9-pilot-bank.wnRW5Ge4"
MISSING = ("599c87d20266518a", "498f6a834cab5dc3")


def effective_protocol(raw):
    settings = raw["settings"]
    key = "stopped_speed_threshold"
    require(settings[key] == "5e-03", "Unexpected raw TTC threshold")
    fixed = dict(settings, stopped_speed_threshold=float(settings[key]))
    require(fixed[key] == 0.005 and fixed["human_penalty_filter"] is True
            and all(type(v) is float for k, v in fixed.items() if k != "human_penalty_filter"),
            "Unexpected scorer settings types")
    return dict(raw, settings=fixed)


def binding(out, manifest):
    if out.name != RECOVERY:
        return pilot.bound_manifest(out, manifest)
    # Reconstruct the original input manifest from Git, not from claims in
    # the run directory. Only the CPU adapter and its tests changed in Python.
    helpers = dict(manifest["helpers"])
    require(LEGACY_BLOBS.keys() <= helpers.keys(), "Missing pilot helpers")
    helpers.update(LEGACY_BLOBS)
    return pilot.bound_manifest(out, dict(manifest, helpers=helpers, revision=LEGACY))


def provenance(context, manifest, pin):
    protocol = effective_protocol(context["protocol"])
    return dict(revision=manifest["revision"], manifest_sha256=pin,
                raw_protocol_id=pilot.cpu.PROTOCOL, effective_protocol=protocol,
                effective_protocol_id=sha(canonical(protocol) + b"\n"))


def check_protocol(out, dest, token, context):
    path = dest / "scoring_adapter.json"
    if out.name == RECOVERY and token not in MISSING:
        require(not path.exists(), "Unexpected adapter on legacy score")
    else:
        require(read_json(pilot.cpu.regular(path)) == context["adapter"],
                "Scoring adapter changed")


def workers_for(out):
    return 2 if out.name == RECOVERY else 4

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def guard(out, gpu=False):
    require(sys.version_info[:2] == (3, 9), "Python 3.9 required")
    require(os.environ.get("SLURM_JOB_ID")
            and socket.gethostname().split(".")[0] != "slurm-master01", "Slurm compute only")
    require(all(os.environ.get(n) == "1" for n in THREADS), "Threads must be one")
    if not gpu:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                and not os.environ.get("SLURM_JOB_GPUS")
                and os.environ.get("SLURM_GPUS", "0") in ("", "0")
                and os.environ.get("SLURM_GPUS_ON_NODE", "0") in ("", "0"),
                "CPU stage cannot hold GPUs")
    require(out.parent == pilot.transfer.BASE / "runtime" and out.name.startswith("a9-pilot-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077,
            "Expected private pilot directory")
    require(Path(pilot.gpu.git("rev-parse", "--show-toplevel")) == Path.cwd()
            and pilot.gpu.git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra")
            and not pilot.gpu.git("status", "--porcelain", "--untracked-files=all"),
            "Expected clean source")
    os.umask(0o077)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Received signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)


@contextlib.contextmanager
def lock(out, name="pilot.lock"):
    import fcntl
    path = out / name
    require(not path.is_symlink(), "Unsafe lock")
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def no_active_workers(out):
    for n in range(4):
        with lock(out, "worker-" + str(n) + ".lock"):
            pass


def invocation(out, phase, tick, status, **extra):
    folder = out / "invocations"
    folder.mkdir(exist_ok=True)
    require(folder.resolve() == folder, "Unsafe invocation directory")
    pilot.save_atomic(folder / (phase + "-" + uuid.uuid4().hex + ".json"), dict(
        phase=phase, elapsed_s=time.monotonic()-tick, exit_status=status,
        command=sys.argv, job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(),
        python=sys.version, platform=platform.platform(), worker=pilot.usage(),
        error=traceback.format_exc() if status else None, **extra))


def context_and_manifest(out, full_verify=True):
    causal = pilot.input_context(pilot.gpu.PACKAGE)
    expected = pilot.gpu.runtime_pins(Path.cwd(), causal)
    manifest = pilot.identity(causal, Path.cwd())
    pin = binding(out, manifest)
    # Coordinator verifies the full package once before workers and once before
    # final acceptance. Workers recheck pinned control/protocol/causal metadata,
    # source/maps, then their own raw log immediately BEFORE pickle. Do not have
    # four workers each rehash all 6.6 GB of unrelated package bytes.
    if full_verify:
        full = pilot.cpu.package_context(pilot.gpu.PACKAGE)
    else:
        full = dict(causal, protocol=pilot.gpu.read_pinned(
            pilot.gpu.PACKAGE, causal["files"], "a8_reference/protocol.json"))
    require(full["files"] == causal["files"], "Package changed")
    package_info = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, full["files"], "control/provenance.json")
    full.update(episodes=causal["episodes"], photos=causal["photos"],
                log_sha256=package_info["log_sha256"])
    maps = pilot.cpu.map_pins(pilot.cpu.MAPS, full)
    require(pilot.cpu.digest(pilot.gpu.PACKAGE / "a8_reference/protocol.json") == pilot.cpu.PROTOCOL,
            "Protocol changed")
    packages = {n: importlib.metadata.version(n)
                for n in causal["request"]["environment"]["observed"]["packages"]}
    require(packages == causal["request"]["environment"]["observed"]["packages"],
            "A8 package versions changed")
    full["adapter"] = provenance(full, manifest, pin)
    return full, pin, expected, maps, manifest


def production_functions(context, expected):
    import yaml
    import cache_smoke as cache
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    root = Path.cwd()
    require(tuple(cache.METRICS) == METRICS, "Metrics changed")
    common = yaml.safe_load((root / "navsim/planning/script/config/common/default_common.yaml").read_bytes())
    require(common["proposal_sampling"]["num_poses"] == 40
            and common["proposal_sampling"]["interval_length"] == 0.1, "Sampling changed")
    config = yaml.safe_load((root / "navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml").read_bytes())
    settings = {k: v for k, v in config["config"].items() if not k.startswith("_")}
    require(settings == context["protocol"]["settings"]
            and settings["human_penalty_filter"] is True, "Scorer settings changed")
    settings = effective_protocol(context["protocol"])["settings"]
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    cache.MAPS = pilot.cpu.MAPS
    pilot.cpu.loaded_sources(root, expected)
    checked = {}

    def build(dest, row, raw, index):
        _, new, data, processor_s, scene_s = cache.build_one(dest, sampling, row, raw, index)
        pilot.cpu.loaded_sources(root, expected)
        return Path(new.file_path), data, dict(processor_seconds=processor_s, scene_to_disk_seconds=scene_s)

    def probe(data, poses):
        values, _ = cache.probe(data, sampling, settings, poses)
        current = {k: (id(v), getattr(v, "__file__", None)) for k, v in list(sys.modules.items())
                   if k == "navsim" or k.startswith("navsim.")}
        if current != checked:
            pilot.cpu.loaded_sources(root, expected)
            checked.clear()
            checked.update(current)
        return dict(zip(METRICS, values))
    return build, probe


def worker(out, number):
    tick = time.monotonic()
    worker_root = out / "workers" / (str(number) + "-" + uuid.uuid4().hex)
    worker_root.mkdir(parents=True)
    for name in ("tmp", "cache"):
        (worker_root / name).mkdir()
    os.environ.update(TMPDIR=str(worker_root / "tmp"), XDG_CACHE_HOME=str(worker_root / "cache"),
                      MPLCONFIGDIR=str(worker_root / "cache/matplotlib"))
    try:
        context, pin, expected, maps, manifest = context_and_manifest(out, full_verify=False)
        build, probe = production_functions(context, expected)
        partition = context["episodes"][number::4]
        if out.name == RECOVERY:
            partition = [e for e in context["episodes"] if e["point"]["token"] == MISSING[number]]
            require(len(partition) == 1, "Missing recovery token")
        for episode in partition:
            token = episode["point"]["token"]
            infer = pilot.accepted(out, "infer", token, pin)
            require(infer is not None, "Missing committed inference")
            pool = pilot.verify_inference(infer, token)
            model_id = pilot.cpu.digest(infer / "inference.json")
            done = pilot.accepted(out, "score", token, pin)
            log_pin = context["log_sha256"][episode["point"]["log"] + ".pkl"]
            if done is not None:
                check_protocol(out, done, token, context)
                pilot.verify_score(done, episode, pool, log_pin, model_id)
                print("REUSE SCORE", token, flush=True)
                continue
            dest = pilot.transaction(out, "score", token, pin)
            save(dest / "scoring_adapter.json", context["adapter"])
            check_protocol(out, dest, token, context)
            pilot.score_episode(dest, pilot.gpu.PACKAGE, context, episode, pool, build, probe, model_id)
            # Recheck dependencies before publishing an episode, not only at job end.
            pilot.cpu.source_pins(Path.cwd(), context)
            require(pilot.cpu.map_pins(pilot.cpu.MAPS, context) == maps, "Maps changed")
            require(pilot.identity(context, Path.cwd()) == manifest, "Source changed")
            pilot.cpu.loaded_sources(Path.cwd(), expected)
            pilot.commit(out, "score", token, dest, pin)
            print("ACCEPTED SCORE", token, flush=True)
        invocation(out, "worker-" + str(number), tick, 0)
    except BaseException:
        invocation(out, "worker-" + str(number), tick, 1)
        raise


def verify_all(out, context, pin):
    tokens = [e["point"]["token"] for e in context["episodes"]]
    pilot.registry(out, "infer", tokens)
    pilot.registry(out, "score", tokens)
    reports = []
    caches = set()
    for e in context["episodes"]:
        token = e["point"]["token"]
        infer = pilot.accepted(out, "infer", token, pin)
        score = pilot.accepted(out, "score", token, pin)
        require(infer is not None and score is not None, "Incomplete pilot")
        check_protocol(out, score, token, context)
        pool = pilot.verify_inference(infer, token)
        reports.append(pilot.verify_score(score, e, pool, context["log_sha256"][e["point"]["log"] + ".pkl"],
                                          pilot.cpu.digest(infer / "inference.json")))
        row = read_json(score / "episode.json")
        cache = score / row["cache_path"]
        require(cache not in caches, "Duplicate cache")
        caches.add(cache)
    require(len(reports) == 12 and len(caches) == 12, "Wrong pilot size")
    completion = read_json(pilot.cpu.regular(out / "cpu_completion.json"))
    for name, digest in completion["invocation_artifacts"].items():
        require(pilot.cpu.relative(name).name == name
                and pilot.cpu.digest(out / "invocations" / name) == digest,
                "Completion timing/error provenance changed")
    return dict(status="PASS", schema=pilot.SCHEMA, episodes=12, unique_pairs=3072, calls=6168,
                metrics=list(METRICS), absolute_atol=1e-8, rtol=0, safety=list(SAFETY), safety_atol=0,
                workers=workers_for(out), threads_per_worker=1, manifest_sha256=pin, summary=reports,
                adapter=context["adapter"],
                legacy_score_tokens=sorted(set(tokens)-set(MISSING)) if out.name == RECOVERY else [],
                scope=pilot.cpu.SCOPE, query_authorized=False,
                completion=completion,
                accepted_markers={stage + "/" + t: pilot.cpu.digest(out / "accepted" / stage / (t + ".json"))
                                  for stage in ("infer", "score") for t in tokens})


def launch_workers(out):
    """Four OS processes, no pool/map nesting. On interruption reap every child."""
    children, streams = [], []
    try:
        logdir = out / "worker_logs"
        logdir.mkdir(exist_ok=True)
        require(logdir.resolve() == logdir, "Unsafe worker log directory")
        for n in range(workers_for(out)):
            stream = (logdir / (str(n) + "-" + uuid.uuid4().hex + ".log")).open("xb")
            streams.append(stream)
            children.append(subprocess.Popen(
                [sys.executable, "-Bu", str(Path(__file__).resolve()), "worker", str(out), str(n)],
                stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in children]
        require(statuses == [0]*workers_for(out), "Worker exit statuses: " + str(statuses))
        return statuses
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for stream in streams:
            stream.close()


def main():
    require(len(sys.argv) in (3, 4) and sys.argv[1] in ("score", "verify", "worker"),
            "Use a9_pilot_cpu.py score|verify RUN_DIR (worker is internal)")
    phase, out = sys.argv[1], Path(sys.argv[2])
    guard(out)
    if phase == "worker":
        require(len(sys.argv) == 4 and sys.argv[3] in [str(i) for i in range(workers_for(out))]
                and os.environ.get("A9_PILOT_PARENT") == str(os.getppid()), "Internal worker only")
        # Survives coordinator SIGKILL: an old still-running worker prevents a
        # replacement from scoring its partition concurrently.
        with lock(out, "worker-" + sys.argv[3] + ".lock"):
            worker(out, int(sys.argv[3]))
        return
    require(os.environ.get("SLURM_CPUS_PER_TASK") == str(workers_for(out)), "Wrong CPU allocation")
    with lock(out):
        tick = time.monotonic()
        try:
            no_active_workers(out)
            context, pin, expected, maps, manifest = context_and_manifest(out)
            tokens = [e["point"]["token"] for e in context["episodes"]]
            if out.name == RECOVERY:
                require(set(MISSING) <= set(tokens), "Unexpected recovery selection")
            pilot.registry(out, "infer", tokens)
            pilot.registry(out, "score", tokens)
            for token in tokens:
                dest = pilot.accepted(out, "infer", token, pin)
                require(dest is not None, "All twelve exports required before CPU stage")
                pilot.verify_inference(dest, token)
                # Fail before any new work if an already accepted result is corrupt.
                done = pilot.accepted(out, "score", token, pin)
                if out.name == RECOVERY and token not in MISSING:
                    require(done is not None, "Legacy score missing: " + token)
                if done is not None:
                    check_protocol(out, done, token, context)
                    e = next(e for e in context["episodes"] if e["point"]["token"] == token)
                    pilot.verify_score(done, e, pilot.verify_inference(dest, token),
                                       context["log_sha256"][e["point"]["log"] + ".pkl"],
                                       pilot.cpu.digest(dest / "inference.json"))
            if phase == "score" and not (out / "verified.json").exists():
                os.environ["A9_PILOT_PARENT"] = str(os.getpid())
                launch_workers(out)
            require(pilot.cpu.package_context(pilot.gpu.PACKAGE)["files"] == context["files"], "Package changed")
            require(pilot.identity(context, Path.cwd()) == manifest, "Source changed")
            pilot.cpu.source_pins(Path.cwd(), context)
            require(pilot.cpu.map_pins(pilot.cpu.MAPS, context) == maps, "Maps changed")
            if not (out / "cpu_completion.json").exists():
                require(phase == "score", "No completed CPU run")
                prior = {p.name: read_json(p) for p in (out / "invocations").glob("*.json")}
                pilot.save_atomic(out / "cpu_completion.json", dict(
                    elapsed_wall_s=time.monotonic()-tick, worker=pilot.usage(),
                    job_id=os.environ["SLURM_JOB_ID"], command=sys.argv,
                    timing_scope="successful coordinator attempt to final publication checks; full wall in score invocation",
                    observed_failures={n: r for n, r in prior.items() if r["exit_status"] != 0},
                    worker_runs={n: r for n, r in prior.items() if r["phase"].startswith("worker-")},
                    invocation_artifacts={p.name: pilot.cpu.digest(p)
                                          for p in (out / "invocations").glob("*.json")}))
            report = verify_all(out, context, pin)
            marker = out / "verified.json"
            if marker.exists():
                require(read_json(pilot.cpu.regular(marker)) == report, "Final marker changed")
            else:
                pilot.save_atomic(marker, report)
            require(read_json(marker) == verify_all(out, context, pin), "Final disk verification failed")
            invocation(out, phase, tick, 0)
            print("VERIFIED_SHA256=" + pilot.cpu.digest(marker), flush=True)
            print("A9.5 PILOT PASS: 12 / 3072 / 6168 (engineering evidence only)", flush=True)
        except BaseException:
            invocation(out, phase, tick, 1)
            raise


if __name__ == "__main__":
    main()
