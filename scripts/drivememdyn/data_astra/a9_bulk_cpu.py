"""A9.6 one-node dynamic CPU queue, bounded cache construction, disk acceptance."""
import importlib.metadata
import multiprocessing
import os
import queue
import signal
import socket
import sys
import time
import uuid
from pathlib import Path

import a9_bulk as bulk
import a9_pilot as pilot
import a9_pilot_cpu as old
from a8_contract import METRICS, SAFETY, read_json, save
from catalog_tables import require

MAX_WORKERS = 64


def environment(context):
    packages = {n: importlib.metadata.version(n)
                for n in context["request"]["environment"]["observed"]["packages"]}
    require(packages == context["request"]["environment"]["observed"]["packages"],
            "A8 package versions changed")


def guard(out, gpu=False):
    require(sys.version_info[:2] == (3, 9), "Python 3.9 required")
    require(os.environ.get("SLURM_JOB_ID")
            and socket.gethostname().split(".")[0] != "slurm-master01", "Slurm compute only")
    require(os.environ.get("SLURM_NNODES") == os.environ.get("SLURM_NTASKS") == "1",
            "Exactly one node and one task required")
    require(all(os.environ.get(n) == "1" for n in old.THREADS), "Threads must be one")
    if not gpu:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                and not os.environ.get("SLURM_JOB_GPUS")
                and all(os.environ.get(n, "0") in ("", "0")
                        for n in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE")), "CPU cannot hold GPUs")
        require(os.environ.get("SLURM_CPUS_PER_TASK") in ("32", "64"), "Use 64 or 32 CPUs")
    else:
        require(os.environ.get("SLURM_CPUS_PER_TASK") == "1", "GPU requires one CPU")
    require(out.parent == pilot.transfer.BASE / "runtime" and out.name.startswith("a9-bulk-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077,
            "Expected private bulk directory")
    require(Path(pilot.gpu.git("rev-parse", "--show-toplevel")) == Path.cwd()
            and pilot.gpu.git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra")
            and not pilot.gpu.git("status", "--porcelain", "--untracked-files=all"),
            "Expected clean source")
    os.umask(0o077)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Received signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)


def no_active_workers(out):
    for n in range(MAX_WORKERS):
        with old.lock(out, "worker-" + str(n) + ".lock"):
            pass


def context_and_manifest(out):
    control = bulk.control_file(out)
    causal = bulk.input_context(pilot.gpu.PACKAGE, control)
    expected = pilot.cpu.source_pins(Path.cwd(), causal)
    manifest = bulk.identity(causal, out)
    pin = pilot.bound_manifest(out, manifest)
    full = pilot.cpu.package_context(pilot.gpu.PACKAGE)  # ONCE, coordinator only
    require(full["files"] == causal["files"], "Package changed")
    info = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, full["files"], "control/provenance.json")
    context = dict(causal, protocol=full["protocol"], log_sha256=info["log_sha256"])
    maps = pilot.cpu.map_pins(pilot.cpu.MAPS, context)
    environment(context)
    adapter = old.provenance(context, manifest, pin)
    require(adapter["effective_protocol_id"] == bulk.EFFECTIVE, "TTC protocol changed")
    context["adapter"] = adapter
    return context, pin, expected, maps, manifest


def check_score(out, episode, pin, context):
    token = episode["point"]["token"]
    infer = pilot.accepted(out, "infer", token, pin)
    require(infer is not None, "Missing inference: " + token)
    pool = pilot.verify_inference(infer, token)
    model_id = pilot.cpu.digest(infer / "inference.json")
    score = pilot.accepted(out, "score", token, pin)
    if score is None:
        return None
    require(read_json(pilot.cpu.regular(score / "scoring_adapter.json")) == context["adapter"],
            "Scoring adapter changed")
    return pilot.verify_score(score, episode, pool,
                              context["log_sha256"][episode["point"]["log"] + ".pkl"], model_id)


def worker_loop(out, number, context, pin, expected, tasks, results, builders,
                factory=old.production_functions):
    """Forked before numerical imports. Metadata is inherited COW, not rehashed."""
    tick = time.monotonic()
    private = out / "workers" / (str(number) + "-" + uuid.uuid4().hex)
    private.mkdir(parents=True)
    for name in ("tmp", "cache"):
        (private / name).mkdir()
    os.environ.update(TMPDIR=str(private / "tmp"), XDG_CACHE_HOME=str(private / "cache"),
                      MPLCONFIGDIR=str(private / "cache/matplotlib"))
    logdir = out / "worker_logs"
    logdir.mkdir(exist_ok=True)
    require(logdir.resolve() == logdir and private.resolve() == private, "Unsafe worker paths")
    # Redirect both Python and native-library messages without a coordinator pipe.
    with (logdir / (private.name + ".log")).open("xb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            with old.lock(out, "worker-" + str(number) + ".lock"):
                build, probe = factory(context, expected)
                while True:
                    index = tasks.get()
                    if index is None:
                        break
                    e = context["episodes"][index]
                    token = e["point"]["token"]
                    require(check_score(out, e, pin, context) is None, "Queue duplicated accepted token")
                    infer = pilot.accepted(out, "infer", token, pin)
                    pool = pilot.verify_inference(infer, token)
                    model_id = pilot.cpu.digest(infer / "inference.json")
                    dest = pilot.transaction(out, "score", token, pin)
                    save(dest / "scoring_adapter.json", context["adapter"])
                    # Bound raw-log RAM and simultaneous cache writes, NOT scoring.
                    # score_episode reads raw log before calling build. Release the
                    # slot after build; finally covers hash/build/validation failures.
                    held = [True]
                    builders.acquire()
                    def bounded_build(*args):
                        try:
                            return build(*args)
                        finally:
                            builders.release()
                            held[0] = False
                    try:
                        report = pilot.score_episode(dest, pilot.gpu.PACKAGE, context, e, pool,
                                                     bounded_build, probe, model_id)
                    finally:
                        if held[0]:
                            builders.release()
                    pilot.cpu.loaded_sources(Path.cwd(), expected)
                    pilot.commit(out, "score", token, dest, pin)
                    results.put(dict(index=index, token=token, elapsed_s=report["elapsed_s"],
                                     pid=os.getpid()))
                old.invocation(out, "worker-" + str(number), tick, 0)
        except BaseException:
            old.invocation(out, "worker-" + str(number), tick, 1)
            raise


def coordinate(out, context, pin, expected, indices, workers,
               factory=None, stagger=0.25):
    """Demand-driven queue: at most one episode held by a worker at a time."""
    require(1 <= workers <= MAX_WORKERS and len(indices) == len(set(indices)),
            "Invalid worker count or duplicate queue")
    if not indices:
        return []
    require(all(0 <= i < len(context["episodes"]) for i in indices), "Invalid queue index")
    # No parent numerical runtime, no fork from a multi-threaded CUDA process.
    require("torch" not in sys.modules and "numpy" not in sys.modules,
            "CPU coordinator must start before numerical imports")
    if factory is None:
        factory = old.production_functions
    ctx = multiprocessing.get_context("fork")
    tasks, results = ctx.Queue(), ctx.Queue()
    builders = ctx.BoundedSemaphore(min(4, workers))
    children, reports = [], []
    try:
        for n in range(min(workers, len(indices))):
            p = ctx.Process(target=worker_loop,
                            args=(out, n, context, pin, expected, tasks, results, builders, factory))
            p.start()
            children.append(p)
            time.sleep(stagger)  # bound simultaneous library/map initialisation
        # Queue feeder threads are created only AFTER the final fork.
        for index in indices:
            tasks.put(index)
        for _ in children:
            tasks.put(None)
        seen = set()
        tick = time.monotonic()
        while len(seen) < len(indices):
            try:
                report = results.get(timeout=0.5)
                i = report["index"]
                require(i in indices and i not in seen
                        and report["token"] == context["episodes"][i]["point"]["token"],
                        "Foreign/duplicate worker result")
                seen.add(i)
                reports.append(report)
                print("ACCEPTED SCORE %d/%d %s %.3fs wall=%.1fs" %
                      (len(seen), len(indices), report["token"], report["elapsed_s"],
                       time.monotonic()-tick), flush=True)
            except queue.Empty:
                require(not any(p.exitcode not in (None, 0) for p in children), "Worker failed")
                require(not all(p.exitcode is not None for p in children),
                        "Workers exited before queue completion")
            require(not any(p.exitcode not in (None, 0) for p in children), "Worker failed")
        for p in children:
            p.join()
        require(all(p.exitcode == 0 for p in children), "Worker exit failure")
        return reports
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
        for p in children:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
                p.join()
        # On failure the abandoned task queue is NOT a source of resume truth.
        tasks.cancel_join_thread()
        tasks.close()
        results.close()
        results.join_thread()


def verify_all(out, context, pin):
    tokens = [e["point"]["token"] for e in context["episodes"]]
    require(len(tokens) == len(set(tokens)) == bulk.COUNT, "Wrong final token count")
    for stage in ("infer", "score"):
        pilot.registry(out, stage, tokens)
    reports = []
    for e in context["episodes"]:
        report = check_score(out, e, pin, context)
        require(report is not None, "Incomplete bulk")
        reports.append(report)
    completion = read_json(pilot.cpu.regular(out / "cpu_completion.json"))
    for name, digest in completion["invocation_artifacts"].items():
        require(pilot.cpu.relative(name).name == name
                and pilot.cpu.digest(out / "invocations" / name) == digest, "Timing provenance changed")
    return dict(status="PASS", schema=bulk.SCHEMA, episodes=len(tokens),
                unique_pairs=len(tokens)*256, calls=len(tokens)*514,
                manifest_sha256=pin, adapter=context["adapter"], summary=reports,
                metrics=list(METRICS), safety=list(SAFETY), safety_atol=0,
                absolute_atol=1e-8, rtol=0, threads_per_worker=1,
                scope=pilot.cpu.SCOPE, query_authorized=False, completion=completion,
                accepted_markers={stage + "/" + t: pilot.cpu.digest(
                    out / "accepted" / stage / (t + ".json"))
                    for stage in ("infer", "score") for t in tokens})


def main():
    require(len(sys.argv) == 3 and sys.argv[1] in ("score", "verify"),
            "Use a9_bulk_cpu.py score|verify RUN_DIR")
    phase, out = sys.argv[1], Path(sys.argv[2])
    guard(out)
    with old.lock(out):
        tick = time.monotonic()
        try:
            no_active_workers(out)
            context, pin, expected, maps, manifest = context_and_manifest(out)
            tokens = [e["point"]["token"] for e in context["episodes"]]
            for stage in ("infer", "score"):
                pilot.registry(out, stage, tokens)
            # Validate EVERY existing result before doing ANY new work.
            indices = [i for i, e in enumerate(context["episodes"])
                       if check_score(out, e, pin, context) is None]
            require(not indices or not (out / "verified.json").exists(), "Incomplete accepted run")
            workers = int(os.environ["SLURM_CPUS_PER_TASK"])
            if phase == "score" and indices:
                coordinate(out, context, pin, expected, indices, workers)
            require(pilot.cpu.package_context(pilot.gpu.PACKAGE)["files"] == context["files"],
                    "Package changed")
            require(bulk.identity(context, out) == manifest, "Source changed")
            pilot.cpu.source_pins(Path.cwd(), context)
            require(pilot.cpu.map_pins(pilot.cpu.MAPS, context) == maps, "Maps changed")
            # Completion is published only AFTER full semantic disk verification.
            for e in context["episodes"]:
                require(check_score(out, e, pin, context) is not None, "Incomplete score")
            if not (out / "cpu_completion.json").exists():
                require(phase == "score", "Missing CPU completion")
                paths = sorted((out / "invocations").glob("*.json"))
                prior = {p.name: read_json(p) for p in paths}
                pilot.save_atomic(out / "cpu_completion.json", dict(
                    elapsed_wall_s=time.monotonic()-tick, worker=pilot.usage(),
                    workers=workers, threads_per_worker=1, job_id=os.environ["SLURM_JOB_ID"],
                    command=sys.argv, observed_failures={n: r for n, r in prior.items()
                                                        if r["exit_status"] != 0},
                    worker_runs={n: r for n, r in prior.items() if r["phase"].startswith("worker-")},
                    invocation_artifacts={p.name: pilot.cpu.digest(p) for p in paths},
                    timing_scope="successful coordinator attempt before final report; full wall in invocation"))
            report = verify_all(out, context, pin)
            marker = out / "verified.json"
            if marker.exists():
                require(read_json(pilot.cpu.regular(marker)) == report, "Final marker changed")
            else:
                pilot.save_atomic(marker, report)
            require(read_json(marker) == verify_all(out, context, pin), "Final disk verification failed")
            old.invocation(out, phase, tick, 0)
            print("VERIFIED_SHA256=" + pilot.cpu.digest(marker), flush=True)
            print("A9.6 PASS: %d / %d / %d (engineering evidence only)" %
                  (report["episodes"], report["unique_pairs"], report["calls"]), flush=True)
        except BaseException:
            old.invocation(out, phase, tick, 1)
            raise


if __name__ == "__main__":
    main()
