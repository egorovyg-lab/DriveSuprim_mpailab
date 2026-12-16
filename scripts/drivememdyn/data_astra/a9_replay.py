"""A9.4.2: CPU-only saved-plan replay; no model, transfer, or old cache reads.

Entry point is run_a9_replay.sbatch, from a clean source checkout. Every attempt
uses a fresh private directory. An interrupted attempt is evidence, not resumable
success. Public PASS is printed only after re-reading scores, report and marker.
"""
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path, PurePosixPath

import a9_transfer as transfer
import a8_preflight as pre
from a8_contract import (ENVIRONMENT_SHA, METRICS, SAFETY, TOKENS, assemble, close,
                         pool_check, read_json, save, verify_episode)
from catalog_tables import canonical, require, sha, unique


PACKAGE = transfer.BASE / transfer.NAME
MAPS = transfer.BASE / "dataset/maps"
PROTOCOL = "c75a6b76100ba976e2cdc6ccf40e4e66e3af4be09951bbe6776fc8c14946c300"
A8_MARKER = "e2b87280c559b81a8d6234f08c01a5d4fda6df6aec8840e7cce76015f5c20bf7"
A8_REVISION = "b43b160b23c0103e6b2bec7f5dda30c2ef4d70ce"
SCOPE = "engineering_smoke_not_scientific_protocol"


def regular(path):
    require(path.is_file() and path.resolve(strict=True) == path, "Unsafe/missing file: " + str(path))
    return path


def digest(path):
    return transfer.digest(regular(path))


def relative(name):
    p = PurePosixPath(name)
    require(p.as_posix() == name and not p.is_absolute() and ".." not in p.parts
            and "\\" not in name and "\0" not in name, "Unsafe relative path")
    return p


def pinned(root, files, name):
    relative(name)
    path = root / name
    require(name in files and transfer.matches(path, files[name]), "Changed package file: " + name)
    return path


def package_context(root):
    """All package bytes and reference provenance checked BEFORE any pickle use."""
    files = transfer.metadata(root)
    transfer.verify(root, files)

    def data(name):
        return read_json(pinned(root, files, name))

    marker = data("a8_reference/verified.json")
    require(digest(root / "a8_reference/verified.json") == A8_MARKER
            and marker["query_authorized"] is False and marker["unique_links"] == 1024
            and marker["selection_sha256"] == pre.SELECTION
            and marker["environment_sha256"] == ENVIRONMENT_SHA
            and set(marker["summary"]) == TOKENS, "Wrong accepted A8 marker")
    for name in files:
        if name.startswith("a8_reference/") and name != "a8_reference/verified.json":
            short = name[len("a8_reference/"):]
            require(files[name]["sha256"] == marker["artifacts"][short], "A8 artifact provenance changed")
    request = data("a8_reference/request.json")
    execution = data("a8_reference/execution.json")
    require(execution["revision"] == A8_REVISION and execution["dirty"] is False
            and execution["exit_status"] == 0, "Wrong Astra execution")
    selection = request["selection"]
    require(sha(canonical(selection) + b"\n") == pre.SELECTION
            and sha(canonical(request["environment"]) + b"\n") == ENVIRONMENT_SHA,
            "Selection/environment provenance changed")
    assignment = data("control/assignment.json")
    require(assignment["pilot"] == sorted(TOKENS) and assignment["pool"] == selection["pool"]
            and assignment["pending"] == sorted(set(selection["pool"]) - TOKENS)
            and len(assignment["pending"]) == 1176 and assignment["query_authorized"] is False
            and assignment["selection_sha256"] == pre.SELECTION, "Assignment changed")
    provenance = data("control/provenance.json")
    protocol = data("a8_reference/protocol.json")
    require(digest(root / "a8_reference/protocol.json") == PROTOCOL, "Protocol pin changed")
    completed = data("a8_reference/score_complete.json")
    require(completed == dict(episodes=4, links=1024, calls=2056, protocol_id=PROTOCOL),
            "Incomplete Astra scoring")
    require(len(request["episodes"]) == 4
            and {e["point"]["token"] for e in request["episodes"]} == TOKENS
            and selection["pilot"] == [e["point"] for e in request["episodes"]],
            "Episode selection changed")
    histories_raw = pinned(root, files, "inputs/a7/bank_history.jsonl").read_bytes()
    histories = [json.loads(line, object_pairs_hook=unique) for line in histories_raw.splitlines()]
    histories_by_token = {h["token"]: h for h in histories}
    require(len(histories_by_token) == len(histories) == 1180, "History keys changed")
    pools, references = {}, {}
    logs = set()
    for episode in request["episodes"]:
        point, history = episode["point"], episode["history"]
        token, log = point["token"], point["log"]
        require(point["keep"] is True and history == histories_by_token[token]
                and history["log_name"] == log and history["session_id"] == point["prefix"]
                and log.rsplit("_", 2)[0] == point["prefix"]
                and history["frame_ids"][-1] == token, "Unauthorized center/history")
        require(relative(log).name == log, "Unsafe log name")
        name = "offline_only/trainval/" + log + ".pkl"
        pin = request["environment"]["logs"][log]
        require(files[name]["sha256"] == provenance["log_sha256"][log + ".pkl"] == pin,
                "Offline log provenance changed")
        logs.add(name)
        pool = data("a8_reference/exports/" + token + ".json")
        scores = data("a8_reference/scores/" + token + ".json")
        saved = data("a8_reference/episodes/" + token + ".json")
        pool_check(pool, token)
        validate_scores(pool, scores)
        verify_episode(saved, pool, keyed(scores["forward"]), keyed(scores["reverse"]), scores["baseline"])
        require(saved["log_name"] == log and saved["session_id"] == history["session_id"]
                and saved["timestamp_us"] == point["time_us"]
                and saved["map_name"] == point["cell"].split("/")[0]
                and saved["log_sha256"] == pin and saved["protocol_id"] == PROTOCOL
                and saved["model_id"] == marker["artifacts"]["inference.json"],
                "Astra episode identity changed")
        pools[token], references[token] = pool, (scores, saved)
    require(len(logs) == 4, "Expected exactly four authorized logs")
    return dict(files=files, request=request, protocol=protocol, pools=pools,
                references=references, logs=sorted(logs))


def keyed(values):
    require(all(str(int(k)) == k for k in values), "Noncanonical absolute ID")
    return {int(k): v for k, v in values.items()}


def validate_scores(pool, scores):
    require(set(scores) == {"forward", "reverse", "baseline", "baseline_repeat"},
            "Wrong score schema")
    close(scores["baseline"], scores["baseline_repeat"])
    result = assemble(pool, keyed(scores["forward"]), keyed(scores["reverse"]), scores["baseline"])
    close(scores["baseline_repeat"], keyed(scores["reverse"])[pool["baseline_id"]])
    return result


def compare_astra(pool, scores, reference_scores, reference_episode):
    result = validate_scores(pool, scores)
    validate_scores(pool, reference_scores)
    delta = 0.
    for direction in ("forward", "reverse"):
        left, right = keyed(scores[direction]), keyed(reference_scores[direction])
        require(set(left) == set(right) == set(pool["candidate_ids"]), "Absolute ID set changed")
        delta = max(delta, max(close(left[i], right[i]) for i in left))
    for name in ("baseline", "baseline_repeat"):
        delta = max(delta, close(scores[name], reference_scores[name]))
    require(result["admissible"] == reference_episode["admissible"], "Astra admissibility changed")
    for name in ("oracle", "constrained_oracle"):
        a, b = result[name], reference_episode[name]
        require(a["candidate_id"] == b["candidate_id"]
                and abs(a["regret"] - b["regret"]) <= 1e-8, "Astra oracle/regret changed")
    return dict(max_astra_delta=delta, admissible=sum(result["admissible"]),
                baseline_id=pool["baseline_id"], oracle=result["oracle"],
                constrained_oracle=result["constrained_oracle"],
                max_repeat_delta=result["max_repeat_delta"])


def source_pins(root, context):
    request = context["request"]
    expected = dict(request["expected"])
    env = request["environment"]
    require(env["observed"]["r34_source_profile"] == "astra_diagnostic_export_off"
            and tuple(expected[n] for n in pre.R34_FILES) == pre.DIAGNOSTIC,
            "Wrong Astra source profile")
    # Only the exact previously audited paired diagnostic patch differs.
    expected.update(zip(pre.R34_FILES, pre.REFERENCE))
    for name, pin in expected.items():
        relative(name)
        require(digest(root / name) == pin, "Runtime source/vocabulary changed: " + name)
    local = Path(__file__).parent
    for name in ("a8_contract.py", "cache_smoke.py", "catalog_tables.py"):
        require(digest(local / name) == context["files"]["a8_reference/code/" + name]["sha256"],
                "Replay helper differs from accepted A8: " + name)
    return expected


def map_pins(maps, context):
    observed = context["request"]["environment"]["observed"]
    paths = {"map_manifest": maps / "nuplan-maps-v1.0.json"}
    for city, old in observed["maps"].items():
        suffix = PurePosixPath(old).relative_to("/workspace/dataset/maps")
        relative(suffix.as_posix())
        require(suffix.parts[0] == city, "Map path/city mismatch")
        paths[city] = maps / suffix.as_posix()
    require(len(paths) == 5, "Need all four maps and manifest")
    for key, path in paths.items():
        require(digest(path) == observed["hashes"][key], "Map pin changed: " + key)
    return {str(p): digest(p) for p in paths.values()}


def loaded_sources(root, expected):
    imports = {}
    for name, module in list(sys.modules.items()):
        if name == "navsim" or name.startswith("navsim."):
            path = getattr(module, "__file__", None)
            if path is None:
                require(all(Path(p).resolve().is_relative_to(root / "navsim") for p in module.__path__),
                        "Unexpected NAVSIM namespace")
                continue
            path = regular(Path(path)).resolve()
            require(path.is_relative_to(root / "navsim"), "NAVSIM imported outside pinned checkout")
            short = path.relative_to(root).as_posix()
            require(short in expected and digest(path) == expected[short], "Unpinned import: " + short)
            imports[name] = dict(path=str(path), sha256=expected[short])
    return imports


def replay(out, package, context, build, probe):
    """Dependency-injected only for synthetic tests; production uses cache_smoke."""
    for name in ("exports", "scores", "episodes"):
        (out / name).mkdir()
    save(out / "protocol.json", context["protocol"])
    require(digest(out / "protocol.json") == PROTOCOL, "Replay protocol changed")
    for token, pool in context["pools"].items():
        save(out / "exports" / (token + ".json"), pool)
    with (out / "calls.jsonl").open("xb") as stream:
        for episode in context["request"]["episodes"]:
            point, history = episode["point"], episode["history"]
            token, log = point["token"], point["log"]
            pool = read_json(out / "exports" / (token + ".json"))
            require(pool == context["pools"][token], "Saved export changed")
            row = dict(token=token, log_name=log, session_id=history["session_id"],
                       timestamp_us=point["time_us"], map_name=point["cell"].split("/")[0])
            name = "offline_only/trainval/" + log + ".pkl"
            require(name in context["logs"], "Log not authorized")
            raw = pinned(package, context["files"], name).read_bytes()
            require(sha(raw) == context["request"]["environment"]["logs"][log], "Log changed before pickle")
            tick = time.monotonic()
            cache_path, data, timing = build(out, row, raw, point["index"])
            require(cache_path.is_relative_to(out / "offline_only")
                    and digest(cache_path) == sha(data), "New cache roundtrip changed")
            del raw

            def evaluate(poses, direction, absolute_id):
                values = probe(data, poses)
                # close validates exact metric keys, finite scalars and [0,1].
                close(values, values)
                stream.write(canonical(dict(token=token, direction=direction,
                                            absolute_id=absolute_id, metrics=values)) + b"\n")
                stream.flush()
                return values

            baseline = evaluate(pool["final_traj"], "baseline", pool["baseline_id"])
            passes = {}
            for direction, order in (("forward", range(256)), ("reverse", range(255, -1, -1))):
                passes[direction] = {str(pool["candidate_ids"][i]):
                                     evaluate(pool["trajectories"][i], direction, pool["candidate_ids"][i])
                                     for i in order}
            repeat = evaluate(pool["final_traj"], "baseline_repeat", pool["baseline_id"])
            scores = dict(passes, baseline=baseline, baseline_repeat=repeat)
            result = validate_scores(pool, scores)
            compare_astra(pool, scores, *context["references"][token])
            save(out / "scores" / (token + ".json"), scores)
            save(out / "episodes" / (token + ".json"), dict(
                pool, **result, scope=SCOPE, query_authorized=False,
                log_name=log, session_id=row["session_id"], timestamp_us=row["timestamp_us"],
                map_name=row["map_name"], log_sha256=context["files"][name]["sha256"],
                cache_path=str(cache_path), cache_sha256=sha(data),
                elapsed_s=time.monotonic()-tick, timings=timing))
            require(digest(cache_path) == sha(data), "Scorer mutated saved cache")
            print("EPISODE COMPUTED", token, flush=True)


def verify_written(out, context):
    """Independent disk read, keyed by (token, absolute ID), never loop counters."""
    require(digest(out / "protocol.json") == PROTOCOL, "Saved protocol changed")
    calls = [json.loads(line, object_pairs_hook=unique)
             for line in regular(out / "calls.jsonl").read_bytes().splitlines()]
    require(len(calls) == 2056, "Expected exactly 2056 recorded calls")
    summaries, links, expected_calls, caches = {}, set(), [], set()
    for folder in ("exports", "scores", "episodes"):
        require({p.name for p in (out / folder).iterdir()} == {t + ".json" for t in TOKENS},
                "Missing/extra saved episode")
    for episode_request in context["request"]["episodes"]:
        token = episode_request["point"]["token"]
        pool = read_json(regular(out / "exports" / (token + ".json")))
        require(pool == context["pools"][token], "Saved plans changed")
        scores = read_json(regular(out / "scores" / (token + ".json")))
        episode = read_json(regular(out / "episodes" / (token + ".json")))
        validate_scores(pool, scores)
        verify_episode(episode, pool, keyed(scores["forward"]), keyed(scores["reverse"]), scores["baseline"])
        summaries[token] = compare_astra(pool, scores, *context["references"][token])
        source = context["references"][token][1]
        for name in ("log_name", "session_id", "timestamp_us", "map_name", "log_sha256"):
            require(episode[name] == source[name], "Written episode provenance changed: " + name)
        cache = Path(episode["cache_path"])
        require(cache.is_relative_to(out / "offline_only") and cache not in caches
                and digest(cache) == episode["cache_sha256"], "Saved cache changed/duplicated")
        caches.add(cache)
        for direction, ids in (("baseline", [pool["baseline_id"]]),
                               ("forward", pool["candidate_ids"]),
                               ("reverse", list(reversed(pool["candidate_ids"]))),
                               ("baseline_repeat", [pool["baseline_id"]])):
            for key in ids:
                values = scores[direction] if direction.startswith("baseline") else scores[direction][str(key)]
                expected_calls.append(dict(token=token, direction=direction, absolute_id=key, metrics=values))
        links.update((token, i) for i in pool["candidate_ids"])
    require(calls == expected_calls and len(links) == 1024, "Recorded order/links/metrics changed")
    require({p for p in (out / "offline_only").rglob("*") if p.is_file()} == caches,
            "Missing/extra new cache")
    return dict(episodes=4, unique_pairs=1024, calls=2056, new_caches=4,
                metrics=list(METRICS), absolute_atol=1e-8, rtol=0,
                safety=list(SAFETY), safety_atol=0, summary=summaries,
                scope=SCOPE, query_authorized=False)


def publish(out, context):
    report = verify_written(out, context)
    save(out / "report.json", report)
    require(read_json(out / "report.json") == verify_written(out, context), "Written report changed")
    artifacts = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "run.log"}
    marker = dict(status="PASS", artifacts=artifacts, query_authorized=False, scope=SCOPE)
    save(out / "verification.pending.json", marker)
    require(read_json(out / "verification.pending.json") == marker, "Written marker changed")
    for name, pin in read_json(out / "verification.pending.json")["artifacts"].items():
        require(digest(out / name) == pin, "Final artifact changed")
    require(read_json(out / "report.json") == verify_written(out, context), "Final report changed")
    os.link(out / "verification.pending.json", out / "verified.json")
    require(read_json(out / "verified.json") == marker, "Published marker changed")
    print("VERIFIED_SHA256=" + digest(out / "verified.json"), flush=True)
    print("A9.4.2 CPU REPLAY PASS (engineering evidence only)", flush=True)


def main():
    require(len(sys.argv) == 2 and sys.version_info[:2] == (3, 9), "Use Python 3.9 a9_replay.py RUN_DIR")
    require(os.environ.get("SLURM_JOB_ID") and socket.gethostname().split(".")[0] != "slurm-master01"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU Slurm compute only")
    out = Path(sys.argv[1])
    require(out.parent == transfer.BASE / "runtime" and out.name.startswith("a9-replay-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Expected fresh private empty run directory")
    os.umask(0o077)
    for name in ("tmp", "private_cache"):
        (out / name).mkdir()
    os.environ.update(TMPDIR=str(out / "tmp"), XDG_CACHE_HOME=str(out / "private_cache"),
                      MPLCONFIGDIR=str(out / "private_cache/matplotlib"))
    root = Path.cwd()

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    require(Path(git("rev-parse", "--show-toplevel")) == root
            and git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra")
            and not git("status", "--porcelain", "--untracked-files=all"), "Expected clean source checkout")
    revision = git("rev-parse", "HEAD")
    own_pins = {str(p): digest(p) for p in Path(__file__).parent.glob("*.py")}
    tick = time.monotonic()
    try:
        context = package_context(PACKAGE)
        expected = source_pins(root, context)
        maps = map_pins(MAPS, context)
        import yaml
        import cache_smoke as cache
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        require(tuple(cache.METRICS) == METRICS, "Metric contract changed")
        common = yaml.safe_load((root / "navsim/planning/script/config/common/default_common.yaml").read_bytes())
        require(common["proposal_sampling"]["num_poses"] == 40
                and common["proposal_sampling"]["interval_length"] == 0.1, "Sampling changed")
        config = yaml.safe_load((root / "navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml").read_bytes())
        settings = {k: v for k, v in config["config"].items() if not k.startswith("_")}
        require(settings == context["protocol"]["settings"]
                and settings["human_penalty_filter"] is True, "Scorer settings changed")
        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        cache.MAPS = MAPS
        loaded_sources(root, expected)
        packages = {}
        for distribution in importlib.metadata.distributions():
            packages[distribution.metadata["Name"]] = distribution.version
        save(out / "execution.json", dict(
            revision=revision, dirty=False, command=sys.argv, python=sys.version,
            platform=platform.platform(), host=socket.gethostname(),
            job_id=os.environ["SLURM_JOB_ID"], cpu_count=os.cpu_count(), packages=packages,
            package_index_sha256=transfer.INDEX, package_marker_sha256=transfer.MARKER,
            astra_source_profile="astra_diagnostic_export_off", runtime_source_profile="reference",
            inference=False, saved_inference_seed=42, replay_seed=None,
            randomness="saved plans only; no stochastic plan generation",
            source_pins=own_pins, map_pins=maps))

        def build(dest, row, raw, index):
            scenario, new, data, processor_s, scene_s = cache.build_one(dest, sampling, row, raw, index)
            loaded_sources(root, expected)
            return Path(new.file_path), data, dict(processor_seconds=processor_s, scene_to_disk_seconds=scene_s)

        # Check new imports immediately, but do not re-read every source file
        # from Lustre for each candidate. Full hashes are rechecked before PASS.
        checked_modules = {}

        def probe(data, poses):
            values, _ = cache.probe(data, sampling, settings, poses)
            current = {k: (id(v), getattr(v, "__file__", None))
                       for k, v in list(sys.modules.items())
                       if k == "navsim" or k.startswith("navsim.")}
            if current != checked_modules:
                loaded_sources(root, expected)
                checked_modules.clear()
                checked_modules.update(current)
            return dict(zip(METRICS, values))

        replay(out, PACKAGE, context, build, probe)
        require(package_context(PACKAGE) == context, "Package changed during replay")
        source_pins(root, context)
        require(map_pins(MAPS, context) == maps, "Maps changed")
        require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain", "--untracked-files=all")
                and all(digest(Path(p)) == pin for p, pin in own_pins.items()), "Checkout changed")
        import resource
        save(out / "runtime.json", dict(elapsed_s=time.monotonic()-tick, exit_status=0,
                                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                       imported_sources=loaded_sources(root, expected)))
        publish(out, context)
    except Exception:
        save(out / "failure.json", dict(exit_status=1, elapsed_s=time.monotonic()-tick,
                                       error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
