"""A9.5 bounded pilot: immutable selection and reusable per-episode transactions.

No mutation of the four-token A8 contracts: the adapter changes only their
token allowlist check on a temporary copy, after checking our own token.
"""
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

import a8_contract as contract
import a8_runtime as a8
import a9_gpu_replay as gpu
import a9_replay as cpu
import a9_transfer as transfer
from catalog_tables import canonical, require, sha, unique

SCHEMA = "a9.5-12cell-v1"
SOURCE = Path(__file__).resolve().parent


def adapted(pool, token):
    require(pool["token"] == token and re.fullmatch("[0-9a-f]{16}", token)
            and token not in contract.TOKENS, "Unexpected pilot token")
    return dict(pool, token=min(contract.TOKENS))


def validate_pool(pool, token):
    gpu.validate_pool(adapted(pool, token), min(contract.TOKENS))


def validate_scores(pool, scores):
    return cpu.validate_scores(adapted(pool, pool["token"]), scores)


def input_context(package):
    context = gpu.input_context(package)  # metadata and causal inputs ONLY
    files = context["files"]

    def table(name, key):
        raw = cpu.pinned(package, files, "inputs/a7/" + name + ".jsonl").read_bytes()
        rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        result = {r[key]: r for r in rows}
        require(len(result) == len(rows), "Duplicate " + name)
        return result

    assignment = gpu.read_pinned(package, files, "control/assignment.json")
    histories, frames, cameras = (table("bank_history", "token"),
                                  table("bank_frames", "token"), table("bank_cameras", "path"))
    episodes = []
    for token in assignment["pending"]:
        h = histories[token]
        fs = [frames[t] for t in h["frame_ids"]]
        f = fs[-1]
        command = f["driving_command"]
        require(len(command) == 4 and command.count(1) == 1
                and all(v in (0, 1) for v in command), "Invalid command")
        label = ("left", "forward", "right", "unknown")[command.index(1)]
        require(label != "unknown" and f["index"] >= 10, "Invalid pending point")
        point = dict(token=token, log=h["log_name"], prefix=h["session_id"],
                     index=f["index"], time_us=h["timestamp_us"],
                     cell=f["map_name"] + "/" + label, keep=True)
        require(point["log"].rsplit("_", 2)[0] == point["prefix"], "Session mismatch")
        e = dict(point=point, history=h, frames=fs)
        a8.causal_frames(e)
        require(all(len(f["driving_command"]) == len(f["ego_dynamic_state"]) == 4
                    and all(type(v) in (float, int) and math.isfinite(v)
                            for v in f["driving_command"] + f["ego_dynamic_state"])
                    for f in fs), "Invalid finite history status")
        episodes.append(e)
    chosen = select(episodes)
    photos = {}
    for e in chosen:
        for f in e["frames"]:
            for path in f["camera_paths"]:
                row = cameras[path]
                pin = files["inputs/photos/" + path]
                require(pin["sha256"] == row["sha256"] and pin["size"] == row["size"],
                        "Camera index mismatch")
                photos[path] = row["sha256"]
    return dict(context, episodes=chosen, photos=photos)


def select(episodes):
    """True last_index is absent from causal projection; never infer it from max
    selected index. Prefer the known beginning boundary, then lexical token."""
    cells = {}
    tokens = set()
    for e in episodes:
        p = e["point"]
        require(p["token"] not in tokens and p["token"] not in contract.TOKENS,
                "Duplicate/A8 pilot point")
        tokens.add(p["token"])
        cells.setdefault(p["cell"], []).append(e)
    require(len(cells) == 12 and len({c.split("/")[0] for c in cells}) == 4
            and all({c.split("/")[1] for c in cells if c.startswith(city + "/")}
                    == {"left", "forward", "right"} for city in {c.split("/")[0] for c in cells}),
            "Expected all twelve map/command cells")
    return [min(cells[c], key=lambda e: (e["point"]["index"]-10, e["point"]["token"]))
            for c in sorted(cells)]


def identity(context, root):
    require(not gpu.git("status", "--porcelain", "--untracked-files=all"), "Source became dirty")
    return dict(schema=SCHEMA, revision=gpu.git("rev-parse", "HEAD"), dirty=False,
                helpers={p.name: cpu.digest(p) for p in SOURCE.glob("*.py")},
                package_index_sha256=transfer.INDEX, package_marker_sha256=transfer.MARKER,
                protocol_id=cpu.PROTOCOL, seed=42, dtype="float32", batch_size=1,
                checkpoint_sha256=gpu.pre.WEIGHTS, vocabulary_sha256=a8.TEACHER_SHA,
                selection_rule="min(index-10, token) per map/command; true log end unavailable",
                query_authorized=False, episodes=context["episodes"],
                photos=context["photos"])


def bound_manifest(out, value, create=False):
    path = out / "manifest.json"
    if create and not path.exists():
        # A partial manifest is never accepted; no overwriting on a later run.
        save_atomic(path, value)
    require(contract.read_json(cpu.regular(path)) == value, "Manifest/provenance changed")
    return cpu.digest(path)


def save_atomic(path, value):
    pending = path.with_name(path.name + ".pending-" + uuid.uuid4().hex)
    contract.save(pending, value)
    with pending.open("r+b") as stream:
        os.fsync(stream.fileno())
    os.link(pending, path)  # atomic, fails if another writer already published
    pending.unlink()
    # File content is durable before publication; directory durability on POSIX.
    if os.name == "posix":
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def transaction(out, stage, token, manifest_pin):
    require(re.fullmatch("[0-9a-f]{16}", token) is not None, "Unsafe token")
    parent = out / "attempts" / stage / token
    parent.mkdir(parents=True, exist_ok=True)
    require(parent.resolve() == parent, "Unsafe attempt parent")
    dest = parent / uuid.uuid4().hex
    dest.mkdir(mode=0o700)
    contract.save(dest / "owner.json", dict(schema=SCHEMA, stage=stage, token=token,
                                           manifest_sha256=manifest_pin))
    return dest


def commit(out, stage, token, dest, manifest_pin):
    require(all(not p.is_symlink() and p.resolve() == p for p in dest.rglob("*")),
            "Unsafe transaction path")
    artifacts = {p.relative_to(dest).as_posix(): cpu.digest(p)
                 for p in dest.rglob("*") if p.is_file()}
    marker = dict(schema=SCHEMA, stage=stage, token=token, manifest_sha256=manifest_pin,
                  attempt=dest.relative_to(out).as_posix(), artifacts=artifacts)
    folder = out / "accepted" / stage
    folder.mkdir(parents=True, exist_ok=True)
    require(folder.resolve() == folder, "Unsafe accepted parent")
    # Re-read all transaction bytes before a no-replace atomic publication.
    require(all(cpu.digest(dest / n) == h for n, h in artifacts.items()), "Transaction changed")
    for name in artifacts:
        with (dest / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    if os.name == "posix":
        directories = [p for p in dest.rglob("*") if p.is_dir()] + [dest]
        for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
            fd = os.open(str(directory), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    save_atomic(folder / (token + ".json"), marker)
    return accepted(out, stage, token, manifest_pin)


def accepted(out, stage, token, manifest_pin):
    path = out / "accepted" / stage / (token + ".json")
    if not path.exists() and not path.is_symlink():
        return None
    m = contract.read_json(cpu.regular(path))
    require(m["schema"] == SCHEMA and m["stage"] == stage and m["token"] == token
            and m["manifest_sha256"] == manifest_pin, "Foreign accepted transaction")
    parts = cpu.relative(m["attempt"]).parts
    require(len(parts) == 4 and parts[:3] == ("attempts", stage, token)
            and re.fullmatch("[0-9a-f]{32}", parts[3]), "Foreign attempt")
    dest = out / m["attempt"]
    require(dest.resolve(strict=True) == dest, "Unsafe accepted directory")
    require(all(not p.is_symlink() and p.resolve() == p for p in dest.rglob("*")),
            "Unsafe accepted path")
    require({p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
            == set(m["artifacts"]), "Missing/extra transaction bytes")
    for name, pin in m["artifacts"].items():
        cpu.relative(name)
        require(cpu.digest(dest / name) == pin, "Corrupt accepted transaction: " + name)
    require(contract.read_json(dest / "owner.json") == dict(
        schema=SCHEMA, stage=stage, token=token, manifest_sha256=manifest_pin), "Foreign owner")
    return dest


def registry(out, stage, tokens):
    folder = out / "accepted" / stage
    if folder.exists():
        names = {t + ".json" for t in tokens}
        require(folder.resolve() == folder, "Unsafe registry")
        for path in folder.iterdir():
            # A kill before/after link may leave the unpublished temporary name.
            name, sep, suffix = path.name.partition(".pending-")
            require(name in names and not path.is_symlink() and path.is_file()
                    and (not sep or re.fullmatch("[0-9a-f]{32}", suffix)),
                    "Extra/foreign accepted token")


def usage():
    import resource
    return dict(pid=os.getpid(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify_inference(dest, token):
    pool = contract.read_json(cpu.regular(dest / "export.json"))
    validate_pool(pool, token)
    settings = contract.read_json(cpu.regular(dest / "inference.json"))
    require(settings["seed"] == 42 and settings["dtype"] == "float32"
            and settings["batch_size"] == 1 and settings["teacher_sha256"] == a8.TEACHER_SHA
            and settings["input_mode"] == "current" and settings["gradients_enabled"] is False
            and settings["tf32"] is False and settings["cudnn_benchmark"] is False
            and settings["checkpoint_sha256"] == gpu.pre.WEIGHTS
            and settings["vocabulary_key"] == a8.TEACHER_KEY
            and settings["input_frame"] == token
            and "A100" in settings["gpu"]["name"], "Inference settings changed")
    return pool


def calls_expected(pool, scores):
    token = pool["token"]
    rows = []
    for direction, ids in (("baseline", [pool["baseline_id"]]),
                           ("forward", pool["candidate_ids"]),
                           ("reverse", list(reversed(pool["candidate_ids"]))),
                           ("baseline_repeat", [pool["baseline_id"]])):
        for key in ids:
            values = scores[direction] if direction.startswith("baseline") else scores[direction][str(key)]
            rows.append(dict(token=token, direction=direction, absolute_id=key, metrics=values))
    return rows


def score_episode(dest, package, context, episode, pool, build, probe, model_id):
    """One independent process, pristine cache bytes for each of 514 probes."""
    tick = time.monotonic()
    p, h = episode["point"], episode["history"]
    token, log = p["token"], p["log"]
    validate_pool(pool, token)
    name = "offline_only/trainval/" + log + ".pkl"
    pin = context["log_sha256"][log + ".pkl"]
    raw = cpu.pinned(package, context["files"], name).read_bytes()
    require(sha(raw) == pin, "Log changed BEFORE pickle")
    row = dict(token=token, log_name=log, session_id=h["session_id"],
               timestamp_us=p["time_us"], map_name=p["cell"].split("/")[0])
    cache, data, timing = build(dest, row, raw, p["index"])
    require(cache.is_relative_to(dest / "offline_only") and cpu.digest(cache) == sha(data),
            "Cache escaped/changed")
    del raw
    scores = {}
    with (dest / "calls.jsonl").open("xb") as stream:
        def evaluate(poses, direction, key):
            values = probe(data, poses)
            contract.close(values, values)
            stream.write(canonical(dict(token=token, direction=direction,
                                        absolute_id=key, metrics=values)) + b"\n")
            stream.flush()
            return values
        scores["baseline"] = evaluate(pool["final_traj"], "baseline", pool["baseline_id"])
        for direction, order in (("forward", range(256)), ("reverse", range(255, -1, -1))):
            scores[direction] = {str(pool["candidate_ids"][i]):
                                 evaluate(pool["trajectories"][i], direction, pool["candidate_ids"][i])
                                 for i in order}
        scores["baseline_repeat"] = evaluate(pool["final_traj"], "baseline_repeat", pool["baseline_id"])
    result = validate_scores(pool, scores)
    contract.save(dest / "export.json", pool)
    contract.save(dest / "scores.json", scores)
    contract.save(dest / "episode.json", dict(
        pool, **result, scope=cpu.SCOPE, query_authorized=False, **row,
        log_sha256=pin, protocol_id=cpu.PROTOCOL, cache_path=cache.relative_to(dest).as_posix(),
        cache_sha256=sha(data), model_id=model_id,
        elapsed_s=time.monotonic()-tick, timings=timing, worker=usage()))
    return verify_score(dest, episode, pool, pin, model_id)


def verify_score(dest, request, pool, log_pin, model_id):
    p, h = request["point"], request["history"]
    require(contract.read_json(cpu.regular(dest / "export.json")) == pool, "Saved plans changed")
    validate_pool(pool, p["token"])
    scores = contract.read_json(cpu.regular(dest / "scores.json"))
    result = validate_scores(pool, scores)
    e = contract.read_json(cpu.regular(dest / "episode.json"))
    require(all(e[k] == v for k, v in dict(pool, **result).items()), "Saved scores/regret changed")
    require(e["token"] == p["token"] and e["log_name"] == p["log"]
            and e["session_id"] == h["session_id"] and e["timestamp_us"] == p["time_us"]
            and e["map_name"] == p["cell"].split("/")[0] and e["log_sha256"] == log_pin
            and e["protocol_id"] == cpu.PROTOCOL and e["scope"] == cpu.SCOPE
            and e["query_authorized"] is False and e["model_id"] == model_id,
            "Saved episode provenance changed")
    name = cpu.relative(e["cache_path"])
    require(name.parts[0] == "offline_only"
            and cpu.digest(dest / name) == e["cache_sha256"], "Saved cache changed")
    require({f for f in (dest / "offline_only").rglob("*") if f.is_file()} == {dest / name},
            "Extra cache")
    calls = [json.loads(line, object_pairs_hook=unique)
             for line in cpu.regular(dest / "calls.jsonl").read_bytes().splitlines()]
    require(len(calls) == 514 and calls == calls_expected(pool, scores), "Call order/count/metrics changed")
    return dict(token=p["token"], unique_pairs=256, calls=514,
                oracle=result["oracle"], constrained_oracle=result["constrained_oracle"],
                max_repeat_delta=result["max_repeat_delta"], worker=e["worker"],
                elapsed_s=e["elapsed_s"], timings=e["timings"])
