"""A9.1: read-only host audit. No Docker, GPU, archive extraction or new scoring."""
import json
import os
import socket
import sys
from collections import Counter
from pathlib import Path

import a8_run as a8
from a8_contract import TOKENS, close, read_json, verify_episode
from catalog_run import git
from catalog_tables import canonical, require, sha, unique


PILOT = a8.BASE / "dataastra-a8.zg1izskh"
MARKER = "e2b87280c559b81a8d6234f08c01a5d4fda6df6aec8840e7cce76015f5c20bf7"
REVISION = "b43b160b23c0103e6b2bec7f5dda30c2ef4d70ce"


def audit_pilot(root, marker):
    require(root.resolve(strict=True) == root, "Unexpected pilot root")
    raw = (root / "verified.json").read_bytes()
    require(sha(raw) == marker, "A8 verified.json changed")
    report = json.loads(raw, object_pairs_hook=unique)
    require(report["query_authorized"] is False and report["unique_links"] == 1024
            and report["selection_sha256"] == a8.pre.SELECTION
            and report["environment_sha256"] == a8.ENVIRONMENT_SHA
            and set(report["summary"]) == TOKENS, "Unexpected A8 scope")
    pins = report["artifacts"]
    for name, pin in pins.items():
        path = root / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and path.resolve(strict=True) == path and a8.pre.digest(path) == pin,
                "A8 artifact changed: " + name)

    def saved(name):
        require(name in pins, "Unverified A8 artifact: " + name)
        return read_json(root / name)

    execution = saved("execution.json")
    require(execution["revision"] == REVISION and execution["dirty"] is False
            and execution["exit_status"] == 0, "Unexpected A8 execution")
    completed = saved("score_complete.json")
    require(completed["calls"] == 2056 and completed["episodes"] == 4 and completed["links"] == 1024
            and completed["protocol_id"] == pins["protocol.json"], "Incomplete A8 scoring")
    sizes, seconds = [], []
    for token in sorted(TOKENS):
        names = [f"{folder}/{token}.json" for folder in ("exports", "scores", "episodes")]
        pool, scores, episode = map(saved, names)
        cache = Path(episode["cache_path"]).relative_to("/workspace/exp_v2", root.name).as_posix()
        require(pool["token"] == token and episode["cache_sha256"] == pins[cache]
                and episode["model_id"] == pins["inference.json"]
                and episode["protocol_id"] == pins["protocol.json"], "A8 identity changed")
        close(scores["baseline"], scores["baseline_repeat"])
        verify_episode(episode, pool, {int(k): v for k, v in scores["forward"].items()},
                       {int(k): v for k, v in scores["reverse"].items()}, scores["baseline"])
        sizes.append(sum((root / p).stat().st_size for p in names + [cache]))
        seconds.append(episode["elapsed_s"])
    return dict(artifacts=len(pins), protocol_sha256=pins["protocol.json"],
                episode_payload_bytes=sizes, episode_score_seconds=seconds,
                score_phase_seconds=execution["score"]["elapsed_s"])


def inventory(inputs, request):
    pool = request["selection"]["pool"]
    pending = sorted(set(pool) - TOKENS)
    require(len(pool) == len(set(pool)) == 1180 and len(pending) == 1176, "Unexpected pool")

    def rows(name, key):
        path = Path.home() / "dataastra-a7.pglltlnu" / (name + ".jsonl")
        raw = path.read_bytes()
        require(sha(raw) == request["a7_pins"][str(path)], "Changed A7 table: " + name)
        values = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        index = {r[key]: r for r in values}
        require(len(index) == len(values), "Duplicate keys: " + name)
        return index

    histories = rows("bank_history", "token")
    frames = rows("bank_frames", "token")
    cameras = rows("bank_cameras", "path")
    used = set()
    for token in pending:
        history = histories[token]
        ids = history["frame_ids"]
        require(len(ids) == len(set(ids)) == 11 and ids[-1] == token
                and history["session_id"] == inputs["points"][token]["prefix"], "Invalid history")
        used.update(ids)
    paths = {p for t in used for p in frames[t]["camera_paths"]}
    require(len(paths) == 3 * len(used), "Unexpected camera count")
    points = [inputs["points"][t] for t in pending]
    return dict(pending=len(pending), pending_sha256=sha(canonical(pending)),
                cells=dict(Counter(p["cell"] for p in points)),
                groups=len({p["prefix"] for p in points}), logs=len({p["log"] for p in points}),
                unique_frames=len(used), unique_photos=len(paths),
                archives=len({cameras[p]["archive"] for p in paths}),
                photo_bytes=sum(cameras[p]["size"] for p in paths))


def main():
    require(len(sys.argv) == 1 and socket.gethostname().split(".")[0] == "astra"
            and git("branch", "--show-current") == "DriveMemDyn-DataAstra"
            and not git("status", "--porcelain"), "Expected clean Astra checkout, no arguments")
    revision = git("rev-parse", "HEAD")
    inputs, request = a8.frozen_inputs()
    pilot = audit_pilot(PILOT, MARKER)
    todo = inventory(inputs, request)
    fs = os.statvfs(a8.BASE)
    n = todo["pending"]
    require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"), "Checkout changed")
    print(json.dumps(dict(revision=revision, a8=pilot, remaining=todo,
                          available_bytes=fs.f_bavail * fs.f_frsize, available_inodes=fs.f_favail,
                          payload_plus_photos_at_pilot_max_bytes=todo["photo_bytes"] +
                          n * max(pilot["episode_payload_bytes"]),
                          linear_score_hours=n * pilot["score_phase_seconds"] / 4 / 3600),
                     sort_keys=True, indent=2))
    print("A9.1 INVENTORY PASS (read-only; no capacity or execution authorization)")


if __name__ == "__main__":
    main()
