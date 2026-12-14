"""A2: read trusted NAVSIM trainval pickles one at a time. YAML on stdin, JSON on stdout."""
import hashlib
import json
import math
import pickle
import re
import sys
from collections import Counter
from numbers import Integral
from pathlib import Path

import yaml


ROOT = Path("/workspace/exp_v2/drivemem_data/navsim_logs/trainval")
HISTORY = (2, 5, 10, 15, 20, 30)
COMMANDS = ("left", "forward", "right", "unknown")


def vector(value, n):
    try:
        if len(value) == n:
            result = tuple(map(float, value))
            if all(map(math.isfinite, result)):
                return result
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def duration_ok(t, start, end, seconds):
    return abs(t[end] - t[start] - seconds * 1_000_000) <= 100_000


def inspect_log(path, tokens, seen, observer=None):
    with path.open("rb") as stream:
        frames = pickle.load(stream)
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path.name}: expected nonempty list")
    counts = Counter(frames=len(frames))
    maps = Counter()
    timestamps, valid, poses, selected = [], [], [], []
    local = set()
    for i, f in enumerate(frames):
        if f.get("log_name") != path.stem:
            counts["log_name_mismatch"] += 1
        maps[str(f.get("map_location") or "missing")] += 1
        token = f.get("token")
        known = isinstance(token, str) and bool(token)
        if not known:
            counts["missing_token"] += 1
        elif token in local:
            counts["repeat_within_log"] += 1
        else:
            local.add(token)
            if token in seen:
                counts["repeat_across_logs"] += 1
        # Match the checked navtrain SceneFilter, not an assertion of scorer readiness.
        eligible = (known and token in tokens and i >= 3 and i + 10 < len(frames)
                    and len(f.get("roadblock_ids", [])) > 0)
        selected.append(eligible)
        counts["navtrain_positions"] += int(eligible)
        time = f.get("timestamp")
        time = int(time) if isinstance(time, Integral) and not isinstance(time, bool) else None
        timestamps.append(time)
        if time is None:
            counts["missing_time"] += 1
        state = vector(f.get("ego_dynamic_state"), 4)
        command = vector(f.get("driving_command"), 4)
        onehot = command is not None and command.count(1) == 1 and command.count(0) == 3
        if onehot:
            counts["command_" + COMMANDS[command.index(1)]] += 1
        else:
            counts["bad_command"] += 1
        if state is None:
            counts["bad_state"] += 1
        else:
            speed = math.hypot(*state[:2])
            counts["state_frames"] += 1
            counts["speed_sum_mps"] += speed
            counts["accel_norm_sum_mps2"] += math.hypot(*state[2:])
            counts["speed_below_0.5_mps"] += int(speed < 0.5)
        valid.append(state is not None and onehot)
        pose = (vector(f.get("ego2global_translation"), 3) is not None
                and vector(f.get("ego2global_rotation"), 4) is not None)
        poses.append(pose)
        if not pose:
            counts["bad_pose"] += 1
    seen.update(local)

    t = timestamps
    # Prefix sums of broken edges permit O(1) interval checks without reordering frames.
    breaks = [0]
    for a, b in zip(t, t[1:]):
        dt = None if a is None or b is None else b - a
        good = dt is not None and 450_000 <= dt <= 550_000
        breaks.append(breaks[-1] + int(not good))
        if good:
            counts["continuous_us"] += dt
        elif dt is None:
            counts["unknown_intervals"] += 1
        elif dt <= 0:
            counts["nonpositive_intervals"] += 1
        else:
            counts["off_grid_intervals"] += 1

    for i, seconds, future in windows(t, breaks, valid, poses):
        counts[f"history_{seconds}s"] += 1
        if future:
            counts[f"plus4_{seconds}s"] += 1
            if selected[i]:
                counts[f"navtrain_plus4_{seconds}s"] += 1
    row = {"counts": counts, "map_frames": maps,
           "prefix": re.sub(r"_\d+_\d+$", "", path.stem),
           "first_us": t[0], "last_us": t[-1]}
    if observer is not None:
        observer(path.stem, row, frames, t, breaks, valid, poses, selected)
    return row


def windows(t, breaks, valid, poses):
    """Yield decision index, history seconds and pose availability, within one log."""
    run = 0
    for i, ok in enumerate(valid):
        if i and breaks[i] != breaks[i-1]:
            run = 0
        run = run + 1 if ok else 0
        future = (i + 8 < len(t) and breaks[i+8] == breaks[i]
                  and duration_ok(t, i, i+8, 4) and all(poses[i:i+9]))
        for seconds in HISTORY:
            start = i - 2 * seconds
            if run <= 2 * seconds or not duration_ok(t, start, i, seconds):
                continue
            yield i, seconds, future


def audit(root, raw, observer=None):
    cfg = yaml.safe_load(raw)
    if [cfg[k] for k in ("num_history_frames", "num_future_frames", "frame_interval",
                         "has_route", "max_scenes")] != [4, 10, 1, True, None]:
        raise ValueError("Unexpected navtrain filter")
    expected, tokens = set(cfg["log_names"]), set(cfg["tokens"])
    files = {p.stem: p for p in root.glob("*.pkl") if p.is_file()}
    names = sorted(expected.intersection(files))
    if not names or not tokens:
        raise ValueError("No matching logs or no configured tokens")
    seen, logs = set(), {}
    totals, maps = Counter(), Counter()
    for n, name in enumerate(names, 1):
        if n == 1 or n % 25 == 0 or n == len(names):
            print(f"Metadata {n}/{len(names)} {name}", file=sys.stderr, flush=True)
        try:
            row = inspect_log(files[name], tokens, seen, observer)
        except Exception as exc:
            raise RuntimeError(f"Cannot audit {name}") from exc
        logs[name] = row
        totals.update(row["counts"])
        maps.update(row["map_frames"])
    size = totals["state_frames"]
    summary = {
        "expected": len(expected), "found": len(files), "audited": len(logs),
        "missing": len(expected - files.keys()), "extra": len(files.keys() - expected),
        "prefixes_not_independent_sessions": len({r["prefix"] for r in logs.values()}),
        "configured_tokens": len(tokens), "missing_tokens": len(tokens - seen),
        "unique_tokens": len(seen), "map_frames": maps,
        "continuous_log_hours": totals["continuous_us"] / 3_600_000_000,
        "mean_speed_mps": totals["speed_sum_mps"] / size if size else None,
        "mean_accel_norm_mps2": totals["accel_norm_sum_mps2"] / size if size else None,
        "totals": totals,
        "windows": {str(s): [totals[f"history_{s}s"], totals[f"plus4_{s}s"],
                              totals[f"navtrain_plus4_{s}s"],
                              sum(r["counts"][f"navtrain_plus4_{s}s"] > 0 for r in logs.values())]
                    for s in HISTORY},
        "columns": ["history", "history_plus4", "navtrain_plus4", "logs_navtrain_plus4"],
    }
    return {"schema": "astra-metadata-v1", "navtrain_sha256": hashlib.sha256(raw).hexdigest(),
            "missing_logs": sorted(expected - files.keys()), "extra_logs": sorted(files.keys() - expected),
            "summary": summary, "logs": logs}


if __name__ == "__main__":
    report = audit(ROOT, sys.stdin.buffer.read())
    json.dump(report, sys.stdout, sort_keys=True, allow_nan=False)
    print(json.dumps(report["summary"], indent=2, sort_keys=True), file=sys.stderr)
