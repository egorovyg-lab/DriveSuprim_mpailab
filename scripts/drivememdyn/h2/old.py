"""Pinned old-only preparation. No E5 loader, inference, traffic or scorer."""
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path
import pickle

import numpy as np

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require, unique


RANK = RUNTIME / "h1-rank-audit-367493.Kyh8bfro"
RANK_PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
PACK = s1.ROOT / "dataastra-a9-pack.d9c6gsv0"
PACK_MARKER = "8614090a0e777e467828d3b3bbd03be3777cf61f14cc7886b01ac779d6364fd1"
PACK_INDEX = "89fae09cadb6c9c0dafd14fc365ca306a97c0dc77c1e335d04fed7cb3beb99dd"


def rankings(centers, root=RANK):
    """Validate the frozen Current permutation, not a fresh similarity fit."""
    m = read(root / "verified.json", RANK_PIN)
    require(m["status"] == "PASS" and m["query_authorized"] is False
            and m["schema"] == "h1.1-full-ranking-descriptive-v1", "H1.1 seal")

    def payload(name):
        return pinned_bytes(root / name, m["artifacts"][name])

    def identity(r):
        return r["token"], r["prefix"], r["command"]

    # centers.jsonl also contains old outcomes. Never pass those to selection.
    rows = [json.loads(line, object_pairs_hook=unique)
            for line in payload("centers.jsonl").splitlines()]
    require(len(rows) == len(centers) == 1180 and all(
        r["center_index"] == i and identity(r) == identity(centers[i])
        for i, r in enumerate(rows)), "H1.1 center order")
    offsets, donors = [np.load(BytesIO(payload("full-current-" + key + ".npy")),
                               allow_pickle=False) for key in ("offsets", "donors")]
    require(offsets.dtype == donors.dtype == np.int64 and offsets.shape == (1181,)
            and donors.shape == (638204,) and offsets[0] == 0 and offsets[-1] == len(donors),
            "H1.1 full Current layout")
    result = []
    for i, c in enumerate(centers):
        lo, hi = int(offsets[i]), int(offsets[i+1])
        expected = {j for j, d in enumerate(centers)
                    if d["command"] == c["command"] and d["prefix"] != c["prefix"]}
        pool = donors[lo:hi].tolist()
        require(0 <= lo < hi <= len(donors) and len(pool) == len(expected)
                and set(pool) == expected, "LOPO pool incomplete or leaked")
        result.append(pool)
    return result


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def unpack(row, center, episode, vocabulary):
    """Split the decision view, offline outcomes and donor tie set explicitly."""
    ids, b = episode["candidate_ids"], episode["selected_local"]
    scores, paths, offline = (episode[k] for k in ("selection_scores", "trajectories", "offline"))
    require(episode["query_authorized"] is False
            and center["token"] == episode["token"] == row["token"]
            and center["prefix"] == episode["session_id"] == episode["log_name"].rsplit("_", 2)[0]
            and center["command"] == row["command"] and episode["map_name"] == row["map"],
            "Old episode identity")
    require(ids == row["absolute_ids"] and all(type(k) is int and 0 <= k < 8192 for k in ids)
            and len(ids) == len(set(ids)) == len(scores) == len(paths) == len(offline) == 256
            and all(map(finite, scores)), "Candidate IDs or model scores")
    order = sorted(range(256), key=scores.__getitem__, reverse=True)
    require(type(b) is int and b == order[0] and ids[b] == episode["baseline_id"]
            and paths[b] == episode["final_traj"], "Invalid baseline")
    for key, path in zip(ids, paths):
        if key not in vocabulary:
            require(len(path) == 40 and all(len(p) == 3 and all(map(finite, p)) for p in path),
                    "Invalid candidate trajectory")
            vocabulary[key] = path
        require(vocabulary[key] == path, "Same absolute ID, different geometry")
    require(all(finite(m[k]) and 0 <= m[k] <= 1
                for m in offline for k in s1.SAFETY + ("pdm_score",)), "Invalid offline score")
    q = [m["pdm_score"] for m in offline]
    best = max(q)
    ties = [key for key, value in zip(ids, q) if value == best]
    gain = best - q[b]
    require(row["baseline"] == q[b] and row["oracle"] == best and row["R"] == gain
            and episode["oracle"] == dict(candidate_id=ids[b] if not gain else ties[0],
                                          regret=gain), "B identity or regret")
    # Empty = no intervention, even when the baseline ties with other maxima.
    view = dict(baseline=ids[b], ranks={ids[j]: n for n, j in enumerate(order, 1)})
    return view, dict(zip(ids, offline)), ties if gain > 0 else []


def local_xy(positions, yaw):
    """Same initial rear-axle XY convention as Scene.get_future_trajectory."""
    require(len(positions) == 9 and math.isfinite(yaw), "Driver horizon or heading")
    x0, y0 = positions[0]
    c, s = math.cos(yaw), math.sin(yaw)
    result = [((x-x0)*c + (y-y0)*s, (y-y0)*c - (x-x0)*s) for x, y in positions[1:]]
    require(all(math.isfinite(v) for p in result for v in p), "Driver XY")
    return result


def demonstration(frames, token, log, timestamp, city):
    """Eight nominal 2 Hz ego samples; do not extract participants or scorer data."""
    from pyquaternion import Quaternion

    indices = [i for i, f in enumerate(frames) if f["token"] == token]
    require(len(indices) == 1, "Driver token")
    i = indices[0]
    window = frames[i:i+9]
    require(len(window) == 9 and all(f["log_name"] == log and f["map_location"] == city
                                    for f in window), "Driver log or horizon")
    times = [int(f["timestamp"]) for f in window]
    require(times[0] == timestamp and all(450000 <= b-a <= 550000
            for a, b in zip(times, times[1:])), "Driver time alignment")
    quat = [float(v) for v in window[0]["ego2global_rotation"]]
    require(len(quat) == 4 and all(map(finite, quat)) and math.hypot(*quat) > 0,
            "Driver quaternion")
    yaw = Quaternion(*quat).yaw_pitch_roll[0]
    xy = [tuple(float(v) for v in f["ego2global_translation"][:2]) for f in window]
    return local_xy(xy, yaw)


def d1(ties, vocab, demo):
    require(len(demo) == 8 and len(ties) > 1, "D1 requires a complete demonstration and tie")

    def distance(key):
        xy = vocab[key][4::5]
        require(len(xy) == 8, "Teacher horizon")
        return math.fsum(math.dist(p[:2], h) for p, h in zip(xy, demo)) / 8

    return min(ties, key=lambda key: (distance(key), key))


def resolve_drivers(requests, vocab, targets):
    """Trust only the intersection of two external pin chains, before unpickling."""
    seal = read(PACK / "verified.json", PACK_MARKER)
    require(seal["status"] == "PASS" and seal["query_authorized"] is False
            and seal["index_sha256"] == PACK_INDEX, "A9 package seal")
    files = read(PACK / "index.json", PACK_INDEX)["files"]
    require(len(files) == seal["files"] == 29044, "A9 package size")
    for log, cases in sorted(requests.items()):
        name = "offline_only/trainval/" + log + ".pkl"
        ref = files[name]
        require(all(case["log_sha256"] == ref["sha256"] for case in cases),
                "A9.7 donor log pin")
        frames = pickle.loads(pinned_bytes(PACK / name, ref["sha256"], ref["size"]))
        for case in cases:
            xy = demonstration(frames, case["token"], log, case["timestamp_us"], case["map_name"])
            targets[case["row"]] = d1(case["ties"], vocab, xy)
        del frames


def prepare(centers, with_driver):
    rows = s1.bank(s1.SOURCE / "verified.json", s1.SOURCE / "index.json")
    require(len(centers) == len(rows) == 1180, "Old population")
    views, outcomes, b, vocab = [], [], [], {}
    requests = defaultdict(list)
    for i, (row, center) in enumerate(zip(rows, centers)):
        require(center["score_ref"]["row"] == i and center["score_ref"]["sha256"] == s1.INDEX,
                "A9.7 catalog order")
        ref = row["files"]["episode" if row["origin"] == "a8" else "score/episode.json"]
        path = Path(ref["path"])
        require(s1.ROOT in path.parents, "Unexpected A9 episode path")
        episode = read(path, ref["sha256"])
        view, metrics, ties = unpack(row, center, episode, vocab)
        views.append(view)
        outcomes.append(metrics)
        b.append(ties[0] if ties else None)
        if len(ties) > 1:
            requests[episode["log_name"]].append(dict(row=i, ties=ties, **{
                k: episode[k] for k in ("token", "timestamp_us", "map_name", "log_sha256")}))
    n_tied = sum(map(len, requests.values()))
    require(sum(key is not None for key in b) == 623 and n_tied == 211, "S1 support mismatch")
    targets = {"B": b}
    audit = dict(positive=623, positive_with_ties=n_tied, driver_cases_read=0)
    if with_driver:
        targets["D1"] = b.copy()
        resolve_drivers(requests, vocab, targets["D1"])
        audit.update(driver_cases_read=n_tied, driver_logs=len(requests),
                     d1_changed=sum(x != y for x, y in zip(b, targets["D1"])),
                     package_index=PACK_INDEX, package_marker=PACK_MARKER)
    return views, outcomes, targets, vocab, audit
