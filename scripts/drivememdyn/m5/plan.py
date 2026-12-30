"""M5: freeze the old-bank Current edges and role boundaries, before any scoring."""
from collections import Counter, defaultdict
import math
from pathlib import Path

from scripts.drivememdyn.h2 import e10, old
from scripts.drivememdyn.h2.e10 import read, require
from scripts.drivememdyn.h3 import selector as h3
from scripts.drivememdyn.mvp import replay, selector


A8 = {"1a5fbad9ec9a52b9", "23d78015952f5f06", "76176a7828aa5c3c", "c58059782d1b5565"}
A8_FLAGS = {"teacher_input_parity", "teacher_final_traj_parity"}
FIELDS = {"token", "candidate_ids", "selected_local", "baseline_id", "trajectories",
          "selection_scores", "logits", "final_traj", "use_imi"}
NATIVE = {"pilot": "a9-pilot-bank.wnRW5Ge4", "remaining": "a9-bulk-bank.pE7ITAXw"}


def export_ref(row):
    """Keep only the inference export, not the episode, scores or selection labels."""
    origin, token, files = row["origin"], row["token"], row["files"]
    require((token in A8) == (origin == "a8"), "A8 assignment")
    if origin == "a8":
        ref = files["export"]
        expected = old.PACK / "a8_reference" / "exports" / (token + ".json")
    else:
        require(origin in NATIVE, "Unknown A9 origin")
        ref = files["infer/export.json"]
        require(ref["sha256"] == files["score/export.json"]["sha256"], "A9 export copies")
        attempt = Path(ref["path"]).parent.name
        require(attempt not in ("", ".", ".."), "Invalid inference attempt")
        expected = e10.RUNTIME / NATIVE[origin] / "attempts" / "infer" / token / attempt / "export.json"
    require(ref["path"] == str(expected), "Wrong export path")
    return dict(path=str(expected), sha256=e10.sha(ref["sha256"]))


def _numeric_array(x, shape):
    """Validate JSON before coercion: False must not match a coordinate of 0."""
    if not shape:
        return type(x) in (float, int) and math.isfinite(x)
    return (isinstance(x, list) and len(x) == shape[0]
            and all(_numeric_array(v, shape[1:]) for v in x))


def load_export(ep):
    """One pinned archive at a time. Never reinterpret A8 local positions as IDs."""
    ref = ep["export"]
    data = read(Path(ref["path"]), ref["sha256"])
    extra = A8_FLAGS if ep["origin"] == "a8" else set()
    require(set(data) == FIELDS | extra and all(data[k] is True for k in extra)
            and data["token"] == ep["token"] and data["use_imi"] is True, "Export provenance")
    # parity.compare expects only model fields. Do not edit the on-disk A8 file.
    pool = {k: v for k, v in data.items() if k in FIELDS}
    selector.view(pool)
    paths = pool["trajectories"]
    require(_numeric_array(paths, (256, 40, 3)) and _numeric_array(pool["final_traj"], (40, 3))
            and paths[pool["selected_local"]] == pool["final_traj"], "Archive trajectories")
    heads = pool["logits"]
    require(set(heads) == {*h3.HEADS, "imi"} and all(
        _numeric_array(v, (256,)) for v in heads.values()), "Archive heads")
    return pool


def schedule(centers, rows, pools):
    """Use exactly rank 1, including A8 in either role. No replacement or backfill."""
    n = len(centers)
    require(n == len(rows) == len(pools) == len({c["token"] for c in centers}) > 0,
            "Missing/duplicate centers")
    episodes, first, groups = [], [], defaultdict(list)
    for i, (q, row, pool) in enumerate(zip(centers, rows, pools)):
        require(q["token"] == row["token"] and q["command"] == row["command"], "A9.7 order")
        require(pool and type(pool[0]) is int and 0 <= pool[0] < n, "Missing first donor")
        j = pool[0]
        d = centers[j]
        require(q["prefix"] != d["prefix"] and q["command"] == d["command"], "Ineligible donor")
        first.append(j)
        groups[q["prefix"]].append(i)
        episodes.append(dict(center_row=i, token=q["token"], command=q["command"],
                             prefix=q["prefix"], origin=row["origin"], export=export_ref(row)))
    folds = []
    for prefix, test in sorted(groups.items()):
        # This is the entire score-read allowlist for this fold, not a global donor cache.
        donors = sorted({first[i] for i in test})
        require(not set(test).intersection(donors), "Held-out prefix leak")
        folds.append(dict(prefix=prefix, test_rows=test, donor_rows=donors))
    return dict(episodes=episodes, first=first, folds=folds)


def build():
    """Metadata only. Old sealed readers validate H1 identity and every full permutation."""
    pins = {k: replay.PINS[k] for k in ("h1", "current", "a97", "index")}
    _, meta, _ = e10.cache(e10.RUNTIME / e10.OLD[0], pins["h1"], "old")
    centers = meta["centers"]
    # old.rankings checks only identity in mixed centers.jsonl; order comes from pinned arrays.
    require(pins["current"] == old.RANK_PIN, "Current pin")
    plan = schedule(centers, replay.catalog(), old.rankings(centers))
    episodes = plan["episodes"]
    require(len(episodes) == 1180 and len(plan["folds"]) == 29
            and Counter(e["origin"] for e in episodes) == {"a8": 4, "pilot": 12, "remaining": 1164},
            "Old bank population")
    pilot = read(replay.PLAN, replay.PINS["plan"])
    require(pilot["pairs"] == [[0, 1], [2, 3]] and len(pilot["episodes"]) == 4
            and all(pilot[k + "_sha256"] == pin for k, pin in pins.items()), "B1 sources")
    for e in pilot["episodes"]:
        ep = episodes[e["center_row"]]
        require(all(ep[k] == e[k] for k in ep), "B1 episode drift")
    for a, b in pilot["pairs"]:
        q, d = (pilot["episodes"][k]["center_row"] for k in (a, b))
        require(plan["first"][q] == d, "B1 pair drift")
    return dict(plan, sources=dict(pins, plan=replay.PINS["plan"]))
