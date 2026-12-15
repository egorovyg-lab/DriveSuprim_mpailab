"""Fail-closed, dependency-free contracts for the four-episode A8 engineering smoke."""
import json
import math
import re
from pathlib import Path

from catalog_tables import canonical, require, sha, unique


ENVIRONMENT_SHA = "d27ed9857dca9d52d61b89e4c6c65f85a927f6fd97792e3a84d842b3c2a19e7d"
PREFLIGHT = "dataastra-a8-preflight.aze5ff20"
TOKENS = {"23d78015952f5f06", "c58059782d1b5565", "1a5fbad9ec9a52b9",
          "76176a7828aa5c3c"}
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
           "lane_keeping", "history_comfort", "pdm_score")
SAFETY = METRICS[:4] + ("time_to_collision_within_bound",)
REPEAT_ATOL = 1e-8
MIN_FREE_MIB = 7500


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def save(path, value):
    raw = canonical(value) + b"\n"
    with Path(path).open("xb") as stream:
        stream.write(raw)
    require(read_json(path) == value, "JSON roundtrip changed: " + str(path))
    return sha(raw)


def gpu_identity(devices, processes, expected=None):
    """Parse unfiltered host nvidia-smi CSV; never select a fallback device."""
    rows = [line.split(",") for line in devices.splitlines() if line.strip()]
    rows = [[x.strip() for x in row] for row in rows]
    zero = [r for r in rows if r[0] == "0"]
    require(len(zero) == 1 and len(zero[0]) == 5, "Missing/ambiguous physical GPU0")
    index, uuid, name, total, free = zero[0]
    require(re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid) is not None, "Invalid GPU UUID")
    require(name == "NVIDIA GeForce GTX 1080" or name == "GeForce GTX 1080",
            "GPU0 is not GTX1080")
    # Driver-reserved memory can make the reported total slightly below 8192 MiB.
    require(8000 <= int(total) <= 8192 and int(free) >= MIN_FREE_MIB, "GPU0 memory gate")
    require(expected is None or uuid == expected, "Physical GPU0 UUID changed")
    for line in processes.splitlines():
        if line.strip():
            fields = [x.strip() for x in line.split(",")]
            require(len(fields) == 2, "Unrecognized compute-process report")
            require(fields[0] != uuid, "GPU0 has a compute process")
    return dict(index=0, uuid=uuid, name=name, total_mib=int(total), free_mib=int(free),
                compute_processes=processes.splitlines())


def metrics(values):
    require(set(values) == set(METRICS), "Expected exactly nine PDM metrics")
    require(all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1
                for v in values.values()), "Nonfinite or out-of-range PDM metric")
    return values


def close(left, right):
    metrics(left)
    metrics(right)
    delta = max(abs(left[k] - right[k]) for k in METRICS)
    require(delta <= REPEAT_ATOL, "PDM repeat/baseline mismatch: " + str(delta))
    return delta


def pool_check(pool, token):
    require(pool["token"] == token and token in TOKENS, "Unexpected episode token")
    ids, plans = pool["candidate_ids"], pool["trajectories"]
    require(len(ids) == len(set(ids)) == len(plans) == 256
            and all(type(i) is int and 0 <= i < 8192 for i in ids), "Invalid absolute IDs")
    require(all(len(p) == 40 and all(len(x) == 3 and all(
        type(v) in (float, int) and math.isfinite(v) for v in x) for x in p) for p in plans),
        "Expected finite [256,40,3] plans")
    selected = pool["selected_local"]
    require(type(selected) is int and 0 <= selected < 256 and ids[selected] == pool["baseline_id"],
            "Invalid baseline ID")
    require(len(pool["selection_scores"]) == 256
            and all(math.isfinite(x) for x in pool["selection_scores"]), "Invalid selection scores")
    require(max(range(256), key=lambda i: pool["selection_scores"][i]) == selected,
            "Selection argmax changed")
    require(pool["final_traj"] == plans[selected], "final_traj/selected ID mismatch")


def assemble(pool, forward, reverse, baseline):
    """Join by absolute ID, not callback rank; safety is engineering-only, atol=0."""
    pool_check(pool, pool["token"])
    ids = pool["candidate_ids"]
    require(set(forward) == set(reverse) == set(ids), "Incomplete/extra candidate scores")
    maximum = max(close(forward[i], reverse[i]) for i in ids)
    close(baseline, forward[pool["baseline_id"]])
    rows = [metrics(forward[i]) for i in ids]
    base = pool["selected_local"]
    allowed = [all(r[k] >= rows[base][k] for k in SAFETY) for r in rows]
    require(allowed[base], "Baseline not admissible")

    def oracle(indices):
        i = max(indices, key=lambda j: (rows[j]["pdm_score"], j == base))
        return dict(candidate_id=ids[i], regret=rows[i]["pdm_score"] - rows[base]["pdm_score"])

    unrestricted = oracle(range(256))
    constrained = oracle(i for i, ok in enumerate(allowed) if ok)
    require(0 <= constrained["regret"] <= unrestricted["regret"], "Invalid regret ordering")
    return dict(offline=rows, admissible=allowed, oracle=unrestricted,
                constrained_oracle=constrained, baseline_metrics=metrics(baseline),
                max_repeat_delta=maximum, safety=list(SAFETY), safety_atol=0,
                repeat_atol=REPEAT_ATOL)


def verify_episode(episode, pool, forward, reverse, baseline):
    for key, value in pool.items():
        require(episode[key] == value, "Saved export changed: " + key)
    result = assemble(pool, forward, reverse, baseline)
    require(all(episode[k] == v for k, v in result.items()), "Saved scores/regret changed")
    require(episode["scope"] == "engineering_smoke_not_scientific_protocol"
            and episode["query_authorized"] is False, "Invalid scope")
    return result
