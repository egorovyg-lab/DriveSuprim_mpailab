"""A6: read-only historical role and interval audit. No outcome files or bank admission."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


ROOT = Path("/auto/ws/diffusiondrive_workspace/exp_v2/drivemem_memory")
NAVTEST = Path("navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
SPLITS = {
    "budget20gb_v1": "836265a5fefe5f33116efb6a83ff5eab118674dfaeaf23d29781b06e7c2a9d75",
    "mf_new4_shard174_v1": "5abc01fe160bb097ebb7725e8abd9f15042967764f8cbc7ac0956d3ff13c4c57",
    "navsim-straight-fresh-v1": "7da7aa2c09222003137183840d054ffae79ed5bba68ca308ee31c1c1128dc899",
    "pilot_v1": "00b88133cd5f3b15e691835bd0699fc34d66a071798c8999458b8d0dfb520e34",
    "selector_collection_v2": "40c7bdf029d9fff1957e2b48c817e59bde8ebc889b0758b86edfca6e550cf135",
    "selector_collection_v3_30gb": "6d3075c23e923b2f4a2efa18f2ad31098dd08df8c8b4d99b8da6374b7994a878",
    "validation_cached4_v1": "ca53f6279addadfc0bb6f788f03a6c0ab4472697673fe60e9d837cf6f97f1688",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, hashes, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    check(expected is None or digest == expected, f"Changed input: {path} {digest}")
    hashes[str(path)] = digest
    return data


def prefix(log):
    match = re.fullmatch(r"(.+_veh-[^_]+)_\d+_\d+", log)
    check(match, f"Invalid session name: {log}")
    return match.group(1)


def historical(obj, points):
    roles, allocated = {}, {}
    for role, sessions in obj.get("allocation", {}).items():
        for sid in sessions:
            check(sid not in allocated, f"Duplicate allocation: {sid}")
            allocated[sid] = role
    seen = set()
    for r in obj["records"]:
        sid, role, token = r["session_id"], r["role"], r["token"]
        check(token not in seen and sid == prefix(r["log_name"]), f"Invalid record: {token}")
        seen.add(token)
        check(roles.setdefault(sid, role) == role, f"Mixed roles within manifest: {sid}")
        if "allocation" in obj:
            check(allocated.get(sid) == role, f"Allocation mismatch: {sid}")
        if token in points:
            p = points[token]
            check((p["prefix"], p["log"], p["time_us"], p["cell"].split("/")[0]) ==
                  (sid, r["log_name"], r["timestamp_us"], r["map_name"]), f"A4 mismatch: {token}")
    return {**allocated, **roles}


def intervals(logs):
    """Same-vehicle temporal overlaps between different prefixes, including non-A4 logs."""
    vehicles = defaultdict(list)
    for log, row in logs.items():
        sid = prefix(log)
        start, end = row["first_us"], row["last_us"]
        check(sid == row["prefix"] and start is not None and end is not None and start <= end,
              f"Invalid A2 interval: {log}")
        vehicles[sid.rsplit("_veh-", 1)[1]].append((start, end, sid))
    return sorted({tuple(sorted((a, b))) for spans in vehicles.values()
                   for (x, y, a), (u, v, b) in combinations(spans, 2)
                   if a != b and max(x, u) <= min(y, v)})


def bucket(roles, flags):
    # Status categories, NOT assignments. Never make a query group a donor.
    if roles & {"test", "calibration", "holdout"} or "navtest" in flags:
        return "protected"
    if "development" in roles:
        return "development_only"
    if flags or roles - {"memory", "train", "fit"}:
        return "review"
    if not roles:
        return "no_known_role"
    return "training_or_memory_history"


def run():
    hashes = {}
    home = Path.home()
    logs = json.loads(read(home / "dataastra-a2.uEC036gv/metadata.json", hashes,
                           "949340f98bccccd59f78b8ab6469e557ead9dbfbbc38cb893dafd0fc462e4567"))["logs"]
    rows = json.loads(read(home / "dataastra-a4.VOzKJbp7/stride.json", hashes,
                           "d72608a79650e176b3e717530f348c3770c627ff4b32a490babe668a155a7d16"))["inventory_only"]
    decode = json.loads(read(home / "dataastra-a54.MQvHhm4l/decode.json", hashes,
                             "a018818824bb924acb680383495b8593a9c22c100b4ccacadd6678f5175180ac"))
    check(decode["summary"]["passed"] is True, "Decode not accepted")
    points = {p["token"]: p for p in rows}
    counts = defaultdict(Counter)
    for p in rows:
        sid, log = p["prefix"], p["log"]
        check(prefix(log) == sid and logs[log]["first_us"] <= p["time_us"] <= logs[log]["last_us"],
              f"Log mismatch: {log}")
        counts[sid]["all"] += 1
        counts[sid]["keep" if p["keep"] else "reserve"] += 1
    check(len(points) == len(rows) == 8511 and len(counts) == 69 and sum(p["keep"] for p in rows) == 2145,
          "Unexpected A4 inventory")
    history, flags = defaultdict(dict), defaultdict(set)
    overlaps = intervals(logs)
    for a, b in overlaps:
        flags[a].add("time_overlap")
        flags[b].add("time_overlap")

    # Parse only the two literal lists in this exact pinned file, no YAML dependency on host.
    config = read(NAVTEST, hashes, "46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2").decode()
    names, tokens = config.split("\nlog_names:\n")[1].split("\ntokens:\n")

    def literals(text):
        lines = [line for line in text.splitlines() if line.strip()]
        check(all(re.fullmatch("  - '[^']+'", line) for line in lines), "Unexpected NAVTEST syntax")
        return {line[5:-1] for line in lines}

    nav = {prefix(name) for name in literals(names)}
    nav_tokens = literals(tokens)
    check(len(nav) == 44 and len(nav_tokens) == 12146, "Missing NAVTEST entries")
    for sid in nav:
        flags[sid].add("navtest")
    for token in nav_tokens & points.keys():
        flags[points[token]["prefix"]].add("navtest")

    def metadata(relative, expected=None):
        path = (ROOT / relative).resolve(strict=True)
        check(ROOT.resolve() in path.parents, f"Outside historical root: {relative}")
        return json.loads(read(path, hashes, expected))

    extras = []
    residual = "experiments/residual_memory_top64_v1/split.json"
    known = {name + "/splits.json" for name in SPLITS} | {residual}
    found = {p.relative_to(ROOT).as_posix() for depth in (1, 2, 3)
             for p in ROOT.glob("*/" * depth + "*split*.json") if p.name != "split_identity.json"}
    check(found == known, f"Split inventory changed: {sorted(found ^ known)}")
    bindings = {}
    for name, digest in SPLITS.items():
        obj = metadata(name + "/splits.json", digest)
        if name != "navsim-straight-fresh-v1":
            check(metadata(name + "/split_identity.json")["splits"] == digest, f"Identity mismatch: {name}")
        for sid, role in historical(obj, points).items():
            history[sid][name] = role
        for r in obj["records"]:
            key = (r["log_name"], r["timestamp_us"], r["map_name"])
            check(bindings.setdefault(r["token"], key) == key, "Conflicting historical token identity")
        for sid in obj.get("navtest_sessions_excluded", []):
            flags[sid].add("navtest")
        # An experiment-specific exclusion is not necessarily a permanent test role.
        for sid in obj.get("all_excluded_sessions", []):
            flags[sid].add("historical_exclusion")

    folds = metadata(residual)["groups"]
    for i, fold in enumerate(folds):
        check(isinstance(fold, list), "Unexpected residual split format")
        for sid in fold:
            check("residual_fold" not in history[sid], "Repeated residual fold session")
            history[sid]["residual_fold"] = f"fold_{i}"
            if "train" not in history[sid].values():
                flags[sid].add("unmapped_fold")
    for bundle in ("selector_training_bundle_v2", "selector_training_bundle_v3_30gb"):
        protected = metadata(bundle + "/identity.json").get("protected_sessions")
        if not isinstance(protected, list):
            extras.append(bundle + ": protected_sessions unavailable")
            continue
        for sid in protected:
            flags[sid].add("bundle_protected")

    groups, summary, signatures = {}, defaultdict(Counter), defaultdict(Counter)
    for sid, n in sorted(counts.items()):
        roles = {v for k, v in history[sid].items() if k != "residual_fold"}
        status = bucket(roles, flags[sid])
        groups[sid] = dict(counts=n, history=history[sid], flags=sorted(flags[sid]), status=status)
        summary[status].update(n)
        summary[status]["groups"] += 1
        signature = signatures["+".join(sorted(roles)) or "none"]
        signature.update(n)
        signature["groups"] += 1
    for p in rows:
        if p["keep"]:
            summary[groups[p["prefix"]]["status"]][p["cell"].split("/")[0]] += 1
    check(sum(v["all"] for v in summary.values()) == 8511 and sum(v["keep"] for v in summary.values()) == 2145,
          "Incomplete partition")
    report = dict(scope="audit_only_no_admission", inputs=hashes, groups=groups, overlap_pairs=overlaps,
                  summary=dict(status=summary, role_combinations=signatures, notes=extras,
                               flags=Counter(f for sid in counts for f in flags[sid]),
                               navtest_token_matches=len(nav_tokens & points.keys()),
                               navtest_prefix_matches=len(nav & counts.keys()),
                               residual_groups_in_A4=sum("residual_fold" in history[sid] for sid in counts)))
    json.dump(report, sys.stdout, sort_keys=True, allow_nan=False)
    print(json.dumps(report["summary"], indent=2, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    run()
