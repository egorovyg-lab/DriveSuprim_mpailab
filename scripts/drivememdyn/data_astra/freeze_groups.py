"""Freeze the conservative A6 group partition for A7, not a model input or test split."""
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_groups import NAVTEST, ROOT, SPLITS, bucket, check, historical, prefix, read


AUDIT_SHA = "7ce107a578978593f0ec729aa5dd6a3830af88b0a5458cdf23663e2792922a1e"
STRIDE_SHA = "d72608a79650e176b3e717530f348c3770c627ff4b32a490babe668a155a7d16"
ROLES = {"training_or_memory_history": "bank", "development_only": "development_reserved",
         "protected": "protected", "review": "quarantine_review", "no_known_role": "quarantine_unknown"}
# Number of sessions, initial points, reserve. These are acceptance checks, not selection quotas.
EXPECTED = {"bank": (29, 1182, 3509), "development_reserved": (10, 224, 717),
            "protected": (12, 414, 1208), "quarantine_review": (9, 234, 675),
            "quarantine_unknown": (9, 91, 257)}


def provenance(audit, inputs, points):
    """Reconstruct exclusion sources. Historical exclusions are never silently lifted."""
    groups = audit["groups"]
    reasons = defaultdict(set)
    warnings = []

    def load(relative, extra_pin=None):
        path = (ROOT / relative).resolve(strict=True)
        check(ROOT.resolve() in path.parents, f"Outside historical data root: {relative}")
        return json.loads(read(path, inputs, extra_pin or audit["inputs"][str(path)]))

    splits = {name: load(name + "/splits.json", digest) for name, digest in SPLITS.items()}
    for name, obj in splits.items():
        mapping = historical(obj, points)
        for sid, info in groups.items():
            check(mapping.get(sid) == info["history"].get(name), f"Role drift: {name}/{sid}")
        for sid in obj.get("all_excluded_sessions", []):
            reasons[sid].add(name + ":all_excluded_sessions")
        for sid in obj.get("navtest_sessions_excluded", []):
            reasons[sid].add(name + ":navtest")

    # Historical preparation recipes (07adc87): check set equality before attributing causes.
    pilot = splits["pilot_v1"]
    parts = {
        "budget20gb_v1": {r["session_id"] for r in splits["budget20gb_v1"]["records"]},
        "pilot_calibration_test": {r["session_id"] for r in pilot["records"]
                                   if r["role"] in ("calibration", "test")},
        "navtest": set(pilot["navtest_sessions_excluded"]),
    }
    for name in ("validation_cached4_v1", "mf_new4_shard174_v1"):
        actual = set(splits[name]["all_excluded_sessions"])
        if actual == set().union(*parts.values()):
            for label, sessions in parts.items():
                for sid in sessions:
                    reasons[sid].add(f"{name}:excluded_via:{label}")
        else:
            warnings.append(name + ": exclusion recipe not fully reproduced; keep flags")
        parts[name] = {r["session_id"] for r in splits[name]["records"]}

    for version in ("v2", "v3_30gb"):
        bundle = "selector_training_bundle_" + version
        identity = load(bundle + "/identity.json")
        protected = set(identity["protected_sessions"])
        for sid in protected:
            reasons[sid].add(bundle + ":protected_sessions")
        folder = "selector_data_expansion_" + version
        relative = folder + "/selection.json"
        pins = {v for k, v in identity.get("inputs", {}).items() if k.endswith("/" + relative)}
        if len(pins) != 1 or not (ROOT / relative).is_file():
            warnings.append(relative + ": unavailable or unbound; retain bundle protection")
            continue
        selection = load(relative, pins.pop())
        for key in ("fresh_holdout_sessions", "excluded_sessions"):
            for sid in selection[key]:
                check(sid in protected, f"Missing bundle protection: {sid}")
                reasons[sid].add(folder + ":" + key)
        for r in selection.get("legacy_training_records", []):
            reasons[r["session_id"]].add(folder + ":legacy_training")
        for r in selection["records"]:
            if r["role"] == "holdout":
                reasons[r["session_id"]].add(folder + ":holdout")

    folds = load("experiments/residual_memory_top64_v1/split.json")["groups"]
    for i, fold in enumerate(folds):
        for sid in fold:
            if sid in groups:
                check(groups[sid]["history"].get("residual_fold") == f"fold_{i}", "Fold drift")
                reasons[sid].add(f"residual:fold_{i}")
    return reasons, warnings


def partition(groups, points, reasons):
    result = {}
    for sid, row in sorted(groups.items()):
        history, flags = row["history"], set(row["flags"])
        old_roles = {role for name, role in history.items() if name != "residual_fold"}
        check(bucket(old_roles, flags) == row["status"], f"Status mismatch: {sid}")
        role = ROLES[row["status"]]
        result[sid] = dict(role=role, history=history, flags=sorted(flags),
                           sources=sorted(reasons.get(sid, ())), points=[])
    for p in points.values():
        sid = p["prefix"]
        check(prefix(p["log"]) == sid and isinstance(p["keep"], bool), "Invalid A4 point")
        result[sid]["points"].append({"token": p["token"], "keep": p["keep"]})
    return result


def verify(result, audit, points):
    """Check the persisted assignment against the pinned source, not just totals."""
    check(result.keys() == audit["groups"].keys(), "Session coverage changed")
    seen, logs, stats = set(), {}, defaultdict(Counter)
    overlapping = {sid for pair in audit["overlap_pairs"] for sid in pair}
    for sid, group in result.items():
        source = audit["groups"][sid]
        role = group["role"]
        check(role == ROLES[source["status"]] and group["history"] == source["history"]
              and group["flags"] == sorted(source["flags"]), f"Assignment changed: {sid}")
        if role == "bank":
            roles = {v for k, v in source["history"].items() if k != "residual_fold"}
            check(roles and roles <= {"train", "fit", "memory"} and not source["flags"]
                  and sid not in overlapping, f"Forbidden donor: {sid}")
            check(all(s.startswith("residual:") or s.endswith(":legacy_training") for s in group["sources"]),
                  f"Additional exclusion: {sid}")
        count = Counter()
        for item in group["points"]:
            token = item["token"]
            check(token not in seen and token in points, "Repeated or unknown token")
            seen.add(token)
            p = points[token]
            check(p["prefix"] == sid and p["keep"] is item["keep"] and
                  logs.setdefault(p["log"], sid) == sid, f"Point moved: {token}")
            count["keep" if item["keep"] else "reserve"] += 1
        check(len(group["points"]) == source["counts"]["all"] and
              count["keep"] == source["counts"].get("keep", 0), f"Count drift: {sid}")
        stats[role].update(count)
        stats[role]["groups"] += 1
    check(seen == points.keys() and len(seen) == 8511 and len(logs) == 99, "Incomplete A4 coverage")
    check({k: (v["groups"], v["keep"], v["reserve"]) for k, v in stats.items()} == EXPECTED,
          "Unexpected partition sizes")
    return stats


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    check(git("branch", "--show-current") == "DriveMemDyn-DataAstra" and not git("status", "--porcelain"),
          "Expected clean DataAstra checkout")
    home, inputs = Path.home(), {}
    audit = json.loads(read(home / "dataastra-a6.Mp0vtHU6/groups.json", inputs, AUDIT_SHA))
    stride = home / "dataastra-a4.VOzKJbp7/stride.json"
    check(audit["scope"] == "audit_only_no_admission" and not audit["summary"]["notes"]
          and not audit["summary"]["navtest_token_matches"] and not audit["summary"]["navtest_prefix_matches"],
          "Unresolved A6 input or NAVTEST overlap")
    check(audit["inputs"][str(stride)] == STRIDE_SHA, "Audit/stride mismatch")
    for name, digest in audit["inputs"].items():
        path = Path(name)
        check(path == NAVTEST or home in path.parents or ROOT in path.parents, "Unexpected input path")
        if ROOT in path.parents and path.name not in ("split_identity.json",):
            continue  # provenance() reads the remaining historical inputs with their pins.
        if path != stride:
            read(path, inputs, digest)
    rows = json.loads(read(stride, inputs, STRIDE_SHA))["inventory_only"]
    points = {p["token"]: p for p in rows}
    check(len(rows) == len(points), "Duplicate A4 tokens")
    reasons, warnings = provenance(audit, inputs, points)
    check(all(inputs.get(k) == v for k, v in audit["inputs"].items()), "Incomplete A6 source verification")
    groups = partition(audit["groups"], points, reasons)
    stats = verify(groups, audit, points)
    manifest = dict(schema="dataastra-group-roles-v1", revision=git("rev-parse", "HEAD"),
                    inputs=inputs, scope="A7_inventory_only", active_rule="bank AND keep",
                    query_authorized=False, warnings=warnings, summary=stats, groups=groups)
    out = Path(tempfile.mkdtemp(prefix="dataastra-a6-final.", dir=home))
    print("RUN_DIR=" + str(out), flush=True)
    tmp = out / "roles.json.partial"
    tmp.write_text(json.dumps(manifest, sort_keys=True, allow_nan=False), encoding="utf-8")
    raw = tmp.read_bytes()
    saved = json.loads(raw)
    check(saved == manifest and verify(saved["groups"], audit, points) == stats, "Roundtrip mismatch")
    os.rename(tmp, out / "roles.json")
    print(json.dumps(dict(summary=stats, warnings=warnings, revision=manifest["revision"]), indent=2))
    for role in ("quarantine_review", "quarantine_unknown"):
        signatures = Counter("|".join(g["sources"]) or "no additional source"
                             for g in groups.values() if g["role"] == role)
        print(role, dict(signatures))
    print(hashlib.sha256(raw).hexdigest(), out / "roles.json")
    print("A6 PARTITION PASS (conservative A7 inventory only)")


if __name__ == "__main__":
    main()
