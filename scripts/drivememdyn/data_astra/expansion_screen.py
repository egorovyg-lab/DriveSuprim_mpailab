"""E2: read-only metadata screen of non-A6 prefixes. Never assigns roles."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from audit_groups import ROOT, SPLITS, check, historical, intervals, read
from catalog_inputs import load_inputs
from freeze_groups import AUDIT_SHA, provenance


def screen(data, audit, load):
    logs = data["metadata"]["logs"]
    prefixes = sorted({r["prefix"] for r in logs.values()})
    old = set(data["groups"])
    new = set(prefixes) - old
    check(len(prefixes) == 162 and len(old) == 69 and len(new) == 93, "Prefix set changed")
    check(old == {r["prefix"] for r in data["archives"]["logs"].values()
                  if r["counts"].get("visual_5s")}, "A3/A6 disagreement")
    reasons, warnings = provenance(audit, {}, data["points"])
    check(not warnings, "Historical provenance changed")
    roles = defaultdict(set)
    for name in SPLITS:
        for sid, role in historical(load(name + "/splits.json"), data["points"]).items():
            roles[sid].add(role)
    for fold in load("experiments/residual_memory_top64_v1/split.json")["groups"]:
        for sid in fold:
            reasons[sid].add("residual_fold")
    for pair in intervals(logs):
        for sid in pair:
            reasons[sid].add("overlap")
    for sid in data["navtest"]["prefixes"]:
        reasons[sid].add("navtest")
    categories = Counter()
    review = []
    training = []
    for i, sid in enumerate(prefixes):
        if sid not in new:
            continue
        if roles[sid] & {"test", "holdout", "calibration", "development"}:
            categories["reserved_history"] += 1
        elif reasons[sid] or roles[sid] - {"train", "fit", "memory"}:
            categories["flags_or_other_role"] += 1
        else:
            categories["unknown" if not roles[sid] else "training_history"] += 1
            review.append(i)
            if roles[sid]:
                training.append(i)
    no_window = sorted(name for name, row in data["archives"]["logs"].items()
                       if not row["counts"].get("metadata_5s"))
    check(len(no_window) == 3, "A3 eligibility changed")
    return dict(scope="E2_metadata_only_no_admission", bank_changed=False, query_authorized=False,
                counts=categories, review_only_zero_based_sorted_prefix_indices=review,
                training_history_indices=training,
                excluded_logs_without_5s=no_window)


if __name__ == "__main__":
    check(len(sys.argv) == 1 and Path.home() == Path("/home/egorov"), "Expected egorov@astra")
    data = load_inputs()
    audit = json.loads(read(Path.home() / "dataastra-a6.Mp0vtHU6/groups.json", {}, AUDIT_SHA))

    def load(name):
        p = (ROOT / name).resolve(strict=True)
        return json.loads(read(p, {}, data["hashes"][str(p)]))

    print(json.dumps(screen(data, audit, load), sort_keys=True))
