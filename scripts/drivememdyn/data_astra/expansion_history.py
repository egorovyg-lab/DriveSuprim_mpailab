"""E2.2: measure independent strides and matched extensions without changing any centre."""
import hashlib
import json
from collections import Counter, defaultdict

import expansion_audit


SECONDS = (5, 10, 15, 20, 30)
# E2.1 positive log indices for the two fixed OpenScene plans in STATE (d5352d9).
PLANS = {
    "plan150": {11,16,28,29,34,40,42,52,61,65,66,72,77,82,91,93,99,101,102,308,364,369,
                372,425,551,560,574,577,590,592,593,595,596,597,600,603,617,625,626,650,
                668,678,684,704,718,723,742,743,751,755,816,822,826,829,830,833,839,840,
                842,845,846,849,853,867,872,873,874,876,896,914,921,923,926,930,947,952,
                976,978,992,995,996,1009,1020,1036,1094,1098,1099,1134,1138,1139,1144},
    "plan208": {11,16,28,29,34,40,42,52,60,62,65,66,72,77,82,86,91,94,97,99,101,102,300,
                364,369,372,420,425,437,556,560,575,577,590,593,595,596,597,600,603,615,
                625,626,629,650,668,672,680,684,704,716,723,741,742,743,744,745,746,751,
                755,816,819,822,826,829,830,833,835,839,840,842,845,846,849,853,867,873,
                876,896,917,921,923,928,930,952,976,990,995,996,1009,1020,1035,1094,1098,
                1129,1134,1139,1144},
}


def measure(name, frames, t, breaks, valid, poses, selected, continuous, frozen=None, collect=None,
            report_centres=None):
    from audit_metadata import windows
    from audit_stride import STEP_US
    from audit_camera_archives import camera_paths

    eligible = defaultdict(set)
    stride = defaultdict(set)
    last = {}
    for i, seconds, future in windows(t, breaks, valid, poses):
        if seconds not in SECONDS or not future or not selected[i]:
            continue
        if continuous(i):
            eligible[seconds].add(i)
        if seconds not in last or t[i] - last[seconds] >= STEP_US:
            last[seconds] = t[i]  # Same no-refill rule as E2.1.
            if continuous(i):
                stride[seconds].add(i)
    base = stride[5] if frozen is None else frozen
    if not base <= eligible[5]:
        raise ValueError("Frozen centre lost its metadata history")
    paths = {}
    result = {}
    joint = set(base)
    union = set()
    for seconds in SECONDS:
        paired = base & eligible[seconds]
        if report_centres is not None:
            report_centres(seconds, frozenset(stride[seconds]), frozenset(paired))
        joint &= paired
        centres = paired if frozen is not None else stride[seconds] | paired
        indices = {j for i in centres for j in range(i - 2*seconds, i+1)}
        for j in indices - paths.keys():
            paths[j] = tuple(camera_paths(name, frames[j]))
            if len(paths[j]) != 3:
                raise ValueError("Missing or invalid history camera path: " + name)
        images = {p for j in indices for p in paths[j]}
        if collect is not None:
            collect(seconds, images)
        union.update(images)
        row = dict(paired=len(paired), paired_groups=int(bool(paired)), joint=len(joint),
                   images=len(images), cumulative_images=len(union))
        if frozen is None:
            row.update(keep=len(stride[seconds]), groups=int(bool(stride[seconds])),
                       windows=len(eligible[seconds]))
        result[seconds] = row
    return result


def scan(d):
    names = sorted(d["expected"])
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != "f50f6ab67983deb28e900206b687e8117155f8245ff36e3ddfef0b44f71afaf4":
        raise ValueError("NAVTRAIN log order changed")
    indices = {name: j for j, name in enumerate(names)}
    prefixes = sorted({n.rsplit("_", 2)[0] for n in names})
    review = {prefixes[i] for i in d["review"]}
    donors = set(d["donors"])
    tables = defaultdict(lambda: defaultdict(Counter))
    groups = defaultdict(set)
    per_log = {}

    def observe(name, sid, frames, t, breaks, valid, poses, selected, continuous):
        j = indices[name]
        if sid in review:
            frozen = None
            labels = ["all_review"] + [label for label, plan in PLANS.items() if j in plan]
        else:
            frozen = {i for i, f in enumerate(frames) if f["token"] in donors and continuous(i)}
            if not frozen:
                return
            labels = ["v1_fixed"]
        rows = measure(name, frames, t, breaks, valid, poses, selected, continuous, frozen)
        if frozen is None:
            per_log[j] = [[r["keep"], r["paired"], r["cumulative_images"]] for r in rows.values()]
        for label in labels:
            for seconds, row in rows.items():
                for key, value in row.items():
                    if key in ("groups", "paired_groups"):
                        if value:
                            groups[label, seconds, key].add(sid)
                    else:
                        tables[label][seconds][key] += value

    control = expansion_audit.scan(d, observe)
    raw = (json.dumps(control, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != "ab6057bdcfafcbc41e0d666421707fb00005c2820579b2b89f025c97495033da":
        raise ValueError("E2.1 reproduction failed")
    for label, table in tables.items():
        for seconds, row in table.items():
            for key in (("paired_groups",) if label == "v1_fixed" else ("paired_groups", "groups")):
                row[key] = len(groups[label, seconds, key])
    expected = {"plan150": (69, 1847), "plan208": (77, 2195), "all_review": (77, 9300),
                "v1_fixed": (29, 1180)}
    for label, pair in expected.items():
        row = tables[label][5]
        if (row["paired_groups"], row["paired"]) != pair:
            raise ValueError("Unexpected 5s coverage: " + label)
    if ({j: v[0][0] for j, v in per_log.items() if v[0][0]}
            != control["keep_by_sorted_navtrain_log_index"] or tables["v1_fixed"][5]["images"] != 28956):
        raise ValueError("Unexpected E2.1 stride or v1 path count")
    return dict(scope="E2.2_metadata_paths_only", bank_changed=False, query_authorized=False,
                seconds=SECONDS, tables=tables, per_log_columns=["keep", "paired", "cumulative_images"],
                by_sorted_navtrain_log_index=per_log)


if __name__ == "__main__":
    expansion_audit.main(multiscale=True)
