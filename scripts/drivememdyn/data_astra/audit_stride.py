"""A4.2: measure 5 s archive histories with a strict 2.5 s donor stride. No split assignment."""
import hashlib
import json
import statistics
import sys
from collections import Counter

import audit_camera_archives as a3
import audit_metadata as a2


A3_SHA = "71a49a8883ad0d8088e9eaf73e63b86f1d64ecca85f57a982107628064d6603d"
STEP_US = 2_500_000


def describe(values):
    if not values:
        return None
    return dict(pairs=len(values), minimum=min(values), median=statistics.median(values),
                mean=statistics.mean(values), maximum=max(values))


def summarize(points):
    gaps, history, full = [], [], []
    cells = Counter()
    groups = Counter()
    previous = None
    for p in points:
        groups[p["prefix"]] += 1
        cells[p["cell"]] += 1
        if previous and previous["log"] == p["log"]:
            gaps.append((p["time_us"] - previous["time_us"]) / 1e6)
            delta = p["index"] - previous["index"]
            history.append(max(0, 11 - delta))
            full.append(max(0, 19 - delta))
        previous = p
    return dict(positions=len(points), logs=len({p["log"] for p in points}),
                prefixes=len(groups), top10_positions=sum(sorted(groups.values(), reverse=True)[:10]),
                map_command=cells, adjacent_gap_s=describe(gaps),
                shared_history_frames_of_11=describe(history), shared_total_frames_of_19=describe(full))


def select(frames, t, breaks, valid, poses, selected, name, prefix, images=None):
    if images is not None:
        valid = [ok and sum(p in images for p in a3.camera_paths(name, f)) == 3
                 for f, ok in zip(frames, valid)]
    last = None
    result = []
    for i, seconds, future in a2.windows(t, breaks, valid, poses):
        if seconds != 5 or not future or not selected[i]:
            continue
        if result and t[i] <= result[-1]["time_us"]:
            raise ValueError(f"Non-monotone decision times: {name}")
        keep = last is None or t[i] - last >= STEP_US
        if keep:
            last = t[i]
        f = frames[i]
        command = a2.COMMANDS[list(f["driving_command"]).index(1)]
        result.append(dict(log=name, prefix=prefix, token=str(f["token"]), index=i,
                           time_us=t[i], keep=keep, cell=f"{f.get('map_location') or 'missing'}/{command}"))
    return result


def measure(report, raw, images=None):
    points = []

    def observe(name, row, frames, t, breaks, valid, poses, selected):
        counts = report["logs"][name]["counts"]
        expected = counts.get("visual_5s", 0)
        if not expected:
            return
        # A3 visual positions are a subset of A2 within each log. Equal counts imply
        # identical sets, conditional on the same input snapshot and filter.
        partial = expected != counts["metadata_5s"]
        if partial and images is None:
            raise ValueError(f"Ambiguous positions: {name}")
        rows = select(frames, t, breaks, valid, poses, selected, name, row["prefix"],
                      images if partial else None)
        if len(rows) != expected:
            raise ValueError(f"Position count changed: {name}")
        points.extend(rows)

    metadata = a2.audit(a2.ROOT, raw, observe)
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != report["summary"]["A2_sha256"]:
        raise ValueError("A2 summary/per-log digest changed; refresh A3")
    if len(points) != 8511 or len({p["token"] for p in points}) != len(points):
        raise ValueError("Unexpected count or duplicate decision tokens")
    before = summarize(points)
    expected_cells = {k: v["visual_5s"] for k, v in report["map_command"].items() if v.get("visual_5s")}
    if before["map_command"] != expected_cells:
        raise ValueError("A3 map/command counts changed")
    after = summarize([p for p in points if p["keep"]])
    return dict(schema="astra-stride-v1", source_sha256=A3_SHA, history_s=5, step_us=STEP_US,
                summary=dict(before=before, after=after), inventory_only=points)


def main():
    line = sys.stdin.buffer.readline().rstrip(b"\n")
    if hashlib.sha256(line).hexdigest() != A3_SHA:
        raise ValueError("Expected the accepted A3 archives.json")
    report = json.loads(line)
    raw = sys.stdin.buffer.read()
    if not report["summary"]["matches_A2"] or hashlib.sha256(raw).hexdigest() != report["navtrain_sha256"]:
        raise ValueError("A3 or navtrain mismatch")
    partial = [name for name, row in report["logs"].items()
               if 0 < row["counts"].get("visual_5s", 0) < row["counts"].get("metadata_5s", 0)]
    print("Partially covered logs:", len(partial), file=sys.stderr)
    images = None
    if partial:
        if "--rescan" not in sys.argv[1:]:
            print("A4 NEEDS RESCAN: use --rescan to read 17 archives", file=sys.stderr)
            return 2
        root = a2.ROOT.parents[1] / ".downloads/drivemem_camera"
        images, stats, conflicts = a3.scan([root / name for name in sorted(report["archives"])])
        if stats != report["archives"] or conflicts != report["conflicts"]:
            raise ValueError("Archive inventory changed")
    result = measure(report, raw, images)
    json.dump(result, sys.stdout, sort_keys=True, allow_nan=False)
    print(json.dumps(result["summary"], indent=2, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
