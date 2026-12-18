"""A9.9 descriptive bank dependence/support audit BEFORE H1; stdlib Python 3.9."""
import argparse
import math
import os
import platform
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a9_8"))
import diagnose as d

SOURCE = d.BASE / "a9-diagnostics-mKLEig7f"
PIN = "0353d66c9e1974ac3f35f967200c41c5cf035343b8b2de88bb417deb0867380e"
SCHEMA = "a9.9-descriptive-dependence-v1"
SCOPE = "descriptive_bank_dependence_and_support_before_H1"
HISTORY_FIELDS = {"token", "log_name", "session_id", "timestamp_us", "frame_ids"}
FRAME_FIELDS = {"token", "log_name", "session_id", "index", "timestamp_us", "map_name",
                "driving_command", "ego_dynamic_state", "camera_paths"}
COHORTS = ("all", "R256_gt20", "baseline_lt50", "baseline_eq0", "baseline_ge95")
EXPECTED = (1180, 75, 61, 48, 716)
SINGAPORE = "sg-one-north"


def prefix(log):
    match = re.fullmatch(r"(.+_veh-[^_]+)_(\d+)_(\d+)", log)
    d.require(match is not None, "Invalid segmented log name")
    d.require(int(match[2]) <= int(match[3]), "Reversed log name interval")
    return match[1]


def member(row, cohort):
    return {"all": True, "R256_gt20": row["R256_pp"] > 20,
            "baseline_lt50": row["baseline_pp"] < 50,
            "baseline_eq0": row["baseline_pp"] == 0,
            "baseline_ge95": row["baseline_pp"] >= 95}[cohort]


def table(reader, path, fields):
    rows = [d.decode(line) for line in reader.raw(path, reader.sources[str(path)]).splitlines()]
    d.require(all(isinstance(r, dict) and set(r) == fields for r in rows), "Table schema")
    result = {r["token"]: r for r in rows}
    d.require(len(result) == len(rows), "Duplicate table token")
    return result


def authenticate(source=SOURCE, pin=PIN, a97=d.SOURCE, a97_pin=d.PIN):
    """Only marker, input ledger, diagnostics, A9.7 index and two causal tables."""
    reader = d.Reader({})
    marker = d.decode(reader.raw(source / "verified.json", pin))
    d.require(marker["status"] == "PASS" and marker["schema"] == d.SCHEMA
              and marker["scope"] == d.SCOPE and marker["query_authorized"] is False,
              "Unaccepted A9.8 marker")
    d.require(set(marker["artifacts"]) ==
              {"report.json", "summary.txt", "execution.json", "inputs.json", "per_episode.jsonl"},
              "A9.8 artifact schema")
    ledger = d.decode(reader.raw(source / "inputs.json", marker["artifacts"]["inputs.json"]))
    identity = dict(root=str(a97), verified_sha256=a97_pin)
    d.require(marker["source"] == ledger["source"] == identity, "A9.7 identity mismatch")
    a97_marker = d.decode(reader.raw(a97 / "verified.json", a97_pin))
    d.require(a97_marker["status"] == "PASS" and a97_marker["schema"] == "a9.7-offline-bank-v1"
              and a97_marker["scope"] == d.SCOPE and a97_marker["query_authorized"] is False,
              "Unaccepted A9.7 marker")
    index_pin = a97_marker["artifacts"]["index.json"]
    d.require(ledger["used"][str(a97 / "verified.json")] == a97_pin
              and ledger["used"][str(a97 / "index.json")] == index_pin, "A9.8/A9.7 SHA binding")
    index = d.decode(reader.raw(a97 / "index.json", index_pin))
    d.require(index["schema"] == a97_marker["schema"] and index["scope"] == d.SCOPE
              and index["query_authorized"] is False
              and index["counts"] == a97_marker["counts"] == marker["counts"],
              "A9.7 index binding")
    reader.sources = index["sources"]
    paths = [reader.find("inputs/a7/" + name + ".jsonl")
             for name in ("bank_history", "bank_frames")]
    for path in paths:
        d.require(ledger["used"][str(path)] == reader.sources[str(path)], "Causal table SHA binding")
    histories = table(reader, paths[0], HISTORY_FIELDS)
    frames = table(reader, paths[1], FRAME_FIELDS)
    raw = reader.raw(source / "per_episode.jsonl", marker["artifacts"]["per_episode.jsonl"])
    diagnostics = [d.decode(line) for line in raw.splitlines()]
    a97_rows = {r["token"]: r for r in index["rows"]}
    d.require(len(a97_rows) == len(index["rows"]), "Duplicate A9.7 token")
    reader.identity = dict(root=str(source), verified_sha256=pin, a97=identity)
    return diagnostics, a97_rows, histories, frames, reader


def join(diagnostics, a97, histories, frames, expected=EXPECTED):
    tokens = [r["token"] for r in diagnostics]
    d.require(len(set(tokens)) == len(tokens) and set(tokens) == set(histories) == set(a97),
              "Center token coverage")
    output = []
    used = set()
    for r in sorted(diagnostics, key=lambda x: x["token"]):
        token = r["token"]
        d.require(re.fullmatch("[0-9a-f]{16}", token) is not None, "Invalid center token")
        h, old = histories[token], a97[token]
        log, sid = h["log_name"], h["session_id"]
        d.require(sid == prefix(log) and r["log_name"] == log and r["session_id"] == sid,
                  "Center prefix/log mismatch")
        ids = h["frame_ids"]
        d.require(isinstance(ids, list) and len(ids) == len(set(ids)) == 11 and ids[-1] == token,
                  "Invalid causal frame IDs")
        fs = [frames[t] for t in ids]
        center = fs[-1]
        times = [f["timestamp_us"] for f in fs]
        d.require(all(type(t) is int and t >= 0 for t in times)
                  and all(450000 <= b-a <= 550000 for a, b in zip(times, times[1:]))
                  and abs(times[-1]-times[0]-5000000) <= 100000
                  and times[-1] == h["timestamp_us"], "Noncausal history timestamps")
        d.require(type(center["index"]) is int and all(
            f["token"] == ids[i] and re.fullmatch("[0-9a-f]{16}", ids[i]) is not None
            and f["log_name"] == log and f["session_id"] == sid
            and type(f["index"]) is int and f["index"] == center["index"]-10+i
            and f["map_name"] == r["map"] for i, f in enumerate(fs)), "History identity/index/map")
        command = center["driving_command"]
        d.require(command in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]), "Invalid command")
        label = ("left", "forward", "right")[command.index(1)]
        d.require(r["command"] == old["command"] == label and r["map"] == old["map"]
                  and r["baseline_pp"] == 100*old["baseline"]
                  and r["R_pp"] == 100*old["R"] and r["origin"] == old["origin"]
                  and r["protocol"] == old["protocol"], "Diagnostic/A9.7 mismatch")
        d.require(all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 100
                      for v in (r["baseline_pp"], r["R_pp"])), "Invalid scores")
        top = {kind: {k: r[kind+"_rank"]["topk"][k] for k in ("64", "256")}
               for kind in ("ordinary", "safe")}
        d.require(top["ordinary"]["256"]["available_gain_pp"] ==
                  dict(guaranteed=r["R_pp"], possible=r["R_pp"]), "R256/top256 mismatch")
        output.append(dict(token=token, log_name=log, session_id=sid,
                           vehicle=sid.rsplit("_veh-", 1)[1], map=r["map"], command=label,
                           timestamp_us=times[-1], start_us=times[0], end_us=times[-1],
                           frame_ids=ids, baseline_pp=r["baseline_pp"], R256_pp=r["R_pp"],
                           topk=top, origin=r["origin"], protocol=r["protocol"]))
        used.update(ids)
    d.require(used == set(frames), "Missing/extraneous bank frames")
    counts = tuple(sum(member(r, c) for r in output) for c in COHORTS)
    d.require(expected is None or counts == expected, "Frozen cohort counts changed: " + repr(counts))
    return output


def distribution(rows, field):
    counts = Counter(r[field] for r in rows)
    n = len(rows)
    ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    shares = [v/n for _, v in ordered] if n else []
    return dict(n=n, containing_groups=len(counts), counts=dict(sorted(counts.items())),
                largest=[dict(group=k, n=v, fraction=v/n) for k, v in ordered[:5]],
                top1_fraction=sum(shares[:1]) if n else None,
                top3_fraction=sum(shares[:3]) if n else None,
                top5_fraction=sum(shares[:5]) if n else None,
                hhi=sum(v*v for v in shares) if n else None,
                inverse_hhi=1/sum(v*v for v in shares) if n else None)


def numeric(values):
    values = sorted(values)
    n = len(values)
    return dict(n=n, min=values[0] if n else None, max=values[-1] if n else None,
                median=(values[(n-1)//2]+values[n//2])/2 if n else None,
                p10=values[int((n-1)*.1)] if n else None,
                p90=values[int((n-1)*.9)] if n else None)


def gap(a, b):
    """Signed gap of CLOSED observed history windows; zero means boundary contact."""
    return max(a["start_us"], b["start_us"])-min(a["end_us"], b["end_us"])


def temporal(rows):
    """Within prefix, all pairs (not just consecutive centers); nearest neighbor per center."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["session_id"]].append(r)
    nearest, overlap = [], []
    for sid, items in sorted(groups.items()):
        for r in items:
            others = [x for x in items if x["token"] != r["token"]]
            if others:
                other = min(others, key=lambda x: (max(0, gap(r, x)),
                            abs(r["timestamp_us"]-x["timestamp_us"]), x["token"]))
                nearest.append(dict(token=r["token"], other_token=other["token"], session_id=sid,
                                    signed_history_gap_us=gap(r, other),
                                    center_gap_us=abs(r["timestamp_us"]-other["timestamp_us"]),
                                    shared_frames=len(set(r["frame_ids"]) & set(other["frame_ids"])),
                                    cross_log=r["log_name"] != other["log_name"]))
        for a, b in combinations(items, 2):
            shared = sorted(set(a["frame_ids"]) & set(b["frame_ids"]))
            if gap(a, b) <= 0 or shared:
                overlap.append(dict(tokens=[a["token"], b["token"]], session_id=sid,
                                    signed_history_gap_us=gap(a, b), shared_frame_ids=shared,
                                    cross_log=a["log_name"] != b["log_name"]))
    return dict(nearest=nearest, nearest_history_gap_us=numeric(
                [x["signed_history_gap_us"] for x in nearest]),
                nearest_center_gap_us=numeric([x["center_gap_us"] for x in nearest]),
                centers_without_same_prefix_peer=len(rows)-len(nearest),
                overlapping_or_frame_sharing_pairs=overlap,
                overlapping_pairs=len(overlap),
                frame_sharing_pairs=sum(bool(x["shared_frame_ids"]) for x in overlap),
                cross_log_overlap_pairs=sum(x["cross_log"] for x in overlap))


def segment_links(rows, field):
    """Hull is only an observed-frame envelope, NOT full log extent or covered duration."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    segments = {}
    for key, items in sorted(groups.items()):
        d.require(len({r["vehicle"] for r in items}) == 1, "Conflicting vehicle")
        segments[key] = dict(start_us=min(r["start_us"] for r in items),
                             end_us=max(r["end_us"] for r in items),
                             vehicle=items[0]["vehicle"], n=len(items),
                             sessions=sorted({r["session_id"] for r in items}),
                             frame_ids=sorted({t for r in items for t in r["frame_ids"]}))
    pairs = []
    for (ka, a), (kb, b) in combinations(segments.items(), 2):
        shared = sorted(set(a["frame_ids"]) & set(b["frame_ids"]))
        if a["vehicle"] != b["vehicle"] and not shared:
            continue
        actual = [(x, y) for x in groups[ka] for y in groups[kb]
                  if gap(x, y) <= 0]
        closest = min((gap(x, y) for x in groups[ka] for y in groups[kb]), default=None)
        pairs.append(dict(groups=[ka, kb], same_vehicle=a["vehicle"] == b["vehicle"],
                          same_prefix=a["sessions"] == b["sessions"],
                          observed_hull_gap_us=gap(a, b), closest_history_signed_gap_us=closest,
                          shared_frame_ids=shared, actual_history_overlap_pairs=len(actual),
                          suspicious=bool(shared) or bool(actual),
                          possible_continuation_not_proof=closest is not None and closest >= 0))
    nearest = []
    for key in segments:
        candidates = [p for p in pairs if key in p["groups"]]
        if candidates:
            p = min(candidates, key=lambda p: (max(0, p["closest_history_signed_gap_us"]), p["groups"]))
            nearest.append(dict(group=key, pair=p))
    return dict(observed_segments=segments, same_vehicle_or_shared_frame_pairs=pairs,
                nearest_other_segment=nearest)


def support(rows, cohort):
    """Leave WHOLE prefix out; same requested class and command or map x command only."""
    cases = [r for r in rows if member(r, cohort)]
    result = {}
    for mode in ("command", "map_command"):
        details = []
        for r in cases:
            others = [x for x in cases if x["session_id"] != r["session_id"]
                      and x["command"] == r["command"]
                      and (mode == "command" or x["map"] == r["map"])]
            details.append(dict(token=r["token"], excluded_prefix=r["session_id"],
                                other_cases=len(others),
                                other_prefixes=len({x["session_id"] for x in others})))
        result[mode] = dict(denominator=len(cases), per_case=details,
                           no_support=sum(x["other_cases"] == 0 for x in details),
                           supported=sum(x["other_cases"] > 0 for x in details),
                           other_cases=numeric([x["other_cases"] for x in details]),
                           other_prefixes=numeric([x["other_prefixes"] for x in details]))
    return result


def summarize(rows):
    slices = {}
    for name, population in (("all_maps", rows),
                             ("without_singapore", [r for r in rows if r["map"] != SINGAPORE])):
        slices[name] = {}
        for cohort in COHORTS:
            cases = [r for r in population if member(r, cohort)]
            slices[name][cohort] = dict(n=len(cases), distributions={
                f: distribution(cases, f) for f in ("log_name", "session_id", "map", "command")},
                temporal=temporal(cases), leave_prefix_out_support=support(population, cohort))
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
                classification="R256_pp; fixed requested thresholds; cohorts overlap",
                independence=dict(proven=False, physical_trip_count=None,
                    levels=["center token", "segmented log", "prefix/session", "vehicle"],
                    group_definition="session_id == timestamp/vehicle prefix before segment suffix",
                    caveat="Logs and prefixes are descriptive clusters, NOT independent trips."),
                temporal_definition="Closed causal history [first frame, center]; zero gap is contact. "
                    "Negative gap is overlap duration with minus sign; no future window.",
                slices=slices, log_links=segment_links(rows, "log_name"),
                prefix_links=segment_links(rows, "session_id"),
                limitations=[
                    "Only fixed bank observed causal windows; no full log extents, outside-bank "
                    "prefixes, query roles, future tracks, scorers, models or image content opened.",
                    "Timestamp/index checks do not establish causal provenance of precomputed dynamics.",
                    "Frame ID equality is not image/content similarity; different IDs can duplicate content.",
                    "Same-vehicle proximity/overlap flags possible dependence, not physical identity.",
                    "Prefix exclusion cannot guarantee physical independence across prefixes.",
                    "Class support counts are NOT retrieval, similarity, H1 measurement, effective "
                    "sample size, confidence intervals, or evidence of memory benefit.",
                    "HHI and inverse HHI describe concentration only, never independent sample size.",
                    "No tuning, quota, bank deletion or threshold optimization; top64 and top256 "
                    "ordinary/safe tie-aware diagnostics preserved, class labels use R256 only."])


def summary(report):
    lines = ["A9.9 descriptive dependence/support BEFORE H1; NOT retrieval or proof; query=false"]
    for slice_name, cohorts in report["slices"].items():
        lines.append(slice_name + ":")
        for name, item in cohorts.items():
            groups = item["distributions"]["session_id"]
            sup = item["leave_prefix_out_support"]
            lines.append("%s n=%d logs=%d prefixes=%d top1=%.4f top3=%.4f HHI=%.4f overlap_pairs=%d "
                         "shared_frame_pairs=%d median_other_prefixes command/map*command=%s/%s "
                         "unsupported command/map*command=%d/%d" % (
                             name, item["n"], item["distributions"]["log_name"]["containing_groups"],
                             groups["containing_groups"], groups["top1_fraction"] or 0,
                             groups["top3_fraction"] or 0, groups["hhi"] or 0,
                             item["temporal"]["overlapping_pairs"],
                             item["temporal"]["frame_sharing_pairs"],
                             sup["command"]["other_prefixes"]["median"],
                             sup["map_command"]["other_prefixes"]["median"],
                             sup["command"]["no_support"], sup["map_command"]["no_support"]))
    for field in ("log_links", "prefix_links"):
        pairs = report[field]["same_vehicle_or_shared_frame_pairs"]
        lines.append("%s: same-vehicle/shared-frame pairs=%d suspicious=%d" %
                     (field, len(pairs), sum(p["suspicious"] for p in pairs)))
    lines.append("Observed bank windows only; 43 logs are NOT 43 independent trips. "
                 "Full distributions, gaps, overlaps and per-case support: private report.json.")
    return "\n".join(lines) + "\n"


def publish(out, rows, reader, execution):
    report = summarize(rows)
    report["source"] = reader.identity
    text = summary(report)
    values = {"report.json": d.canonical(report), "summary.txt": text.encode(),
              "per_episode.jsonl": b"".join(d.canonical(r) for r in rows),
              "inputs.json": d.canonical(dict(used=reader.used, source=reader.identity)),
              "execution.json": d.canonical(execution)}
    artifacts = {}
    for name, raw in values.items():
        d.save(out / name, raw)
        d.require((out / name).read_bytes() == raw, "Output roundtrip")
        artifacts[name] = d.digest(out / name)
    disk = [d.decode(line) for line in (out / "per_episode.jsonl").read_bytes().splitlines()]
    reconstructed = summarize(disk)
    saved = d.decode((out / "report.json").read_bytes())
    d.require(all(saved[k] == v for k, v in reconstructed.items()), "Disk reconstruction")
    reader.recheck()
    d.require(all(d.digest(out / n) == h for n, h in artifacts.items()), "Output corruption")
    d.save_marker(out / "verified.json", dict(status="PASS", schema=SCHEMA, scope=SCOPE,
                  query_authorized=False, artifacts=artifacts, source=reader.identity))
    print(text, end="", flush=True)
    print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
    print("A9.9 PASS", flush=True)


def guard(out):
    d.allocation(os.environ, socket.gethostname(), sys.version_info)
    d.require(out.parent == d.BASE and out.name.startswith("a9-dependence-")
              and out.resolve(strict=True) == out and out.is_dir()
              and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
              and not list(out.iterdir()), "Fresh empty private output required")
    d.require(Path(d.git("rev-parse", "--show-toplevel")) == Path.cwd(), "Checkout root required")
    d.require(d.git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra"),
              "Unexpected branch")
    d.require(not d.git("status", "--porcelain", "--untracked-files=all"), "Clean checkout required")
    d.require(not {"torch", "numpy", "navsim"}.intersection(sys.modules), "No ML runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    guard(args.out)
    os.umask(0o077)
    start = time.monotonic()
    revision = d.git("rev-parse", "HEAD")
    execution = dict(command=sys.argv, revision=revision, dirty=False,
                     host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
                     python=sys.version, platform=platform.platform(), seeds=None,
                     inference=False, scoring=False, retrieval=False, query_authorized=False,
                     sampling="full frozen bank; no tuning", source_verified_sha256=PIN,
                     source_files={str(p.relative_to(HERE.parent)): d.digest(p) for p in
                         list(HERE.glob("*.py")) + list(HERE.glob("*.md")) +
                         list(HERE.glob("*.sbatch")) + [HERE.parent / "a9_8" / "diagnose.py"]},
                     allocation={k: os.environ.get(k) for k in
                         ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                          "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES") + d.THREADS})
    try:
        diagnostics, index, histories, frames, reader = authenticate()
        rows = join(diagnostics, index, histories, frames)
        outside = [r for r in rows if r["map"] != SINGAPORE]
        d.require(len(outside) == 961 and sum(member(r, "R256_gt20") for r in outside) == 34,
                  "Singapore exclusion differs from A9.7")
        d.require(d.git("rev-parse", "HEAD") == revision
                  and not d.git("status", "--porcelain", "--untracked-files=all"), "Checkout changed")
        execution.update(exit_status=0, elapsed_before_publish_s=time.monotonic()-start)
        publish(args.out, rows, reader, execution)
    except BaseException as exc:
        d.save(args.out / "failure.json", d.canonical(dict(exit_status=1, error=repr(exc),
                                                        elapsed_s=time.monotonic()-start)))
        raise


if __name__ == "__main__":
    main()
