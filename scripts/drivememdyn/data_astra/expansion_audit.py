"""E2.1: host verifies A6, container scans trusted A2 metadata. No role assignment."""
import hashlib
import json
import socket
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def prepare():
    from expansion_screen import ROOT, SPLITS, check, load_inputs, read, screen, AUDIT_SHA
    from audit_groups import intervals

    data = load_inputs()
    audit = json.loads(read(Path.home() / "dataastra-a6.Mp0vtHU6/groups.json", {}, AUDIT_SHA))

    def load(name):
        path = (ROOT / name).resolve(strict=True)
        return json.loads(read(path, {}, data["hashes"][str(path)]))

    e2 = screen(data, audit, load)
    review = e2["review_only_zero_based_sorted_prefix_indices"]
    training = e2["training_history_indices"]
    check(e2["counts"] == dict(training_history=20, unknown=57, reserved_history=16)
          and training == [1, 18, 42, 48, 52, 60, 61, 71, 72, 75, 78, 90, 110, 118,
                           123, 124, 126, 128, 132, 149], "E2 changed")
    protected = set(data["points"])
    bindings = {}
    extra_roles = defaultdict(set)
    missing = Counter()

    def record(row, source):
        sid = row["session_id"]
        role = row.get("role")
        allowed = role in ("train", "fit", "memory")
        if source != "split":
            extra_roles[sid].add(str(role))
        token = row.get("token")
        if not isinstance(token, str) or not token:
            missing[source] += 1
            return
        if not allowed:
            protected.add(token)
        check(bindings.setdefault(token, sid) == sid, "Historical session conflict")

    for name in SPLITS:
        for row in load(name + "/splits.json")["records"]:
            record(row, "split")
    for version in ("v2", "v3_30gb"):
        obj = load("selector_data_expansion_" + version + "/selection.json")
        for key in ("records", "legacy_training_records"):
            for row in obj.get(key, []):
                record(row, version + ":" + key)
    logs = data["metadata"]["logs"]
    overlaps = sorted({sid for pair in intervals(logs) for sid in pair})
    return dict(review=review, training=training, protected=sorted(protected), donors=data["donors"],
                navtest=data["navtest"]["tokens"], bindings=bindings, missing=missing,
                extra_roles={s: sorted(v) for s, v in extra_roles.items()}, overlaps=overlaps,
                navtrain=data["navtrain"], digest=data["archives"]["summary"]["A2_sha256"],
                expected={n: r["counts"].get("metadata_5s", 0)
                          for n, r in data["archives"]["logs"].items()})


def scan(d, history_observer=None):
    import audit_metadata as a2
    from audit_stride import select

    navtest, protected = set(d["navtest"]), set(d["protected"])
    names = sorted(d["expected"])
    prefixes = sorted({n.rsplit("_", 2)[0] for n in names})
    if len(names) != 1192 or len(prefixes) != 162:
        raise ValueError("Unexpected NAVTRAIN inventory")
    groups = {prefixes[i]: i for i in d["review"]}
    flags = defaultdict(set)
    totals = defaultdict(Counter)
    keep = {}
    donors = set(d["donors"])
    checked, rejected = set(), set()
    for sid, i in groups.items():
        if sid in d["overlaps"]:
            flags[i].add("vehicle_time")
        if sid in d["extra_roles"]:
            flags[i].add("selection_review")

    def observe(name, row, frames, t, breaks, valid, poses, selected):
        def continuous(i):
            return (10 <= i < len(t)-10 and breaks[i+10] == breaks[i-10]
                    and a2.duration_ok(t, i, i+10, 5))

        for j, frame in enumerate(frames):
            if frame["token"] in donors:
                checked.add(frame["token"])
                if not continuous(j):
                    rejected.add(frame["token"])
        sid = row["prefix"]
        if history_observer is not None:
            history_observer(name, sid, frames, t, breaks, valid, poses, selected, continuous)
        if sid not in groups:
            return
        i = groups[sid]
        counts = totals[i]
        tokens = {f["token"] for f in frames}
        if len(tokens) != len(frames) or not all(tokens) or row["counts"]["log_name_mismatch"]:
            raise ValueError("Invalid frame identity")
        for label, forbidden in (("navtest", navtest), ("reserved_or_A4", protected)):
            if tokens & forbidden:
                flags[i].add(label)
                counts[label] += len(tokens & forbidden)
        for token in tokens:
            other = d["bindings"].get(token)
            if other is not None:
                counts["historical_tokens"] += 1
                if other != sid:
                    flags[i].add("historical_identity")
        rows = select(frames, t, breaks, valid, poses, selected, name, sid)
        if len(rows) != d["expected"][name]:
            raise ValueError("A3 metadata mismatch: " + name)
        # A7 rejected discontinuities: do not fill a rejected centre from reserve.
        n = sum(p["keep"] and continuous(p["index"]) for p in rows)
        counts.update(windows=len(rows), keep=n, logs=int(n > 0),
                      rejected_time=sum(p["keep"] for p in rows)-n)
        if n:
            keep[name] = n

    report = a2.audit(a2.ROOT, d["navtrain"].encode(), observe)
    sha = hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if sha != d["digest"] or set(totals) != set(groups.values()):
        raise ValueError("A2 snapshot or coverage changed")
    if len(checked) != 1182 or rejected != {"61b6d275cfb45852", "c4e5391675975c60"}:
        raise ValueError("A7 time control mismatch")
    for key in ("repeat_across_logs", "missing_token", "repeat_within_log"):
        if report["summary"]["totals"].get(key, 0):
            raise ValueError("Unresolved global token integrity: " + key)
    summary = defaultdict(Counter)
    for i, counts in totals.items():
        if not counts["keep"]:
            flags[i].add("no_keep")
        label = "training" if i in d["training"] else "unknown"
        summary[label].update(counts)
        summary[label].update(groups=1, flagged=int(bool(flags[i])))
    return dict(scope="E2.1_metadata_only_no_admission", bank_changed=False,
                query_authorized=False, a2_sha256=sha, summary=summary, control_keep=1180,
                missing_manifest_tokens=d["missing"],
                selection_roles={i: d["extra_roles"][s] for s, i in groups.items()
                                 if s in d["extra_roles"]},
                flags={i: sorted(v) for i, v in flags.items() if v},
                keep_by_sorted_navtrain_log_index={i: keep[n] for i, n in enumerate(names) if n in keep})


def main(multiscale=False):
    if socket.gethostname().split(".")[0] != "astra" or Path.home() != Path("/home/egorov"):
        sys.exit("Expected egorov@astra")
    payload = prepare()
    if multiscale:
        raw = (Path.home() / "dataastra-e21.JjwOxXWi/audit.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "ab6057bdcfafcbc41e0d666421707fb00005c2820579b2b89f025c97495033da":
            raise ValueError("E2.1 reference changed")
    folder = Path(__file__).parent
    modules = ["audit_metadata", "audit_camera_archives", "audit_stride", "expansion_audit"]
    if multiscale:
        modules.append("expansion_history")
    loader = """
import sys, types
for name in sys.argv.pop(1).split(','):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(sys.argv.pop(1), name+'.py', 'exec'), vars(mod))
import json
print(json.dumps(mod.scan(json.load(sys.stdin)), sort_keys=True, separators=(',', ':')))
"""
    sources = [(folder / (name + ".py")).read_text(encoding="utf8") for name in modules]
    subprocess.run(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=",
                    "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
                    "egorov_drivesuprim", "/opt/conda/envs/drivesuprim/bin/python",
                    "-Bu", "-c", loader, ",".join(modules), *sources],
                   input=json.dumps(payload).encode(), check=True)


if __name__ == "__main__":
    main()
