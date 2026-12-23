"""E4.2 + E5: export existing plan150 candidates on Astra, without assigning split roles."""
import json
import os
import shutil
import socket
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from catalog_tables import canonical, encoded, require, sha, unique
from expansion_download import ROOT, PIN, digest
from expansion_history import PLANS
from expansion_pilot import HISTORY

SOURCE = ROOT.parent / "dataastra-e35.zmz9k7_m"
INDEX = "62f195622954d065dcaafcd8b82caaa3b8dd5841cd495da138a2b47632082421"
MARKER = "4398a1687128274e4ccd86781991755f4edbdf82caaa20948960b4c4b5f60906"
SCREEN = "ab6057bdcfafcbc41e0d666421707fb00005c2820579b2b89f025c97495033da"


def project(data):
    import audit_metadata as a2
    from catalog_build import observation, offline_check
    from expansion_extract import histories

    frames, checks = {}, {}
    views = {"5": [], "10_paired": [], "10_independent": []}

    def report(name, sid, raw, seconds, stride, paired):
        if seconds not in (5, 10):
            return
        for i in sorted(stride | paired):
            ids = []
            for j in range(i - 2*seconds, i+1):
                row = observation(name, sid, j, raw[j])
                token = row["token"]
                require(frames.setdefault(token, row) == row, "Frame identity conflict")
                ids.append(token)
            h = dict(token=ids[-1], log_name=name, session_id=sid,
                     timestamp_us=row["timestamp_us"], frame_ids=ids)
            if seconds == 5:
                views["5"].append(h)
                point = dict(token=ids[-1], index=i, log=name, time_us=h["timestamp_us"],
                             cell=row["map_name"] + "/")
                checks[ids[-1]] = offline_check(raw, point)
            else:
                if i in paired:
                    views["10_paired"].append(h)
                if i in stride:
                    views["10_independent"].append(h)

    def log_hashes():
        return {n: digest(a2.ROOT / (n + ".pkl")) for n in data["logs"]}

    pins = log_hashes()
    histories(data, report, check_selection=True)
    require(pins == log_hashes(), "Log changed during projection")
    return dict(frames=frames, views=views, checks=checks, pins=pins)


def container(data):
    modules = ["audit_metadata", "audit_camera_archives", "audit_stride", "catalog_tables",
               "catalog_build", "expansion_audit", "expansion_history", "expansion_pilot",
               "expansion_download", "expansion_extract", "expansion_pack"]
    loader = """
import sys, types, json
for name in sys.argv.pop(1).split(','):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(sys.argv.pop(1), name+'.py', 'exec'), vars(mod))
sys.stdout.buffer.write(mod.canonical(mod.project(json.load(sys.stdin))))
"""
    sources = [(Path(__file__).parent / (name + ".py")).read_text(encoding="utf8") for name in modules]
    raw = subprocess.check_output(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=",
                                   "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
                                   "egorov_drivesuprim", "/opt/conda/envs/drivesuprim/bin/python",
                                   "-Bu", "-c", loader, ",".join(modules), *sources],
                                  input=canonical(data))
    return json.loads(raw, object_pairs_hook=unique)


def validate(p, photos, origins, excluded):
    frames, views = p["frames"], p["views"]
    base = {h["token"]: h for h in views["5"]}
    require(len(base) == 1847 and set(base) == set(p["checks"]), "Changed centre set")
    used = set()
    for label, total in (("5", 1847), ("10_paired", 1789), ("10_independent", 1799)):
        rows = views[label]
        require(len(rows) == len({r["token"] for r in rows}) == total, "View mismatch: " + label)
        for h in rows:
            ids = h["frame_ids"]
            fs = [frames[t] for t in ids]
            require(len(ids) == (11 if label == "5" else 21) and ids[-1] == h["token"]
                    and fs[-1]["timestamp_us"] == h["timestamp_us"]
                    and all(f["log_name"] == h["log_name"] and f["session_id"] == h["session_id"]
                            and f["token"] == t for t, f in zip(ids, fs))
                    and all(b["index"] == a["index"]+1 and 450000 <= b["timestamp_us"]-a["timestamp_us"] <= 550000
                            for a, b in zip(fs, fs[1:])), "Non-causal history")
            if label == "10_paired":
                require(ids[-11:] == base[ids[-1]]["frame_ids"], "Paired suffix mismatch")
            used.update(ids)
    require(used == set(frames) and not used & excluded and len(used) == 21565, "Frame set conflict")
    paths = {path for f in frames.values() for path in f["camera_paths"]}
    require(paths == set(photos) and len(paths) == 64695, "Image set conflict")
    require({h["log_name"] for h in base.values()} == set(p["pins"]) and len(p["pins"]) == 91,
            "Log set conflict")
    counts = Counter(h["session_id"] for h in base.values())
    require(set(counts) == set(origins) and Counter(origins.values()) ==
            {"training_history": 20, "unknown": 49}, "Provenance changed")
    totals = Counter()
    for sid, n in counts.items():
        totals[origins[sid]] += n
    require(totals == {"training_history": 473, "unknown": 1374}, "Origin counts changed")
    return dict(totals=totals, groups={sid: dict(origin=origins[sid], count=n,
                role="candidate_only") for sid, n in counts.items()})


def main():
    from a9_pack_io import Writer, relative, regular
    from a9_transfer import NAME, INDEX as OLD
    from audit_groups import read
    from catalog_inputs import load_inputs
    from expansion_audit import prepare

    home = Path.home()
    require(socket.gethostname().split(".")[0] == "astra" and home == Path("/home/egorov")
            and SOURCE.resolve(strict=True) == SOURCE, "Expected Astra E3.5")
    os.umask(0o077)

    def load(path, pin):
        regular(path)
        return json.loads(read(path, {}, pin), object_pairs_hook=unique)

    marker = load(SOURCE / "verified.json", MARKER)
    photos = load(SOURCE / "index.json", INDEX)
    ref = load(home / "dataastra-e22.wp9lepEi/history.json", HISTORY)
    audit = load(home / "dataastra-e21.JjwOxXWi/audit.json", SCREEN)
    old = load(ROOT.parent / NAME / "index.json", OLD)["files"]
    hashes = {r["sha256"] for r in photos.values()}
    require(marker["manifest"] == PIN and marker["history"] == HISTORY and marker["index_sha256"] == INDEX
            and len(hashes) == 64695 and not hashes & {r["sha256"] for n, r in old.items()
            if n.startswith("inputs/photos/")} and not audit["flags"], "E4 evidence conflict")
    data = load_inputs()
    screen = prepare()
    logs = data["metadata"]["logs"]
    prefixes = sorted({r["prefix"] for r in logs.values()})
    names = sorted(logs)
    selected = {names[j]: logs[names[j]] for j in PLANS["plan150"]}
    origins = {}
    for name, row in selected.items():
        sid = row["prefix"]
        i = prefixes.index(sid)
        require(i in screen["review"] and sid not in data["groups"], "Reserved prefix")
        origins[sid] = "training_history" if i in screen["training"] else "unknown"
    print("E4.2: reconstructing the frozen 91-log selection", flush=True)
    p = container(dict(navtrain=data["navtrain"], logs=selected,
                       expected=ref["by_sorted_navtrain_log_index"], table=ref["tables"]["plan150"]))
    require(set(p["pins"]) == set(selected), "Unexpected log names")
    assignment = validate(p, photos, origins, set(screen["protected"]) | set(screen["navtest"]))
    failures = [r for r in p["checks"].values() if not r["passed"]]
    require(not failures, f"Offline structural review needed: {len(failures)} {failures[:2]}")
    base = ROOT.parent / "drivemem_data/navsim_logs/trainval"
    size = sum(regular(base / (n + ".pkl")).st_size for n in selected)
    require(shutil.disk_usage(ROOT.parent).free > size + 13297738481 + 32*2**30, "Low free space")
    out = Path(tempfile.mkdtemp(prefix="dataastra-e5-pack.", dir=str(ROOT.parent)))
    print("OUTPUT=" + str(out), flush=True)
    writer = Writer(out)
    for label, rows in p["views"].items():
        writer.raw(f"inputs/history_{label}.jsonl", encoded("bank_history", rows))
    writer.raw("inputs/frames.jsonl", encoded("bank_frames", p["frames"].values()))
    writer.json("control/assignment.json", assignment)
    writer.json("control/provenance.json", dict(e21=SCREEN, e22=HISTORY, e35=MARKER, index=INDEX,
                v1_index=OLD, manifest=PIN, source_sha256=digest(Path(__file__))))
    writer.raw("offline_only/checks.jsonl", encoded("offline_checks", p["checks"].values()))
    for name, pin in sorted(p["pins"].items()):
        historical = data["historical_log_hashes"].get(name, [])
        require(not historical or set(historical) == {pin}, "Conflicting historical log hash")
        writer.copy("offline_only/trainval/" + name + ".pkl", base / (name + ".pkl"), pin)
    for i, (name, row) in enumerate(sorted(photos.items()), 1):
        writer.copy("inputs/photos/" + name, SOURCE / "photos" / relative(name), row["sha256"])
        if i % 10000 == 0:
            print("JPEG", i, flush=True)
    summary = dict(groups=69, logs=91, origins=assignment["totals"], centres=1847,
                   centres_sha256=sha(canonical(sorted(p["checks"]))),
                   paired10=1789, independent10=1799, images=64695,
                   payload_bytes=sum(r["size"] for r in writer.index.values()))
    pin = writer.finish(dict(schema="dataastra-e5-candidates-v1", summary=summary,
                        bank_changed=False, query_authorized=False, bank_authorized=False))
    print(json.dumps(summary, sort_keys=True))
    print("E5 PASS", out, "FILES", len(writer.index)-1, "INDEX", writer.index["index.json"]["sha256"],
          "VERIFIED", pin)


if __name__ == "__main__":
    main()
