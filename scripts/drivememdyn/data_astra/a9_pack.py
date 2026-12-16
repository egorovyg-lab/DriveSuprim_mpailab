"""A9.2 host-only packaging. No network, Docker, GPU, deserialization or scoring.

Run: python3 -B scripts/drivememdyn/data_astra/a9_pack.py
Only verified.json signifies success. Failed fresh directories remain unaccepted.
"""
import getpass
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import a8_run as a8
import a9_inventory as audit
from a8_contract import TOKENS, read_json
from a8_runtime import causal_frames
from a9_pack_io import Writer, photos, regular, relative
from audit_groups import NAVTEST
from catalog_run import ROOT, SOURCE, git
from catalog_tables import FIELDS, canonical, encoded, require, sha, unique


PENDING_SHA = "ded82e2b68b3a0e729f0c5bc813b7e5fdf9a047f62fba8659d2fc12f80342050"
PROTOCOL_SHA = "c75a6b76100ba976e2cdc6ccf40e4e66e3af4be09951bbe6776fc8c14946c300"
A91 = dict(pending=1176, pending_sha256=PENDING_SHA, groups=29, logs=43,
           unique_frames=9629, unique_photos=28887, archives=14, photo_bytes=6124072628)


def table(root, request, name, key):
    path = root / (name + ".jsonl")
    regular(path)
    raw = path.read_bytes()
    require(sha(raw) == request["a7_pins"][str(path)], "Changed A7 " + name)
    rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows) and all(set(r) == FIELDS[name] for r in rows),
            "Duplicate/schema mismatch in " + name)
    return result


def project(inputs, request, a7):
    pool = request["selection"]["pool"]
    require(pool == sorted(set(pool)) and len(pool) == 1180 and TOKENS <= set(pool),
            "Frozen pool changed")
    histories = table(a7, request, "bank_history", "token")
    frames = table(a7, request, "bank_frames", "token")
    cameras = table(a7, request, "bank_cameras", "path")
    offline = table(a7, request, "offline_checks", "token")
    selected, used, paths = [], set(), set()
    for token in pool:
        p, h = inputs["points"][token], histories[token]
        require(p["keep"] is True and inputs["groups"][p["prefix"]]["role"] == "bank"
                and offline[token]["passed"] is True, "Unauthorized center")
        fs = [frames[t] for t in h["frame_ids"]]
        require(len(h["frame_ids"]) == len(set(h["frame_ids"])) == 11
                and h["session_id"] == p["prefix"] and h["log_name"] == p["log"],
                "Invalid history")
        causal_frames(dict(point=p, history=h, frames=fs))
        selected.append(h)
        used.update(h["frame_ids"])
        paths.update(path for f in fs for path in f["camera_paths"])
    require(len(paths) == len(used) * 3, "Camera/frame collision")
    return dict(bank_history=selected, bank_frames=[frames[t] for t in sorted(used)],
                bank_cameras=[cameras[p] for p in sorted(paths)])


def log_sources(inputs, request, projection, a7, base):
    report_path = a7 / "report.json"
    regular(report_path)
    raw = report_path.read_bytes()
    require(sha(raw) == request["a7_pins"][str(report_path)], "A7 report changed")
    pins = json.loads(raw, object_pairs_hook=unique)["log_sha256"]
    result = {}
    for log in sorted({h["log_name"] for h in projection["bank_history"]}):
        require(relative(log).name == log, "Unsafe log")
        name = log + ".pkl"
        pin = pins[name]
        historical = inputs.get("historical_log_hashes", {}).get(log, [])
        require(not historical or set(historical) == {pin}, "Conflicting historical log pins")
        source = base / "drivemem_data/navsim_logs/trainval" / name
        regular(source)  # No container-path fallback, mount, permission fix or alternate source.
        result[name] = (source, pin)
    return result


def reference(writer, root):
    report = read_json(root / "verified.json")
    names = ["verified.json", "execution.json", "request.json", "check.json", "inference.json",
             "exports.json", "protocol.json", "score_complete.json"]
    names += [folder + "/" + t + ".json"
              for folder in ("exports", "scores", "episodes") for t in sorted(TOKENS)]
    names += [phase + "_runtime.json" for phase in ("check", "prepare", "infer", "score")]
    names += sorted(n for n in report["artifacts"] if n.startswith("code/")
                    and relative(n).suffix in (".py", ".sh"))
    for name in names:
        pin = audit.MARKER if name == "verified.json" else report["artifacts"][name]
        writer.copy("a8_reference/" + name, root / name, pin)


def check_pins(inputs, request):
    for pins in (inputs["hashes"], request["a7_pins"]):
        for name, pin in pins.items():
            path = Path(name)
            if not path.is_absolute():
                require(path in (NAVTEST, NAVTEST.with_name("navtrain.yaml")),
                        "Unexpected relative pin: " + name)
                path = ROOT / path
            regular(path)
            require(a8.pre.digest(path) == pin, "Historical input changed: " + name)


def reuse_photos(writer, wanted, previous):
    # Treat the failed run as untrusted bytes, never as a manifest or accepted run.
    require(previous.resolve(strict=True) == previous and previous.is_dir()
            and not (previous / "verified.json").exists(), "Expected an unfinished photo source")
    for name, row in sorted(wanted.items()):
        source = previous / "inputs/photos" / relative(name)
        require(regular(source).st_size == row["size"], "Wrong photo size: " + name)
        writer.copy("inputs/photos/" + name, source, row["sha256"])


def main():
    require(sys.argv[1:] in ([], ["--reuse-mxltpkct"]) and socket.gethostname().split(".")[0] == "astra"
            and getpass.getuser() == "egorov", "Expected egorov@astra, no arguments")
    os.chdir(str(ROOT))
    require(git("branch", "--show-current") == "DriveMemDyn-DataAstra"
            and not git("status", "--porcelain"), "Expected clean DataAstra checkout")
    revision = git("rev-parse", "HEAD")
    start = time.monotonic()
    state = (ROOT / "docs/drivememdyn/STATE.md").read_text(encoding="utf-8")
    require(all(pin in state for pin in (PENDING_SHA, PROTOCOL_SHA, audit.MARKER)),
            "STATE checkpoint does not contain accepted pins")
    inputs, request = a8.frozen_inputs()
    check_pins(inputs, request)
    pilot = audit.audit_pilot(audit.PILOT, audit.MARKER)
    todo = audit.inventory(inputs, request)
    require(all(todo[k] == v for k, v in A91.items()) and len(todo["cells"]) == 12
            and pilot["artifacts"] == 186 and pilot["protocol_sha256"] == PROTOCOL_SHA,
            "A9.1 checkpoint changed")
    a7 = Path.home() / "dataastra-a7.pglltlnu"
    projection = project(inputs, request, a7)
    logs = log_sources(inputs, request, projection, a7, a8.BASE)
    wanted = {r["path"]: r for r in projection["bank_cameras"]}
    require(a8.BASE.resolve(strict=True) == a8.BASE, "Unsafe base")
    archive_root = a8.BASE / "drivemem_data/.downloads/drivemem_camera"
    archives = sorted({r["archive"] for r in wanted.values()})
    for name in archives:
        path = archive_root / relative(name)
        stat = regular(path)
        pin = request["archives"][name]
        require((stat.st_size, stat.st_mtime_ns) == (pin["size"], pin["mtime_ns"]),
                "Archive changed: " + name)
        with path.open("rb") as stream:
            require(stream.read(2) == b"\x1f\x8b", "Unreadable gzip header: " + name)
    # Conservative payload space estimate; an observation, not a quota guarantee.
    needed = sum(r["size"] for r in wanted.values()) + sum(p.stat().st_size for p, _ in logs.values())
    require(shutil.disk_usage(a8.BASE).free >= needed + 1024**3, "Insufficient free space")
    os.umask(0o077)
    out = Path(tempfile.mkdtemp(prefix="dataastra-a9-pack.", dir=str(a8.BASE)))
    print("PACK_DIR=" + str(out), flush=True)
    writer = Writer(out)
    try:
        for name, rows in projection.items():
            writer.raw("inputs/a7/" + name + ".jsonl", encoded(name, rows))
        for name, (source, pin) in logs.items():
            writer.copy("offline_only/trainval/" + name, source, pin)
        if sys.argv[1:]:
            previous = a8.BASE / "dataastra-a9-pack.mxltpkct"
            print("RECHECK AND COPY JPEG", len(wanted), "from", previous, flush=True)
            reuse_photos(writer, wanted, previous)
        else:
            photos(writer, wanted, archive_root, request["archives"])
        reference(writer, audit.PILOT)
        writer.json("control/assignment.json", dict(
            pool=request["selection"]["pool"], pilot=sorted(TOKENS),
            pending=sorted(set(request["selection"]["pool"]) - TOKENS),
            selection_sha256=a8.pre.SELECTION, query_authorized=False))
        writer.json("control/provenance.json", dict(
            schema="dataastra-a9-pack-v1", revision=revision, dirty=False,
            host=socket.gethostname(), python=sys.version, command=sys.argv,
            a9_1=todo, a8=pilot, a7_pins=request["a7_pins"], input_pins=inputs["hashes"],
            log_sha256={n: pin for n, (_, pin) in logs.items()},
            sources={p.name: a8.pre.digest(p) for p in
                     (SOURCE / "a9_pack.py", SOURCE / "a9_pack_io.py")},
            limits=["Packaging only; no A9.3 or compute authorization.",
                    "Only inputs/a7 and inputs/photos are observation inputs.",
                    "Assignment is not a causal availability feature.",
                    "Raw pickles are offline-only; other centers are not authorized.",
                    "A8 original verified.json references intentionally omitted cache/photos.",
                    "No new JPEG decoding; byte SHA reuses accepted A7 decode evidence."]))
        writer.json("control/layout.json", dict(
            inputs="Causal A7 projection and unique photos at original relative paths.",
            offline_only="Pinned raw log bytes, never deserialize or expose to model here.",
            a8_reference="Original pilot evidence/provenance; no caches or duplicate photos.",
            transfer="Use index.json relative paths/size/SHA to exclude verified destination files.",
            counts={n: len(r) for n, r in projection.items()}, logs=len(logs)))
        require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"),
                "Checkout changed")
        check_pins(inputs, request)
        require(audit.audit_pilot(audit.PILOT, audit.MARKER) == pilot, "Pilot changed")
        summary = dict(revision=revision, episodes=len(projection["bank_history"]),
                       frames=len(projection["bank_frames"]), photos=len(wanted),
                       archives=len(archives), logs=len(logs), payload_files=len(writer.index),
                       payload_bytes=sum(r["size"] for r in writer.index.values()))
        pin = writer.finish(dict(schema="dataastra-a9-pack-v1", summary=summary, revision=revision,
                                 elapsed_s=time.monotonic()-start, query_authorized=False))
        print(json.dumps(summary, sort_keys=True))
        print("INDEX_SHA256=" + writer.index["index.json"]["sha256"])
        print("VERIFIED_SHA256=" + pin, flush=True)
        print("A9.2 PACK PASS (preparation only; no transfer or computations)", flush=True)
    except Exception:
        print("A9.2 STOP; unaccepted fresh directory retained: " + str(out), flush=True)
        raise


if __name__ == "__main__":
    main()
