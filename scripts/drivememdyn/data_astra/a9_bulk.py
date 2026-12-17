"""A9.6 ID-only control, causal context and immutable run identity.

The frozen A9.5 implementation is reused, never patched or monkeypatched.
"""
import json
import math
import subprocess
from pathlib import Path

import a9_pilot as pilot
import a9_pilot_cpu as old
from a8_contract import read_json
from catalog_tables import canonical, require, sha, unique

SCHEMA = "a9.6-remainder-v1"
PILOT = pilot.transfer.BASE / "runtime" / old.RECOVERY
PILOT_SHA = "d8b366d0f4310e32de8e291f5e8526467430ee1ee7376983d0ba4e9916a32012"
EFFECTIVE = "e233ef12c3eed637b7d963d4f5650c11e4b3b475321a5bc1432a50db994801e7"
COUNT = 1164
SOURCE = Path(__file__).resolve().parent


def partition(pool, pending, excluded):
    """Control IDs only; no score-dependent choice, replacements or reserves."""
    for values in (pool, pending, excluded):
        require(len(values) == len(set(values)), "Duplicate partition ID")
        require(all(pilot.re.fullmatch("[0-9a-f]{16}", t) for t in values), "Invalid ID")
    a8 = set(pilot.contract.TOKENS)
    require(len(pool) == 1180 and len(pending) == 1176 and len(excluded) == 12
            and a8 <= set(pool) and set(pending) == set(pool)-a8
            and set(excluded) <= set(pending), "Wrong 1180 partition")
    remaining = sorted(set(pending)-set(excluded))
    require(len(remaining) == COUNT
            and a8 | set(excluded) | set(remaining) == set(pool)
            and not (a8 & set(excluded)), "Incomplete/disjoint partition")
    return dict(pool=sorted(pool), a8=sorted(a8), pilot=sorted(excluded), remaining=remaining)


def historical_manifest(out, context, report):
    """Use the OLD helper set, not today's *.py glob enlarged by A9.6."""
    manifest = read_json(pilot.cpu.regular(out / "manifest.json"))
    require(pilot.cpu.digest(out / "manifest.json") == report["manifest_sha256"],
            "Pilot manifest SHA changed")
    revision = manifest["revision"]
    require(revision == old.LEGACY and manifest["dirty"] is False, "Unknown pilot revision")
    prefix = "scripts/drivememdyn/data_astra/"
    # Enumerate the historical immediate tree, not the current helper glob.
    names = pilot.gpu.git("ls-tree", "--name-only", revision + ":" + prefix.rstrip("/")).splitlines()
    expected_names = {n for n in names if n.endswith(".py")}
    require(set(manifest["helpers"]) == expected_names, "Historical helper set changed")
    for name, pin in manifest["helpers"].items():
        raw = subprocess.check_output(["git", "show", revision + ":" + prefix + name])
        require(sha(raw) == pin, "Historical helper changed: " + name)
    # Identity fields independent of the historical helper glob/revision.
    current = pilot.identity(context, Path.cwd())
    current.update(revision=revision, helpers=manifest["helpers"])
    require(current == manifest, "Pilot causal identity changed")
    return manifest


def prepare(out):
    """Separate CPU preflight. Reads prior metrics here, emits ONLY ID controls."""
    require(pilot.cpu.digest(PILOT / "verified.json") == PILOT_SHA, "Unaccepted A9.5 marker")
    report = read_json(PILOT / "verified.json")
    causal = pilot.input_context(pilot.gpu.PACKAGE)
    historical_manifest(PILOT, causal, report)
    files = causal["files"]
    protocol = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, files, "a8_reference/protocol.json")
    info = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, files, "control/provenance.json")
    context = dict(causal, protocol=protocol, log_sha256=info["log_sha256"], adapter=report["adapter"])
    require(report["adapter"]["effective_protocol_id"] == EFFECTIVE
            and sha(canonical(old.effective_protocol(protocol)) + b"\n") == EFFECTIVE,
            "Effective TTC protocol changed")
    require(old.verify_all(PILOT, context, report["manifest_sha256"]) == report,
            "Pilot disk verification changed")
    require(len(report["accepted_markers"]) == 24
            and len(report["legacy_score_tokens"]) == 10, "Wrong pilot recovery coverage")
    assignment = pilot.gpu.read_pinned(pilot.gpu.PACKAGE, files, "control/assignment.json")
    groups = partition(assignment["pool"], assignment["pending"],
                       [e["point"]["token"] for e in causal["episodes"]])
    control = dict(schema=SCHEMA, groups=groups, pilot_verified_sha256=PILOT_SHA,
                   pilot_manifest_sha256=report["manifest_sha256"],
                   package_index_sha256=pilot.transfer.INDEX,
                   effective_protocol_id=EFFECTIVE, query_authorized=False)
    if out.exists():
        require(read_json(pilot.cpu.regular(out)) == control, "Control changed")
    else:
        pilot.save_atomic(out, control)
    print("CONTROL_SHA256=" + pilot.cpu.digest(out), flush=True)
    return control


def control_file(out):
    control = read_json(pilot.cpu.regular(out / "control.json"))
    require(control["schema"] == SCHEMA and control["pilot_verified_sha256"] == PILOT_SHA
            and control["package_index_sha256"] == pilot.transfer.INDEX
            and control["effective_protocol_id"] == EFFECTIVE
            and control["query_authorized"] is False, "Foreign bulk control")
    g = control["groups"]
    require(partition(g["pool"], sorted(set(g["pool"])-set(g["a8"])), g["pilot"]) == g,
            "Bulk partition changed")
    causal = pilot.input_context(pilot.gpu.PACKAGE)
    require(sorted(e["point"]["token"] for e in causal["episodes"]) == g["pilot"]
            and pilot.cpu.digest(PILOT / "manifest.json") == control["pilot_manifest_sha256"],
            "Pilot ID/manifest control changed")
    require(set(control) == {"schema", "groups", "pilot_verified_sha256", "pilot_manifest_sha256",
                            "package_index_sha256", "effective_protocol_id", "query_authorized"},
            "Unexpected control fields")
    return control


def input_context(package, control):
    """Read causal tables and ID control only. Never read offline or pilot scores."""
    context = pilot.gpu.input_context(package)
    files = context["files"]
    assignment = pilot.gpu.read_pinned(package, files, "control/assignment.json")
    groups = control["groups"]
    require(partition(assignment["pool"], assignment["pending"], groups["pilot"]) == groups,
            "Assignment/control mismatch")

    def table(name, key):
        raw = pilot.cpu.pinned(package, files, "inputs/a7/" + name + ".jsonl").read_bytes()
        rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        result = {r[key]: r for r in rows}
        require(len(result) == len(rows), "Duplicate " + name)
        return result

    histories, frames, cameras = (table("bank_history", "token"), table("bank_frames", "token"),
                                  table("bank_cameras", "path"))
    require(set(histories) == set(groups["pool"]), "History center set changed")
    episodes, photos = [], {}
    for token in groups["remaining"]:
        h = histories[token]
        fs = [frames[t] for t in h["frame_ids"]]
        f, command = fs[-1], fs[-1]["driving_command"]
        require(len(command) == 4 and command.count(1) == 1
                and all(v in (0, 1) for v in command), "Invalid command")
        label = ("left", "forward", "right", "unknown")[command.index(1)]
        require(label != "unknown" and f["index"] >= 10, "Invalid center")
        p = dict(token=token, log=h["log_name"], prefix=h["session_id"], index=f["index"],
                 time_us=h["timestamp_us"], cell=f["map_name"] + "/" + label, keep=True)
        require(p["log"].rsplit("_", 2)[0] == p["prefix"]
                and pilot.cpu.relative(p["log"]).name == p["log"], "Unsafe/mismatched log")
        e = dict(point=p, history=h, frames=fs)
        pilot.a8.causal_frames(e)
        require(len(set(h["frame_ids"])) == 11, "Duplicate history")
        for frame in fs:
            require(len(frame["driving_command"]) == len(frame["ego_dynamic_state"]) == 4
                    and all(type(v) in (float, int) and math.isfinite(v)
                            for v in frame["driving_command"] + frame["ego_dynamic_state"]),
                    "Invalid status")
            for path in frame["camera_paths"]:
                row, pin = cameras[path], files["inputs/photos/" + path]
                require(row["size"] == pin["size"] and row["sha256"] == pin["sha256"],
                        "Camera index mismatch")
                photos[path] = row["sha256"]
        episodes.append(e)
    require(len(episodes) == COUNT, "Wrong remainder")
    return dict(context, episodes=episodes, photos=photos)


def identity(context, out):
    value = pilot.identity(context, Path.cwd())
    return dict(value, schema=SCHEMA, selection_rule="sorted pool minus A8 IDs minus accepted A9.5 IDs",
                control_sha256=pilot.cpu.digest(out / "control.json"),
                effective_protocol_id=EFFECTIVE,
                launchers={p.name: pilot.cpu.digest(p) for p in SOURCE.iterdir()
                           if p.name.startswith(("a9_bulk", "run_a9_bulk"))
                           and p.suffix in (".sh", ".sbatch")})


if __name__ == "__main__":
    import sys
    require(len(sys.argv) == 3 and sys.argv[1] == "prepare",
            "Use a9_bulk.py prepare CONTROL_JSON (CPU preflight, no jobs submitted)")
    prepare(Path(sys.argv[2]).resolve())
