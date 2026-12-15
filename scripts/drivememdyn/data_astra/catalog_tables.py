"""A7 wire schemas, causal projection and independent saved-table verification.

Only bank_history, bank_frames and bank_cameras are the observation projection.
Identifiers are join/exclusion keys, never similarity features. No cache is built.
"""
import hashlib
import json
import math
import os


VERSION = "dataastra-catalog-v1"
FIELDS = {
    "inventory": {"log", "prefix", "token", "index", "time_us", "keep", "cell", "role", "frame_ids"},
    "frames": {"token", "log_name", "session_id", "index", "timestamp_us", "map_name",
               "driving_command", "ego_dynamic_state", "camera_paths"},
    "cameras": {"path", "archive", "member", "size", "sha256"},
    "bank_history": {"token", "log_name", "session_id", "timestamp_us", "frame_ids"},
    "bank_frames": {"token", "log_name", "session_id", "index", "timestamp_us", "map_name",
                    "driving_command", "ego_dynamic_state", "camera_paths"},
    "bank_cameras": {"path", "archive", "member", "size", "sha256"},
    "offline_checks": {"token", "passed", "reasons", "sampling", "window_indices"},
    "artifacts": {"token", "cache", "candidates", "scores"},
}
KEYS = {name: "token" for name in FIELDS}
KEYS.update(cameras="path", bank_cameras="path")
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ordered(name, rows):
    return sorted(rows, key=lambda row: row[KEYS[name]])


def encoded(name, rows):
    return b"".join(canonical(row) + b"\n" for row in ordered(name, rows))


def projection(inventory, frames, cameras, donors):
    positions = {row["token"]: row for row in inventory}
    histories = []
    for token in sorted(donors):
        row = positions[token]
        histories.append(dict(token=token, log_name=row["log"], session_id=row["prefix"],
                              timestamp_us=row["time_us"], frame_ids=row["frame_ids"]))
    ids = {t for row in histories for t in row["frame_ids"]}
    bank_frames = [row for row in frames if row["token"] in ids]
    paths = {p for row in bank_frames for p in row["camera_paths"]}
    return histories, bank_frames, [row for row in cameras if row["path"] in paths]


def finite_vector(value):
    return (isinstance(value, list) and len(value) == 4
            and all(type(x) in (float, int) and math.isfinite(x) for x in value))


def verify(tables, points, groups, donors):
    """Rebuild joins and the complete allowlisted bank view from saved bytes."""
    require(set(tables) == set(FIELDS), "Undeclared/missing table")
    indexed = {}
    for name, rows in tables.items():
        require(isinstance(rows, list), "Expected table rows")
        for row in rows:
            require(set(row) == FIELDS[name], "Undeclared/missing field in " + name)
        keys = [row[KEYS[name]] for row in rows]
        require(len(set(keys)) == len(keys), "Duplicate key in " + name)
        require(keys == sorted(keys), "Noncanonical row order in " + name)
        indexed[name] = dict(zip(keys, rows))
    inv, frames, cameras = (indexed[n] for n in ("inventory", "frames", "cameras"))
    require(inv.keys() == points.keys(), "Inventory token mismatch")
    expected_donors = {t for t, p in points.items()
                       if p["keep"] and groups[p["prefix"]]["role"] == "bank"}
    require(set(donors) == expected_donors, "Unauthorized donor set")
    owners, used_paths, used_ids = {}, {}, set()
    for token, row in inv.items():
        p = points[token]
        require({k: row[k] for k in p} == p, "Changed source position/flag")
        role = groups[p["prefix"]]["role"]
        require(row["role"] == role, "Changed role")
        ids = row["frame_ids"]
        require(len(ids) == len(set(ids)) == 11 and ids[-1] == token, "Invalid causal window")
        window = []
        for offset, frame_id in enumerate(ids):
            require(frame_id in frames, "Missing frame")
            f = frames[frame_id]
            require((f["log_name"], f["session_id"], f["index"]) ==
                    (p["log"], p["prefix"], p["index"] - 10 + offset),
                    "Cross-log or invalid frame index")
            require(owners.setdefault(frame_id, role) == role, "Cross-role frame collision")
            require(f["map_name"] == p["cell"].split("/")[0], "History map mismatch")
            require(type(f["timestamp_us"]) is int and finite_vector(f["driving_command"])
                    and finite_vector(f["ego_dynamic_state"]), "Invalid frame observation")
            command = f["driving_command"]
            require(command.count(1) == 1 and command.count(0) == 3, "Ambiguous command")
            paths = f["camera_paths"]
            require(isinstance(paths, list) and len(set(paths)) == len(paths) == 3,
                    "Incomplete camera triple")
            for cam, path in zip(CAMERAS, paths):
                require(path in cameras and path.split("/") ==
                        [f["log_name"], cam, path.split("/")[-1]], "Missing/substituted camera")
                require(used_paths.setdefault(path, frame_id) == frame_id,
                        "Camera path reused by another frame")
            used_ids.add(frame_id)
            window.append(f)
        times = [f["timestamp_us"] for f in window]
        require(times[-1] == p["time_us"] and abs(times[-1] - times[0] - 5_000_000) <= 100_000
                and all(450_000 <= b-a <= 550_000 for a, b in zip(times, times[1:])),
                "Noncausal/noncontinuous history")
        labels = ("left", "forward", "right", "unknown")
        require(p["cell"].split("/")[1] == labels[window[-1]["driving_command"].index(1)],
                "Command provenance mismatch")
    require(used_ids == frames.keys(), "Extraneous frame outside inventory histories")
    for path, row in cameras.items():
        parts = path.split("/")
        require(len(parts) == 3 and parts[1] in CAMERAS and
                all(x not in ("", ".", "..") for x in parts), "Unsafe camera path")
        require(row["archive"].startswith("openscene_sensor_trainval_camera_")
                and "/" not in row["archive"] and "\\" not in row["archive"]
                and not row["member"].startswith("/") and "\\" not in row["member"]
                and ".." not in row["member"].split("/")
                and row["member"].lstrip("./") ==
                "openscene-v1.1/sensor_blobs/trainval/" + path,
                "Invalid archive binding")
        require(type(row["size"]) is int and row["size"] > 0 and
                isinstance(row["sha256"], str) and len(row["sha256"]) == 64
                and all(x in "0123456789abcdef" for x in row["sha256"]), "Invalid camera digest")
    expected = projection(list(inv.values()), list(frames.values()), list(cameras.values()), donors)
    for name, rows in zip(("bank_history", "bank_frames", "bank_cameras"), expected):
        require(tables[name] == ordered(name, rows), "Projection leak/missing row: " + name)
    require(indexed["offline_checks"].keys() == indexed["artifacts"].keys() == set(donors),
            "Offline/artifact permission mismatch")
    for row in tables["offline_checks"]:
        require(type(row["passed"]) is bool and isinstance(row["reasons"], list)
                and row["passed"] == (not row["reasons"])
                and row["sampling"] == {"num_poses": 40, "interval_s": 0.1}
                and row["window_indices"] == [points[row["token"]]["index"] - 3,
                                               points[row["token"]]["index"] + 10],
                "Invalid offline check")
    require(all(set(row.values()) == {row["token"], "not_generated"}
                and all(row[k] == "not_generated" for k in ("cache", "candidates", "scores"))
                for row in tables["artifacts"]), "Fabricated generated artifact")
    return dict(positions=len(inv), keep=sum(p["keep"] for p in points.values()),
                reserve=sum(not p["keep"] for p in points.values()), donors=len(donors),
                history_frame_references=11*len(inv), history_camera_references=33*len(inv),
                donor_frame_references=11*len(donors), donor_camera_references=33*len(donors))


def persist(out, tables, points, groups, donors, report):
    """All tables stay partial until reread, hashes and source joins pass."""
    require(not (out / "manifest.json").exists(), "Refuse to replace an existing catalog")
    require(all(not (out / (name + suffix)).exists()
                for name in FIELDS for suffix in (".jsonl", ".jsonl.partial")),
            "Refuse to replace existing tables")
    descriptors = {}
    for name in sorted(FIELDS):
        raw = encoded(name, tables[name])
        path = out / (name + ".jsonl.partial")
        with path.open("xb") as stream:
            stream.write(raw)
        descriptors[name] = dict(file=name + ".jsonl", schema=VERSION + "/" + name,
                                 fields=sorted(FIELDS[name]), rows=len(tables[name]), sha256=sha(raw))
    saved = {}
    for name, desc in descriptors.items():
        raw = (out / (name + ".jsonl.partial")).read_bytes()
        require(sha(raw) == desc["sha256"], "Saved table damaged: " + name)
        rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        require(len(rows) == desc["rows"] and encoded(name, rows) == raw, "Noncanonical saved table")
        saved[name] = rows
    counts = verify(saved, points, groups, donors)
    report_raw = canonical(report) + b"\n"
    (out / "report.json.partial").write_bytes(report_raw)
    require(json.loads((out / "report.json.partial").read_bytes(), object_pairs_hook=unique) == report,
            "Report roundtrip failed")
    provenance = sha(canonical(report.get("canonical_provenance", {})))
    content = sha(canonical(dict(tables={n: d["sha256"] for n, d in sorted(descriptors.items())},
                                 provenance_sha256=provenance)))
    manifest = dict(schema=VERSION, tables=descriptors, counts=counts, content_sha256=content,
                    provenance_sha256=provenance,
                    report=dict(file="report.json", sha256=sha(report_raw), rows=1,
                                schema=VERSION + "/report"), query_authorized=False,
                    status=dict(catalog_consistent=True,
                                offline_inputs_checked=all(r["passed"] for r in saved["offline_checks"]),
                                cache_built=False, candidates_exported=False, scores_obtained=False),
                    usable_as_memory=False)
    # A manifest is the only publication marker. A failure during renames is not success.
    for name in list(FIELDS) + ["report"]:
        suffix = ".json" if name == "report" else ".jsonl"
        os.rename(out / (name + suffix + ".partial"), out / (name + suffix))
    (out / "manifest.json.partial").write_bytes(canonical(manifest) + b"\n")
    os.rename(out / "manifest.json.partial", out / "manifest.json")
    return manifest


def verify_saved(out, points, groups, donors):
    """Recheck a published catalog against separately verified original inputs."""
    manifest_raw = (out / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw, object_pairs_hook=unique)
    require(canonical(manifest) + b"\n" == manifest_raw and manifest["schema"] == VERSION,
            "Noncanonical or unsupported manifest")
    require(set(manifest["tables"]) == set(FIELDS), "Changed table set")
    tables = {}
    for name in sorted(FIELDS):
        desc = manifest["tables"][name]
        require(set(desc) == {"file", "schema", "fields", "rows", "sha256"}
                and desc["file"] == name + ".jsonl" and desc["schema"] == VERSION + "/" + name
                and desc["fields"] == sorted(FIELDS[name]), "Changed table descriptor")
        raw = (out / desc["file"]).read_bytes()
        require(sha(raw) == desc["sha256"], "Saved table damaged: " + name)
        rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
        require(len(rows) == desc["rows"] and encoded(name, rows) == raw, "Saved table encoding changed")
        tables[name] = rows
    counts = verify(tables, points, groups, donors)
    require(counts == manifest["counts"], "Saved counts changed")
    require(sha(canonical(dict(
                tables={n: d["sha256"] for n, d in sorted(manifest["tables"].items())},
                provenance_sha256=manifest["provenance_sha256"])))
            == manifest["content_sha256"], "Saved content digest changed")
    desc = manifest["report"]
    require(desc["file"] == "report.json" and desc["schema"] == VERSION + "/report"
            and desc["rows"] == 1, "Changed report descriptor")
    raw = (out / "report.json").read_bytes()
    require(sha(raw) == desc["sha256"], "Saved report damaged")
    report = json.loads(raw, object_pairs_hook=unique)
    require(canonical(report) + b"\n" == raw, "Saved report encoding changed")
    require(sha(canonical(report.get("canonical_provenance", {}))) == manifest["provenance_sha256"],
            "Saved canonical provenance changed")
    require(manifest["query_authorized"] is False and manifest["usable_as_memory"] is False
            and manifest["status"] == dict(
                catalog_consistent=True, offline_inputs_checked=all(r["passed"] for r in tables["offline_checks"]),
                cache_built=False, candidates_exported=False, scores_obtained=False),
            "Changed authorization/status")
    return manifest
