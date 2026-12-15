"""Container-side read-only A7 build: one archive scan, one sequential log scan.

No NAVSIM/scorer import, extraction, network, GPU, cache or pixel decoding.
Archives precede logs so the unchanged A4 selector sees actual coverage in one log pass.
"""
import gzip
import hashlib
import io
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import audit_camera_archives as a3
import audit_metadata as a2
import audit_stride as a4
from catalog_tables import canonical, ordered, projection, require, sha, verify


def scan_archives(root, accepted, expected_digest):
    images, rows, stats = {}, {}, {}
    inventory = hashlib.sha256()
    paths = [root / f"openscene_sensor_trainval_camera_{i}.tgz" for i in a3.IDS]
    require(set(paths) == set(root.glob("openscene_sensor_trainval_camera_*.tgz")),
            "Archive inventory changed")
    for path in paths:
        print("A7 archive " + path.name, file=sys.stderr, flush=True)
        before = path.stat()
        counts, cameras = Counter(), Counter()
        with gzip.open(path, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|", bufsize=a3.BLOCK) as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    parts = PurePosixPath(member.name).parts
                    if (len(parts) != 6 or parts[:3] != a3.PREFIX or ".." in parts
                            or not member.name.lower().endswith((".jpg", ".jpeg", ".png"))):
                        counts["other_files"] += 1
                        continue
                    if member.size <= 0:
                        counts["empty_images"] += 1
                        continue
                    camera = parts[-2]
                    cameras[camera] += 1
                    if camera not in a3.CAMERAS:
                        continue
                    key = "/".join(parts[-3:])
                    digest, size = hashlib.sha256(), 0
                    with tar.extractfile(member) as src:
                        for chunk in iter(lambda: src.read(a3.BLOCK), b""):
                            digest.update(chunk)
                            size += len(chunk)
                    require(size == member.size, "Short image read")
                    # Byte-for-byte A5.4 sequence, including tar order and default JSON spaces.
                    inventory.update(json.dumps([key, digest.hexdigest()]).encode() + b"\n")
                    counts["required_members"] += 1
                    counts["required_bytes"] += size
                    require(key not in rows, "Duplicate/ambiguous archive camera: " + key)
                    rows[key] = dict(path=key, archive=path.name, member=member.name,
                                     size=size, sha256=digest.hexdigest())
                    images[key] = (size, digest.digest())
            while stream.read(a3.BLOCK):
                pass
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "Archive changed during scan")
        require(counts["required_members"] > 0, "Empty archive")
        stats[path.name] = dict(size=before.st_size, mtime_ns=before.st_mtime_ns,
                               cameras=dict(cameras), counts=dict(counts))
    require(stats == accepted["archives"] and accepted["conflicts"] == [], "A3 inventory changed")
    require(inventory.hexdigest() == expected_digest
            and len(rows) == accepted["summary"]["unique_unambiguous_paths"],
            "A5.4 content digest changed")
    return images, list(rows.values())


class HashedPath:
    def __init__(self, path, hashes, historical):
        self.path, self.hashes, self.historical = path, hashes, historical
        self.name, self.stem = path.name, path.stem

    def is_file(self):
        return self.path.is_file()

    def open(self, mode):
        require(mode == "rb", "Read-only logs")
        before = self.path.stat()
        raw = self.path.read_bytes()
        after = self.path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                and len(raw) == before.st_size, "Log changed during read")
        digest = sha(raw)
        self.hashes[self.name] = digest
        pins = self.historical.get(self.stem, [])
        require(all(digest == pin for pin in pins), "Historical log hash changed: " + self.name)
        return io.BytesIO(raw)


class HashedRoot:
    def __init__(self, root, hashes, historical):
        self.root, self.hashes, self.historical = root, hashes, historical

    def glob(self, pattern):
        return [HashedPath(p, self.hashes, self.historical) for p in self.root.glob(pattern)]


def observation(name, sid, index, frame):
    command = a2.vector(frame.get("driving_command"), 4)
    state = a2.vector(frame.get("ego_dynamic_state"), 4)
    require(command is not None and state is not None and command.count(1) == 1
            and command.count(0) == 3, "Invalid command/dynamic state")
    paths = list(a3.camera_paths(name, frame))
    require(len(paths) == 3, "Missing/substituted camera metadata")
    require(frame["log_name"] == name, "Wrong history log")
    return dict(token=str(frame["token"]), log_name=name, session_id=sid, index=index,
                timestamp_us=int(frame["timestamp"]), map_name=frame["map_location"],
                driving_command=list(command), ego_dynamic_state=list(state), camera_paths=paths)


def offline_check(frames, point):
    """Structural A5.3 prerequisites only; no Scene construction or cache guarantee."""
    i, reasons = point["index"], []
    window = frames[i-3:i+11] if i >= 3 else []
    if len(window) != 14:
        reasons.append("incomplete_4_plus_10")
    else:
        if any(f.get("log_name") != point["log"] or
               f.get("map_location") != point["cell"].split("/")[0] for f in window):
            reasons.append("mixed_log_or_map")
        times = [f.get("timestamp") for f in window]
        try:
            if (any(not isinstance(t, a2.Integral) or isinstance(t, bool) for t in times)
                    or int(times[3]) != point["time_us"] or
                    any(not 450000 <= int(b)-int(a) <= 550000 for a, b in zip(times, times[1:]))):
                reasons.append("noncontinuous_time")
        except (ValueError, TypeError, OverflowError):
            reasons.append("invalid_time")
        if not window[3].get("roadblock_ids"):
            reasons.append("missing_route")
        for field, n in (("ego2global_translation", 3), ("ego2global_rotation", 4)):
            if any(a2.vector(f.get(field), n) is None for f in window):
                reasons.append("invalid_" + field)
        # Scene.from_scene_dict_list consumes these fields, but never serialize them to bank.
        for field in ("anns", "traffic_lights", "lidar_path", "cams", "roadblock_ids"):
            if any(field not in f for f in window):
                reasons.append("missing_" + field)
        if not window[3].get("scene_token"):
            reasons.append("missing_scene_token")
        if point["cell"].split("/")[0] not in (
                "us-ma-boston", "us-nv-las-vegas-strip", "us-pa-pittsburgh-hazelwood", "sg-one-north"):
            reasons.append("unknown_map")
        if any(a2.vector(f.get("ego_dynamic_state"), 4) is None or
               a2.vector(f.get("driving_command"), 4) is None for f in window):
            reasons.append("invalid_offline_ego_state")
        if any(not isinstance(f.get("lidar_path"), str) or not f.get("lidar_path") for f in window):
            reasons.append("invalid_lidar_path")
        for f in window:
            ann = f.get("anns")
            if not isinstance(ann, dict) or not all(k in ann for k in
                    ("gt_boxes", "gt_names", "gt_velocity_3d", "instance_tokens", "track_tokens")):
                reasons.append("invalid_annotations")
                break
            try:
                n = len(ann["gt_boxes"])
                if any(len(ann[k]) != n for k in ("gt_names", "gt_velocity_3d", "instance_tokens", "track_tokens")):
                    reasons.append("annotation_length_mismatch")
                if any(len(box) != 7 or not all(math.isfinite(float(x)) for x in box)
                       for box in ann["gt_boxes"]):
                    reasons.append("invalid_boxes")
                if any(len(v) != 3 or not all(math.isfinite(float(x)) for x in v)
                       for v in ann["gt_velocity_3d"]):
                    reasons.append("invalid_velocity")
            except (TypeError, ValueError, OverflowError):
                reasons.append("invalid_annotations")
        if any(a2.vector(f.get("ego2global_rotation"), 4) == (0., 0., 0., 0.) for f in window):
            reasons.append("zero_quaternion")
    return dict(token=point["token"], passed=not reasons, reasons=sorted(set(reasons)),
                sampling=dict(num_poses=40, interval_s=0.1), window_indices=[i-3, i+10])


def boundary_diagnostics(metadata, groups, inventory, frame_rows, navtest):
    """Report risks, never infer physical independence from a prefix."""
    spans = []
    logs = metadata["logs"]
    for name, row in logs.items():
        sid = row["prefix"]
        spans.append((name, sid, row["first_us"], row["last_us"],
                      groups.get(sid, {}).get("role", "outside_A4")))
    nearest = []
    for name, sid, start, end, role in sorted(spans):
        vehicle = sid.rsplit("_veh-", 1)[-1]
        others = [x for x in spans if x[1] != sid and x[1].rsplit("_veh-", 1)[-1] == vehicle]
        if others:
            other = min(others, key=lambda x: (max(start-x[3], x[2]-end, 0), x[0]))
            gap = max(start-other[3], other[2]-end)
            nearest.append(dict(log=name, other_log=other[0], gap_us=gap,
                                roles=[role, other[4]], potential_cross_role=role != other[4]))
    same_group = []
    by_log = defaultdict(list)
    for row in inventory:
        by_log[row["log"]].append(row)
    for sid in sorted(groups):
        names = sorted((n for n in by_log if logs[n]["prefix"] == sid),
                       key=lambda n: (logs[n]["first_us"], n))
        for left, right in zip(names, names[1:]):
            a, b = by_log[left], by_log[right]
            ids_a = {t for p in a for t in p["frame_ids"]}
            ids_b = {t for p in b for t in p["frame_ids"]}
            paths_a = {p for f in frame_rows if f["log_name"] == left for p in f["camera_paths"]}
            paths_b = {p for f in frame_rows if f["log_name"] == right for p in f["camera_paths"]}
            keep_a, keep_b = [p["time_us"] for p in a if p["keep"]], [p["time_us"] for p in b if p["keep"]]
            gap = min((abs(x-y) for x in keep_a for y in keep_b), default=None)
            same_group.append(dict(session_id=sid, logs=[left, right],
                                   shared_frame_ids=sorted(ids_a & ids_b),
                                   shared_camera_paths=sorted(paths_a & paths_b),
                                   boundary_gap_us=logs[right]["first_us"]-logs[left]["last_us"],
                                   closest_keep_gap_us=gap, keep_below_stride=gap is not None and gap < 2500000))
    ids = {f["token"] for f in frame_rows}
    require(not ids & set(navtest["tokens"]), "History frame overlaps NAVTEST")
    require(not {f["session_id"] for f in frame_rows} & set(navtest["prefixes"]),
            "History prefix overlaps NAVTEST")
    return dict(nearest_other_prefix_same_vehicle=nearest, same_group_log_boundaries=same_group,
                navtest_all_history_token_matches=0, navtest_all_history_prefix_matches=0)


def build(inputs, log_root=a2.ROOT, archive_root=None):
    if archive_root is None:
        archive_root = log_root.parents[1] / ".downloads/drivemem_camera"
    images, cameras = scan_archives(archive_root, inputs["archives"], inputs["inventory_sha256"])
    require(len(cameras) == 146820, "Unexpected A5.4 camera count")
    coverage = a3.Coverage(images)
    points, donors, groups = inputs["points"], set(inputs["donors"]), inputs["groups"]
    by_log = defaultdict(list)
    for p in points.values():
        by_log[p["log"]].append(p)
    inventory, frames_by_id, offline, hashes = [], {}, [], {}
    replayed = []

    def observe(name, row, frames, t, breaks, valid, poses, selected):
        coverage(name, row, frames, t, breaks, valid, poses, selected)
        if name not in by_log:
            return
        selected_points = a4.select(frames, t, breaks, valid, poses, selected,
                                    name, row["prefix"], images)
        expected = sorted(by_log[name], key=lambda p: p["index"])
        require(selected_points == expected, "A4 identity/keep/coverage changed: " + name)
        replayed.extend(selected_points)
        for p in expected:
            ids = []
            for index in range(p["index"]-10, p["index"]+1):
                require(index >= 0, "History crosses log boundary")
                f = observation(name, p["prefix"], index, frames[index])
                require(f["token"] not in frames_by_id or frames_by_id[f["token"]] == f,
                        "Conflicting frame identity (including other roles)")
                frames_by_id[f["token"]] = f
                ids.append(f["token"])
            inventory.append(dict(p, role=groups[p["prefix"]]["role"], frame_ids=ids))
            if p["token"] in donors:
                offline.append(offline_check(frames, p))

    metadata = a2.audit(HashedRoot(log_root, hashes, inputs.get("historical_log_hashes", {})),
                        inputs["navtrain"].encode(), observe)
    require(metadata == inputs["metadata"], "A2 metadata changed")
    require(len(replayed) == len(points), "Missing source log")
    cov = coverage.summary(metadata["summary"])
    require(cov["matched_paths"] == 137871 and cov["triples"] == 45957,
            "A3 coverage changed")
    require(coverage.logs == inputs["archives"]["logs"], "A3 per-log coverage changed")
    frames = list(frames_by_id.values())
    bank_history, bank_frames, bank_cameras = projection(inventory, frames, cameras, donors)
    tables = dict(inventory=inventory, frames=frames, cameras=cameras,
                  bank_history=bank_history, bank_frames=bank_frames, bank_cameras=bank_cameras,
                  offline_checks=offline,
                  artifacts=[dict(token=t, cache="not_generated", candidates="not_generated",
                                  scores="not_generated") for t in sorted(donors)])
    tables = {name: ordered(name, rows) for name, rows in tables.items()}
    counts = verify(tables, points, groups, donors)
    require(counts == dict(positions=8511, keep=2145, reserve=6366, donors=1182,
                          history_frame_references=93621, history_camera_references=280863,
                          donor_frame_references=13002, donor_camera_references=39006),
            "Unexpected A7 counts")
    report = diagnostics(inputs, tables, metadata, cov, hashes)
    return dict(tables=tables, report=report)


def diagnostics(inputs, tables, metadata, coverage, hashes):
    groups, inventory = inputs["groups"], tables["inventory"]
    frames, cameras = tables["frames"], tables["cameras"]
    camera_index = {r["path"]: r for r in cameras}
    frame_index = {r["token"]: r for r in frames}
    stats = {}

    def sizes(rows):
        ids = {t for p in rows for t in p["frame_ids"]}
        paths = {path for t in ids for path in frame_index[t]["camera_paths"]}
        return dict(positions=len(rows), unique_frames=len(ids), unique_images=len(paths),
                    unique_bytes=sum(camera_index[p]["size"] for p in paths),
                    frame_references=11*len(rows), image_references=33*len(rows))

    for label, rows in (
            ("bank_initial", [p for p in inventory if p["role"] == "bank" and p["keep"]]),
            ("bank_reserve", [p for p in inventory if p["role"] == "bank" and not p["keep"]]),
            ("all", inventory)):
        stats[label] = sizes(rows)
    distributions = {}
    for axis in ("prefix", "cell", "role", "city", "command"):
        buckets = defaultdict(list)
        for p in inventory:
            key = p["cell"].split("/")[0 if axis == "city" else 1] if axis in ("city", "command") else p[axis]
            buckets[key].append(p)
        distributions[axis] = {key: dict(sizes(rows), keep=sum(p["keep"] for p in rows))
                               for key, rows in sorted(buckets.items())}
    donor_groups = defaultdict(set)
    donor_counts = Counter()
    for p in inventory:
        if p["role"] == "bank" and p["keep"]:
            command = p["cell"].split("/")[1]
            donor_groups[command].add(p["prefix"])
            donor_counts[command, p["prefix"]] += 1
    cross_group = {}
    for p in inventory:
        if p["role"] == "bank" and p["keep"]:
            command = p["cell"].split("/")[1]
            other_groups = donor_groups[command] - {p["prefix"]}
            cross_group[p["token"]] = dict(groups=len(other_groups),
                                           donors=sum(donor_counts[command, sid] for sid in other_groups))
    by_digest = defaultdict(list)
    for row in cameras:
        by_digest[row["sha256"]].append(row["path"])
    duplicated = {h: sorted(paths) for h, paths in by_digest.items() if len(paths) > 1}
    boundaries = boundary_diagnostics(metadata, groups, inventory, frames, inputs["navtest"])
    return dict(schema="dataastra-catalog-v1/report", source_hashes=inputs["hashes"],
                log_sha256=hashes, historical_log_hashes_checked=inputs.get("historical_log_hashes", {}),
                raw_log_hash_limit="New hashes do not establish past immutability; only listed historical pins compared.",
                groups={sid: {k: g[k] for k in ("role", "history", "flags", "sources")}
                        for sid, g in sorted(groups.items())},
                development_role_flag_combinations=dict(Counter(
                    canonical(dict(history=g["history"], flags=g["flags"])).decode()
                    for g in groups.values() if g["role"] == "development_reserved")),
                historical_search_scope="Pinned A6 inputs; *split*.json at depths 1..3 only; no global provenance claim.",
                split_identity_limit="navsim-straight-fresh-v1 has no separate split_identity; SHA is not origin proof.",
                binding=dict(token="frame.token", log_name="frame.log_name",
                             session_id="A6 prefix(frame.log_name)", timestamp_us="frame.timestamp",
                             command="frame.driving_command (four-component one-hot, unknown preserved)",
                             dynamics="frame.ego_dynamic_state (four finite source components)",
                             causal_derivation="Unknown: recording time alone does not establish causal computation."),
                limitations=[
                    "Inventory only; query_authorized=false for every role. No memory activation.",
                    "A4 donor selection depends on recorded future; never reuse it as a query availability rule.",
                    "Prefix is a record key, not proven physical independence.",
                    "NAVTEST list covers configured centers/prefixes, not all future query windows.",
                    "Matching A5.4 digest reuses old decode evidence, not calibration or black-frame validation.",
                    "Offline checks are structural prerequisites, not Scene/cache generation success.",
                    "Two real complete builds have not been compared for reproducibility.",
                    "Physical independence, historical completeness and derived-signal causality remain unresolved.",
                ], boundaries=boundaries, sizes=stats, density=distributions,
                same_command_other_group_availability=cross_group,
                identical_bytes_different_paths=duplicated, coverage=coverage,
                canonical_provenance=dict(
                    source_digests=sorted(set(inputs["hashes"].values())),
                    log_sha256=hashes,
                    groups={sid: {k: g[k] for k in ("role", "history", "flags", "sources")}
                            for sid, g in sorted(groups.items())}),
                offline_rejections={r["token"]: r["reasons"] for r in tables["offline_checks"] if not r["passed"]},
                query_authorized=False, next_stage_authorized=False)


if __name__ == "__main__":
    inputs = json.load(sys.stdin)
    json.dump(build(inputs), sys.stdout, sort_keys=True, allow_nan=False)
