"""A3. Inventory archived trainval images without extracting files or reading scores."""
import gzip
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

import audit_metadata as a2


CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")
PREFIX = ("openscene-v1.1", "sensor_blobs", "trainval")
IDS = (13, 16, 62, 68, 71, 74, 87, 120, 122, 133, 142, 146, 158, 167, 174, 183, 198)
BLOCK = 1024 * 1024


def scan(paths):
    """Keep (size, SHA256) by relative path. Ambiguous paths never count as cameras."""
    images, archives = {}, {}
    conflicts = set()
    for n, path in enumerate(paths, 1):
        print(f"A3 {n}/{len(paths)} {path.name}", file=sys.stderr, flush=True)
        info = path.stat()
        counts, cameras = Counter(), Counter()
        with gzip.open(path, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|", bufsize=BLOCK) as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    parts = PurePosixPath(member.name).parts
                    if (len(parts) != 6 or parts[:3] != PREFIX or ".." in parts
                            or not member.name.lower().endswith((".jpg", ".jpeg", ".png"))):
                        counts["other_files"] += 1
                        continue
                    if member.size <= 0:
                        counts["empty_images"] += 1
                        continue
                    cam = parts[-2]
                    cameras[cam] += 1
                    if cam not in CAMERAS:
                        continue
                    key = "/".join(parts[-3:])
                    digest = hashlib.sha256()
                    with tar.extractfile(member) as src:
                        for chunk in iter(lambda: src.read(BLOCK), b""):
                            digest.update(chunk)
                    value = member.size, digest.digest()
                    counts["required_members"] += 1
                    counts["required_bytes"] += member.size
                    if key not in images:
                        images[key] = value
                    elif images[key] != value:
                        conflicts.add(key)
                        counts["different_from_first"] += 1
                    else:
                        counts["identical_repeats"] += 1
            # Reach gzip EOF to check the trailer even if tar ended earlier.
            while stream.read(BLOCK):
                pass
        end = path.stat()
        if (info.st_size, info.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
            raise RuntimeError(f"Archive changed during read: {path}")
        if not counts["required_members"]:
            raise ValueError(f"No recognized front cameras in {path}: {counts}")
        archives[path.name] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
                               "cameras": cameras, "counts": counts}
        print(dict(counts), file=sys.stderr, flush=True)
    for key in conflicts:
        del images[key]
    return images, archives, sorted(conflicts)


def camera_paths(name, frame):
    cams = frame.get("cams") or {}
    for camera in CAMERAS:
        raw = (cams.get(camera) or {}).get("data_path")
        if raw:
            path = PurePosixPath(raw)
            if path.parts == (name, camera, path.name) and path.name != "..":
                yield str(path)


class Coverage:
    def __init__(self, images):
        self.images = images
        self.matched = set()
        self.full = set()
        self.logs = {}
        self.cells = defaultdict(Counter)
        self.groups = defaultdict(set)

    def __call__(self, name, row, frames, t, breaks, valid, poses, selected):
        counts = Counter()
        visual, cells = [], []
        for i, frame in enumerate(frames):
            paths = [p for p in camera_paths(name, frame) if p in self.images]
            self.matched.update(paths)
            complete = len(paths) == 3
            if complete:
                self.full.update(paths)
                counts["triples"] += 1
            visual.append(complete and valid[i])
            command = a2.vector(frame.get("driving_command"), 4)
            label = (a2.COMMANDS[command.index(1)] if command and command.count(1) == 1
                     and command.count(0) == 3 else "invalid")
            cell = f"{frame.get('map_location') or 'missing'}/{label}"
            cells.append(cell)
            self.cells[cell]["frames"] += 1
            self.cells[cell]["triples"] += int(complete)
        for mask, kind in ((valid, "metadata"), (visual, "visual")):
            for i, seconds, future in a2.windows(t, breaks, mask, poses):
                if kind == "visual":
                    counts[f"history_{seconds}s"] += 1
                    if future:
                        counts[f"plus4_{seconds}s"] += 1
                if future and selected[i]:
                    key = f"{kind}_{seconds}s"
                    counts[key] += 1
                    self.cells[cells[i]][key] += 1
                    self.groups[cells[i], key].add(row["prefix"])
        self.logs[name] = {"prefix": row["prefix"], "counts": counts}

    def summary(self, metadata):
        totals = Counter()
        for row in self.logs.values():
            totals.update(row["counts"])
        windows = {}
        for s in a2.HISTORY:
            key = f"visual_{s}s"
            base = metadata["windows"][str(s)][2]
            logs = [r for r in self.logs.values() if r["counts"][key]]
            if totals[f"metadata_{s}s"] != base or totals[key] > base:
                raise ValueError(f"Inconsistent denominator at {s}s")
            windows[str(s)] = [base, totals[f"history_{s}s"], totals[f"plus4_{s}s"],
                               totals[key], len(logs), len({r["prefix"] for r in logs})]
        joint = {}
        for cell, counts in sorted(self.cells.items()):
            joint[cell] = [counts["metadata_10s"], counts["visual_10s"],
                           len(self.groups[cell, "visual_10s"]), counts["visual_20s"]]
        return {
            "frames": metadata["totals"]["frames"], "triples": totals["triples"],
            "logs_with_triples": sum(bool(r["counts"]["triples"]) for r in self.logs.values()),
            "matched_paths": len(self.matched), "complete_triple_paths": len(self.full),
            "complete_triple_bytes": sum(self.images[k][0] for k in self.full),
            "columns": ["A2_navtrain_plus4", "visual_history", "visual_plus4",
                        "visual_navtrain_plus4", "logs", "prefixes"],
            "windows": windows, "joint_columns": ["A2_10", "visual_10", "prefixes_10", "visual_20"],
            "navtrain_plus4_by_map_command": joint,
        }


def run():
    root = a2.ROOT.parents[1] / ".downloads/drivemem_camera"
    paths = [root / f"openscene_sensor_trainval_camera_{i}.tgz" for i in IDS]
    if set(paths) != set(root.glob("openscene_sensor_trainval_camera_*.tgz")):
        raise ValueError("Archive inventory differs from the 17 expected files; inspect before running")
    images, archives, conflicts = scan(paths)
    coverage = Coverage(images)
    metadata = a2.audit(a2.ROOT, sys.stdin.buffer.read(), coverage)
    base = metadata["summary"]
    summary = coverage.summary(base)
    a2_sha = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()).hexdigest()
    summary["A2_sha256"] = a2_sha
    summary["matches_A2"] = a2_sha == "949340f98bccccd59f78b8ab6469e557ead9dbfbbc38cb893dafd0fc462e4567"
    summary.update(archives=len(archives), unique_unambiguous_paths=len(images),
                   conflicting_paths=len(conflicts),
                   identical_repeats=sum(r["counts"]["identical_repeats"] for r in archives.values()),
                   unique_required_bytes=sum(v[0] for v in images.values()),
                   unmatched_paths=len(images) - len(coverage.matched))
    for (cell, key), groups in coverage.groups.items():
        coverage.cells[cell][key + "_prefixes"] = len(groups)
    report = {"schema": "astra-archives-v1", "navtrain_sha256": metadata["navtrain_sha256"],
              "archives": archives, "conflicts": conflicts, "metadata_summary": base,
              "summary": summary, "map_command": coverage.cells, "logs": coverage.logs}
    json.dump(report, sys.stdout, sort_keys=True, allow_nan=False)
    print(json.dumps(summary, indent=2, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    run()
