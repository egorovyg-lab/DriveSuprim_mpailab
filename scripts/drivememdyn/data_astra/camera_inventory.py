"""Read-only Astra inventory: names and metadata only, no archive or image reads."""
import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path


ROOT = Path("/auto/ws/diffusiondrive_workspace")
A3 = "71a49a8883ad0d8088e9eaf73e63b86f1d64ecca85f57a982107628064d6603d"
CAM = ("CAM_L0", "CAM_F0", "CAM_R0")
PATTERN = re.compile(r"(openscene_sensor_trainval_camera|navtrain_current|navtrain_history)_(\d+)\.tgz")


def directory(path):
    if path.is_symlink() or (path.is_dir() and path.resolve(strict=True) != path):
        raise ValueError("Symlink skipped: " + str(path))
    return path.is_dir()


def inventory(root, report):
    logs = report["logs"]
    old = {k for k, v in logs.items() if v["counts"].get("visual_5s", 0)}
    eligible = {k for k, v in logs.items() if v["counts"].get("metadata_5s", 0)}

    def groups(names):
        return {logs[n]["prefix"] for n in names}

    previous = groups(old)
    if (len(logs), len(groups(logs)), len(old), len(previous)) != (1192, 162, 99, 69):
        raise ValueError("Unexpected A3 denominator")
    data = root / "exp_v2/drivemem_data"
    bases = [data, root / "dataset", root]
    errors, archives, loose, candidates = [], {}, {}, set()
    expected = report["archives"]
    unchanged = set()
    folders = set()
    for base in bases:
        for folder in (base, base / ".downloads", base / "openscene-v1.1"):
            folders.add(folder)
            for sub in ("drivemem_camera", "openscene_sensor_trainval_camera", "navtrain"):
                folders.add(folder / sub)
    extra = set()
    for folder in sorted(folders):
        try:
            if not directory(folder):
                continue
            found = []
            for path in folder.iterdir():
                match = PATTERN.fullmatch(path.name)
                if not match:
                    if re.fullmatch(r"navtrain_(current|history)_\d+", path.name):
                        extra.add(path)
                    continue
                if path.is_symlink() or not path.is_file() or not os.access(path, os.R_OK):
                    errors.append("Unreadable: " + str(path))
                    continue
                st = path.stat()
                if not st.st_size:
                    errors.append("Empty: " + str(path))
                    continue
                found.append(path.name)
                if folder == data / ".downloads/drivemem_camera" and path.name in expected:
                    pin = expected[path.name]
                    if (st.st_size, st.st_mtime_ns) == (pin["size"], pin["mtime_ns"]):
                        unchanged.add(path.name)
            archives[str(folder)] = sorted(found)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    roots = extra | {base / sub for base in bases for sub in
                     ("sensor_blobs/trainval", "trainval_sensor_blobs/trainval",
                      "openscene-v1.1/sensor_blobs/trainval")}
    for folder in sorted(roots):
        try:
            if not directory(folder):
                continue
            present = {p.name for p in folder.iterdir() if p.name in logs and directory(p)}
            triples = set()
            for name in sorted(present & eligible):
                try:
                    for cam in CAM:
                        d = folder / name / cam
                        if not directory(d) or not any(
                                p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.is_symlink()
                                and p.is_file() and os.access(p, os.R_OK) and p.stat().st_size
                                for p in d.iterdir()):
                            break
                    else:
                        triples.add(name)
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
            candidates.update(triples)
            loose[str(folder)] = dict(log_dirs=len(present), three_nonempty_cameras=len(triples),
                                      outside_A3_prefixes=len(groups(triples) - previous))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    names = {name for items in archives.values() for name in items}
    ids = {int(PATTERN.fullmatch(n)[2]) for n in names if n.startswith("openscene_")}
    return dict(A3_unchanged_stat=len(unchanged), A3_missing_or_changed=sorted(set(expected)-unchanged),
                known_archive_dirs={k: len(v) for k, v in archives.items()},
                extra_by_dir={k: sorted(set(v)-set(expected)) for k, v in archives.items() if set(v)-set(expected)},
                full_series_ids_seen=len(ids & set(range(200))),
                eligible_5s_logs=len(eligible), eligible_5s_prefixes=len(groups(eligible)),
                outside_A3_eligible_prefixes=len(groups(eligible)-previous),
                loose=loose, loose_new_logs_same_prefix=len({n for n in candidates-old
                                                              if logs[n]["prefix"] in previous}),
                loose_candidate_prefixes=sorted(groups(candidates)-previous),
                loose_candidate_count=len(groups(candidates)-previous), errors=errors,
                scope="Known paths only; no timestamp alignment, JPEG decode, role or query approval")


if __name__ == "__main__":
    if socket.gethostname().split(".")[0] != "astra" or Path.home() != Path("/home/egorov"):
        sys.exit("Expected egorov@astra")
    raw = (Path.home() / "dataastra-a3.IbqeN1J2/archives.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != A3:
        sys.exit("A3 hash mismatch")
    print(json.dumps(inventory(ROOT, json.loads(raw)), indent=2, sort_keys=True))
