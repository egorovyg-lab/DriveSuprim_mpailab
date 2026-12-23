"""E3.5: verify plan150 and write a private, deduplicated 5/10 s candidate cache."""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import expansion_download as dl
from expansion_history import PLANS, SECONDS, measure
from expansion_pilot import HISTORY, SHA, require


def plan(root, log):
    hashes = {4: SHA}
    for i, sha in re.findall(r"^VERIFIED (\d+) ([0-9a-f]{64})$", log, re.M):
        require(int(i) not in hashes, "Repeated archive in E3.4 log")
        hashes[int(i)] = sha
    require(set(hashes) == set(dl.IDS), "Incomplete E3.4 log")
    files = {i: root / f"openscene_sensor_trainval_camera_{i}.tgz" for i in dl.IDS}
    sizes = {i: [p.stat().st_size, hashes[i]] for i, p in files.items()}
    require(hashlib.sha256(json.dumps(sizes, sort_keys=True).encode()).hexdigest() == dl.PIN,
            "Archive sizes or E3.4 hashes changed")
    return files, hashes


def histories(data, report_centres=None, check_selection=False):
    import audit_metadata as a2
    import yaml

    cfg = yaml.safe_load(data["navtrain"])
    tokens = set(cfg["tokens"])
    names = sorted(cfg["log_names"])
    paths, seen, rows = defaultdict(set), set(), {}

    def observe(name, row, frames, t, breaks, valid, poses, selected):
        def continuous(i):
            return (10 <= i < len(t)-10 and breaks[i+10] == breaks[i-10]
                    and a2.duration_ok(t, i, i+10, 5))

        if check_selection:
            from audit_stride import select
            expected = {p["index"] for p in select(frames, t, breaks, valid, poses, selected, name,
                                                    row["prefix"]) if p["keep"] and continuous(p["index"])}

        def report(seconds, stride, paired):
            if check_selection and seconds == 5:
                require(stride == expected, "E2.1 decision indices changed: " + name)
            report_centres(name, row["prefix"], frames, seconds, stride, paired)

        rows[name] = measure(name, frames, t, breaks, valid, poses, selected, continuous,
                             collect=lambda s, keys: paths[s].update(keys),
                             report_centres=report if report_centres is not None else None)

    for j in sorted(PLANS["plan150"]):
        name = names[j]
        row = a2.inspect_log(a2.ROOT / (name + ".pkl"), tokens, seen, observe)
        require(row == data["logs"][name], "A2 log drift: " + name)
        actual = [[r["keep"], r["paired"], r["cumulative_images"]] for r in rows[name].values()]
        require(actual == data["expected"][str(j)], "E2.2 drift: " + name)
    require(len(rows) == 91 and len({n.rsplit("_", 2)[0] for n in rows}) == 69, "Plan drift")
    union = set()
    for s in SECONDS:
        union.update(paths[s])
        ref = data["table"][str(s)]
        require(len(paths[s]) == ref["images"] and len(union) == ref["cumulative_images"]
                and all(sum(r[s][key] for r in rows.values()) == ref[key]
                        for key in ("paired", "keep")), "Plan coverage changed")
    require(len(paths[5] | paths[10]) == 64695, "Unexpected extraction size")
    return paths


def extract(out, paths, files, hashes):
    import audit_camera_archives as a3

    needed = paths[5] | paths[10]
    wanted = set.union(*paths.values())
    decoder = a3.DecodeAudit()
    records, sizes = {}, {}
    photos = out / "photos"
    photos.mkdir(mode=0o700)

    class Selected:
        def check(self, key, payload, digest):
            if key not in wanted:
                return
            require(key not in sizes, "Repeated target: " + key)
            sizes[key] = len(payload)
            if key not in needed:
                return
            decoder.check(key, payload, digest)
            require(key not in decoder.failures, "Decode failure: " + key)
            target = photos / key
            require(photos in target.resolve().parents and len(Path(key).parts) == 3,
                    "Unsafe target path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)
            records[key] = dict(size=len(payload), sha256=digest.hex(), archive=i)

    for pos, (i, path) in enumerate(files.items(), 1):
        print(f"E3.5 [{pos}/{len(files)}] ID={i} saved={len(records)}", file=sys.stderr, flush=True)
        require(shutil.disk_usage(out).free >= 32 * 2**30, "Low free space")
        before = path.stat()
        require(path.is_file() and not path.is_symlink() and dl.digest(path) == hashes[i],
                "Archive changed: " + str(path))
        _, _, conflicts = a3.scan([path], Selected())
        after = path.stat()
        require(not conflicts and (before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns), "Archive conflict or drift")
    require(records.keys() == needed, f"Missing required images: {len(needed - records.keys())}")
    require(all(k.startswith("JPEG/RGB/") for k in decoder.layouts), "Unexpected layout")
    for key, record in records.items():
        target = photos / key
        require(target.stat().st_size == record["size"] and dl.digest(target) == record["sha256"],
                "Saved image changed: " + key)
    union, table = set(), {}
    for s in SECONDS:
        union.update(paths[s])
        table[s] = dict(paths=len(union), missing=len(union - sizes.keys()),
                        available_bytes=sum(sizes.get(key, 0) for key in union))
    with (out / "index.json").open("x") as stream:
        json.dump(records, stream, sort_keys=True, separators=(",", ":"))
    return dict(status="PASS", scope="E3.5_5_10_candidates_only", bank_changed=False,
                query_authorized=False, archives=len(files), manifest=dl.PIN, history=HISTORY,
                saved=len(records), decoded=decoder.decoded, layouts=decoder.layouts,
                pillow=decoder.version, cumulative=table, index_sha256=dl.digest(out / "index.json"))


def scan(data):
    import audit_metadata as a2
    os.umask(0o077)
    out = Path(data["out"])
    require(out.resolve(strict=True) == out and out.stat().st_uid == os.getuid(), "Unexpected output")
    files, hashes = plan(a2.ROOT.parents[2] / dl.ROOT.name, data["download_log"])
    paths = histories(data)
    result = extract(out, paths, files, hashes)
    result["coverage"] = data["table"]
    return result


def main():
    import fcntl
    from catalog_inputs import load_inputs
    from audit_groups import read

    home = Path.home()
    require(socket.gethostname().split(".")[0] == "astra" and home == Path("/home/egorov")
            and dl.ROOT.resolve(strict=True) == dl.ROOT and dl.ROOT.stat().st_uid == os.getuid(),
            "Expected Astra E3.4 directory")
    os.umask(0o077)
    lock = os.open(dl.ROOT / ".download-4.lock", os.O_RDWR | os.O_NOFOLLOW)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log = (home / "dataastra-e34.IsJIC8KC/download.log").read_text(errors="replace")
    plan(dl.ROOT, log)
    require(dl.digest(home / "dataastra-e33.tTw4YRfA/pilot.json") == dl.PILOT, "E3.3 drift")
    ref = json.loads(read(home / "dataastra-e22.wp9lepEi/history.json", {}, HISTORY))
    data = load_inputs()
    logs = data["metadata"]["logs"]
    names = sorted(logs)
    require(hashlib.sha256("\n".join(names).encode()).hexdigest() ==
            "f50f6ab67983deb28e900206b687e8117155f8245ff36e3ddfef0b44f71afaf4", "Log order drift")
    require(shutil.disk_usage(dl.ROOT).free >= 64 * 2**30, "Insufficient space")
    out = Path(tempfile.mkdtemp(prefix="dataastra-e35.", dir=str(dl.ROOT.parent)))
    print("OUTPUT=" + str(out), flush=True)
    dest = "/workspace/exp_v2/" + out.name
    payload = dict(navtrain=data["navtrain"], logs={names[j]: logs[names[j]] for j in PLANS["plan150"]},
                   expected=ref["by_sorted_navtrain_log_index"], table=ref["tables"]["plan150"],
                   download_log=log, out=dest)
    modules = ["audit_metadata", "audit_camera_archives", "audit_stride", "expansion_audit",
               "expansion_history", "expansion_pilot", "expansion_download", "expansion_extract"]
    loader = """
import sys, types, json
for name in sys.argv.pop(1).split(','):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(sys.argv.pop(1), name+'.py', 'exec'), vars(mod))
print(json.dumps(mod.scan(json.load(sys.stdin)), sort_keys=True))
"""
    sources = [(Path(__file__).parent / (name + ".py")).read_text(encoding="utf8") for name in modules]
    raw = subprocess.check_output(["docker", "exec", "-i", "-u", f"{os.getuid()}:{out.stat().st_gid}",
                                   "-e", "HOME=" + dest, "-e", "CUDA_VISIBLE_DEVICES=",
                                   "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
                                   "egorov_drivesuprim", "/opt/conda/envs/drivesuprim/bin/python",
                                   "-Bu", "-c", loader, ",".join(modules), *sources],
                                  input=json.dumps(payload).encode())
    result = json.loads(raw)
    require(result["status"] == "PASS" and result["saved"] == 64695 and result["archives"] == 31
            and result["index_sha256"] == dl.digest(out / "index.json"), "Incomplete output")
    with (out / "verified.json").open("xb") as stream:
        stream.write(raw)
    print(raw.decode().strip())
    print("E3.5 PASS", out, dl.digest(out / "verified.json"))


if __name__ == "__main__":
    main()
