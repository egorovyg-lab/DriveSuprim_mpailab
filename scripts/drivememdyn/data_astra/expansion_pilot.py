"""E3.2–3: read-only OpenScene archive 4 pilot, host launcher and CPU container check."""
import hashlib
import json
import socket
import subprocess
from collections import defaultdict
from pathlib import Path


SHA = "21270ca84c318edb553aa31773896adc9f6a509deba5cf7717f0b9091d31b86c"
SIZE = 7061934429
KEEP = {28: 4, 91: 23, 830: 13, 833: 28, 896: 35}
HISTORY = "7113499bec1683b7cf68de3b4204c456b7170e8e27cfa5bee3d7c3ab890bf8fd"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scan(data):
    import yaml
    import audit_metadata as a2
    import audit_camera_archives as a3
    from expansion_history import measure, SECONDS

    archive = a2.ROOT.parents[2] / "dataastra-e3-cameras/openscene_sensor_trainval_camera_4.tgz"
    require(archive.is_file() and not archive.is_symlink() and archive.stat().st_size == SIZE,
            "Expected regular E3.1 file in container: " + str(archive))
    before = archive.stat()
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(a3.BLOCK), b""):
            digest.update(block)
    require(digest.hexdigest() == SHA, "Archive SHA mismatch")
    cfg = yaml.safe_load(data["navtrain"])
    tokens = set(cfg["tokens"])
    seen, rows, paths = set(), {}, defaultdict(set)

    def observe(name, row, frames, t, breaks, valid, poses, selected):
        def continuous(i):
            return (10 <= i < len(t)-10 and breaks[i+10] == breaks[i-10]
                    and a2.duration_ok(t, i, i+10, 5))

        rows[name] = measure(name, frames, t, breaks, valid, poses, selected, continuous,
                             collect=lambda s, keys: paths[s].update(keys))

    for j, count in KEEP.items():
        name = sorted(cfg["log_names"])[j]
        row = a2.inspect_log(a2.ROOT / (name + ".pkl"), tokens, seen, observe)
        require(row == data["logs"][name], "A2 log drift: " + name)
        actual = [[r["keep"], r["paired"], r["cumulative_images"]] for r in rows[name].values()]
        require(actual == data["expected"][str(j)] and actual[0][0] == count,
                "E2.2 coverage drift: " + name)
    needed = set.union(*paths.values())
    decoder = a3.DecodeAudit()

    class Selected:
        def check(self, key, payload, digest):
            if key in needed:
                decoder.check(key, payload, digest)

    images, info, conflicts = a3.scan([archive], Selected())
    after = archive.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), "Archive changed")
    require(not conflicts, f"Conflicting camera paths: {len(conflicts)}")
    missing = needed - images.keys()
    require(not missing, f"Missing {len(missing)} paths: {sorted(missing)[:3]}")
    require(not decoder.failures, f"Decode errors: {list(decoder.failures.items())[:3]}")
    require(sum(decoder.decoded.values()) == len(needed), "Repeated or skipped target image")
    require(all(key.startswith("JPEG/RGB/") for key in decoder.layouts), "Unexpected layout")
    table, union = {}, set()
    for s in SECONDS:
        union.update(paths[s])
        total = sum(images[key][0] for key in union)
        require(len(union) == sum(r[s]["cumulative_images"] for r in rows.values()),
                "Unexpected shared paths between logs")
        table[s] = dict(keep=sum(r[s]["keep"] for r in rows.values()),
                        paired=sum(r[s]["paired"] for r in rows.values()),
                        images=len(paths[s]), cumulative_images=len(union), cumulative_bytes=total)
    return dict(status="PASS", scope="E3.2-3_archive4_only", bank_changed=False,
                query_authorized=False, archive_sha256=SHA, history_sha256=HISTORY,
                archive=info[archive.name], logs=len(rows), tables=table,
                decoded=decoder.decoded, layouts=decoder.layouts, pillow=decoder.version,
                inventory_sha256=decoder.inventory.hexdigest())


def main():
    from audit_groups import read
    from catalog_inputs import load_inputs

    require(socket.gethostname().split(".")[0] == "astra" and Path.home() == Path("/home/egorov"),
            "Expected egorov@astra")
    ref = json.loads(read(Path.home() / "dataastra-e22.wp9lepEi/history.json", {}, HISTORY))
    data = load_inputs()
    logs = data["metadata"]["logs"]
    names = sorted(logs)
    require(hashlib.sha256("\n".join(names).encode()).hexdigest() ==
            "f50f6ab67983deb28e900206b687e8117155f8245ff36e3ddfef0b44f71afaf4", "Log order drift")
    payload = dict(navtrain=data["navtrain"], logs={names[j]: logs[names[j]] for j in KEEP},
                   expected={j: ref["by_sorted_navtrain_log_index"][str(j)] for j in KEEP})
    folder = Path(__file__).parent
    modules = ["audit_metadata", "audit_camera_archives", "audit_stride", "expansion_audit",
               "expansion_history", "expansion_pilot"]
    loader = """
import sys, types, json
for name in sys.argv.pop(1).split(','):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(sys.argv.pop(1), name+'.py', 'exec'), vars(mod))
print(json.dumps(mod.scan(json.load(sys.stdin)), sort_keys=True))
"""
    sources = [(folder / (name + ".py")).read_text(encoding="utf8") for name in modules]
    subprocess.run(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=",
                    "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
                    "egorov_drivesuprim", "/opt/conda/envs/drivesuprim/bin/python",
                    "-Bu", "-c", loader, ",".join(modules), *sources],
                   input=json.dumps(payload).encode(), check=True)


if __name__ == "__main__":
    main()
