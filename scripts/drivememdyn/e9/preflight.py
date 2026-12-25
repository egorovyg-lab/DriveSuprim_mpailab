"""E9.1: verify a frozen donor bank and a disjoint 5 s evaluation cohort.

No labels, predictions, query data or modifications to the two packages.
"""
from collections import Counter
import hashlib
import os
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "e7"), str(HERE.parent)]
import pilot as e7
import e6_transfer as e6

BASE = e7.RUNTIME
E5 = e7.E5
CACHE = BASE / "h1-spatial-367173.GG2UKmlE"
CACHE_SHA = "701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31"
require = e7.require


def project(stage, histories, frames, files):
    """Keep only frames reachable from history_5. E5 stores camera pins in index."""
    used = {t for h in histories.values() for t in h["frame_ids"]}
    require(used <= frames.keys(), "Missing E5 frame")
    rows = [frames[t] for t in sorted(used)]
    paths = {p for f in rows for p in f["camera_paths"]}
    cameras = []
    for path in sorted(paths):
        key = "inputs/photos/" + path
        require(key in files, "Unindexed E5 image")
        # A7 archive/member are not used by projection. E5 is an unpacked pack.
        cameras.append(dict(path=path, archive=None, member=None,
                            size=files[key]["size"], sha256=files[key]["sha256"]))
    view = stage.projection(list(histories.values()), rows, cameras, list(histories),
                            expected=None)
    require(len(paths) == 3 * len(rows), "Camera coverage")
    view["photos"] = {p: r["sha256"] for p, r in view["photos"].items()}
    return view


def split(old, new):
    result = {}
    for key, rows, field in (("prefix", "centers", "prefix"),
                             ("center", "centers", "token"),
                             ("frame", "frames", "token"),
                             ("log", "frames", "log_name")):
        a, b = ({r[field] for r in data[rows]} for data in (old, new))
        require(not a.intersection(b), "Old/new overlap: " + key)
        result[key] = dict(donors=len(a), evaluation=len(b), intersection=0)
    for data in (old, new):
        lookup = {f["token"]: f for f in data["frames"]}
        require(len(lookup) == len(data["frames"]), "Duplicate frame")
        for c in data["centers"]:
            require(len(c["frame_ids"]) == 11 and c["frame_ids"][-1] == c["token"]
                    and all(lookup[t]["session_id"] == c["prefix"] for t in c["frame_ids"]),
                    "History crosses prefix")
    donors, evaluation = (Counter(c["command"] for c in data["centers"])
                          for data in (old, new))
    require(all(donors[k] >= 5 for k in evaluation), "Insufficient same-command donors")
    result.update(donor_commands=dict(donors), evaluation_commands=dict(evaluation),
                  cross_pairs=sum(n * donors[k] for k, n in evaluation.items()))
    return result


def prepare():
    root = Path.cwd()
    ref = Path(os.environ["E7_REFERENCE"])
    require(root == HERE.parents[2] and e7.git(root, "rev-parse", "HEAD") == os.environ["E9_REV"]
            and not e7.git(root, "status", "--porcelain", "--untracked-files=all"),
            "Need clean pinned Core")
    pilot, _ = e7.reference(ref)
    h1 = ref / "scripts/drivememdyn/data_astra/h1"
    sys.path.insert(0, str(h1))
    import gpu_stage as stage
    require(Path(stage.__file__).resolve() == h1 / "gpu_stage.py"
            and stage.gpu is pilot.gpu, "Unexpected H1 import")
    runtime = stage.gpu.input_context(stage.gpu.PACKAGE)
    e7.runtime_pins(root, ref, runtime, pilot)
    files = e6.metadata(E5)
    for name in ("control/assignment.json", "control/provenance.json"):
        e7.pinned(E5, files, name)
    e6.controls(E5)
    histories = e7.table(E5, files, "inputs/history_5.jsonl", "token")
    frames = e7.table(E5, files, "inputs/frames.jsonl", "token")
    require(len(histories) == 1847 and len(frames) == 21565, "Wrong E5 cohort")
    groups = e7.read(E5 / "control/assignment.json")["groups"]
    require(Counter(h["session_id"] for h in histories.values()) ==
            {k: v["count"] for k, v in groups.items()}, "E5 prefix counts")
    view = project(stage, histories, frames, files)
    print("E9 checking frozen H1 cache", flush=True)
    _, old, arrays = stage.load_cache(CACHE, CACHE_SHA)
    require(arrays["features"].shape == (9652, 512, 16, 64), "Unexpected R34 shape")
    pool = stage.gpu.read_pinned(stage.gpu.PACKAGE, runtime["files"],
                                 "control/assignment.json")["pool"]
    require([c["token"] for c in old["centers"]] == sorted(pool), "Old pool mismatch")
    counts = split(old, view)
    require((counts["prefix"]["donors"], counts["prefix"]["evaluation"],
             counts["center"]["donors"], counts["center"]["evaluation"],
             counts["log"]["evaluation"]) == (29, 69, 1180, 1847, 91), "Split counts")
    print("E9 checking E5 5s JPEG", len(view["photos"]), flush=True)
    stage.gpu.photo_pins(E5, view)
    summary = dict(schema="core-e9-disjoint-v1", status="PASS", counts=counts,
                   cache_sha256=CACHE_SHA, e5_index_sha256=e6.INDEX, reference=e7.REF_REV,
                   preflight_sha256=e7.digest(HERE / "preflight.py"),
                   evaluation_sha256=hashlib.sha256(stage.canonical(
                       dict(centers=view["centers"], frames=view["frames"]))).hexdigest(),
                   evaluation_photos=len(view["photos"]), bank_changed=False,
                   query_authorized=False, evaluation_as_donors=False)
    # Only the A9 runtime pins are consumed by the teacher. Images come from E5.
    view.update(request=runtime["request"], files=runtime["files"])
    return stage, old, arrays, view, summary


if __name__ == "__main__":
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit() and socket.gethostname().split(".")[0] != "slurm-master01"
            and sys.version_info[:2] == (3, 9), "Use preflight.sbatch")
    stage, _, _, _, summary = prepare()
    target = BASE / ("e9-preflight-" + job + ".json")
    stage.save(target, summary)
    print(target.read_text(), flush=True)
    print("E9_PREFLIGHT=" + str(target))
    print("E9_PREFLIGHT_SHA256=" + e7.digest(target))
    print("E9.1 PASS")
