"""Read-only E10 logical catalogue; no arrays, new labels, ranking or queries.

From the repository root: ``from scripts.drivememdyn.h2.e10 import build``.
``build()`` returns a JSON-serializable object and never publishes files.
The parent caches and their complete histories remain authoritative, in separate
row spaces. Pins below are external acceptance pins, not discovered checksums.
"""
import hashlib
import json
from pathlib import Path
import re


RUNTIME = Path("/scratch/pr0201/drivememdyn/runtime")
OLD = ("h1-spatial-367173.GG2UKmlE",
       "701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31")
NEW = ("e9-cross-379271.URT7IBGE",
       "02d305603d8bc9ed0b6cdd46474c39fd291dccd9d43bef4b92215df66ddb1a5b")
E7 = (
    ("e7-pilot.dm9cGUYa",
     "cfc1704e34c97f21d6c76a6abaec7a639b8ce0df62a36d54533b14bba6d167ad", 12),
    ("e7-bulk-n10sIhw8",
     "7db8f4dea96975b07190a9a72afb703609d6ae19bbbfd6a417fa538fff380534", 1835),
)
A97 = ("a9-consolidated-TyZ0T4q4",
       "70b141b4bbafea2e8d204316a4f140f1b4bd335b641692123945a7e5e67ec4cd")
PREFLIGHT = "e485c334e1150b9826b815b63929e015901a5c0cff8096ad1068c6d615cfdf28"
COUNTS = {"old": (1180, 9652), "new": (1847, 15262)}
SCHEMAS = {"old": ("h1-spatial-cache-v1", "causal_bank_features_and_aligned_cosines_only"),
           "new": ("core-e9-h1-cross-v1",
                   "all_e5_history5_maps_and_eligible_new_old_aligned_cosines_only")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(pin):
    require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) is not None,
            "Invalid SHA256")
    return pin


def unique(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "Duplicate JSON key")
    return value


def pinned_bytes(path, pin, size=None):
    path = Path(path)
    require(path.is_file() and path.resolve(strict=True) == path,
            "Unsafe/missing metadata: " + str(path))
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha(pin), "SHA mismatch: " + str(path))
    require(size is None or (type(size) is int and len(raw) == size), "Size mismatch")
    return raw


def read(path, pin, size=None):
    return json.loads(pinned_bytes(path, pin, size), object_pairs_hook=unique)


def artifact(root, manifest, name):
    ref = manifest["artifacts"][name]
    return read(root / name, ref["sha256"], ref["size"])


def cache(root, pin, kind):
    marker = read(root / "verified.json", pin)
    schema, scope = SCHEMAS[kind]
    require(marker["status"] == "PASS" and marker["schema"] == schema
            and marker["scope"] == scope and marker["query_authorized"] is False,
            "Unaccepted " + kind + " marker")
    manifest = read(root / "manifest.json", marker["manifest_sha256"])
    require(manifest["schema"] == schema and manifest["scope"] == scope
            and manifest["query_authorized"] is False and manifest["exit_status"] == 0,
            "Wrong cache manifest")
    meta = artifact(root, manifest, "observations.json")
    centers, frames = meta["centers"], meta["frames"]
    require((len(centers), len(frames)) == COUNTS[kind]
            and manifest["centers"] == len(centers) and manifest["frames"] == len(frames)
            and manifest["feature_shape"] == [len(frames), 512, 16, 64], "Cache counts/layout")
    for rows in (centers, frames):
        require([r["token"] for r in rows] == sorted({r["token"] for r in rows})
                and all(re.fullmatch("[0-9a-f]{16}", r["token"]) for r in rows),
                "Noncanonical/duplicate tokens")
    used = set()
    for c in centers:
        rows, ids = c["frame_rows"], c["frame_ids"]
        require(c["command"] in ("left", "forward", "right")
                and isinstance(c["prefix"], str) and bool(c["prefix"])
                and len(rows) == len(ids) == len(set(ids)) == 11
                and all(type(i) is int and 0 <= i < len(frames) for i in rows)
                and [frames[i]["token"] for i in rows] == ids and ids[-1] == c["token"]
                and all(frames[i]["session_id"] == c["prefix"] for i in rows),
                "Center/history identity")
        used.update(rows)
    require(used == set(range(len(frames))), "Missing/unused history rows")
    # Record array pins, but deliberately do not open/stat/hash array payloads.
    for name in ("features", "pairs", "cosines"):
        ref = manifest["artifacts"]["arrays/" + name + ".npy"]
        sha(ref["sha256"])
        require(type(ref["size"]) is int and ref["size"] > 0, "Invalid array reference")
    source = dict(path=str(root), verified_sha256=pin,
                  manifest_sha256=marker["manifest_sha256"], artifacts=manifest["artifacts"])
    return manifest, meta, source


def build(runtime=RUNTIME):
    """Include ALL old + new centers, preserving token order and local cache rows.

    ``runtime`` is the input parent directory; pinned internal paths must match it.
    ``score_ref`` identifies existing outcomes; new outcome payloads are NOT read.
    No complete enlarged-bank pair graph or fold scales are implied by this index.
    """
    runtime = Path(runtime)
    require(runtime.is_absolute() and runtime.resolve(strict=True) == runtime,
            "Absolute canonical runtime required")
    old_root, new_root = runtime / OLD[0], runtime / NEW[0]
    _, old, osrc = cache(old_root, OLD[1], "old")
    nm, new, nsrc = cache(new_root, NEW[1], "new")
    require(nm["old_cache"] == str(old_root) and nm["old_marker_sha256"] == OLD[1]
            and new["old_centers"] == old["centers"]
            and nm["old_centers"] == len(old["centers"]), "Frozen parent changed")
    execution = artifact(new_root, nm, "execution.json")
    require(execution["old_cache"] == str(old_root)
            and execution["old_marker_sha256"] == OLD[1]
            and execution["preflight_sha256"] == PREFLIGHT
            and execution["query_authorized"] is False, "E9 execution provenance")
    artifact(new_root, nm, "preflight.json")
    require(nm["artifacts"]["preflight.json"]["sha256"] == PREFLIGHT,
            "E9 external preflight mismatch")
    for rows, key in (("centers", "token"), ("centers", "prefix"),
                      ("frames", "token"), ("frames", "session_id"), ("frames", "log_name")):
        require(not {r[key] for r in old[rows]} & {r[key] for r in new[rows]},
                "Old/new overlap: " + rows + "/" + key)

    # A9.7 index is externally pinned. Do not copy its outcomes into the catalogue.
    index_path = runtime / A97[0] / "index.json"
    index = read(index_path, A97[1])
    require(index["query_authorized"] is False, "A9.7 query scope")
    rows = index["rows"]
    lookup = {r["token"]: i for i, r in enumerate(rows)}
    require(len(lookup) == len(rows) == len(old["centers"])
            and set(lookup) == {c["token"] for c in old["centers"]}, "A9.7 1:1 coverage")
    old_refs = {}
    for c in old["centers"]:
        i = lookup[c["token"]]
        require(rows[i]["command"] == c["command"], "A9.7 command mismatch")
        old_refs[c["token"]] = dict(path=str(index_path), sha256=A97[1],
                                    row=i, token=c["token"])

    new_refs, score_sources = {}, []
    for name, pin, count in E7:
        root = runtime / name
        marker = read(root / "verified.json", pin)
        require(marker["status"] == "PASS" and all(marker[k] is False for k in
                ("query_authorized", "bank_authorized", "bank_changed")), "Unaccepted E7")
        refs = {}
        for key, value in marker["artifacts"].items():
            if not key.startswith("accepted/score/"):
                continue
            match = re.fullmatch(r"accepted/score/([0-9a-f]{16})\.json", key)
            require(match is not None, "Invalid accepted score key")
            token = match[1]
            require(token not in new_refs, "Pilot/bulk overlap")
            refs[token] = dict(path=str(root / key), sha256=sha(value), token=token)
        require(len(refs) == count, "Pilot/bulk count")
        new_refs.update(refs)
        score_sources.append(dict(path=str(root), verified_sha256=pin, count=count))
    require(set(new_refs) == {c["token"] for c in new["centers"]}, "E7 1:1 coverage")

    def catalogue(meta, kind, refs):
        # Preserve every center field (including original history IDs/row order).
        return [dict(c, cache=kind, cache_row=i, score_ref=refs[c["token"]])
                for i, c in enumerate(meta["centers"])]

    return dict(schema="core-e10-logical-v1", query_authorized=False,
                parent_unchanged=True, row_spaces="separate old/new; zero-based",
                old=catalogue(old, "old", old_refs), new=catalogue(new, "new", new_refs),
                sources=dict(old=osrc, new=nsrc, e7=score_sources,
                             a97=dict(path=str(index_path), sha256=A97[1]),
                             preflight_sha256=PREFLIGHT),
                split=dict(primary="old LOPO: exclude whole prefix",
                           diagnostic="new->old only", new_new=False),
                limitations=["Metadata-only index, not renewed full-array verification.",
                             "No new outcomes read; referenced payloads remain unopened.",
                             "No enlarged-bank pairs or fold scales computed."])
