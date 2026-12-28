"""V1 feasibility only: is the same action present? No warnings or replacements."""

from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import re

import numpy as np

from scripts.drivememdyn import solution_space as s1


RANK_DIR = s1.ROOT / "runtime/h1-rank-audit-367493.Kyh8bfro"
RANK_PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
RANK_REV = "66a7ca3f28191cde32b34f8685eedfbfadaeb5e5"
SIZE = (1180, 29, 638204)  # centers, prefixes, directed pairs
EXPORT_ROOTS = {
    "a8": "dataastra-a9-pack.d9c6gsv0/a8_reference/exports",
    "pilot": "runtime/a9-pilot-bank.wnRW5Ge4/attempts/score",
    "remaining": "runtime/a9-bulk-bank.pE7ITAXw/attempts/score",
}
METRICS = ("rank1", "rank2", "rank3", "rank4", "rank5",
           "any5", "all5", "first_and_second", "first_and_other", "same_top1")
require = s1.require


@dataclass(frozen=True)
class Center:
    token: str
    prefix: str
    command: str
    top: tuple
    pool: frozenset


def _valid_path(path):
    return (type(path) is list and len(path) == 40
            and all(type(p) is list and len(p) == 3
                    and all(type(v) in (float, int) and math.isfinite(v) for v in p)
                    for p in path))


def project(index, meta, row, export, vocabulary):
    """Reduce mixed metadata and one pinned teacher export to an ID-only record."""
    token, prefix, command = meta["token"], meta["prefix"], meta["command"]
    require(type(meta["center_index"]) is int and meta["center_index"] == index
            and all(type(v) is str and v.strip() for v in (token, prefix))
            and token == row["token"] == export["token"]
            and command == row["command"] and command in ("forward", "left", "right"),
            f"center identity {index}")
    ids, values = export["candidate_ids"], export["selection_scores"]
    require(len(ids) == len(set(ids)) == 256 and ids == row["absolute_ids"]
            and all(type(k) is int for k in row["absolute_ids"])
            and all(type(k) is int and 0 <= k < 8192 for k in ids)
            and len(values) == 256
            and all(type(x) in (float, int) and math.isfinite(x) for x in values),
            f"candidate identity or selection scores {index}")
    # Stable descending sort: ties keep refinement/export order, not absolute ID.
    order = sorted(range(256), key=values.__getitem__, reverse=True)
    paths = export["trajectories"]
    require(len(paths) == 256 and all(_valid_path(path) for path in paths)
            and _valid_path(export["final_traj"]), f"poses {index}")
    b = export["selected_local"]
    require(type(b) is int and b == order[0] and type(export["baseline_id"]) is int
            and ids[b] == export["baseline_id"]
            and paths[b] == export["final_traj"], f"Top-1 mismatch {index}")

    for key, path in zip(ids, np.asarray(paths, dtype=np.float64)):
        raw = path.tobytes()
        require(vocabulary.setdefault(key, raw) == raw, f"same ID, different poses {index}")
    return Center(token, prefix, command, tuple(ids[i] for i in order[:5]), frozenset(ids))


def _export(row):
    origin, token = row["origin"], row["token"]
    require(origin in EXPORT_ROOTS and re.fullmatch("[0-9a-f]{16}", token), "A9.7 source")
    root = s1.ROOT / EXPORT_ROOTS[origin]
    key = "export" if origin == "a8" else "score/export.json"
    ref = row["files"][key]
    path = Path(ref["path"])
    if origin == "a8":
        require(path == root / (token + ".json"), "unexpected A8 export path")
    else:
        require(path.parent.parent == root / token and path.name == "export.json"
                and re.fullmatch("[0-9a-f]{32}", path.parent.name), "unexpected A9 export path")
    require(path.resolve() == s1.ROOT.resolve() / path.relative_to(s1.ROOT), "linked export path")
    return s1.read(path, ref["sha256"])


def _inputs():
    """Read pinned A9.7/H1.1 metadata. Never open episode or scorer files."""
    marker = s1.read(RANK_DIR / "verified.json", RANK_PIN)
    require(marker["status"] == "PASS" and marker["query_authorized"] is False
            and marker["schema"] == "h1.1-full-ranking-descriptive-v1", "H1.1 marker")

    def blob(name):
        path = RANK_DIR / name
        require(path.is_file() and not path.is_symlink(), name)
        raw = path.read_bytes()
        require(s1.digest(raw) == marker["artifacts"][name], "SHA mismatch: " + name)
        return raw

    run = json.loads(blob("execution.json"))
    require(run["revision"] == RANK_REV and run["dirty"] is False
            and run["exit_status"] == 0 and str(run["job_id"]) == "367493", "H1.1 execution")
    meta = blob("centers.jsonl").splitlines()
    rows = s1.bank(s1.SOURCE / "verified.json", s1.SOURCE / "index.json")
    require(len(meta) == len(rows) == SIZE[0], "center count")
    vocabulary = {}
    centers = [project(i, json.loads(meta[i]), row, _export(row), vocabulary)
               for i, row in enumerate(rows)]
    arrays = [np.load(BytesIO(blob(f"full-current-{key}.npy")), allow_pickle=False)
              for key in ("offsets", "donors", "scores")]
    return centers, arrays


def _pools(centers, offsets, donors, scores):
    """Validate the complete frozen ranking, never filter or recompute neighbors."""
    tokens = [c.token for c in centers]
    require(tokens == sorted(set(tokens)) and tokens, "noncanonical center order")
    n = len(donors)
    require(offsets.dtype == donors.dtype == np.int64 and scores.dtype == np.float64
            and offsets.shape == (len(centers) + 1,) and donors.shape == (n,)
            and scores.shape == (n, 3) and offsets[0] == 0 and offsets[-1] == n
            and (offsets[1:] >= offsets[:-1]).all() and np.isfinite(scores).all()
            and (scores[:, 2] == .5 * (scores[:, 0] + scores[:, 1])).all(),
            "Current 50/50 rank layout")
    for i, c in enumerate(centers):
        lo, hi = offsets[i:i+2]
        pool = donors[lo:hi].tolist()
        eligible = {j for j, d in enumerate(centers)
                    if d.prefix != c.prefix and d.command == c.command}
        require(len(pool) == len(eligible) and set(pool) == eligible,
                f"not the complete compatible pool {i}")
        # Center indices are in token order; donor ties are by token.
        total = scores[lo:hi, 2]
        require(all(total[k-1] > total[k] or
                    (total[k-1] == total[k] and pool[k-1] < pool[k])
                    for k in range(1, len(pool))), f"Current order {i}")
        yield pool


def _hits(top, donor):
    a, b, c, d, e = (key in donor.pool for key in top)
    other = b or c or d or e
    return (a, b, c, d, e, a or other, a and b and c and d and e,
            a and b, a and other, top[0] == donor.top[0])


def _summary(rows):
    return dict(centers=len(rows), without_donor=sum(n == 0 for n, _, _ in rows),
                current={key: sum(first[k] for _, first, _ in rows)
                         for k, key in enumerate(METRICS)},
                uniform_expected={key: math.fsum(totals[k] / n for n, _, totals in rows if n)
                                  for k, key in enumerate(METRICS)})


def coverage(centers, offsets, donors, scores):
    """Counts, not percentages. Uniform = one draw per center, integrated exactly."""
    require(len(centers) > 0, "empty population")
    rows, groups = [], {}
    for c, pool in zip(centers, _pools(centers, offsets, donors, scores)):
        totals = [0] * len(METRICS)
        first = (False,) * len(METRICS)
        for rank, j in enumerate(pool):
            hits = _hits(c.top, centers[j])
            if rank == 0:
                first = hits
            for k, hit in enumerate(hits):
                totals[k] += hit
        row = (len(pool), first, totals)
        rows.append(row)
        groups.setdefault(c.prefix, []).append(row)
    return dict(all_centers=_summary(rows),
                by_prefix={prefix: _summary(group) for prefix, group in groups.items()})


def census():
    centers, arrays = _inputs()
    require((len(centers), len({c.prefix for c in centers}), len(arrays[1])) == SIZE,
            "wrong population")
    return dict(schema="veto-id-coverage-v1", a97_marker=s1.MARKER, a97_index=s1.INDEX,
                h11_marker=RANK_PIN, directed_pairs=SIZE[2], **coverage(centers, *arrays))
