"""Read-only R1 ablation on the H1.1 bank, not a trajectory evaluation."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from navsim.agents.drivememdyn.retrieval.rerank import rerank_top5


ROOT = Path("/scratch/pr0201/drivememdyn/runtime/h1-rank-audit-367493.Kyh8bfro")
PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
SOURCE = "66a7ca3f28191cde32b34f8685eedfbfadaeb5e5"
WEIGHTS = (.5, 1., 0., .75)
# pairs, centers, prefixes, large N/hit5/hit20, good N/hit5/hit20
EXPECTED = {"full": (638204, 1180, 29, (75, 26, 58), (716, 82, 298)),
            "without_sg": (448414, 961, 26, (34, 7, 24), (669, 65, 228))}


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("SHA mismatch: " + path.name)
    return raw


def select(candidates):
    selections = [rerank_top5(candidates, visual_weight=w) for w in WEIGHTS]
    if selections[0] != tuple(range(min(len(candidates), 5))):
        raise ValueError("H1 Top-5 parity failed")
    return selections


def summarize(events):
    """Each event: prefix, original hit@20, four paired hit@5 flags."""
    baseline = (len(events), sum(flags[0] for _, _, flags in events),
                sum(hit20 for _, hit20, _ in events))
    lines = []
    for j, weight in enumerate(WEIGHTS):
        delta = Counter()
        gained = lost = 0
        for prefix, _, flags in events:
            change = int(flags[j]) - int(flags[0])
            gained += change > 0
            lost += change < 0
            delta[prefix] += change
        pos = sum(x > 0 for x in delta.values())
        neg = sum(x < 0 for x in delta.values())
        lines.append((weight, baseline[1] + gained - lost, gained, lost,
                      pos, neg, len(delta) - pos - neg))
    return baseline, lines


def evaluate(rows, population, offsets, donors, scores):
    pairs, n, prefixes, large, good = EXPECTED[population]
    active = {i for i, row in enumerate(rows)
              if population == "full" or row["map"] != "sg-one-north"}
    if not (len(active) == n and len({rows[i]["prefix"] for i in active}) == prefixes
            and offsets.shape == (len(rows)+1,) and donors.shape == (pairs,)
            and offsets.dtype == donors.dtype == np.int64 and scores.dtype == np.float64
            and scores.shape == (pairs, 3) and offsets[0] == 0 and offsets[-1] == pairs
            and (np.diff(offsets) >= 0).all() and np.isfinite(scores).all()):
        raise ValueError("Unexpected H1.1 rank layout")
    events = {"large": [], "good": []}
    for i, row in enumerate(rows):
        start, stop = map(int, offsets[i:i+2])
        if i not in active:
            if start != stop:
                raise ValueError("Excluded center has donors")
            continue
        ids = donors[start:min(stop, start+20)].tolist()
        if any(k not in active or rows[k]["prefix"] == row["prefix"]
               or rows[k]["command"] != row["command"] for k in ids):
            raise ValueError("Ineligible donor")
        pool = [(rows[k]["token"], *scores[start+j, :2]) for j, k in enumerate(ids)]
        picks = select(pool)
        # Outcome access only after all four orders are fixed.
        positive = [rows[k]["R256_pp"] > 20 for k in ids]
        flags = [any(positive[p] for p in order) for order in picks]
        event = row["prefix"], any(positive), flags
        if row["R256_pp"] > 20:
            events["large"].append(event)
        if row["baseline_pp"] >= 95:
            events["good"].append(event)
    result = []
    for label, expected in (("large", large), ("good", good)):
        base, lines = summarize(events[label])
        if base != expected:
            raise ValueError(f"{population}/{label} R0 mismatch: {base}")
        result.append(f"{population}/{label} N={base[0]} hit20={base[2]}")
        result.extend(" ".join(map(str, line)) for line in lines)
    return result


def main():
    marker = json.loads(checked(ROOT / "verified.json", PIN))
    if marker["status"] != "PASS" or marker["query_authorized"] is not False:
        raise ValueError("Invalid H1.1 marker")

    def load(name):
        return checked(ROOT / name, marker["artifacts"][name])

    e = json.loads(load("execution.json"))
    if not (e["revision"] == SOURCE and e["dirty"] is False
            and e["exit_status"] == 0 and str(e["job_id"]) == "367493"):
        raise ValueError("Incorrect H1.1 execution")
    rows = [json.loads(line) for line in load("centers.jsonl").splitlines()]
    if len(rows) != 1180 or any(r["center_index"] != i for i, r in enumerate(rows)):
        raise ValueError("Misaligned H1.1 centers")
    out = ["H1.1 " + SOURCE + " linear11 ungated 50/50 Top-20",
           "V_weight hit5 gained lost prefixes(+/-/0)  [good: fewer hits preferred]"]
    for population in EXPECTED:
        arrays = (np.load(io.BytesIO(load(f"{population}-linear11-{key}.npy")),
                          allow_pickle=False) for key in ("offsets", "donors", "scores"))
        out.extend(evaluate(rows, population, *arrays))
    print(*out, "R1 OK", sep="\n")


if __name__ == "__main__":
    main()
