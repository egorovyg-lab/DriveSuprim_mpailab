"""T2 v1: paired S5 contrast on the seven pinned H1.1 payloads only.

Protocol: Temporal 7d6a812. Concordance and prefix draws follow Risk
d76dfa5:scripts/drivememdyn/risk/s5.py. No execution.json in this handoff.
"""
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np


PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, pin):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == pin, path.name)
    return data


def fifth(rows, offsets, donors, scores):
    check(offsets.dtype == donors.dtype == np.int64 and scores.dtype == np.float64
          and offsets.shape == (len(rows)+1,) and donors.ndim == 1
          and scores.shape == (len(donors), 3) and np.isfinite(scores).all()
          and offsets[0] == 0 and offsets[-1] == len(donors)
          and (np.diff(offsets) >= 5).all(), "rank arrays")
    check((scores[:, 2] == .5*(scores[:, 0]+scores[:, 1])).all(), "50/50")
    result = []
    for i, row in enumerate(rows):
        lo, hi = offsets[i:i+2]
        ids = donors[lo:hi].tolist()
        allowed = {j for j, r in enumerate(rows) if r["prefix"] != row["prefix"]
                   and r["command"] == row["command"]}
        check(len(ids) == len(allowed) and set(ids) == allowed, "eligible donors")
        tokens = np.array([rows[j]["token"] for j in ids])
        check(np.lexsort((tokens, -scores[lo:hi, 2])).tolist() == list(range(len(ids))),
              "rank/tie order")
        result.append(float(scores[lo+4, 2]))
    return result


def load(root):
    marker = json.loads(verified(root / "verified.json", PIN))
    check(marker["status"] == "PASS" and marker["query_authorized"] is False
          and marker["schema"] == "h1.1-full-ranking-descriptive-v1", "marker")

    def payload(name):
        return verified(root / name, marker["artifacts"][name])

    rows = [json.loads(line) for line in payload("centers.jsonl").splitlines()]
    check(len(rows) == len({r["token"] for r in rows}) == 1180 and all(
        r["center_index"] == i and r["y"] == int(r["R256_pp"] > 20)
        for i, r in enumerate(rows)), "center alignment")
    values = []
    for mode in ("current", "linear11"):
        arrays = [np.load(io.BytesIO(payload("full-"+mode+"-"+k+".npy")), allow_pickle=False)
                  for k in ("offsets", "donors", "scores")]
        check(len(arrays[1]) == 638204, "directed pairs")
        values.append(fifth(rows, *arrays))
    return rows, *values


def paired(rows, current, linear):
    check(len(rows) == len(current) == len(linear), "unaligned S5")
    cells = {}
    for i, row in enumerate(rows):
        key = row["prefix"], row["map"], row["command"]
        cells.setdefault(key, ([], []))[row["y"]].append(i)
    prefixes = sorted({r["prefix"] for r in rows})
    totals = {p: [0., 0., 0] for p in prefixes}
    mixed = positives = negatives = 0
    changes = {"gain": 0, "loss": 0, "unchanged": 0}
    ties = [0, 0]
    for (p, _, _), (neg, pos) in cells.items():
        if not neg or not pos:
            continue
        mixed += 1
        positives += len(pos)
        negatives += len(neg)
        for i in pos:
            for j in neg:
                wins = []
                for k, s in enumerate((current, linear)):
                    ties[k] += int(s[i] == s[j])
                    wins.append(float(s[i] < s[j]) + .5*(s[i] == s[j]))
                    totals[p][k] += wins[k]
                totals[p][2] += 1
                changes["gain" if wins[1] > wins[0] else
                        "loss" if wins[1] < wins[0] else "unchanged"] += 1
    rates = {p: (a/n, b/n) for p, (a, b, n) in totals.items() if n}
    check(len(rates) >= 2, "insufficient informative prefixes")
    sums = list(map(sum, zip(*totals.values())))
    counts = [len(cells), mixed, positives, negatives, len(prefixes), len(rates), sums[2]]
    rng = random.Random(42)
    draws = []
    for _ in range(2000):
        sample = [rates[p] for p in rng.choices(prefixes, k=len(prefixes)) if p in rates]
        if sample:
            a, b = [sum(x)/len(sample) for x in zip(*sample)]
            draws.append((a, b, b-a))
    check(draws, "no valid draws")
    result = dict(counts=counts, valid=len(draws), ties=ties, pair_changes=changes)
    for k, label in enumerate(("current", "linear11", "linear11_minus_current")):
        v = [x[k] if k < 2 else x[1]-x[0] for x in rates.values()]
        leave = [(sum(v)-x)/(len(v)-1) for x in v]
        result[label] = dict(prefix_mean=sum(v)/len(v), leave=[min(leave), max(leave)],
                             ci95=np.percentile([x[k] for x in draws], [2.5, 97.5]).tolist(),
                             pair_mean=(sums[k] if k < 2 else sums[1]-sums[0])/sums[2])
    delta = [b-a for a, b in rates.values()]
    result["prefix_gain_equal_loss"] = [sum(x > 0 for x in delta), delta.count(0),
                                        sum(x < 0 for x in delta)]
    return result


def run(root):
    result = paired(*load(root))
    check(result["counts"] == [79, 31, 75, 551, 29, 20, 1757], "v1 counts")
    ref = result["linear11"]
    check(result["valid"] == 2000 and result["ties"][1] == 0
          and ref["pair_mean"] == 1012/1757 and
          [round(100*x, 2) for x in [ref["prefix_mean"], *ref["ci95"], *ref["leave"]]]
          == [54.64, 44.80, 65.71, 52.26, 56.86], "Risk v1 parity")
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
