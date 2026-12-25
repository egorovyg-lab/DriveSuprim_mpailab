"""Read-only H1.1 full v1 S5 concordance, conditional on fixed rankings."""
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

from v1 import RUNS, check, load


def rankings(parent, *, five_files=False):
    prior, report, records, _ = load(parent, RUNS[0])
    link = prior["provenance"]["H1_1"]
    root = parent / link["root"].split("/")[-1]
    pin = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
    check(link["verified_sha256"] == pin and report["H1.1_parity"]["full"]["status"] == "PASS", "pin")

    def verified(name, sha):
        raw = (root / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == sha, name)
        return raw

    marker = json.loads(verified("verified.json", pin))
    check(marker["status"] == "PASS" and marker["query_authorized"] is False
          and marker["schema"] == "h1.1-full-ranking-descriptive-v1", "H1.1 marker")
    files = marker["artifacts"]
    if five_files:
        parity = report["H1.1_parity"]["full"]
        check(not (root / "execution.json").exists()
              and files["execution.json"] == "1a95b772eac270f3849060f1cf2e6ea206d354bb3e80ccd10a2277727eb26a00"
              and link["execution_revision"] == "66a7ca3f28191cde32b34f8685eedfbfadaeb5e5"
              and root.name == "h1-rank-audit-367493.Kyh8bfro"
              and parity["centers"] == 1180 and parity["directed_pairs"] == 638204
              and parity["max_score_abs_delta"] <= 2e-12
              and all(marker["provenance"][k] == prior["provenance"][k]
                      for k in ("cache", "labels", "used_label_files")), "five-file handoff")
    else:
        execution = json.loads(verified("execution.json", files["execution.json"]))
        check(execution["job_id"] == "367493" and execution["revision"] == link["execution_revision"]
              and execution["dirty"] is False and execution["exit_status"] == 0
              and not any(execution[k] for k in ("gpu", "training", "query_authorized", "scoring")), "execution")
    rows = [r for r in records if r["population"] == "full"]
    centers = [json.loads(line) for line in verified("centers.jsonl", files["centers.jsonl"]).splitlines()]
    check(len(rows) == len(centers) == len({r["token"] for r in rows}) == 1180, "N")
    for i, (row, center) in enumerate(zip(rows, centers)):
        check(center["center_index"] == i and row["y"] == int(row["R256_pp"] > 20)
              and all(center[k] == row[k] for k in ("token", "prefix", "map", "command", "R256_pp",
                                                     "baseline_pp", "y")), "alignment")
    arrays = []
    for field in ("offsets", "donors", "scores"):
        name = "full-linear11-" + field + ".npy"
        verified(name, files[name])
        arrays.append(np.load(root / name, allow_pickle=False))
        verified(name, files[name])
    offsets, donors, scores = arrays
    check(offsets.dtype == donors.dtype == np.int64 and scores.dtype == np.float64
          and offsets.shape == (1181,) and donors.shape == (638204,) and scores.shape == (638204, 3)
          and offsets[0] == 0 and offsets[-1] == len(donors) and (np.diff(offsets) >= 5).all()
          and np.isfinite(scores).all(), "arrays")
    return rows, offsets, donors, scores


def fifth(rows, offsets, donors, scores):
    primary, sensitivity = [], []
    for i, row in enumerate(rows):
        lo, hi = int(offsets[i]), int(offsets[i+1])
        ids = donors[lo:hi].tolist()
        allowed = {j for j, d in enumerate(rows) if d["prefix"] != row["prefix"]
                   and d["command"] == row["command"]}
        check(len(ids) == len(allowed) >= 5 and set(ids) == allowed, "donor pool")
        values = scores[lo:hi]
        check((values[:, 2] == .5*(values[:, 0] + values[:, 1])).all(), "score columns")
        tokens = np.array([rows[j]["token"] for j in ids])
        order = np.lexsort((tokens, -values[:, 2]))
        check(order.tolist() == list(range(len(ids))), "rank order")
        primary.append(float(values[4, 2]))
        alternative = .75*values[:, 0] + .25*values[:, 1]
        sensitivity.append(float(alternative[np.lexsort((tokens, -alternative))[4]]))
    return primary, sensitivity


def concordance(rows, scores):
    check(len(rows) == len(scores), "unaligned S5")
    cells = {}
    for r, s in zip(rows, scores):
        key = r["prefix"], r["map"], r["command"]
        cells.setdefault(key, ([], []))[r["y"]].append(s)
    prefixes = sorted({r["prefix"] for r in rows})
    totals = {g: [0, 0, 0] for g in prefixes}
    mixed = positives = negatives = 0
    for (g, _, _), (neg, pos) in cells.items():
        if not neg or not pos:
            continue
        mixed += 1
        positives += len(pos)
        negatives += len(neg)
        for a in pos:
            for b in neg:
                totals[g][0] += int(a < b)
                totals[g][1] += int(a == b)
                totals[g][2] += 1
    rates = {g: (w + .5*t)/n for g, (w, t, n) in totals.items() if n}
    check(len(rates) >= 2, "insufficient informative prefixes")
    wins, ties, pairs = map(sum, zip(*totals.values()))
    rng = random.Random(42)
    draws = []
    for _ in range(2000):
        sample = [rates[g] for g in rng.choices(prefixes, k=len(prefixes)) if g in rates]
        if sample:
            draws.append(sum(sample)/len(sample))
    check(bool(draws), "empty bootstrap")
    leave = [(sum(rates.values())-v)/(len(rates)-1) for v in rates.values()]
    return dict(cells=len(cells), mixed=mixed, positives=positives, negatives=negatives,
                prefixes=len(prefixes), informative=len(rates), pairs=pairs, wins=wins, ties=ties,
                pair_mean=(wins+.5*ties)/pairs, prefix_mean=sum(rates.values())/len(rates),
                ci95=np.percentile(draws, [2.5, 97.5]).tolist(), empty=2000-len(draws),
                leave_one_range=[min(leave), max(leave)])


def analyze(parent, *, five_files=False):
    rows, offsets, donors, scores = rankings(parent, five_files=five_files)
    results = {}
    for mix, s in zip(("0.5", "0.75"), fifth(rows, offsets, donors, scores)):
        r = concordance(rows, s)
        check([r[k] for k in ("cells", "mixed", "positives", "negatives", "prefixes",
                              "informative", "pairs")] == [79, 31, 75, 551, 29, 20, 1757], "v1 counts")
        results[mix] = r
    if five_files:
        results["H1.1_execution"] = "not rechecked; pinned H1.2 parity only"
    return results


if __name__ == "__main__":
    check(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "--five-files"), "arguments")
    print(json.dumps(analyze(Path(sys.argv[1]), five_files=len(sys.argv) == 3), allow_nan=False))
