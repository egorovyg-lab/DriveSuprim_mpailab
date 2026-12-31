"""CPU-only reduction of already frozen M5 decisions; no file or score loading.

Counts (including W/T/L) refer to centers; W/T/L count changed IDs only.
Quality and gains use ALL centers, including abstentions. Bootstrap intervals
are conditional on this shared bank and frozen fits, not generalization bounds.
The caller owns decision sealing, provenance and the 1180/29/505 checks.
"""
from collections import Counter
import math

import numpy as np

from scripts.drivememdyn.h2 import transfer as t
from scripts.drivememdyn.h3.run import measure
from scripts.drivememdyn.solution_space import SAFETY, require


POLICIES = ("baseline", "no_memory", "mvp")
COUNTS = ("switch", "win", "tie", "loss", "safety_loss", "severe_loss") + SAFETY


def _summary(details, indices):
    n = len(indices)
    return dict(n=n, pdm_pp=math.fsum(details[i]["pdm_pp"] for i in indices) / n,
                gain_pp=math.fsum(details[i]["gain_pp"] for i in indices) / n,
                **{k: int(sum(details[i][k] for i in indices)) for k in COUNTS})


def _paired(rows, details, other, indices):
    changed = [i for i in indices if rows[i]["mvp"] != rows[i][other]]
    # Compare before scaling: two adjacent raw scores can round to the same pp.
    delta = {i: 100 * (details["mvp"][i]["pdm"] - details[other][i]["pdm"]) for i in indices}
    return dict(n=len(indices), changed=len(changed), same=len(indices)-len(changed),
                win=sum(delta[i] > 0 for i in changed), tie=sum(delta[i] == 0 for i in changed),
                loss=sum(delta[i] < 0 for i in changed), delta_pp=math.fsum(delta.values()) / len(indices))


def _distribution(values):
    """Descriptive distribution over the 100 aligned control repeats."""
    return dict(mean=math.fsum(values)/len(values), min=min(values), max=max(values),
                quantiles=dict(zip(("q025", "q25", "q50", "q75", "q975"),
                                   np.percentile(values, [2.5, 25, 50, 75, 97.5]).tolist())))


def evaluate(rows, read_scores):
    """Return a JSON-compatible report; read_scores(center_row) exactly once.

    Requires a nonempty ordered list, absolute integer action IDs and exactly
    100 shuffled IDs per row with common repeat numbering. The callback returns
    the 256-ID metric mapping (as in mvp.replay.outcomes). No choice is made here.
    """
    require(bool(rows), "Empty evaluation")
    for i, row in enumerate(rows):
        require(type(row["center_row"]) is int and row["center_row"] == i,
                "Center order")
        require(all(isinstance(row[k], str) and row[k]
                    for k in ("current", "donor", "held_out_prefix")), "Row identity")
        require(row["current"] != row["donor"], "Self donor")
        require(type(row["ceiling"]) is bool and
                type(row["eligible"]) is int and type(row["supported"]) is int and
                0 <= row["supported"] <= row["eligible"] <= 255, "Support counts")
        require(isinstance(row["shuffled"], list) and len(row["shuffled"]) == 100
                and all(type(k) is int and k >= 0
                        for k in [row[p] for p in POLICIES] + row["shuffled"]),
                "Frozen action IDs")
    require(len({r["current"] for r in rows}) == len(rows), "Duplicate center")
    indices = list(range(len(rows)))
    groups = {}
    details = {p: [] for p in POLICIES}
    shuffled = [[] for _ in range(100)]
    for i, row in enumerate(rows):
        groups.setdefault(row["held_out_prefix"], []).append(i)
        labels = read_scores(i)
        require(len(labels) == 256 and all(type(k) is int for k in labels),
                "256 absolute score IDs")
        require(all(type(v[k]) in (int, float) and math.isfinite(v[k]) and 0 <= v[k] <= 1
                    for v in labels.values() for k in ("pdm_score",) + SAFETY),
                "Finite local metrics in [0,1]")
        require(all(k in labels for k in [row[p] for p in POLICIES] + row["shuffled"]),
                "Action outside score pool")
        view = dict(baseline=row["baseline"],
                    ranks={k: j+1 for j, k in enumerate(labels)})
        # Cache repeated actions within this scene, not duplicate score reads.
        cache = {}
        for key in set([row[p] for p in POLICIES] + row["shuffled"]):
            cache[key] = dict(measure(view, [key], labels), pdm=labels[key]["pdm_score"],
                              pdm_pp=100 * labels[key]["pdm_score"])
        for p in POLICIES:
            details[p].append(cache[row[p]])
        for repeat, key in enumerate(row["shuffled"]):
            shuffled[repeat].append(cache[key])
    groups = dict(sorted(groups.items()))
    draws = np.random.default_rng(42).integers(0, len(groups), size=(2000, len(groups)))
    summary = {p: _summary(details[p], indices) for p in POLICIES}
    paired = {}
    for other in ("no_memory", "baseline"):
        differences = [dict(gain_pp=100 * (m["pdm"] - v["pdm"]))
                       for m, v in zip(details["mvp"], details[other])]
        paired[other] = dict(_paired(rows, details, other, indices),
                             **t.contrast(differences, details["baseline"],
                                          list(groups.values()), draws))
    per_prefix = {
        p: dict(n=len(ids), summary={k: _summary(v, ids) for k, v in details.items()},
                mvp_minus={k: _paired(rows, details, k, ids)
                           for k in ("no_memory", "baseline")})
        for p, ids in groups.items()}
    # Compact scene evidence: gains and direct contrast, no decisions or score tables.
    scenes = [dict(center_row=i, gain_pp={p: details[p][i]["gain_pp"] for p in POLICIES},
                   mvp_minus_no_memory_pp=100 * (details["mvp"][i]["pdm"] -
                                                 details["no_memory"][i]["pdm"])) for i in indices]
    repetitions = [_summary(v, indices) for v in shuffled]
    control = {k: _distribution([v[k] for v in repetitions])
               for k in ("pdm_pp", "gain_pp") + COUNTS}
    control["mvp_minus_shuffled_pp"] = _distribution(
        [summary["mvp"]["pdm_pp"] - v["pdm_pp"] for v in repetitions])
    control["repeats"] = 100
    control["scope"] = "descriptive aligned repeats; not a p-value"
    eligible = [r for r in rows if r["eligible"] > 0]
    ceiling = {}
    for name, subset in (("all", rows), ("eligible", eligible)):
        count = sum(r["ceiling"] for r in subset)
        ceiling[name] = dict(n=len(subset), count=count,
                             fraction=count/len(subset) if subset else None)
    donors = Counter(r["donor"] for r in rows)
    return dict(
        summary=summary, mvp_minus_no_memory_pp=paired["no_memory"]["delta_pp"],
        mvp_minus=paired, prefixes=per_prefix, scenes=scenes, shuffled=control,
        ceiling=ceiling,
        donors=dict(n=len(rows), unique=len(donors), counts=dict(sorted(donors.items())),
                    max_count=max(donors.values()), max_fraction=max(donors.values())/len(rows),
                    hhi=math.fsum((v/len(rows))**2 for v in donors.values())),
        bootstrap=dict(draws=2000, seed=42, unit="whole held_out_prefix",
                       weighting="sum sampled scene deltas / sum sampled scene counts",
                       scope="conditional on shared bank and frozen fits; not generalization"),
        units="PDM and gain: pp on 0-100 scale; counts: centers; W/T/L: changed IDs only",
        scope="retrospective development bank; positive gains to both controls do not establish safety")
