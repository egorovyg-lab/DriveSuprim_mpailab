"""A single proposed replacement or baseline. No training or query rescoring."""
from collections import Counter
import math

import numpy as np

from scripts.drivememdyn.h2.e10 import require
from scripts.drivememdyn.solution_space import SAFETY


def proposals(view, offers):
    """Histogram of separate one-donor trials, NOT a vote or a Top-K search."""
    counts = Counter(offers)
    n = sum(counts.values())
    require(n > 0, "Empty donor pool")
    abstain = counts.pop(None, 0)
    hits = [[key, view["ranks"][key], count] for key, count in sorted(counts.items())
            if key in view["ranks"]]
    return dict(n=n, no_fix=abstain, hits=hits)


def select(views, pools, targets):
    """No current labels, geometry, city, future, substitution or outcome filtering."""
    require(len(views) == len(pools) and "B" in targets
            and all(len(y) == len(views) for y in targets.values()), "Role lengths")
    rows = []
    for i, (view, pool) in enumerate(zip(views, pools)):
        require(pool and i not in pool and len(pool) == len(set(pool))
                and all(0 <= j < len(views) for j in pool), "Invalid donor role")
        row = dict(first=pool[0], baseline=view["baseline"])
        for policy, y in targets.items():
            row[policy] = dict(current=proposals(view, [y[pool[0]]]),
                               uniform=proposals(view, (y[j] for j in pool)))
        rows.append(row)
    return rows


def score(trial, baseline, metrics, k):
    """One center. Take positive part BEFORE expectation for the gate ceiling."""
    n = trial["n"]
    base = metrics[baseline]
    row = dict(no_fix=trial["no_fix"], exact=0, same=0, switch=0, win=0,
               tie=0, loss=0, safety_loss=0, gain_pp=0., ceiling_pp=0., loss_pp=0.)
    for name in SAFETY:
        row[name] = 0
    for key, rank, count in trial["hits"]:
        if rank > k:
            continue
        row["exact"] += count
        if key == baseline:
            row["same"] += count
            continue
        row["switch"] += count
        m = metrics[key]
        delta = 100 * (m["pdm_score"] - base["pdm_score"])
        row["gain_pp"] += count * delta
        row["ceiling_pp"] += count * max(delta, 0.)
        row["loss_pp"] += count * max(-delta, 0.)
        row["win" if delta > 0 else "loss" if delta < 0 else "tie"] += count
        worse = [name for name in SAFETY if m[name] < base[name]]
        for name in worse:
            row[name] += count
        row["safety_loss"] += count * bool(worse)
    row["missing"] = n - row["no_fix"] - row["exact"]
    require(row["missing"] >= 0 and row["switch"] == row["win"] + row["tie"] + row["loss"]
            and row["switch"] == row["exact"] - row["same"], "Trial accounting")
    return {name: v/n for name, v in row.items()}


def first_offset(base, plan):
    """Initial local XY; time of the first >=0.5 m departure, not final displacement."""
    for step, (p, b) in enumerate(zip(plan, base), 1):
        x, y = p[0]-b[0], p[1]-b[1]
        length = math.hypot(x, y)
        if length >= .5:
            return step, x/length, y/length
    return None


def alignment(reference, donors, pools):
    """Joint support of both offsets; no conditioning on absolute ID coverage."""
    counts = Counter()
    dots, times = [], []
    for r, pool in zip(reference, pools):
        w = 1 / len(pool)
        matched = 0
        for j in pool:
            d = donors[j]
            if r is not None and d is not None:
                matched += 1
                dots.append(w*(r[1]*d[1] + r[2]*d[2]))
                times.append(w*abs(r[0]-d[0])/10)
            else:
                counts["neither" if r is d else "donor_only" if r is None else "center_only"] += w
        counts["both"] += matched*w
    support = counts["both"]
    require(math.isclose(sum(counts.values()), len(reference), abs_tol=1e-7), "Vector accounting")
    return dict(n={k: counts[k] for k in ("both", "neither", "donor_only", "center_only")},
                cosine=math.fsum(dots)/support if support else None,
                abs_dt_s=math.fsum(times)/support if support else None)


def summary(rows, indices):
    """Counts are expected center counts for uniform, not numbers of pairs."""
    n = len(indices)
    if not n:
        return dict(n=0)
    return dict(n=n, **{key: math.fsum(rows[i][key] for i in indices) /
                        (n if key.endswith("_pp") else 1) for key in rows[0]})


def contrast(a, b, groups, draws):
    values = [x["gain_pp"] - y["gain_pp"] for x, y in zip(a, b)]
    delta = math.fsum(values)/len(values)
    totals = np.array([math.fsum(values[i] for i in g) for g in groups])
    sizes = np.array([len(g) for g in groups])
    boot = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta_pp=delta, ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist(),
                prefix_positive=int((totals > 0).sum()), prefix_negative=int((totals < 0).sum()))


def evaluate(centers, pools, frozen, outcomes, vocab):
    """Evaluation-only. B is a common offline direction reference for BOTH methods."""
    rows, targets = frozen["rows"], frozen["targets"]
    require(len(centers) == len(rows) == len(pools) == len(outcomes) and all(
        row["first"] == pool[0] for row, pool in zip(rows, pools)), "Frozen order")
    groups = {}
    cohorts = dict(all=list(range(len(rows))), large=[], good=[])
    for i, (c, row, labels) in enumerate(zip(centers, rows, outcomes)):
        groups.setdefault(c["prefix"], []).append(i)
        q = labels[row["baseline"]]["pdm_score"]
        if 100*(max(x["pdm_score"] for x in labels.values()) - q) > 20:
            cohorts["large"].append(i)
        if 100*q >= 95:
            cohorts["good"].append(i)
    groups = [groups[p] for p in sorted(groups)]
    draws = np.random.default_rng(42).integers(0, len(groups), size=(2000, len(groups)))
    vectors = {name: [None if key is None else first_offset(vocab[row["baseline"]], vocab[key])
                      for row, key in zip(rows, y)] for name, y in targets.items()}
    timing = {name: dict(current=alignment(vectors["B"], v, [[r["first"]] for r in rows]),
                         uniform=alignment(vectors["B"], v, pools))
              for name, v in vectors.items()}
    report, by_center = {}, {}
    for k in (256, 64):
        variants, comparisons = {}, {}
        for name in targets:
            for mode in ("current", "uniform"):
                variants[name+"_"+mode] = [
                    score(row[name][mode], row["baseline"], labels, k)
                    for row, labels in zip(rows, outcomes)]
            current, uniform = variants[name+"_current"], variants[name+"_uniform"]
            comparisons[name+"_current_minus_uniform"] = contrast(current, uniform, groups, draws)
        if "D1" in targets:
            comparisons["D1_minus_B_current"] = contrast(
                variants["D1_current"], variants["B_current"], groups, draws)
        report[str(k)] = dict(comparisons=comparisons, variants={
            name: {label: summary(data, ids) for label, ids in cohorts.items()}
            for name, data in variants.items()})
        by_center[str(k)] = variants
    return dict(n=len(rows), prefixes=len(groups), bootstrap=dict(seed=42, draws=2000),
                counts={k: len(ids) for k, ids in cohorts.items()}, pools=report, vectors=timing,
                units="counts of centers (uniform: expected); *_pp per center, abs_dt_s seconds",
                primary="D1_current_minus_uniform/256" if "D1" in targets else "B only; no D1"), by_center
