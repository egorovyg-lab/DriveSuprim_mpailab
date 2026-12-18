"""Pinned H1 CPU local-repeatability pilot; entry point: run_cpu.sbatch.

No tuning, model, scoring, query or raw/offline payload access. Imported GPU-stage
helpers are used ONLY for their existing read-only load_cache integrity entry.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a9_8"))
import diagnose as d
import numpy as np

BASE = Path("/scratch/pr0201/drivememdyn/runtime")
CACHE = BASE / "h1-spatial-367173.GG2UKmlE"
CACHE_PIN = "701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31"
LABELS = BASE / "a9-dependence-IUoXUFTu"
LABEL_PIN = "9661739b838e8f4fb14bc6b5fecfe051b084ff079be52ad36d1f022b9d5c6b2f"
SCHEMA = "h1-cpu-repeatability-v1"
SCOPE = "fixed_bank_local_repeatability_not_intervention_or_history_only_comparison"
SG = "sg-one-north"
SEED, REPEATS, BOOTSTRAPS = 42, 100, 2000
WINDOWS = ("linear11", "current")
COHORTS = ("all", "R256_gt20", "baseline_lt50", "baseline_eq0",
           "zero_to100", "baseline_ge95")
THRESHOLDS = tuple(i / 10 for i in range(4, 10))
GATES = (("ungated", None),) + tuple(
    ("%0.2f_%0.2f" % (v, a), (v, a)) for v in THRESHOLDS for a in THRESHOLDS)
FIXED = ("ungated", "0.60_0.60")
require = d.require


def prefix(log):
    match = re.fullmatch(r"(.+_veh-[^_]+)_(\d+)_(\d+)", log)
    require(match is not None and int(match[2]) <= int(match[3]), "Invalid log prefix")
    return match[1]


def cohort_mask(rows, name):
    predicates = {"all": lambda r: True, "R256_gt20": lambda r: r["R256_pp"] > 20,
                  "baseline_lt50": lambda r: r["baseline_pp"] < 50,
                  "baseline_eq0": lambda r: r["baseline_pp"] == 0,
                  "zero_to100": lambda r: r["baseline_pp"] == 0 and r["R256_pp"] == 100,
                  "baseline_ge95": lambda r: r["baseline_pp"] >= 95}
    return np.array([predicates[name](r) for r in rows], dtype=bool)


def authenticate_labels(root=LABELS, pin=LABEL_PIN):
    """Only accepted A9.9 marker and its pinned per_episode table; no audit re-run."""
    reader = d.Reader({})
    marker = d.decode(reader.raw(root / "verified.json", pin))
    require(marker["status"] == "PASS" and marker["schema"] == "a9.9-descriptive-dependence-v1"
            and marker["scope"] == "descriptive_bank_dependence_and_support_before_H1"
            and marker["query_authorized"] is False, "Unaccepted A9.9 marker")
    require(set(marker["artifacts"]) == {"report.json", "summary.txt", "per_episode.jsonl",
                                        "inputs.json", "execution.json"}, "A9.9 artifact contract")
    rows = [d.decode(line) for line in reader.raw(
        root / "per_episode.jsonl", marker["artifacts"]["per_episode.jsonl"]).splitlines()]
    reader.identity = dict(root=str(root), verified_sha256=pin, source=marker["source"])
    return rows, reader


def join(metadata, labels, expected=True):
    """Exact center/prefix/command/frame links, independent of scores."""
    centers, frames = metadata["centers"], metadata["frames"]
    require(metadata["ego_order"] == ["vx", "vy", "ax", "ay"]
            and metadata["temporal_order"] == "oldest_to_current", "Observation conventions")
    tokens = [c["token"] for c in centers]
    require(tokens == sorted(set(tokens)), "Noncanonical center tokens")
    by_token = {r["token"]: r for r in labels}
    require(len(by_token) == len(labels) and set(tokens) == set(by_token), "A9.9/cache coverage")
    require(len({f["token"] for f in frames}) == len(frames), "Duplicate frame token")
    rows, used = [], set()
    for c in centers:
        r = by_token[c["token"]]
        require(re.fullmatch("[0-9a-f]{16}", c["token"]) is not None, "Invalid token")
        require(c["prefix"] == r["session_id"] == prefix(r["log_name"]), "Prefix mismatch")
        require(c["command"] == r["command"] and c["command"] in ("left", "forward", "right"),
                "Current command mismatch")
        ids, indices = c["frame_ids"], c["frame_rows"]
        require(ids == r["frame_ids"] and len(ids) == len(set(ids)) == 11
                and ids[-1] == c["token"] and len(indices) == 11
                and all(type(i) is int and 0 <= i < len(frames) for i in indices),
                "Exact frame IDs mismatch")
        fs = [frames[i] for i in indices]
        require([f["token"] for f in fs] == ids, "Frame row linkage")
        require(all(f["log_name"] == r["log_name"] and f["session_id"] == c["prefix"]
                    and f["index"] == fs[-1]["index"] - 10 + k for k, f in enumerate(fs)),
                "Frame prefix/index mismatch")
        times = [f["timestamp_us"] for f in fs]
        require(all(type(t) is int and t >= 0 for t in times)
                and all(450000 <= b-a <= 550000 for a, b in zip(times, times[1:]))
                and abs(times[-1]-times[0]-5000000) <= 100000
                and times[-1] == r["timestamp_us"] == r["end_us"]
                and times[0] == r["start_us"], "Frame time mismatch")
        require(fs[-1]["driving_command"] ==
                {"left": [1, 0, 0, 0], "forward": [0, 1, 0, 0],
                 "right": [0, 0, 1, 0]}[c["command"]], "Current command encoding")
        require(all(isinstance(f["ego_dynamic_state"], list)
                    and len(f["ego_dynamic_state"]) == 4
                    and all(type(v) in (float, int) and math.isfinite(v)
                            for v in f["ego_dynamic_state"]) for f in fs), "Invalid ego")
        require(all(type(r[k]) in (float, int) and math.isfinite(r[k]) and 0 <= r[k] <= 100
                    for k in ("baseline_pp", "R256_pp")), "Invalid outcomes")
        require(r["baseline_pp"] + r["R256_pp"] <= 100 + 1e-8, "Inconsistent regret")
        require(isinstance(r["map"], str) and bool(r["map"]), "Missing audit map")
        rows.append(r)
        used.update(ids)
    require(used == {f["token"] for f in frames}, "Frame coverage")
    if expected:
        require(len(frames) == 9652 and
                tuple(int(cohort_mask(rows, c).sum()) for c in COHORTS) ==
                (1180, 75, 61, 48, 20, 716)
                and len({r["session_id"] for r in rows}) == 29, "Full frozen counts changed")
        outside = [r for r in rows if r["map"] != SG]
        require(tuple(int(cohort_mask(outside, c).sum()) for c in COHORTS)[:4] ==
                (961, 34, 24, 15) and len({r["session_id"] for r in outside}) == 26
                and int(cohort_mask(outside, "baseline_ge95").sum()) == 669,
                "Symmetric no-SG frozen counts changed")
    return rows


def time_weights(window):
    require(window in WINDOWS, "Unknown window")
    w = np.arange(1, 12, dtype=np.float64) if window == "linear11" else np.array(
        [0.] * 10 + [1.], dtype=np.float64)
    return w / w.sum()


def pair_distances(ego, pairs):
    """FP32 input contract, FP64 reductions; compute once, never open feature maps."""
    ego = np.asarray(ego, dtype=np.float32).astype(np.float64)
    require(ego.ndim == 3 and ego.shape[1:] == (11, 4)
            and np.isfinite(ego).all(), "Invalid ego tensor")
    dv, da = (np.empty((len(pairs), 11), dtype=np.float64) for _ in range(2))
    for start in range(0, len(pairs), 16384):
        pp = pairs[start:start+16384]
        delta = ego[pp[:, 0]] - ego[pp[:, 1]]
        dv[start:start+len(pp)] = (delta[..., :2] ** 2).sum(axis=-1)
        da[start:start+len(pp)] = (delta[..., 2:] ** 2).sum(axis=-1)
    require(np.isfinite(dv).all() and np.isfinite(da).all(), "Distance overflow")
    return dv, da


def fit_scales(pairs, train, dv, da, weights):
    """Median over unordered eligible TRAIN-TRAIN pairs, pooled across commands."""
    keep = train[pairs[:, 0]] & train[pairs[:, 1]]
    require(bool(keep.any()), "No eligible train-train pairs")
    require(np.isfinite(dv[keep]).all() and np.isfinite(da[keep]).all(),
            "Nonfinite train distance")
    sv2 = float(np.median(dv[keep] @ weights))
    sa2 = float(np.median(da[keep] @ weights))
    require(all(math.isfinite(s) and s > 0 for s in (sv2, sa2)),
            "Invalid/zero train scale sigma_v2=%s sigma_a2=%s train_pairs=%d" %
            (sv2, sa2, int(keep.sum())))
    return sv2, sa2, int(keep.sum())


def scores(visual, dv, da, sv2, sa2, weights):
    require(all(math.isfinite(s) and s > 0 for s in (sv2, sa2)), "Invalid scales")
    require(visual.shape == dv.shape == da.shape and visual.shape[1:] == (11,)
            and np.isfinite(visual).all() and (np.abs(visual) <= 1.0001).all(),
            "Invalid aligned pair scores")
    v = np.clip(visual, -1, 1).astype(np.float64) @ weights
    a = np.exp(-0.5 * (dv / sv2 + da / sa2)) @ weights
    require(np.isfinite(a).all() and ((0 <= a) & (a <= 1+1e-12)).all(),
            "Invalid dynamic scores")
    return np.column_stack((v, a, .5 * (v + a)))


def rank_pool(donors, sc, tokens, gate):
    """Total descending, exact ties by token; independent inclusive gates."""
    keep = np.ones(len(donors), dtype=bool) if gate is None else (
        (sc[:, 0] >= gate[0]) & (sc[:, 1] >= gate[1]))
    accepted = np.flatnonzero(keep)
    order = sorted(accepted, key=lambda i: (-float(sc[i, 2]), tokens[int(donors[i])]))
    return np.asarray(donors, dtype=np.int64)[order], sc[order]


def prediction(labels, weights):
    """Top1 unrestricted; Top5 abstains on ANY selected negative weight or sum<=0."""
    k = min(5, len(labels))
    if not k:
        return [None, None], "no_donors", None
    y = np.asarray(labels[:k], dtype=np.float64)
    w = np.asarray(weights[:k], dtype=np.float64)
    require(np.isfinite(w).all() and np.isin(y, [0, 1]).all(), "Invalid prediction inputs")
    reason = "negative_weight" if (w < 0).any() else (
        "nonpositive_weight_sum" if w.sum() <= 0 else "ok")
    p5 = None if reason != "ok" else float((w * y).sum() / w.sum())
    return [float(y[0]), p5], reason, float(y.mean())


def seeded(kind, *keys):
    """Stable independent streams; no platform-dependent hash or NumPy RNG version."""
    text = json.dumps([SEED, kind] + list(keys), separators=(",", ":"), ensure_ascii=True)
    return random.Random(int.from_bytes(hashlib.sha256(text.encode("ascii")).digest(), "big"))


def shuffle_train(rows, train, slice_name, held_prefix, repeats=REPEATS):
    """ONE permutation per fold/replicate, map x CURRENT command, shared by windows/gates."""
    cells = defaultdict(list)
    for i in np.flatnonzero(train):
        cells[(rows[i]["map"], rows[i]["command"])].append(int(i))
    y = np.full(len(rows), np.nan)
    for i in np.flatnonzero(train):
        y[i] = rows[i]["R256_pp"] > 20
    out = np.full((repeats, len(rows)), np.nan)
    diagnostics = []
    for cell, indices in sorted(cells.items()):
        ys = y[indices]
        diagnostics.append(dict(map=cell[0], command=cell[1], n=len(indices),
                                positives=int(ys.sum()), singleton=len(indices) < 2,
                                degenerate=bool(ys.min() == ys.max())))
    for rep in range(repeats):
        rng = seeded("shuffle", slice_name, held_prefix, rep)
        for cell, indices in sorted(cells.items()):
            source = list(indices)
            rng.shuffle(source)
            out[rep, indices] = y[source]
    require(np.isnan(out[:, ~train]).all(), "Shuffle leaked held-out labels")
    return out, diagnostics


def random_predictions(pool, y, slice_name, held_prefix, token, repeats=REPEATS):
    predictions = np.full((repeats, 2), np.nan)
    selected = []
    # Sampling order does not depend on similarity ordering or on outcomes.
    population = sorted(int(i) for i in pool)
    for rep in range(repeats):
        chosen = seeded("random", slice_name, held_prefix, token, rep).sample(
            population, min(5, len(population)))
        selected.append(chosen)
        if chosen:
            predictions[rep] = (y[chosen[0]], y[chosen].mean())
    return predictions, selected


def as_numbers(values):
    return [None if not math.isfinite(float(x)) else float(x) for x in values]


def alarms(pred):
    # None/NaN is never an alert, and never removed from the all-case denominator.
    return np.isfinite(pred) & (pred >= .5)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def metrics(rows, pred, ns, ks, fractions, reasons):
    require(len(rows) == len(pred) == len(ns) == len(ks) == len(fractions) == len(reasons),
            "Metric alignment")
    y = cohort_mask(rows, "R256_gt20")
    good = cohort_mask(rows, "baseline_ge95")
    r = np.array([x["R256_pp"] for x in rows], dtype=np.float64)
    covered, alarm = np.isfinite(pred), alarms(pred)
    result = {}
    for cohort in COHORTS:
        m = cohort_mask(rows, cohort)
        n, nc = int(m.sum()), int((m & covered).sum())
        positive, positive_covered = int((m & y).sum()), int((m & y & covered).sum())
        alerts, tp = int((m & alarm).sum()), int((m & alarm & y).sum())
        ngood, good_alerts = int((m & good).sum()), int((m & good & alarm).sum())
        f = fractions[m & np.isfinite(fractions)]
        result[cohort] = dict(n=n, prefixes=len({rows[i]["session_id"]
                                               for i in np.flatnonzero(m)}),
            covered=nc, abstained=n-nc, coverage=ratio(nc, n), positives=positive,
            positives_covered=positive_covered, true_positive=tp, alerts=alerts,
            recall_all=ratio(tp, positive), recall_covered=ratio(tp, positive_covered),
            precision=ratio(tp, alerts), good_denominator=ngood, good_alerts=good_alerts,
            good_alert_fraction=ratio(good_alerts, ngood),
            missed_R_large_pp=float(r[m & y & ~alarm].sum()),
            mean_neighbor_y_fraction=float(f.mean()) if len(f) else None,
            neighbor_fraction_denominator=len(f),
            n_distribution=dict(sorted(Counter(int(x) for x in ns[m]).items())),
            k_distribution=dict(sorted(Counter(int(x) for x in ks[m]).items())),
            abstention_reasons=dict(sorted(Counter(str(reasons[i]) for i in
                                                   np.flatnonzero(m & ~covered)).items())))
    return result


def mean_trees(trees):
    """Mean of per-repeat metrics, not metrics of mean probabilities.

    Missing ratio denominators stay undefined and are counted explicitly.
    Missing histogram keys are zero, never omitted from the average.
    """
    if all(isinstance(t, dict) for t in trees):
        keys = sorted(set().union(*(set(t) for t in trees)), key=str)
        mean, defined = {}, {}
        for key in keys:
            a, b = mean_trees([t.get(key, 0) for t in trees])
            mean[key], defined[key] = a, b
        return mean, defined
    finite = [float(t) for t in trees if t is not None]
    return (sum(finite) / len(finite) if finite else None), len(finite)


def bootstrap(rows, delta, draws=BOOTSTRAPS):
    """Paired percentile bootstrap of fixed OOF deltas over WHOLE prefixes."""
    require(len(rows) == len(delta) and np.isfinite(delta).all(), "Invalid paired deltas")
    groups = sorted({r["session_id"] for r in rows})
    pos = cohort_mask(rows, "R256_gt20")
    grouped = []
    for group in groups:
        m = np.array([r["session_id"] == group for r in rows])
        grouped.append(dict(prefix=group, n_all=int(m.sum()), n_large=int((m & pos).sum()),
                            numerator_delta=float(delta[m & pos].sum())))
    require(bool(groups), "Empty bootstrap population")
    numerators = np.array([g["numerator_delta"] for g in grouped])
    denominators = np.array([g["n_large"] for g in grouped])
    rng = random.Random(SEED)
    # The SAME prefix draws are used for each paired contrast in a population.
    counts = np.zeros((draws, len(groups)), dtype=np.int64)
    for b in range(draws):
        for i in rng.choices(range(len(groups)), k=len(groups)):
            counts[b, i] += 1
    den = counts @ denominators
    valid = den > 0
    values = (counts @ numerators)[valid] / den[valid]
    interval = [float(x) for x in np.percentile(values, [2.5, 97.5])] if len(values) else None
    return dict(estimate=ratio(numerators.sum(), denominators.sum()),
                percentile_95=interval, requested_replicates=draws,
                valid_replicates=int(valid.sum()), empty_replicates=int((~valid).sum()),
                prefixes=len(groups), denominator=int(denominators.sum()), per_prefix=grouped,
                method="paired percentile; resample all whole prefixes with replacement; "
                       "fixed OOF predictions and repeat-mean control alarms, no refitting",
                seed=SEED)


def adjacency(pairs, n):
    lists = [[] for _ in range(n)]
    for k, (i, j) in enumerate(pairs):
        lists[int(i)].append(k)
        lists[int(j)].append(k)
    return [np.asarray(v, dtype=np.int64) for v in lists]


def new_case(n, repeats):
    return dict(pred=np.full((n, 2), np.nan), ns=np.zeros(n, dtype=np.int64),
                ks=np.zeros(n, dtype=np.int64), fractions=np.full(n, np.nan),
                reasons=np.full(n, "no_donors", dtype=object),
                random=np.full((repeats, n, 2), np.nan),
                shuffled=np.full((repeats, n, 2), np.nan),
                shuffled_fractions=np.full((repeats, n), np.nan))


def run_population(rows, metadata, pairs, visual, dv, da, active, slice_name,
                   query_stream, fold_stream, prefix_stream, repeats=REPEATS, draws=BOOTSTRAPS):
    """All windows/gates share a fold's one shuffled train-outcome assignment."""
    tokens = [r["token"] for r in rows]
    prefixes = np.array([r["session_id"] for r in rows])
    y = np.array([r["R256_pp"] > 20 for r in rows], dtype=np.float64)
    selected = np.flatnonzero(active)
    local = {int(i): j for j, i in enumerate(selected)}
    population = [rows[i] for i in selected]
    cases = {(window, name): new_case(len(selected), repeats if name in FIXED else 0)
             for window in WINDOWS for name, gate in GATES}
    edges = adjacency(pairs, len(rows))
    fold_count = len(set(prefixes[active]))
    for fi, held in enumerate(sorted(set(prefixes[active]))):
        train = active & (prefixes != held)
        test = np.flatnonzero(active & (prefixes == held))
        shuffled, cells = shuffle_train(rows, train, slice_name, str(held), repeats)
        fold_record = dict(slice=slice_name, held_prefix=str(held), train_n=int(train.sum()),
                           test_n=len(test), permutation_cells=cells, scales={})
        for window in WINDOWS:
            weights = time_weights(window)
            sv2, sa2, n_pairs = fit_scales(pairs, train, dv, da, weights)
            fold_record["scales"][window] = dict(sigma_v2=sv2, sigma_a2=sa2,
                                                eligible_train_pairs=n_pairs,
                                                weights=weights.tolist())
            for i in test:
                loc = local[int(i)]
                slots = edges[i]
                donor = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
                keep = train[donor]
                slots, donor = slots[keep], donor[keep]
                sc = scores(visual[slots], dv[slots], da[slots], sv2, sa2, weights)
                for name, gate in GATES:
                    case = cases[(window, name)]
                    pool, ranked = rank_pool(donor, sc, tokens, gate)
                    near = pool[:5]
                    pred, reason, fraction = prediction(y[near], ranked[:5, 2])
                    case["pred"][loc] = [np.nan if v is None else v for v in pred]
                    case["ns"][loc], case["ks"][loc] = len(pool), len(near)
                    case["fractions"][loc] = np.nan if fraction is None else fraction
                    case["reasons"][loc] = reason
                    if name not in FIXED:
                        continue
                    rp, random_ids = random_predictions(pool, y, slice_name, str(held),
                                                        tokens[i], repeats)
                    case["random"][:, loc] = rp
                    for rep in range(repeats):
                        sp, sr, sf = prediction(shuffled[rep, near], ranked[:5, 2])
                        case["shuffled"][rep, loc] = [np.nan if x is None else x for x in sp]
                        case["shuffled_fractions"][rep, loc] = np.nan if sf is None else sf
                    record = dict(slice=slice_name, window=window, gate=name, token=tokens[i],
                        held_prefix=str(held), map=rows[i]["map"], command=rows[i]["command"],
                        query_y=int(y[i]), R256_pp=rows[i]["R256_pp"],
                        baseline_pp=rows[i]["baseline_pp"], n=len(pool), k=len(near),
                        neighbors=[dict(token=tokens[j], prefix=rows[j]["session_id"],
                                        y=int(y[j]), visual=float(s[0]), dynamic=float(s[1]),
                                        total=float(s[2])) for j, s in zip(near, ranked[:5])],
                        top1=pred[0], top5=pred[1], top5_status=reason,
                        mean_neighbor_y_fraction=fraction,
                        random=dict(donor_tokens=[[tokens[j] for j in rr] for rr in random_ids],
                                    top1=as_numbers(rp[:, 0]), top5=as_numbers(rp[:, 1])),
                        shuffled=dict(top1=as_numbers(case["shuffled"][:, loc, 0]),
                                      top5=as_numbers(case["shuffled"][:, loc, 1])))
                    write_line(query_stream, record)
        write_line(fold_stream, fold_record)
        print("FOLD slice=%s %d/%d train=%d test=%d degenerate_cells=%d/%d" %
              (slice_name, fi+1, fold_count, train.sum(), len(test),
               sum(c["degenerate"] for c in cells), len(cells)), flush=True)
    result = dict(n=len(population), prefixes=fold_count, modes={}, contrasts={})
    for (window, name), case in cases.items():
        key = window + "/" + name
        result["modes"][key] = item = dict(top1={}, top5={})
        for col, predictor in enumerate(("top1", "top5")):
            reasons = np.where(case["ns"] > 0, "ok", "no_donors") if col == 0 else case["reasons"]
            item[predictor]["retrieval"] = metrics(population, case["pred"][:, col],
                case["ns"], case["ks"], case["fractions"], reasons)
            if name not in FIXED:
                continue
            for control in ("random", "shuffled"):
                rep_metrics = []
                control_reasons = np.where(case["ns"] > 0, "ok", "no_donors") if (
                    control == "random" or col == 0) else reasons
                for rep in range(repeats):
                    frac = case["random"][rep, :, 1] if control == "random" else (
                        case["shuffled_fractions"][rep])
                    rep_metrics.append(metrics(population, case[control][rep, :, col],
                        case["ns"], case["ks"], frac, control_reasons))
                mean, defined = mean_trees(rep_metrics)
                item[predictor][control] = dict(mean_metrics=mean, defined_repeats=defined)
                delta = alarms(case["pred"][:, col]).astype(float) - alarms(
                    case[control][:, :, col]).mean(axis=0)
                contrast = bootstrap(population, delta, draws)
                positive = cohort_mask(population, "R256_gt20")
                contrast["paired_delta_by_repeat"] = [
                    ratio(float((alarms(case["pred"][:, col])[positive].astype(float) -
                        alarms(case[control][rep, :, col])[positive]).sum()), int(positive.sum()))
                    for rep in range(repeats)]
                contrast["interpretation"] = "alert/nearest-positive fraction among ALL R256>20 queries"
                result["contrasts"][key + "/" + predictor + "-minus-" + control] = contrast
            for held in sorted({r["session_id"] for r in population}):
                inds = np.array([i for i, r in enumerate(population) if r["session_id"] == held])
                pr = [population[i] for i in inds]
                write_line(prefix_stream, dict(slice=slice_name, window=window, gate=name,
                    predictor=predictor, prefix=held,
                    retrieval=metrics(pr, case["pred"][inds, col], case["ns"][inds],
                        case["ks"][inds], case["fractions"][inds], reasons[inds]),
                    mean_random_alerts=float(alarms(case["random"][:, inds, col]).sum(axis=1).mean()),
                    mean_shuffled_alerts=float(alarms(case["shuffled"][:, inds, col]).sum(axis=1).mean())))
    for name in FIXED:
        for col, predictor in enumerate(("top1", "top5")):
            delta = alarms(cases[("linear11", name)]["pred"][:, col]).astype(float) - alarms(
                cases[("current", name)]["pred"][:, col]).astype(float)
            result["contrasts"]["linear11-minus-current/" + name + "/" + predictor] = bootstrap(
                population, delta, draws)
    result["primary_contrast"] = "linear11/ungated/top1-minus-random"
    return result


def write_line(stream, value):
    stream.write(d.canonical(value))


def protocol():
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
        label="y = 1[R256_pp > 20]; scorer-only outcomes used for train labels/evaluation only",
        split="leave WHOLE prefix out; full and no-SG exclude queries AND donors symmetrically",
        eligibility="different prefix and SAME CURRENT command only; no map retrieval filter",
        windows=list(WINDOWS), weights={w: time_weights(w).tolist() for w in WINDOWS},
        scale="for EACH slice/fold/window, median time-weighted squared L2 over unordered "
              "eligible train-train pairs only; v and a separately, pooled commands; "
              "zero/nonfinite/empty => STOP; sigma^2, not sigma",
        similarity="FP32 causal ego input, FP64 reductions; per-frame exp(-.5*(dv/sigma_v2+"
                   "da/sigma_a2)) THEN time aggregation; total=.5*(visual+dynamic); no shifting",
        ranking="descending total then ascending token; thresholds independent and inclusive >=",
        grid={name: list(gate) if gate is not None else None for name, gate in GATES},
        fixed_modes=list(FIXED), grid_role="descriptive only; NO threshold selection",
        top1="nearest y; alert iff y=1; no donor abstains",
        top5="first min(5,n), weighted by total and normalized; any negative weight or sum<=0 "
             "abstains; diagnostic alert >=0.5",
        random="100 uniform samples of up to 5 WITHOUT replacement from EXACT same gated pool; "
               "Top1 first sampled y, Top5 UNWEIGHTED mean",
        shuffled="one TRAIN-only outcome permutation in each map x current-command cell per "
                 "fold/repeat, shared by windows/gates; original neighbors and weights",
        seed=SEED, repeats=REPEATS, bootstrap_replicates=BOOTSTRAPS,
        rng="stdlib random.Random; seeded by SHA256(JSON([42,kind,*keys], separators=(',',':'))); "
            "shuffle keys=(slice,held_prefix,repeat), cells and indices sorted; random keys="
            "(slice,held_prefix,query_token,repeat), pool sorted by canonical center index; "
            "bootstrap Random(42), sorted prefixes, choices with replacement",
        metrics="abstention is NOT alarm; retained in all-case denominators. Undefined ratios "
                "are null. Control means average metrics per repeat, not mean predictions. "
                "Neighbor fraction is unweighted mean y of the selected first min(5,n).",
        primary="full, linear11, ungated, Top1: nearest-positive fraction on ALL R256>20 "
                "minus uniform-compatible random; also shuffled/current and no-SG",
        uncertainty="paired percentile 95%, 2000 whole-prefix resamples of FIXED OOF forecasts; "
                    "empty-positive replicates counted and excluded; no refitting uncertainty",
        limitations=["Local repeatability only: NOT effect of trajectory intervention.",
                     "NO comparison/claim of superiority over history-only.",
                     "Prefixes are clusters, not proven independent physical trips.",
                     "Bank-only offline pilot; NO query access or threshold tuning.",
                     "Scales zero/nonfinite halt, no fallback or label-driven choice.",
                     "Causal provenance of precomputed dynamics is not established by this check.",
                     "Cache feature integrity verified once by load_cache; maps are never used "
                     "for retrieval and not read again; file stat stability checked at exit."])


def summary(report):
    lines = ["H1 CPU local repeatability; NOT intervention/history-only comparison; query=false"]
    for name, population in report["populations"].items():
        lines.append("%s n=%d prefixes=%d" % (name, population["n"], population["prefixes"]))
        for window in WINDOWS:
            for gate in FIXED:
                key = window + "/" + gate
                for predictor in ("top1", "top5"):
                    item = population["modes"][key][predictor]["retrieval"]
                    m, good = item["R256_gt20"], item["baseline_ge95"]
                    lines.append("%s %s large TP=%d/%d recall=%s covered=%d/%d "
                                 "good alerts=%d/%d missed_R_large_pp=%.5f" %
                                 (key, predictor, m["true_positive"], m["positives"],
                                  m["recall_all"], m["covered"], m["n"],
                                  good["alerts"], good["n"], m["missed_R_large_pp"]))
                    critical = [item[k] for k in ("baseline_lt50", "baseline_eq0", "zero_to100")]
                    overall = item["all"]
                    controls = population["modes"][key][predictor]
                    lines.append("  all covered=%d/%d alerts=%d precision=%s; "
                                 "critical hits/total(covered) <50,=0,0->100: %s" %
                                 (overall["covered"], overall["n"], overall["alerts"],
                                  overall["precision"], " ".join("%d/%d(%d)" %
                                  (c["true_positive"], c["n"], c["covered"]) for c in critical)))
                    for control in ("random", "shuffled"):
                        ref = controls[control]["mean_metrics"]
                        lines.append("  %s mean hits large/<50/=0/0->100: %s; good alerts=%.2f" %
                                     (control, "/".join("%.2f" % ref[k]["true_positive"] for k in
                                      ("R256_gt20", "baseline_lt50", "baseline_eq0", "zero_to100")),
                                      ref["baseline_ge95"]["alerts"]))
                    if predictor == "top1":
                        counts = overall["n_distribution"]
                        lines.append("  eligible donors: total=%d mean=%.2f min=%d max=%d" %
                                     (sum(n * count for n, count in counts.items()),
                                      sum(n * count for n, count in counts.items()) / overall["n"],
                                      min(counts), max(counts)))
        for key in (population["primary_contrast"],
                    "linear11/ungated/top1-minus-shuffled",
                    "linear11-minus-current/ungated/top1"):
            c = population["contrasts"][key]
            lines.append("PAIRED %s delta=%s CI95=%s empty_bootstrap=%d" %
                         (key, c["estimate"], c["percentile_95"], c["empty_replicates"]))
    lines.append("All 36 gates + ungated are descriptive; no best gate chosen. "
                 "Counts/cohorts, controls, prefix diagnostics and neighbor IDs: private artifacts.")
    return "\n".join(lines) + "\n"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def source_identity():
    require(Path(git("rev-parse", "--show-toplevel")) == Path.cwd(), "Checkout root required")
    require(git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra"), "Wrong branch")
    require(not git("status", "--porcelain", "--untracked-files=all"), "Clean accepted checkout required")
    # Include helper imports transitively, not merely this directory.
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.sbatch")) + list(HERE.glob("*.md"))
    files += [HERE.parent / n for n in ("a9_gpu_replay.py", "a9_replay.py", "a9_transfer.py",
              "a8_runtime.py", "a8_preflight.py", "a8_contract.py", "catalog_tables.py")]
    files += [HERE.parent / "a9_8/diagnose.py", HERE.parent.parent / "replay_temporal.py"]
    return dict(revision=git("rev-parse", "HEAD"), dirty=False,
                sources={str(p.relative_to(Path.cwd())): d.digest(p) for p in files})


def allocation(env, host, version):
    require(version[:2] == (3, 9), "Python 3.9 required")
    require(env.get("SLURM_JOB_ID") and host.split(".")[0] != "slurm-master01", "Slurm compute only")
    require(env.get("SLURM_NNODES") == env.get("SLURM_NTASKS") == "1"
            and env.get("SLURM_CPUS_PER_TASK") == "4", "Exactly one node/task, four CPUs")
    require(env.get("SLURM_MEM_PER_NODE", "").isdigit()
            and 0 < int(env["SLURM_MEM_PER_NODE"]) <= 48*1024, "RAM must be at most 48G")
    require(not env.get("SLURM_JOB_GPUS") and not env.get("SLURM_STEP_GPUS")
            and env.get("SLURM_GPUS", "0") in ("", "0")
            and env.get("SLURM_GPUS_ON_NODE", "0") in ("", "0")
            and env.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only allocation required")
    require(all(env.get(k) == "1" for k in d.THREADS), "Single-thread runtime libraries required")


def output_guard(out):
    require(out.parent == BASE and out.name.startswith("h1-cpu-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private RUN_DIR required")


def stable_stat(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def publish_marker(out, artifacts, provenance):
    """Atomic no-clobber verified.json LAST, after durable output and SHA checks."""
    require(all(d.digest(out / n) == h for n, h in artifacts.items()), "Output corruption")
    marker = dict(status="PASS", schema=SCHEMA, scope=SCOPE, query_authorized=False,
                  artifacts=artifacts, provenance=provenance)
    d.save(out / "verification.pending.json", d.canonical(marker))
    os.link(out / "verification.pending.json", out / "verified.json")
    if os.name == "posix":
        fd = os.open(str(out), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def run(out):
    allocation(os.environ, socket.gethostname(), sys.version_info)
    output_guard(out)
    os.umask(0o077)
    identity = source_identity()
    start = time.monotonic()
    try:
        import gpu_stage as g
        print("H1 CPU: verifying pinned spatial cache; no extraction/model/scorer/GPU", flush=True)
        manifest, metadata, arrays = g.load_cache(CACHE, CACHE_PIN)  # EXACT normal integrity entry
        require(manifest["centers"] == 1180 and manifest["frames"] == 9652
                and manifest["pair_count"] == 319102 and manifest["exit_status"] == 0,
                "Pinned cache frozen counts")
        cache_paths = [CACHE / n for n in manifest["artifacts"]]
        cache_paths += [CACHE / "verified.json", CACHE / "manifest.json"]
        cache_stats = {str(p): stable_stat(p) for p in cache_paths}
        # load_cache already hashed and checked all spatial maps; never touch them again.
        del arrays["features"]
        labels, reader = authenticate_labels()
        rows = join(metadata, labels)
        print("H1 CPU INPUT centers=%d frames=%d pairs=%d cohorts=%s" %
              (len(rows), len(metadata["frames"]), len(arrays["pairs"]),
               "/".join(str(int(cohort_mask(rows, name).sum())) for name in COHORTS)), flush=True)
        pairs = np.array(arrays["pairs"], copy=True)
        visual = np.array(arrays["cosines"], copy=True)
        del arrays
        ego_frames = np.array([f["ego_dynamic_state"] for f in metadata["frames"]], dtype=np.float32)
        ego = ego_frames[np.array([c["frame_rows"] for c in metadata["centers"]], dtype=np.int64)]
        dv, da = pair_distances(ego, pairs)
        require(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
                "Model/scorer imports forbidden")
        torch = sys.modules.get("torch")  # load_cache's eligible_pairs imports similarity only
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized in CPU pilot")
        populations = {}
        with (out / "per_query.jsonl").open("xb") as qs, (
                out / "folds.jsonl").open("xb") as fs, (out / "per_prefix.jsonl").open("xb") as ps:
            for name in ("full", "without_sg"):
                active = np.array([name == "full" or r["map"] != SG for r in rows], dtype=bool)
                populations[name] = run_population(rows, metadata, pairs, visual, dv, da, active,
                                                   name, qs, fs, ps)
            for stream in (qs, fs, ps):
                stream.flush()
                os.fsync(stream.fileno())
        report = dict(protocol(), populations=populations)
        provenance = dict(cache=dict(root=str(CACHE), verified_sha256=CACHE_PIN,
                                     manifest_sha256=d.digest(CACHE / "manifest.json"),
                                     artifacts=manifest["artifacts"]),
                          labels=reader.identity, used_label_files=reader.used)
        report["provenance"] = provenance
        text = summary(report)
        reader.recheck()
        for path, before in cache_stats.items():
            require(stable_stat(Path(path)) == before, "Cache modified during pilot: " + path)
        # Small payload recheck, no second map read.
        for name in ("observations.json", "arrays/pairs.npy", "arrays/cosines.npy"):
            require(d.digest(CACHE / name) == manifest["artifacts"][name]["sha256"], "Cache changed")
        require(d.digest(CACHE / "verified.json") == CACHE_PIN, "Cache marker changed")
        require(source_identity() == identity, "Checkout changed during pilot")
        import resource
        execution = dict(identity, command=sys.argv, executable=sys.executable,
            python=sys.version, platform=platform.platform(), processor=platform.processor(),
            host_logical_cpus=os.cpu_count(),
            host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
            packages={n: importlib.metadata.version(n) for n in ("numpy", "torch")},
            seed=SEED, repeats=REPEATS, bootstrap_replicates=BOOTSTRAPS,
            elapsed_before_publish_s=time.monotonic()-start, exit_status=0,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=False, inference=False, scoring=False, training=False, tuning=False,
            query_authorized=False, allocation={k: os.environ.get(k) for k in
                ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                 "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES") + d.THREADS})
        for name, value in (("report.json", report), ("execution.json", execution),
                            ("provenance.json", provenance)):
            d.save(out / name, d.canonical(value))
        d.save(out / "summary.txt", text.encode("utf-8"))
        artifacts = {p.name: d.digest(p) for p in out.iterdir() if p.is_file()}
        publish_marker(out, artifacts, provenance)
        print(text, end="", flush=True)
        print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
        print("H1 CPU PILOT PASS; local repeatability only, no intervention/history-only claim",
              flush=True)
    except BaseException:
        if not (out / "verified.json").exists():
            d.save(out / "failure.json", d.canonical(
                dict(exit_status=1, elapsed_s=time.monotonic()-start, error=traceback.format_exc())))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
