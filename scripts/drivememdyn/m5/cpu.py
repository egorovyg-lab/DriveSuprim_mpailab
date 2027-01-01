"""M5 CPU replay: commit all matches, then all decisions, then evaluate."""
from collections import Counter
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from scripts.drivememdyn.b1 import stability
from scripts.drivememdyn.h2 import e10, old, run as io
from scripts.drivememdyn.h2.e10 import read, require
from scripts.drivememdyn.h3 import selector as h3
from scripts.drivememdyn.m5 import keys, plan, report
from scripts.drivememdyn.mvp import replay, selector


SCHEMA = "core-m5-offline-v2"
REPEATS = 100
SEED = 42


def weights(schedule):
    seal = read(replay.H31 / "verified.json", replay.PINS["h31"])
    require(seal["job"] == "381722" and seal["status"] == "PASS"
            and seal["query_authorized"] is False
            and seal["artifacts"]["decisions.json"] == replay.PINS["weights"], "H3.1 seal")
    obj = read(replay.H31 / "decisions.json", replay.PINS["weights"])
    require(obj["features"] == list(h3.FEATURES) and obj["targets"] == list(h3.TARGETS)
            and obj["penalty"] == h3.PENALTY and len(obj["rows"]) == 1180
            and [f["test_rows"] for f in obj["folds"]] == [f["test_rows"] for f in schedule["folds"]],
            "H3.1 contract or held-out groups")
    # Discard historical offers, including donor-dependent diagnostics.
    return dict(folds=obj["folds"], rows=[
        {k: row[k] for k in ("baseline", "eligible", "no_memory")} for row in obj["rows"]])


def bind(schedule, first_pass, baselines):
    """Score references only. Content is opened later, under a specific role."""
    catalog = replay.catalog()
    require(len(schedule["episodes"]) == len(first_pass) == len(baselines) == len(catalog),
            "Catalog coverage")
    episodes = []
    for ep, r, key, b in zip(schedule["episodes"], catalog, first_pass, baselines):
        token = ep["token"]
        require(token == r["token"] == key.token and ep["origin"] == r["origin"]
                and ep["command"] == r["command"] and plan.export_ref(r) == ep["export"]
                and b in key.ids and r["protocol"] in ("legacy", "fixed"), "A9.7 identity")
        if ep["origin"] == "a8":
            ref = r["files"]["scores"]
            path = old.PACK / "a8_reference" / "scores" / (token + ".json")
        else:
            ref = r["files"]["score/scores.json"]
            attempt = Path(ref["path"]).parent.name
            require(attempt not in ("", ".", ".."), "Invalid score attempt")
            path = (e10.RUNTIME / plan.NATIVE[ep["origin"]] / "attempts" / "score"
                    / token / attempt / "scores.json")
        require(ref["path"] == str(path), "Wrong score path")
        episodes.append(dict(ep, scores=dict(path=str(path), sha256=e10.sha(ref["sha256"])),
                             protocol=r["protocol"], candidate_ids=list(key.ids), baseline_id=b))
    return episodes


def summarize_pair(pair, q, d, allowed):
    """Stability is mandatory exactly where the gate can depend on donor PDM."""
    rows = pair["rows"]
    require(pair["current"] == q["token"] and pair["donor"] == d["token"]
            and pair["baseline_id"] == q["baseline_id"]
            and [r["current_id"] for r in rows] == q["candidate_ids"], "Assignment identity")
    relevant = {q["baseline_id"], *allowed} if allowed else set()
    bad = [r["current_id"] for r in rows if not r["stable"] or r["any_tie"]]
    choices = {}
    for tag in replay.COMBOS:
        choices[tag] = [[c["donor_id"], c["cosine"], c["tied"], c["gap"]]
                        for c in (r["choices"][tag] for r in rows)]
    return dict(current=q["token"], donor=d["token"], center_row=q["center_row"],
                donor_row=d["center_row"], ids=q["candidate_ids"], baseline=q["baseline_id"],
                allowed=list(allowed), choices=choices, unstable_or_tied=bad,
                any_tie=pair["any_tie"], critical=sorted(relevant.intersection(bad)))


def match_all(out, pins, episodes, first, passes, trained, anchors):
    """No call to outcomes until this entire function has succeeded."""
    a, b = passes
    require(len(a) == len(b) == len(first) == len(episodes) == len(trained["rows"]), "Key coverage")
    rows, predictions = [], []
    for i, (q, j, expected) in enumerate(zip(episodes, first, trained["rows"])):
        d = episodes[j]
        require(q["center_row"] == i and d["center_row"] == j
                and d["prefix"] != q["prefix"] and q["command"] == d["command"], "Current edge")
        export, pred = replay.predict(q, episodes, trained)
        best, allowed, _ = h3.alternatives(selector.view(export), pred)
        require(expected == dict(baseline=q["baseline_id"], no_memory=best, eligible=len(allowed)),
                "H3.1 control mismatch: " + q["token"])
        pair = stability.compare_pair(a[i], b[i], a[j], b[j], q["baseline_id"])
        row = summarize_pair(pair, q, d, allowed)
        if q["token"] in anchors:
            original = replay.assignments(anchors[q["token"]], q, d)
            # Compare with history separately; the four-way gate is identical for all centers.
            row["anchor_q1d1_changed"] = [k for k, v in zip(row["ids"], row["choices"]["Q1D1"])
                                         if v[0] != original[k]["donor_id"]]
        rows.append(dict(row, no_memory=best))
        predictions.append(pred)
    stats = dict(total=sum(len(r["ids"]) for r in rows),
                 any_tie=sum(r["any_tie"] for r in rows),
                 unstable_or_tied=sum(len(r["unstable_or_tied"]) for r in rows),
                 critical=sum(len(r["critical"]) for r in rows),
                 anchor_changes={r["current"]: len(r["anchor_q1d1_changed"])
                                 for r in rows if "anchor_q1d1_changed" in r},
                 eligible_centers=sum(bool(r["allowed"]) for r in rows))
    frozen = io.publish(out, pins, "assignments.json", dict(
        stats=stats, columns=["donor_id", "cosine", "tied", "gap"], rows=rows))
    print("ASSIGNMENTS_SHA256=" + pins["assignments.json"], flush=True)
    print("MATCHES", stats)
    require(not stats["critical"], "Unstable or tied decision-relevant match; no score files read")
    return frozen, predictions


def permutations(donor, outcomes):
    """One reproducible stream per donor, independent of read order and fold."""
    ids = donor["candidate_ids"]
    require(len(outcomes) == len(ids) == 256 and set(ids) == set(outcomes), "Permutation pool")
    rng = np.random.default_rng([SEED, donor["center_row"]])
    for _ in range(REPEATS):
        yield {key: outcomes[source] for key, source in zip(ids, rng.permutation(ids).tolist())}


def shuffled(donor, outcomes, baseline, matches, allowed):
    # Same gate as selector.decide; only PDM is read from the permuted whole rows.
    # Stable descending sort preserves model order for equal H3 predictions.
    order = sorted(allowed, key=allowed.get, reverse=True)
    ids = {k: m["donor_id"] for k, m in matches.items()}
    actions = []
    for labels in permutations(donor, outcomes):
        reference = labels[ids[baseline]]["pdm_score"]
        actions.append(next((k for k in order if labels[ids[k]]["pdm_score"] > reference), baseline))
    return actions


def decide(q, d, row, pred):
    require(q["token"] == row["current"] and d["token"] == row["donor"]
            and q["candidate_ids"] == row["ids"] and not row["critical"], "Decision binding")
    export = plan.load_export(q)
    matches = {k: dict(donor_id=v[0], cosine=v[1], tied=v[2])
               for k, v in zip(row["ids"], row["choices"]["Q1D1"])}
    best, allowed, _ = h3.alternatives(selector.view(export), pred)
    require(list(allowed) == row["allowed"] and best == row["no_memory"], "Frozen alternatives")
    outcomes = replay.outcomes(d)
    choice = selector.decide(export, pred, matches, outcomes)
    baseline = choice["baseline"]
    require(baseline == row["baseline"] and choice["no_memory"] == best
            and choice["eligible"] == len(allowed), "Selector control")
    choice.update(center_row=q["center_row"], donor_row=d["center_row"],
                  current=q["token"], donor=d["token"], held_out_prefix=q["prefix"],
                  donor_scores_sha256=d["scores"]["sha256"], donor_protocol=d["protocol"],
                  current_scores_sha256=q["scores"]["sha256"], current_protocol=q["protocol"],
                  ceiling=outcomes[matches[baseline]["donor_id"]]["pdm_score"] == 1,
                  shuffled=shuffled(d, outcomes, baseline, matches, allowed))
    return choice


def freeze(out, pins, schedule, episodes, assignments, predictions, sources):
    """Local score capability: only first[i] for i in this held-out prefix."""
    first = schedule["first"]
    rows = [None] * len(episodes)
    files = {}
    for number, fold in enumerate(schedule["folds"]):
        test = fold["test_rows"]
        allowed = fold["donor_rows"]
        require(test == [i for i, q in enumerate(episodes) if q["prefix"] == fold["prefix"]]
                and allowed == sorted({first[i] for i in test}) and set(test).isdisjoint(allowed),
                "Fold role violation")
        donors = {j: episodes[j] for j in allowed}
        decisions = []
        for i in test:
            r = assignments["rows"][i]
            require(r["center_row"] == i and r["donor_row"] == first[i] and rows[i] is None,
                    "Edge changed or duplicate decision")
            decisions.append(decide(episodes[i], donors[first[i]], r, predictions[i]))
        name = f"fold-{number:02d}.json"
        restored = io.publish(out, pins, name, dict(fold=fold, decisions=decisions))
        files[name] = pins[name]
        for d in restored["decisions"]:
            rows[d["center_row"]] = {k: v for k, v in d.items()
                                     if k not in ("baseline_traj", "final_traj", "evidence")}
    require(all(rows), "Incomplete decision coverage")
    frozen = io.publish(out, pins, "decisions.json", dict(
        rows=rows, evidence=files, assignments_sha256=pins["assignments.json"], sources=sources,
        assignment="Q1D1", shuffled_repeats=REPEATS, seed=SEED, prediction_columns=list(h3.TARGETS),
        prediction_units="pp", permutation="default_rng([seed, donor_row]), frozen ID order"))
    print("DECISIONS_SHA256=" + pins["decisions.json"], flush=True)
    return frozen


def execute(out, schedule, episodes, passes, trained, anchors, sources):
    pins = {}
    assignments, predictions = match_all(out, pins, episodes, schedule["first"], passes, trained, anchors)
    stats = assignments["stats"]
    require(stats["total"] == 302080 and stats["eligible_centers"] == 505, "H3.1 population")
    frozen = freeze(out, pins, schedule, episodes, assignments, predictions, sources)
    result = report.evaluate(frozen["rows"], lambda i: replay.outcomes(episodes[i]))
    control = result["summary"]["no_memory"]
    require(len(result["prefixes"]) == 29 and [control[k] for k in
            ("n", "switch", "win", "tie", "loss", "safety_loss", "severe_loss")]
            == [1180, 505, 46, 227, 232, 3, 6]
            and abs(control["gain_pp"] - .716009) < 1e-6, "No Memory evaluation mismatch")
    result.update(decisions_sha256=pins["decisions.json"], matches=stats,
                  reasons=dict(Counter(r["reason"] for r in frozen["rows"])))
    io.publish(out, pins, "report.json", result)
    for name in ("summary", "mvp_minus", "ceiling", "reasons"):
        print(name.upper(), result[name])
    print("SHUFFLED", {k: result["shuffled"][k] for k in ("pdm_pp", "switch", "mvp_minus_shuffled_pp")})
    print("DONORS", {k: v for k, v in result["donors"].items() if k != "counts"})
    return pins


def main():
    start = time.monotonic()
    out, context = keys.job_context("cpu")
    require(not any(out.iterdir()) and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and not os.getenv("SLURM_JOB_GPUS"), "Expected fresh CPU run")
    schedule = plan.build()
    root = Path(os.environ["M5_GPU_RUN"])
    pin = e10.sha(os.environ["M5_GPU_SHA256"])
    passes, baselines = keys.restore(root, pin, context, schedule)
    episodes = bind(schedule, passes[0], baselines)
    require(Counter(e["protocol"] for e in episodes) == {"legacy": 14, "fixed": 1166},
            "Mixed TTC provenance")
    old_pairs = read(replay.STABILITY, replay.PINS["stability"])["matching"]["pairs"]
    anchors = {p["current"]: p for p in old_pairs}
    require(len(anchors) == 2 and set(anchors) <= {e["token"] for e in episodes}, "B1 anchors")
    sources = dict(gpu_run=str(root), gpu_sha256=pin, pins=replay.PINS)
    pins = execute(out, schedule, episodes, passes, weights(schedule), anchors, sources)
    io.publish(out, pins, "execution.json", dict(
        **context, sources=sources, host=platform.node(), python=sys.version, numpy=np.__version__,
        torch=str(torch.__version__), seed=SEED, elapsed_s=time.monotonic()-start,
        command=[sys.executable, "-Bu", "-m", "scripts.drivememdyn.m5.cpu"],
        metric="saved local PDM A9.7 (mixed legacy/fixed TTC)", matcher="CPU FP64 B1",
        training=False, teacher_forward=False, rescoring=False, new_outcomes=False,
        query_authorized=False))
    keys.stage_marker(out, SCHEMA, pins, context)


if __name__ == "__main__":
    main()
