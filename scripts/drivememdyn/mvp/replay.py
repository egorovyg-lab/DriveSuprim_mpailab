"""MVP v0.1: bind two sealed B1 pairs to native A9 exports and held-out H3 weights."""
import json
from pathlib import Path

import numpy as np

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.h2 import e10, old
from scripts.drivememdyn.h2.e10 import RUNTIME, pinned_bytes, read, require
from scripts.drivememdyn.h3 import selector as h3
from scripts.drivememdyn.mvp import selector


PLAN = RUNTIME / "core-b1-382014.EiQB9c85/plan.json"
STABILITY = RUNTIME / "core-b1-stability-382847.EqsNaRni/stability.json"
H31 = RUNTIME / "core-h31-381722.y5jemwx2"
PINS = dict(plan="8f1482ab0c9e6b9c3f4f565b450d06fc288dec06b1f8c1499a621aeac78d67d9",
            stability="a311633516f89c5b05e7f99e466374510b4641392453bd1e697f0e8989754efc",
            h31="8de2d46361127c2b7f6d5a76e24d62fd0f2f5e5ce86d77f7a4c897114ebb06f6",
            weights="ed61d9499c2f4b8328ae4c730df18632acd60d4b1390692e0459b766e6b71c15",
            h1=e10.OLD[1], current=old.RANK_PIN, a97=s1.MARKER, index=s1.INDEX)
COMBOS = ("Q1D1", "Q2D1", "Q1D2", "Q2D2")


def catalog():
    """Keep provenance only. Even the aggregate numeric labels in the mixed index are masked."""
    seal = read(s1.SOURCE / "verified.json", PINS["a97"])
    require(seal["status"] == "PASS" and seal["query_authorized"] is False
            and seal["artifacts"]["index.json"] == PINS["index"], "A9.7 seal")
    raw = pinned_bytes(s1.SOURCE / "index.json", PINS["index"])
    obj = json.loads(raw, object_pairs_hook=e10.unique, parse_float=lambda _: None,
                     parse_int=lambda _: None, parse_constant=lambda _: None)
    require(obj["query_authorized"] is False and len(obj["rows"]) == 1180, "A9.7 population")
    return [{k: r[k] for k in ("token", "command", "origin", "protocol", "files")}
            for r in obj["rows"]]


def bind(ep, centers, rows):
    i, token, ids = ep["center_row"], ep["token"], ep["candidate_ids"]
    require(type(i) is int and 0 <= i < len(centers) == len(rows), "Center index")
    c, row = centers[i], rows[i]
    require(token == c["token"] == row["token"] and ep["prefix"] == c["prefix"]
            and ep["command"] == c["command"] == row["command"]
            and ep["origin"] == row["origin"] in ("pilot", "remaining"), "Plan identity")
    files = row["files"]
    require(ep["export"] == files["infer/export.json"]
            and ep["export"]["sha256"] == files["score/export.json"]["sha256"]
            and len(ids) == len(set(ids)) == 256 and ep["baseline_id"] in ids
            and all(type(k) is int and 0 <= k < 8192 for k in ids), "A9 plan/export")
    scores = files["score/scores.json"]
    for ref, stage, name in ((ep["export"], "infer", "export.json"), (scores, "score", "scores.json")):
        p = Path(ref["path"])
        require(RUNTIME in p.parents and p.name == name and p.parent.parent.name == token
                and p.parents[2].name == stage and p.parents[3].name == "attempts", "A9 source")
    return dict(ep, scores=scores, protocol=row["protocol"])


def assignments(pair, q, d):
    require(pair["current"] == q["token"] and pair["donor"] == d["token"]
            and pair["baseline_id"] == q["baseline_id"] and q["prefix"] != d["prefix"]
            and q["command"] == d["command"], "B1 pair identity")
    require([r["current_id"] for r in pair["rows"]] == q["candidate_ids"], "B1 coverage")
    matches = {}
    donor_ids = set(d["candidate_ids"])
    for r in pair["rows"]:
        choices = r["choices"]
        first = choices["Q1D1"]
        require(set(choices) == set(COMBOS) and r["stable"] is True and r["any_tie"] is False
                and first["donor_id"] in donor_ids and all(
                    v["donor_id"] == first["donor_id"] and v["tied"] is False
                    and v["gap"] > 0 for v in choices.values()), "Unstable or foreign assignment")
        # Q1D1 is the predeclared reference. Never pick a repeat by score.
        matches[r["current_id"]] = {k: first[k] for k in ("donor_id", "cosine", "tied")}
    return matches


def predict(q, centers, trained):
    """Use only the fold excluding the entire current drive, on the original H3 inputs."""
    test = [i for i, c in enumerate(centers) if c["prefix"] == q["prefix"]]
    folds = [f for f in trained["folds"] if q["center_row"] in f["test_rows"]]
    require(len(folds) == 1 and folds[0]["test_rows"] == test
            and folds[0]["train_centers"] == len(centers) - len(test), "Wrong held-out prefix")
    weights = np.asarray(folds[0]["slopes"], dtype=np.float64)
    require(weights.shape == (len(h3.FEATURES), len(h3.TARGETS))
            and np.isfinite(weights).all(), "Frozen H3 slopes")
    ref = q["export"]
    export = read(Path(ref["path"]), ref["sha256"])
    require(export["candidate_ids"] == q["candidate_ids"] and export["token"] == q["token"]
            and export["baseline_id"] == q["baseline_id"], "Original A9 export")
    ranks = selector.view(export)["ranks"]
    order = sorted(range(256), key=lambda j: ranks[q["candidate_ids"][j]])
    x = h3.features(export["selection_scores"], export["logits"], export["trajectories"], order)
    return export, x @ weights


def prepare():
    plan = read(PLAN, PINS["plan"])
    report = read(STABILITY, PINS["stability"])
    identity, m = report["identity"], report["matching"]
    require(plan["pairs"] == [[0, 1], [2, 3]] and len(plan["episodes"]) == 4
            and len({e["token"] for e in plan["episodes"]}) == 4 and all(
                plan[k + "_sha256"] == PINS[k] for k in ("h1", "current", "a97", "index")),
            "Frozen Current plan")
    require(report["schema"] == "core-b1-stability-v1" and report["query_authorized"] is False
            and identity["job"] == "382847" and identity["plan_sha256"] == PINS["plan"]
            and identity["revision"] == "0b5de12e5d7393ed6d49b7382bdc53bf0be34c1e"
            and identity["dirty"] is False and report["same_inputs"] is True
            and report["heads_exact"] == 72 and m["total"] == m["stable_untied"] == 512
            and len(m["pairs"]) == 2, "B1 stability seal")
    _, meta, _ = e10.cache(RUNTIME / e10.OLD[0], PINS["h1"], "old")
    centers, rows = meta["centers"], catalog()
    episodes = [bind(e, centers, rows) for e in plan["episodes"]]
    seal = read(H31 / "verified.json", PINS["h31"])
    require(seal["status"] == "PASS" and seal["job"] == "381722"
            and seal["query_authorized"] is False
            and seal["artifacts"]["decisions.json"] == PINS["weights"], "H3.1 seal")
    trained = read(H31 / "decisions.json", PINS["weights"])
    require(trained["features"] == list(h3.FEATURES) and trained["targets"] == list(h3.TARGETS)
            and trained["penalty"] == h3.PENALTY and len(trained["folds"]) == 29
            and len(trained["rows"]) == len(centers) == 1180, "H3.1 contract")
    cases = []
    for (i, j), pair in zip(plan["pairs"], m["pairs"]):
        q, d = episodes[i], episodes[j]
        matches = assignments(pair, q, d)
        export, prediction = predict(q, centers, trained)
        expected = trained["rows"][q["center_row"]]
        control = {k: expected[k] for k in ("baseline", "no_memory", "eligible")}
        cases.append(dict(q=q, d=d, matches=matches, export=export, prediction=prediction,
                          control=control))
    return cases


def outcomes(ep):
    """Read exactly one native A9 score file, joined by absolute ID, never by rank."""
    ref = ep["scores"]
    sc = read(Path(ref["path"]), ref["sha256"])
    ids, b = ep["candidate_ids"], ep["baseline_id"]
    require(set(sc["forward"]) == set(sc["reverse"]) == set(map(str, ids))
            and sc["forward"] == sc["reverse"]
            and sc["baseline"] == sc["baseline_repeat"] == sc["forward"][str(b)], "A9 scores")
    values = {k: sc["forward"][str(k)] for k in ids}
    require(all(old.finite(v[name]) and 0 <= v[name] <= 1
                for v in values.values() for name in ("pdm_score", *h3.HEADS)), "A9 metrics")
    return values
