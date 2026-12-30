"""MVP donor-only support gate over frozen H3.1 alternatives; no fitting or I/O."""
from numbers import Real

import numpy as np

from scripts.drivememdyn.h2.e10 import require
from scripts.drivememdyn.h3 import selector as h3


def _number(value, low, high):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value) and low <= value <= high)


def view(export):
    """Stable export-score ranks, including the unchanged selected baseline."""
    require(isinstance(export, dict) and all(k in export for k in (
        "candidate_ids", "selection_scores", "selected_local", "baseline_id")), "Export keys")
    ids, scores, b = (export[k] for k in (
        "candidate_ids", "selection_scores", "selected_local"))
    require(len(ids) == len(scores) == 256 and all(type(k) is int and 0 <= k < 8192 for k in ids)
            and len(set(ids)) == 256 and all(_number(s, -np.inf, np.inf) for s in scores),
            "Export IDs/scores")
    order = sorted(range(256), key=scores.__getitem__, reverse=True)
    require(type(b) is int and b == order[0] and type(export["baseline_id"]) is int
            and ids[b] == export["baseline_id"], "Export baseline/rank")
    return dict(baseline=ids[b], ranks={ids[j]: rank for rank, j in enumerate(order, 1)})


def decide(export, prediction, matches, outcomes):
    """Return absolute current IDs, current paths and 256 donor evidence rows.

    prediction rows follow view ranks excluding baseline; columns are h3.TARGETS.
    delta_pp is donor PDM minus the current baseline's donor PDM, in pp.
    No current-scene outcomes enter this function. Ties use frozen H3 rank order.
    """
    v = view(export)
    require(all(k in export for k in ("token", "trajectories", "final_traj"))
            and isinstance(export["token"], str) and bool(export["token"]), "Export keys/token")
    paths = np.asarray(export["trajectories"], dtype=np.float64)
    final = np.asarray(export["final_traj"], dtype=np.float64)
    require(paths.shape == (256, 40, 3) and np.isfinite(paths).all()
            and final.shape == (40, 3) and np.isfinite(final).all()
            and np.array_equal(final, paths[export["selected_local"]]), "Export trajectories")
    require(isinstance(prediction, np.ndarray), "Prediction array")
    best, allowed, scores = h3.alternatives(v, prediction)
    ids = export["candidate_ids"]
    require(isinstance(matches, dict) and all(type(k) is int for k in matches)
            and set(matches) == set(ids), "Match coverage")
    require(isinstance(outcomes, dict) and len(outcomes) == 256
            and all(type(k) is int and 0 <= k < 8192 for k in outcomes), "Donor coverage")
    metrics = ("pdm_score",) + h3.HEADS
    require(all(isinstance(row, dict) and all(k in row and _number(row[k], 0, 1)
                for k in metrics) for row in outcomes.values()), "Donor metrics")
    require(all(isinstance(m, dict) and type(m.get("donor_id")) is int
                and m["donor_id"] in outcomes and _number(m.get("cosine"), -1, 1)
                and type(m.get("tied")) is bool for m in matches.values()), "Match values")
    b = v["baseline"]
    reference = float(outcomes[matches[b]["donor_id"]]["pdm_score"])
    supported = {k: score for k, score in allowed.items()
                 if outcomes[matches[k]["donor_id"]]["pdm_score"] > reference}
    chosen = max(supported, key=supported.get, default=b)
    evidence = []
    for k in ids:
        m = matches[k]
        donor = {name: float(outcomes[m["donor_id"]][name]) for name in metrics}
        evidence.append(dict(current_id=k, donor_id=m["donor_id"], cosine=float(m["cosine"]),
                             tied=m["tied"], donor_metrics=donor,
                             delta_pp=100 * (donor["pdm_score"] - reference),
                             h3_allowed=k in allowed,
                             prediction=scores[k].tolist() if k in scores else None))
    return dict(baseline=b, no_memory=best, mvp=chosen, switched=chosen != b,
                reason="switch" if supported else ("no_supported" if allowed else "no_eligible"),
                eligible=len(allowed), supported=len(supported), baseline_traj=final.tolist(),
                final_traj=paths[ids.index(chosen)].tolist(), evidence=evidence)
