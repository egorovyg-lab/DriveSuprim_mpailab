"""H3.1: prefix-held-out verifier. Neither the fit nor the features use donors."""
import numpy as np

from scripts.drivememdyn.h2.e10 import require
from scripts.drivememdyn.solution_space import SAFETY


HEADS = SAFETY + ("ego_progress", "lane_keeping", "history_comfort")
FEATURES = HEADS + ("selection_score", "mean_dx", "mean_dy", "mean_distance")
TARGETS = ("pdm_score",) + SAFETY
PENALTY = .01


def ranked(view):
    return sorted(view["ranks"], key=view["ranks"].get)


def features(scores, logits, paths, order):
    """Only frozen model outputs. Rows are in model rank order, excluding b."""
    scores = np.asarray(scores, dtype=np.float64)
    heads = np.asarray([logits[k] for k in HEADS], dtype=np.float64).T
    plans = np.asarray(paths, dtype=np.float64)
    require(scores.shape == (256,) and heads.shape == (256, len(HEADS))
            and plans.shape == (256, 40, 3) and np.isfinite(heads).all()
            and np.isfinite(scores).all() and np.isfinite(plans).all(), "Model export")
    # Stable sigmoid. No softmax across candidates or recomputation of selection.
    prob = .5 + .5 * np.tanh(.5 * heads)
    values = np.column_stack((prob, scores))[order]
    xy = plans[order, :, :2]
    diff = xy[1:] - xy[0]
    distance = np.hypot(diff[:, :, 0], diff[:, :, 1]).mean(axis=1)
    return np.column_stack((values[1:] - values[0], diff.mean(axis=1), distance))


def targets(view, labels):
    values = np.asarray([[labels[i][k] for k in TARGETS] for i in ranked(view)],
                        dtype=np.float64)
    return 100 * (values[1:] - values[0])


def fit(x, y):
    """Train-only RMS, no intercept. Return slopes in the original coordinates."""
    x = x.reshape(-1, len(FEATURES))
    y = y.reshape(-1, len(TARGETS))
    rms = np.sqrt((x*x).mean(axis=0))
    rms[rms == 0] = 1.
    z = x / rms
    gram = z.T @ z + (len(z) * PENALTY) * np.eye(len(FEATURES))
    return np.linalg.solve(gram, z.T @ y) / rms[:, None]


def crossfit(x, y, groups):
    n = len(x)
    require(len(groups) >= 2 and all(groups)
            and sorted(i for g in groups for i in g) == list(range(n)), "Prefix partition")
    require(x.shape == (n, 255, len(FEATURES)) and y.shape == (n, 255, len(TARGETS))
            and np.isfinite(x).all() and np.isfinite(y).all(), "Training arrays")
    predicted = np.empty(y.shape, dtype=np.float64)
    folds = []
    for test in groups:
        held = set(test)
        train = [i for i in range(n) if i not in held]
        weights = fit(x[train], y[train])
        predicted[test] = x[test] @ weights
        folds.append(dict(test_rows=test, train_centers=len(train), slopes=weights.tolist()))
    require(np.isfinite(predicted).all(), "Nonfinite verifier")
    return predicted, folds


def alternatives(view, prediction):
    """No memory access, even to determine the opportunities to switch."""
    ids = ranked(view)
    require(ids[0] == view["baseline"] and len(ids) == 256
            and prediction.shape == (255, len(TARGETS))
            and np.isfinite(prediction).all(), "Prediction order")
    scores = dict(zip(ids[1:], prediction))
    allowed = {k: v[0] for k, v in scores.items() if v[0] > 0 and min(v[1:]) >= 0}
    # max keeps the first model rank on ties, including ties in selection score.
    best = max(allowed, key=allowed.get, default=ids[0])
    return best, allowed, scores


def decide(view, prediction, offers):
    """One final ID per trial; the first trial is Current, not the first success."""
    best, allowed, scores = alternatives(view, prediction)
    b = view["baseline"]
    require(offers and all(k is None or (type(k) is int and k in view["ranks"])
                           for k in offers), "Invalid Relative offer")
    actions = [k if k in allowed else b for k in offers]
    first = offers[0]
    if first is None:
        reason = "no_fix"
    elif first == b:
        reason = "baseline"
    elif scores[first][0] <= 0:
        reason = "nonpositive"
    elif first not in allowed:
        reason = "risk"
    else:
        reason = "switch"
    return dict(baseline=b, no_memory=best, current=actions[0], uniform=actions,
                eligible=len(allowed), offer=first, reason=reason,
                offer_prediction=scores[first].tolist() if first in scores else None)
