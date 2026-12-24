"""Outcome-blind second stage. The caller supplies the original 50/50 shortlist."""

from math import isfinite
from typing import Sequence, Tuple


def rerank_top5(candidates: Sequence[Tuple[str, float, float]], *,
                visual_weight: float) -> Tuple[int, ...]:
    """Return local indices into at most 20 (token, visual, dynamic) rows.

    Never expand or filter the shortlist. Higher scores win; exact ties use
    ascending token, as in H1. The input and original scores are not modified.
    """
    if len(candidates) > 20:
        raise ValueError("Expected the fixed Top-20, not the full bank")
    alpha = float(visual_weight)
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid visual weight")
    keys = []
    seen = set()
    for token, visual, dynamic in candidates:
        if not isinstance(token, str) or not token or token in seen:
            raise ValueError("Expected unique nonempty donor tokens")
        seen.add(token)
        v, d = float(visual), float(dynamic)
        if not isfinite(v) or not isfinite(d):
            raise ValueError("Non-finite similarity")
        total = .5 * (v + d) if alpha == .5 else alpha * v + (1 - alpha) * d
        keys.append((-total, token))
    return tuple(sorted(range(len(keys)), key=keys.__getitem__)[:5])
