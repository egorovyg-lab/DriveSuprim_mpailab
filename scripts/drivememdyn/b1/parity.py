"""Strict B1 JSON parity and separate, absolute-ID-aligned diagnostics."""
import numpy as np

from scripts.drivememdyn.b1 import latent
from scripts.drivememdyn.h2.e10 import require


HEADS = (*latent.COMPONENTS, "imi")
SCALARS = ("token", "use_imi", "selected_local", "baseline_id")
FIELDS = {*SCALARS, "candidate_ids", "trajectories", "logits", "selection_scores", "final_traj"}


def delta(a, b, ids=None):
    """Same shape, already aligned. Object arrays preserve individual JSON types."""
    require(a.shape == b.shape and a.dtype == b.dtype, "Incomparable arrays")
    if not a.size:
        return dict(total=0, different=None, max_abs=None, first=None)
    if a.dtype == object:
        types = np.fromiter((type(x) is not type(y) for x, y in zip(a.flat, b.flat)),
                            dtype=bool, count=a.size).reshape(a.shape)
        mask = (a != b) | types
        ntypes = int(types.sum())
    else:
        mask, ntypes = a != b, 0
    n = int(mask.sum())
    first, maximum = None, 0.0
    if n:
        index = tuple(map(int, np.unravel_index(mask.argmax(), mask.shape)))
        x, y = a[index], b[index]
        first = dict(index=list(index), left=float(x), right=float(y))
        if a.dtype == object:
            first.update(left=x, right=y, left_type=type(x).__name__, right_type=type(y).__name__)
        if ids is not None:
            first["id"] = ids[index[0]]
        maximum = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    return dict(total=int(a.size), different=n, type_differences=ntypes, max_abs=maximum, first=first)


def alignment(left, right):
    """Compare membership and order BEFORE interpreting rows as the same action."""
    for ids in (left, right):
        require(type(ids) is list and len(ids) == 256
                and all(type(i) is int and 0 <= i < 8192 for i in ids)
                and len(set(ids)) == 256, "Invalid candidate_ids; cannot align")
    positions = {v: i for i, v in enumerate(right)}
    common = [v for v in left if v in positions]
    rows = [i for i, v in enumerate(left) if v in positions], [positions[v] for v in common]
    moved = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
    report = dict(same_set=len(common) == 256, same_order=not moved, common=len(common),
                  left_only=sorted(set(left) - set(right)), right_only=sorted(set(right) - set(left)),
                  different_positions=len(moved), first=None)
    if moved:
        i = moved[0]
        report["first"] = dict(index=i, left=left[i], right=right[i])
    return report, common, rows


def compare(left, right, hidden=None):
    for pool in (left, right):
        require(set(pool) == FIELDS and set(pool["logits"]) == set(HEADS), "Unexpected export fields")
    ids, common, (i, j) = alignment(left["candidate_ids"], right["candidate_ids"])

    def field(a, b, shape, by_id=True):
        x, y = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
        require(x.shape == y.shape == shape, "Unexpected export dimensions")
        return delta(x[i], y[j], common) if by_id else delta(x, y)

    # Ordered JSON equality is the pilot gate. Aligned comparisons never replace it.
    ordered = {k: latent._same_json(left[k], right[k]) for k in sorted(FIELDS)}
    result = dict(exact=all(ordered.values()), ordered=ordered, ids=ids,
                  ordered_heads={k: latent._same_json(left["logits"][k], right["logits"][k]) for k in HEADS},
                  scalars={k: dict(left=left[k], right=right[k], exact=ordered[k]) for k in SCALARS},
                  trajectories=field(left["trajectories"], right["trajectories"], (256, 40, 3)),
                  logits={k: field(left["logits"][k], right["logits"][k], (256,)) for k in HEADS},
                  selection_scores=field(left["selection_scores"], right["selection_scores"], (256,)),
                  final_traj=field(left["final_traj"], right["final_traj"], (40, 3), by_id=False))
    if hidden is not None:
        a, b = hidden
        require(all(z.shape == (256, 256) and z.dtype == np.float32 and np.isfinite(z).all()
                    for z in hidden), "Invalid B snapshot")
        result["hidden"] = delta(a[i], b[j], common)
    return result
