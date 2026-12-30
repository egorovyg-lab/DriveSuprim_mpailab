"""Veto paired diagnostic, not a selector. No bank reader or execution entry point."""
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Optional

from scripts.drivememdyn.veto import id_coverage as ids


@dataclass(frozen=True)
class Pair:
    token: str
    prefix: str
    first: int
    second: int
    donors: tuple  # matched tokens in rank order, empty iff Current cannot compare


@dataclass(frozen=True)
class Signal:
    pair: Pair
    current_sign: Optional[int]  # None: no comparison, 0: exact donor tie
    positive: int

    @property
    def matched(self):
        return len(self.pair.donors)

    @property
    def probability(self):
        return Fraction(self.positive, self.matched) if self.matched else 0


def _unit(x):
    ids.require(type(x) in (float, int) and 0 <= x <= 1, "invalid offline value")
    return x


def prepare(centers, offsets, donors, scores):
    """Freeze both arms without outcomes. Inputs are ID-only records from ids.project."""
    ids.require(len(centers) > 0, "empty population")
    rows = []
    for c, pool in zip(centers, ids._pools(centers, offsets, donors, scores)):
        b, a = c.top[:2]
        ids.require(b != a and all(type(k) is int and k in c.pool for k in (b, a)),
                    "invalid target pair")

        def contains_pair(j):
            return b in centers[j].pool and a in centers[j].pool

        # Never backfill Current. The control must abstain on exactly the same centers.
        matched = ()
        if pool and contains_pair(pool[0]):
            matched = tuple(centers[j].token for j in pool if contains_pair(j))
        rows.append(Pair(c.token, c.prefix, b, a, matched))
    return tuple(rows)


def predict(plan, *, donor_pdm):
    """Consume prepare()'s frozen plan. Never look up a PDM within the target prefix."""
    prefixes = {p.token: p.prefix for p in plan}
    ids.require(type(plan) is tuple and plan and len(prefixes) == len(plan)
                and all(prefixes[j] != p.prefix for p in plan for j in p.donors),
                "invalid donor plan")
    signals = []
    for p in plan:
        first_sign, positive = None, 0
        for j in p.donors:  # includes the nearest donor in the uniform expectation
            qb, qa = _unit(donor_pdm(j, p.first)), _unit(donor_pdm(j, p.second))
            sign = (qa > qb) - (qa < qb)
            if first_sign is None:
                first_sign = sign
            positive += sign > 0
        signals.append(Signal(p, first_sign, positive))
    return tuple(signals)


def _validate(plan, signals):
    """Structural checks on predict()'s trusted in-memory output; not an external loader."""
    ids.require(type(plan) is tuple and type(signals) is tuple and plan
                and len({p.token for p in plan}) == len(plan) == len(signals),
                "one frozen signal per center")
    for p, s in zip(plan, signals):
        ids.require(type(s) is Signal and s.pair is p and type(s.positive) is int,
                    "signal binding")
        sign = s.current_sign
        if not s.matched:
            ids.require(sign is None and s.positive == 0, "invalid abstention")
        else:
            # The first donor is one of the matched draws, even on a tie.
            ids.require(type(sign) is int and sign in (-1, 0, 1)
                        and 0 <= s.positive - int(sign == 1) < s.matched,
                        "inconsistent donor counts")


@dataclass(frozen=True)
class _Observation:
    signal: Signal
    delta: Fraction
    good: bool
    safety_delta: tuple


def _mean_pp(total, n):
    """The decision uses a strict sign. Round only after summing exact contributions."""
    if not n:
        return None
    mean = float(100 * total / n)
    ids.require(not total or mean != 0, "effect underflow")
    return mean


def _effects(rows, n, uniform):
    # Average *indicators* over eligible donors within each center, not scores or pairs.
    def weight(s):
        return s.probability if uniform else int(s.current_sign == 1)

    return _weighted_effects([(weight(r.signal), r) for r in rows], n)


def _weighted_effects(weighted, n):
    """One (event weight, observation) per supported center, including weight zero."""
    def total(value):
        return math.fsum(w * value(r) for w, r in weighted)

    net = sum(w * r.delta for w, r in weighted)
    return dict(
        warnings=math.fsum(w for w, _ in weighted),
        helped=total(lambda r: r.delta > 0),
        harmed=total(lambda r: r.delta < 0),
        tied=total(lambda r: r.delta == 0),
        gain_pp_sum=100 * total(lambda r: max(r.delta, 0)),
        loss_pp_sum=100 * total(lambda r: max(-r.delta, 0)),
        worst_possible_loss_pp=float(100 * max((max(-r.delta, 0) for w, r in weighted if w), default=0)),
        net_pp_all=_mean_pp(net, n),
        net_pp_supported=_mean_pp(net, len(weighted)),
        good_changed=total(lambda r: r.good),
        good_harmed=total(lambda r: r.good and r.delta < 0),
        good_loss_pp_sum=100 * total(lambda r: max(-r.delta, 0) if r.good else 0),
        any_safety_drop=total(lambda r: any(d < 0 for d in r.safety_delta)),
        safety={key: dict(drops=total(lambda r: r.safety_delta[k] < 0),
                          loss_pp_sum=100 * total(lambda r: max(-r.safety_delta[k], 0)),
                          improvements=total(lambda r: r.safety_delta[k] > 0),
                          gain_pp_sum=100 * total(lambda r: max(r.safety_delta[k], 0)))
                for k, key in enumerate(ids.s1.SAFETY)},
    )


def _contrast(rows, n):
    # Accumulate paired differences directly, not the difference of two rounded means.
    excess = sum((int(r.signal.current_sign == 1) - r.signal.probability) * r.delta for r in rows)
    return dict(centers=n, supported=len(rows), excess_pp_all=_mean_pp(excess, n),
                excess_pp_supported=_mean_pp(excess, len(rows)))


def _summary(group):
    n = len(group)
    rows = [r for r in group if r is not None]
    current = _effects(rows, n, False)
    uniform = _effects(rows, n, True)
    return dict(**_contrast(rows, n), good_supported=sum(r.good for r in rows),
                single_donor=sum(r.signal.matched == 1 for r in rows),
                donors_disagree_on_warning=sum(0 < r.signal.positive < r.signal.matched for r in rows),
                current_donor_ties=sum(r.signal.current_sign == 0 for r in rows),
                target_second_better=sum(r.delta > 0 for r in rows),
                target_ties=sum(r.delta == 0 for r in rows),
                current=current, uniform_matched=uniform)


def _omit(groups, prefix):
    """Remove only evaluated centers. Donor identities, weights and signs stay frozen."""
    n = sum(len(g) for k, g in groups.items() if k != prefix)
    if not n:
        return None
    rows = [r for k, g in groups.items() if k != prefix for r in g if r is not None]
    net = sum(r.delta for r in rows if r.signal.current_sign == 1)
    return dict(**_contrast(rows, n), current_pp_all=_mean_pp(net, n),
                current_pp_supported=_mean_pp(net, len(rows)))


def evaluate(plan, signals, *, target_metrics, is_good):
    """Grade frozen warnings against the original plan, never the sign-selected subset.

    target_metrics(token, absolute_id) returns one metric mapping. The caller must
    specify the evaluation-only is_good(baseline_pdm) definition in advance.
    """
    _validate(plan, signals)
    rows, groups = [], {}
    for s in signals:
        p = s.pair
        obs = None
        if s.current_sign is not None:
            b, a = target_metrics(p.token, p.first), target_metrics(p.token, p.second)
            qb, qa = _unit(b["pdm_score"]), _unit(a["pdm_score"])
            good = is_good(qb)
            ids.require(type(good) is bool, "good flag")
            safety = tuple(_unit(a[k]) - _unit(b[k]) for k in ids.s1.SAFETY)
            obs = _Observation(s, Fraction(qa) - Fraction(qb), good, safety)
        rows.append(obs)
        groups.setdefault(p.prefix, []).append(obs)
    return dict(all_centers=_summary(rows),
                by_prefix={prefix: _summary(group) for prefix, group in groups.items()},
                without_target_prefix={prefix: _omit(groups, prefix) for prefix in groups})
