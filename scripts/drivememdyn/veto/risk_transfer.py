"""Veto diagnostic 3: absolute risk on pair support, separately from swap outcomes."""
from dataclasses import dataclass
from fractions import Fraction

from scripts.drivememdyn.veto import pair_bank as bank


ids, pair, s1, require = bank.ids, bank.pair, bank.s1, bank.require
CLASSES = ("D", "G", "L")
ARMS = ("current", "uniform_matched")


def _failures(record):
    return frozenset(k for k in s1.SAFETY if pair._unit(record[k]) < 1)


@dataclass(frozen=True)
class Evidence:
    failures: frozenset
    high: bool
    prefers_second: bool

    @property
    def category(self):
        return "D" if self.failures else "G" if self.high else "L"


def predict(plan, *, donor_metrics):
    """Freeze every donor observation before any target lookup. No backfill."""
    prefixes = {p.token: p.prefix for p in plan}
    require(type(plan) is tuple and len(prefixes) == len(plan) > 0
            and all(p.first != p.second and len(set(p.donors)) == len(p.donors)
                    and all(j in prefixes and prefixes[j] != p.prefix for j in p.donors)
                    for p in plan), "invalid risk plan")

    def observe(p, j):
        b = donor_metrics(j, p.first)
        qb = pair._unit(b["pdm_score"])
        qa = pair._unit(donor_metrics(j, p.second)["pdm_score"])
        return Evidence(_failures(b), bank._good(qb), qa > qb)

    return tuple(tuple(observe(p, j) for j in p.donors) for p in plan)


@dataclass(frozen=True)
class _Row:
    prefix: str
    truth: bool
    good: bool
    delta: Fraction
    safety_delta: tuple
    events: dict
    hit_sources: tuple


def _grade(p, evidence, target_metrics):
    b, a = target_metrics(p.token, p.first), target_metrics(p.token, p.second)
    qb, qa = pair._unit(b["pdm_score"]), pair._unit(a["pdm_score"])
    truth = _failures(b)
    safety = tuple(pair._unit(a[k]) - b[k] for k in s1.SAFETY)

    def weights(test):
        return int(test(evidence[0])), Fraction(sum(test(e) for e in evidence), len(evidence))

    # The control averages JOINT events, never products of marginal frequencies.
    events = {c: weights(lambda e: e.prefers_second and e.category == c) for c in CLASSES}
    events["risk"] = weights(lambda e: bool(e.failures))
    events["high_risk_overlap"] = weights(lambda e: e.high and bool(e.failures))
    events["same_component"] = weights(lambda e: bool(e.failures & truth))
    events["same_on_swap"] = weights(lambda e: e.prefers_second and bool(e.failures & truth))
    hits = tuple(j for j, e in zip(p.donors, evidence) if truth and e.failures)
    return _Row(p.prefix, bool(truth), bank._good(qb), Fraction(qa) - Fraction(qb), safety,
                events, ((p.donors[0],) if truth and evidence[0].failures else (), hits))


def _number(value):
    if value is None:
        return None
    out = float(value)
    require(not value or out != 0, "risk contrast underflow")
    return out


def _ratio(num, den):
    return Fraction(num, den) if den else None


def _moments(rows, event):
    """Raw mass and either true positives or summed swap gains (unit PDM)."""
    def arm(k):
        w = [r.events[event][k] for r in rows]
        total = sum(v * (r.truth if event == "risk" else r.delta) for v, r in zip(w, rows))
        return sum(w), total

    return arm(0), arm(1)


def _compare(rows, n, event):
    """Precision vs prevalence, or equal-rate PDM pp vs zero. Signs before float."""
    (c, x), (u, y) = _moments(rows, event)
    budget = min(c, u)
    contrast = sum(0 < r.events[event][1] < 1 for r in rows)
    if event == "risk":
        base = _ratio(sum(r.truth for r in rows), len(rows))
        left, right = _ratio(x, c), _ratio(y, u)
    else:
        base = 0
        # Thin the more frequent method uniformly in expectation, without RNG.
        left = _ratio(100 * budget * x, n * c) if budget else None
        right = _ratio(100 * budget * y, n * u) if budget else None
    vs_base = left - base if left is not None else None
    excess = left - right if budget else None
    if not budget or (event == "risk" and base in (0, 1, None)):
        status = "undefined"
    elif not contrast:
        status = "no_donor_contrast"
    elif vs_base > 0 and excess > 0:
        status = "positive"
    else:
        status = "not_better_than_both"
    return dict(current_count=c, matched_count=_number(u), common_count=_number(budget),
                donors_disagree=contrast, baseline=_number(base), current=_number(left),
                uniform_matched=_number(right), vs_baseline=_number(vs_base),
                excess=_number(excess), status=status)


def _detection(rows):
    positives = sum(r.truth for r in rows)
    comparison = _compare(rows, len(rows), "risk")
    moments = _moments(rows, "risk")
    budget = min(count for count, _ in moments)
    risk = dict(target_flags=positives, target_high_overlap=sum(r.truth and r.good for r in rows),
                precision=comparison)
    for k, (count, tp) in enumerate(moments):
        fp = count - tp
        recall = _ratio(tp, positives)
        # Distinct sources with positive hit weight, NOT an expected distinct count.
        risk[ARMS[k]] = dict(
            tp=_number(tp), fp=_number(fp), fn=_number(positives - tp),
            tn=_number(len(rows) - positives - fp), recall=_number(recall),
            recall_at_common_count=_number(recall * budget / count if positives and budget else None),
            same_component_hits=_number(sum(r.events["same_component"][k] for r in rows)),
            donor_high_overlap=_number(sum(r.events["high_risk_overlap"][k] for r in rows)),
            distinct_hit_sources=len({j for r in rows for j in r.hit_sources[k]}),
            distinct_hit_prefixes=len({r.prefix for r in rows if r.hit_sources[k]}))
    return risk


def _swaps(rows, n, category):
    result = {name: pair._weighted_effects([(r.events[category][k], r) for r in rows], n)
              for k, name in enumerate(ARMS)}
    for k, name in enumerate(ARMS):
        result[name]["target_flags"] = _number(sum(r.events[category][k] for r in rows if r.truth))
        if category == "D":
            result[name]["same_component_hits"] = _number(sum(r.events["same_on_swap"][k] for r in rows))
    c = result["current"]
    result["zero_budgets_met"] = not (c["good_changed"] or c["any_safety_drop"])
    result["equal_pp_all"] = _compare(rows, n, category)
    return result


def _sensitivity(groups):
    """Each group's sufficient statistics and the re-normalized complement."""
    summary = {}
    for prefix, group in groups.items():
        rows = [r for r in group if r is not None]
        others = [r for k, g in groups.items() if k != prefix for r in g]
        rest = [r for r in others if r is not None]
        data = dict(centers=len(group), supported=len(rows), target_flags=sum(r.truth for r in rows))
        for key in ("risk", "D"):
            # Per arm: count, then TP (risk) or raw net pp SUM (D and preference).
            factor = 1 if key == "risk" else 100
            data[key] = [[_number(w), _number(factor * t)] for w, t in _moments(rows, key)]
            data["omit_" + key] = _compare(rest, len(others), key)
        summary[prefix] = data
    return summary


def _verdict(full, groups, event):
    if full["status"] != "positive":
        return full["status"]
    if any(g["omit_" + event]["status"] != "positive" for g in groups.values()):
        return "fragile"
    return "stable_positive"


def evaluate(plan, *, donor_metrics, target_metrics):
    """Only trusted in-memory predictions from this plan; no external signal file."""
    signals = predict(plan, donor_metrics=donor_metrics)
    groups, rows = {}, []
    for p, history in zip(plan, signals):
        row = _grade(p, history, target_metrics) if history else None
        groups.setdefault(p.prefix, []).append(row)
        if row is not None:
            rows.append(row)
    n = len(plan)
    risk = _detection(rows)
    classes = {c: _swaps(rows, n, c) for c in CLASSES}
    sensitivity = _sensitivity(groups)
    decision = dict(risk=_verdict(risk["precision"], sensitivity, "risk"),
                    danger_swap=_verdict(classes["D"]["equal_pp_all"], sensitivity, "D"),
                    danger_swap_zero_budgets_met=classes["D"]["zero_budgets_met"])
    return dict(centers=n, supported=len(rows), good_supported=sum(r.good for r in rows),
                target_second_better=sum(r.delta > 0 for r in rows),
                target_ties=sum(r.delta == 0 for r in rows),
                risk=risk, classes=classes, by_prefix=sensitivity, decision=decision)


# Additive checks from the accepted report, not inputs to prediction or selection.
_FIELDS = ("warnings", "helped", "tied", "harmed", "good_changed", "good_harmed",
           "any_safety_drop", "gain_pp_sum", "loss_pp_sum", "good_loss_pp_sum")
_PAIR = {
    "current": (122, 78, 36, 8, 67, 3, 4, 113.80356682680824, 289.99659462216835, 202.48186961281158),
    "uniform_matched": (144.71935557940054, 69.1818900378143, 62.01633223665072, 13.521133304935516,
                        93.43788214294348, 6.315737758763755, 4.087217352483045,
                        131.6237534782059, 340.0642060120389, 200.56168655565992),
}
# In s1.SAFETY order. The sums of component drops need not equal any_safety_drop.
_SAFETY = {
    "current": [(1, 100, 0, 0), (1, 100, 0, 0), (1, 50, 0, 0), (1, 100, 0, 0), (1, 100, 0, 0)],
    "uniform_matched": [
        (.44132653061224486, 44.13265306122449, 0, 0),
        (.7184615384615385, 71.84615384615385, .2461047724205619, 24.610477242056188),
        (.6, 30, .5, 25),
        (2.269176856224796, 226.91768562247958, 0, 0),
        (.4460075292252823, 44.60075292252823, .13606837606837607, 13.606837606837608),
    ],
}


def _audit(result):
    require([result[k] for k in ("centers", "supported", "good_supported", "target_second_better",
                                 "target_ties")] == [1180, 551, 378, 116, 294]
            and len(result["by_prefix"]) == 29, "382944 target parity")
    for arm, expected in _PAIR.items():
        parts = [result["classes"][c][arm] for c in CLASSES]
        for key, value in zip(_FIELDS, expected):
            require(abs(sum(p[key] for p in parts) - value) < 1e-9, "382944 " + arm + " " + key)
        require(max(p["worst_possible_loss_pp"] for p in parts) == 100, "382944 worst loss")
        for component, checks in zip(s1.SAFETY, _SAFETY[arm]):
            for key, value in zip(("drops", "loss_pp_sum", "improvements", "gain_pp_sum"), checks):
                require(abs(sum(p["safety"][component][key] for p in parts) - value) < 1e-9,
                        "382944 safety parity")


def diagnose():
    centers, arrays = ids._inputs()
    require((len(centers), len({c.prefix for c in centers}), len(arrays[1])) == ids.SIZE,
            "wrong population")
    plan = pair.prepare(centers, *arrays)
    require(sum(bool(p.donors) for p in plan) == bank.SUPPORTED, "pair support changed")
    donors, targets, nbytes, counts = bank._outcomes(centers, plan, with_risk=True)
    result = evaluate(plan, donor_metrics=lambda j, k: donors[j][k],
                      target_metrics=lambda i, k: targets[i][k])
    _audit(result)
    rules = dict(safety=list(s1.SAFETY), flag_any_lt=1, good_baseline_pdm_gte=bank.GOOD_MIN,
                 class_priority=list(CLASSES), max_good_changes=0, max_any_safety_drop=0,
                 rate="min expected count per event and target omission; raw protection",
                 risk="precision > prevalence and matched on support and every target omission",
                 danger_swap="D and second preferred; pp > 0 and matched on all and every target omission")
    return dict(schema="veto-risk-transfer-v1", a97_marker=s1.MARKER, a97_index=s1.INDEX,
                h11_marker=ids.RANK_PIN, directed_pairs=ids.SIZE[2], score_files=len(centers),
                score_bytes=nbytes, cohorts=counts, rules=rules, parity_job=382944, **result)
