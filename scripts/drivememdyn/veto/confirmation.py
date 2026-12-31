"""Veto diagnostic 4. Confirm alerts on the original pair support; never select a path."""
from dataclasses import dataclass
from fractions import Fraction

from scripts.drivememdyn.veto import risk_transfer as risk


bank, ids, pair, s1, require = risk.bank, risk.ids, risk.pair, risk.s1, risk.require
PRIMARY = ("B", "A", "E", "U_B")
DESCRIPTIVE = ("C", "B", "U_C+")
STAGES = ("A", "E", "B", "C")
ARMS = STAGES + ("U_B", "U_C+")


def _pools(plan):
    """Keep the original order in M, excluding the WHOLE first donor prefix."""
    prefixes = {p.token: p.prefix for p in plan}
    require(type(plan) is tuple and len(prefixes) == len(plan) > 0
            and all(p.first != p.second and len(set(p.donors)) == len(p.donors)
                    and all(j in prefixes and prefixes[j] != p.prefix for j in p.donors)
                    for p in plan), "invalid confirmation plan")
    return tuple(tuple(k for k in p.donors if prefixes[k] != prefixes[p.donors[0]])
                 for p in plan)


@dataclass(frozen=True)
class _Signal:
    first: frozenset
    second: tuple
    shared: tuple
    positive: int
    weights: dict


def _observe(p, pool, donor_metrics):
    if not p.donors:
        return None
    first = risk._failures(donor_metrics(p.donors[0], p.first))
    # The second is pool[0] even when it reports nothing. No need to read K outside A.
    flags = tuple(risk._failures(donor_metrics(k, p.first)) for k in pool) if first else ()
    shared = tuple(first & f for f in flags)
    positive = sum(map(bool, flags))
    a, e = int(bool(first)), int(bool(flags))
    b, c = int(bool(flags and flags[0])), int(bool(shared and shared[0]))
    ub = Fraction(positive, len(pool)) if e else 0
    uc = Fraction(sum(map(bool, shared)), positive) if b else 0
    require(c <= b <= e <= a and 0 <= ub <= e and 0 <= uc <= b, "alert nesting")
    return _Signal(first, pool[:1], shared, positive,
                   {"A": a, "E": e, "B": b, "C": c, "U_B": ub, "U_C+": uc})


@dataclass(frozen=True)
class _Row:
    prefix: str
    sources: tuple
    truth: bool
    good: bool
    first_match: bool
    weights: dict
    triple: dict


def _grade(p, signal, target_metrics):
    record = target_metrics(p.token, p.first)
    truth = risk._failures(record)
    good = bank._good(pair._unit(record["pdm_score"]))
    w = signal.weights
    # Joint event, not agreement times a marginal probability of a target match.
    matches = [bool(truth & shared) for shared in signal.shared]
    actual = int(bool(matches and matches[0]))
    triple = {"B": actual, "C": actual,
              "U_B": Fraction(sum(matches), len(matches)) if w["E"] else 0,
              "U_C+": Fraction(sum(matches), signal.positive) if w["B"] else 0}
    require(all(0 <= v <= w[k] * bool(truth) for k, v in triple.items()), "joint match")
    return _Row(p.prefix, p.donors[:1] + signal.second, bool(truth), good,
                bool(truth & signal.first), w, triple)


def _totals(rows, arm):
    n = sum(r.weights[arm] for r in rows)
    tp = sum(r.weights[arm] for r in rows if r.truth)
    high = sum(r.weights[arm] for r in rows if r.good)
    return dict(n=n, tp=tp, fp=n-tp, high=high)


def _raw(rows, positives):
    result = {k: _totals(rows, k) for k in ARMS}
    hits = result["A"]["tp"]
    for k, t in result.items():
        t.update(precision=risk._ratio(t["tp"], t["n"]), recall=risk._ratio(t["tp"], positives),
                 retained=risk._ratio(t["tp"], hits))
        if k not in ("A", "E"):
            t["triple"] = sum(r.triple[k] for r in rows)
    return result


def _compare(rows, arms):
    """Recompute the common mass and all contrasts on this exact set of targets."""
    test, *controls = arms
    totals = {k: _totals(rows, k) for k in arms}
    mass = {k: t["n"] for k, t in totals.items()}
    m = min(mass.values())
    variable = sum(0 < r.weights[arms[-1]] < 1 for r in rows)
    # Equal normalized weight vectors, not merely equal precision.
    same = [x + "=" + y for i, x in enumerate(arms) for y in arms[i+1:]
            if mass[x] and mass[y] and all(r.weights[x] * mass[y] == r.weights[y] * mass[x]
                                           for r in rows)]
    equal, gaps = {}, {}
    if m:
        for k, t in totals.items():
            rate = Fraction(m, mass[k])
            equal[k] = dict(tp=rate*t["tp"], high=rate*t["high"])
        for k in controls:
            gaps[k] = {f: equal[test][f] - equal[k][f] for f in ("tp", "high")}
    if not m:
        status = "empty"
    elif test == "C":
        status = "descriptive"
    elif totals["E"]["tp"] in (0, mass["E"]):
        status = "constant_E"
    elif not variable:
        status = "no_donor_contrast"
    elif all(g["tp"] > 0 for g in gaps.values()):
        status = "positive"
    else:
        status = "not_superior"
    return dict(m=m, mass=mass, variable=variable, same=same, equal=equal, gaps=gaps, status=status)


def _sensitivity(groups, alerts):
    result = {}
    for prefix, group in groups.items():
        rows = [r for r in group if r is not None]
        # Never change assignments, including when a donor belongs to the omitted prefix.
        rest = [r for r in alerts if r.prefix != prefix]
        result[prefix] = dict(centers=len(group), supported=len(rows),
                              target_flags=sum(r.truth for r in rows),
                              variable=sum(0 < r.weights["U_B"] < 1 for r in rows),
                              raw={k: _totals(rows, k) for k in PRIMARY},
                              omit_B=_compare(rest, PRIMARY))
    return result


def _concentration(rows, prefixes):
    """Descending multiplicities: the combined counts also detect reuse across roles."""
    def counts(keys):
        freq = {}
        for key in keys:
            freq[key] = freq.get(key, 0) + 1
        return sorted(freq.values(), reverse=True)

    donors = [r.sources for r in rows]
    return dict(target_groups=counts(r.prefix for r in rows),
                first=counts(j for j, k in donors), second=counts(k for j, k in donors),
                first_groups=counts(prefixes[j] for j, k in donors),
                second_groups=counts(prefixes[k] for j, k in donors),
                both_roles=counts(d for jk in donors for d in jk),
                donor_groups=counts(prefixes[d] for jk in donors for d in jk),
                pairs=counts(donors))


def _decision(raw, full, groups):
    status = full["status"]
    if status == "positive":
        stable = all(g["omit_B"]["status"] == "positive" for g in groups.values())
        status = "stable_positive" if stable else "fragile"
    protected = raw["B"]["high"] == 0
    return dict(primary=status, stop_no_tp=raw["B"]["tp"] == 0, zero_high=protected,
                E_has_high=raw["E"]["high"] > 0, uniform_has_high=raw["U_B"]["high"] > 0,
                discuss_next_check=status == "stable_positive" and protected)


def _numbers(obj):
    # Round only the final report, never the strict decisions or their differences.
    if isinstance(obj, dict):
        return {k: _numbers(v) for k, v in obj.items()}
    return risk._number(obj) if isinstance(obj, Fraction) else obj


def evaluate(plan, *, donor_metrics, target_metrics):
    pools = _pools(plan)
    signals = [_observe(p, pool, donor_metrics) for p, pool in zip(plan, pools)]
    groups, rows = {}, []
    for p, signal in zip(plan, signals):
        row = _grade(p, signal, target_metrics) if signal is not None else None
        groups.setdefault(p.prefix, []).append(row)
        if row is not None:
            rows.append(row)
    positives = sum(r.truth for r in rows)
    alerts = [r for r in rows if r.weights["A"]]
    confirmed = [r for r in alerts if r.weights["B"]]
    prefixes = {p.token: p.prefix for p in plan}
    raw = _raw(alerts, positives)
    losses = {x + "-" + y: {f: raw[x][f] - raw[y][f] for f in ("n", "tp", "fp", "high")}
              for x, y in zip(STAGES, STAGES[1:])}
    primary = _compare(alerts, PRIMARY)
    sensitivity = _sensitivity(groups, alerts)
    return _numbers(dict(
        centers=len(plan), supported=len(rows), good_supported=sum(r.good for r in rows),
        target_flags=positives, target_high_overlap=sum(r.truth and r.good for r in rows),
        first_component_hits=sum(r.first_match for r in rows), raw=raw, losses=losses,
        primary=primary, descriptive=_compare(confirmed, DESCRIPTIVE),
        concentration=dict(B=_concentration(confirmed, prefixes),
                           B_tp=_concentration([r for r in confirmed if r.truth], prefixes)),
        by_prefix=sensitivity, decision=_decision(raw, primary, sensitivity)))


def _audit(t):
    a = t["raw"]["A"]
    require((t["centers"], len(t["by_prefix"]), t["supported"], t["good_supported"],
             t["target_flags"], t["target_high_overlap"], a["n"], a["tp"],
             t["first_component_hits"]) == (1180, 29, 551, 378, 25, 0, 30, 5, 3)
            and a["high"] >= 3, "382957 parity")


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
                 second="first compatible outside first donor prefix; no flag search",
                 primary="B > A,E,U_B in TP at equal mass; all and every target omission; raw H=0",
                 descriptive="C vs B,U_C+ on B only")
    return dict(schema="veto-confirmation-v1", a97_marker=s1.MARKER, a97_index=s1.INDEX,
                h11_marker=ids.RANK_PIN, directed_pairs=ids.SIZE[2], score_files=len(centers),
                score_bytes=nbytes, cohorts=counts, rules=rules, parity_job=382957, **result)
