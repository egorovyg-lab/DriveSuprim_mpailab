"""Paired T5 evaluation of fixed sealed rankings; no outcome I/O at import."""
import math
import random

import numpy as np

from t5_sources import check

MODES = ("Current", "Distant", "Recent")
CONTRASTS = (("Recent", "Current"), ("Distant", "Current"))


def sign(value):
    return "+" if value > 0 else ("-" if value < 0 else "0")


def concordances(rows, scores):
    """One common conditional pair population; no standalone Recent bootstrap."""
    check(set(scores) == set(MODES) and all(len(v) == len(rows) for v in scores.values())
          and all(np.isfinite(v).all() for v in scores.values()), "S5 alignment/finite")
    cells = {}
    prefixes = sorted({r["prefix"] for r in rows})
    totals = {m: {g: [0, 0, 0] for g in prefixes} for m in MODES}
    transitions = {a + "-" + b: [[0]*3 for _ in range(3)] for a, b in CONTRASTS}
    mixed = positives = negatives = 0
    for i, row in enumerate(rows):
        check(type(row["y"]) is int and row["y"] in (0, 1)
              and all(isinstance(row[k], str) and row[k] for k in ("prefix", "map", "command")),
              "S5 metadata")
        cells.setdefault(tuple(row[k] for k in ("prefix", "map", "command")), ([], []))[row["y"]].append(i)
    for (g, _, _), (neg, pos) in cells.items():
        if not neg or not pos:
            continue
        mixed += 1
        positives += len(pos)
        negatives += len(neg)
        for i in pos:
            for j in neg:
                outcome = {}
                for m in MODES:
                    a, b = scores[m][i], scores[m][j]
                    # State 0=loss, 1=tie, 2=win. Half-credit ties.
                    state = 2 if a < b else (1 if a == b else 0)
                    outcome[m] = state
                    totals[m][g][0] += int(state == 2)
                    totals[m][g][1] += int(state == 1)
                    totals[m][g][2] += 1
                for a, b in CONTRASTS:
                    transitions[a + "-" + b][outcome[b]][outcome[a]] += 1
    metrics, rates = {}, {}
    for m in MODES:
        rates[m] = {g: (w + .5*t)/n for g, (w, t, n) in totals[m].items() if n}
        check(len(rates[m]) >= 2, "S5 informative prefixes")
        wins, ties, pairs = map(sum, zip(*totals[m].values()))
        metrics[m] = dict(cells=len(cells), mixed=mixed, positives=positives, negatives=negatives,
                          prefixes=len(prefixes), informative=len(rates[m]), pairs=pairs,
                          wins=wins, ties=ties, pair_mean=(wins+.5*ties)/pairs,
                          prefix_mean=sum(rates[m].values())/len(rates[m]),
                          per_prefix={g: dict(wins=w, ties=t, pairs=n)
                                      for g, (w, t, n) in totals[m].items()})
    return metrics, rates, transitions


def any_groups(rows, hits):
    check(set(hits) == {"Current", "Distant"} and
          all(len(v) == len(rows) and all(type(x) is bool for x in v) for v in hits.values()),
          "Any hits shape")
    result = {}
    for name in ("large", "baseline_ge95"):
        counts = {}
        for i, row in enumerate(rows):
            check(math.isfinite(row["baseline_pp"]), "baseline finite")
            if not (row["y"] == 1 if name == "large" else row["baseline_pp"] >= 95):
                continue
            g = row["prefix"]
            cell = counts.setdefault(g, [0, 0, 0, 0])
            cell[int(hits["Current"][i])*2 + int(hits["Distant"][i])] += 1
        n00, n01, n10, n11 = map(sum, zip(*counts.values())) if counts else (0, 0, 0, 0)
        n = n00+n01+n10+n11
        check(n > 0, "empty Any cohort")
        result[name] = dict(N=n, prefixes=len(counts), n00=n00, n01=n01, n10=n10, n11=n11,
                            Current=(n10+n11)/n, Distant=(n01+n11)/n,
                            delta=(n01-n10)/n, counts=counts)
    return result


def interval(draws, estimate, numerators, denominators, *, require_all=False):
    """Inputs keyed by represented prefix. All 69 draws shared by caller."""
    values, empty = [], 0
    for sample in draws:
        den = sum(denominators.get(g, 0) for g in sample)
        if den:
            values.append(sum(numerators.get(g, 0) for g in sample)/den)
        else:
            empty += 1
    check(not require_all or len(values) == 2000, "S5 bootstrap must be 2000/2000")
    eligible = len(denominators) >= 2 and len(values) >= 1900
    ci = np.percentile(values, [2.5, 97.5]).tolist() if eligible else None
    num, den = sum(numerators.values()), sum(denominators.values())
    leave = [(num-numerators[g])/(den-denominators[g])
             for g in denominators if den-denominators[g] > 0]
    return dict(delta=estimate, ci95=ci, valid=len(values), empty=empty,
                represented_prefixes=len(denominators), inferential=eligible,
                leave_one_range=[min(leave), max(leave)] if leave else None,
                decision=("increase" if ci[0] > 0 else
                          ("decrease" if ci[1] < 0 else "not_established")) if ci else "descriptive_only")


def recent_parity(actual, recent_report):
    """Control only: accepted standalone intervals are copied, not recomputed."""
    accepted = recent_report["metrics"]["50"]
    fields = ("cells", "mixed", "positives", "negatives", "prefixes", "informative", "pairs")
    check(actual["wins"] == 1023 and actual["ties"] == 0
          and round(100*actual["prefix_mean"], 4) == 65.3573, "Recent published parity")
    for k in fields + ("wins", "ties"):
        check(actual[k] == accepted[k], "Recent count parity " + k)
    for k in ("pair_mean", "prefix_mean"):
        check(abs(actual[k]-accepted[k]) <= 1e-12, "Recent numeric parity " + k)
    check(accepted["valid"] == 2000 and accepted["empty"] == 0, "Recent valid parity")
    actual["accepted_ci95"] = accepted["ci95"]
    actual["accepted_leave_one_range"] = accepted["leave_one_range"]


def evaluate(rows, scores, hits, recent_report=None, production=True):
    prefixes = sorted({r["prefix"] for r in rows})
    metrics, rates, transitions = concordances(rows, scores)
    any_result = any_groups(rows, hits)
    if production:
        check(len(rows) == 1847 and len(prefixes) == 69 and sum(r["y"] for r in rows) == 99
              and len({r["prefix"] for r in rows if r["y"]}) == 40, "new outcome counts")
        expected = [175, 55, 97, 708, 69, 39, 1795]
        fields = ("cells", "mixed", "positives", "negatives", "prefixes", "informative", "pairs")
        check(all([metrics[m][k] for k in fields] == expected for m in MODES), "S5 denominators")
        check(any_result["large"]["N"] == 99 and any_result["baseline_ge95"]["N"] == 1180,
              "Any denominators")
        check(recent_report is not None, "Recent accepted report required")
        recent_parity(metrics["Recent"], recent_report)
    rng = random.Random(42)
    draws = [rng.choices(prefixes, k=len(prefixes)) for _ in range(2000)]
    contrasts = {}
    for a, b in CONTRASTS:
        delta = {g: rates[a][g]-rates[b][g] for g in rates[a]}
        estimate = sum(delta.values())/len(delta)
        item = interval(draws, estimate, delta, dict.fromkeys(delta, 1), require_all=production)
        item.update(pair_mean_delta=metrics[a]["pair_mean"]-metrics[b]["pair_mean"],
                    prefix_signs={s: sum(sign(v) == s for v in delta.values()) for s in ("+", "0", "-")},
                    transitions=transitions[a + "-" + b],
                    transition_axes="rows Current loss/tie/win; columns alternative loss/tie/win",
                    per_prefix_delta=delta)
        if a == "Recent":
            item["decision"] = {"increase": "Recent", "decrease": "Current"}.get(
                item["decision"], item["decision"])
        contrasts[a + "-" + b] = item
    for group in any_result.values():
        counts = group["counts"]
        uncertainty = interval(draws, group["delta"],
                               {g: c[1]-c[2] for g, c in counts.items()},
                               {g: sum(c) for g, c in counts.items()})
        group.update(uncertainty)
    large, high = any_result["large"], any_result["baseline_ge95"]
    supported = large["decision"] == "increase"
    tradeoff = ("increased_high_baseline_signals" if high["decision"] == "increase" else
                ("price_unknown" if high["decision"] in ("not_established", "descriptive_only")
                 else "high_baseline_signals_decreased"))
    return dict(primary="Recent-Current", s5=metrics, contrasts=contrasts, any_top5=any_result,
                distant_large_advantage=supported, high_baseline_tradeoff=tradeoff,
                coverage=dict(top5=[len(rows), len(rows)],
                              mixed=[metrics["Current"]["positives"]+metrics["Current"]["negatives"], len(rows)],
                              informative_prefixes=[metrics["Current"]["informative"], len(prefixes)]),
                bootstrap=dict(seed=42, draws=2000, k=len(prefixes), shared=True,
                               unit="whole prefix; multiplicities retained"),
                limitations=["Fixed old donors; no bank-refitting uncertainty.",
                             "Prefixes not proven independent physical trips; not causal or gain.",
                             "Secondary intervals descriptive; no familywise guarantee.",
                             "No inference for uninformative S5 prefixes; local PDM, not EPDMS.",
                             "High-baseline signals are not measured harm; no safety claim."])


def summary(result):
    def uncertainty(item):
        return "NA" if item["ci95"] is None else "%.3f..%.3f" % tuple(100*x for x in item["ci95"])
    lines = ["S5 | wins/ties/pairs | informative/all prefixes | prefix % | pair %",
             *["%s | %d/%d/%d | %d/%d | %.4f | %.4f" %
               (m, r["wins"], r["ties"], r["pairs"], r["informative"], r["prefixes"],
                100*r["prefix_mean"], 100*r["pair_mean"]) for m, r in result["s5"].items()],
             "Paired contrast | delta pp | CI95 pp | valid/2000 | decision"]
    for name, item in result["contrasts"].items():
        lines.append("%s | %.4f | %s | %d/2000 | %s" %
                     (name, 100*item["delta"], uncertainty(item), item["valid"], item["decision"]))
    lines.append("Any Distant-Current | N/prefixes | Current/Distant % | 00/01/10/11 | delta pp | CI95 pp | valid")
    for name, item in result["any_top5"].items():
        lines.append("%s | %d/%d | %.4f/%.4f | %d/%d/%d/%d | %.4f | %s | %d/2000" %
                     (name, item["N"], item["prefixes"], 100*item["Current"], 100*item["Distant"],
                      item["n00"], item["n01"], item["n10"], item["n11"],
                      100*item["delta"], uncertainty(item), item["valid"]))
    lines += ["Fixed donors; secondary descriptive; local PDM; not causality/gain/safety.",
              "Distant large advantage=%s; high-baseline=%s" %
              (result["distant_large_advantage"], result["high_baseline_tradeoff"])]
    return "\n".join(lines) + "\n"
