"""Within-map AP and symmetric decomposition of pooled v1 hits. No fitting."""
import json
import math
import sys
from pathlib import Path

import paired_oof as p
from v1 import check, validated


C = "Crel"
CONTROLS = ("B", "Acompact") + p.REPEATS


def orders(rows, mix):
    return {m: sorted(range(len(rows)), key=lambda i: (-rows[i]["scores"][mix][m], rows[i]["token"]))
            for m in (C,) + CONTROLS}


def split_hits(rows, left, right, k):
    """Return local counts and both cross-budget hit counts, in C vs X orientation."""
    check(0 < k <= len(rows), "invalid budget")
    result = {}
    for city in sorted({r["map"] for r in rows}):
        a, b = ([rows[i]["y"] for i in order if rows[i]["map"] == city] for order in (left, right))
        c, x = (sum(rows[i]["map"] == city for i in order[:k]) for order in (left, right))
        cc, cx, xc, xx = sum(a[:c]), sum(a[:x]), sum(b[:c]), sum(b[:x])
        rank = (cc - xc + cx - xx) / 2
        quota = (cc - cx + xc - xx) / 2
        result[city] = dict(c=c, x=x, cc=cc, cx=cx, xc=xc, xx=xx, rank=rank, quota=quota)
    total = {field: sum(d[field] for d in result.values()) for field in next(iter(result.values()))}
    check(total["c"] == total["x"] == k and total["cc"] - total["xx"] == total["rank"] + total["quota"]
          and [total["cc"], total["xx"]] == [sum(rows[i]["y"] for i in o[:k]) for o in (left, right)],
          "pooled parity")
    return dict(total=total, maps=result)


def local_ap(rows, mix, order):
    output = {}
    for city in sorted({r["map"] for r in rows}):
        local = {m: [i for i in o if rows[i]["map"] == city] for m, o in order.items()}
        prefixes = sorted({rows[i]["prefix"] for i in local[C]})
        output[city] = dict(n=len(local[C]), positives=sum(rows[i]["y"] for i in local[C]),
                            AP=p.ap_summary(rows, local, mix),
                            exclusions={g: p.ap_summary(rows, local, mix, g) for g in prefixes})
    return output


def macro(cities, excluded=None):
    estimates = [d["exclusions"].get(excluded, d["AP"]) for d in cities.values()]
    if any(v is None for v in estimates):
        return None
    return {m: sum(v[m] for v in estimates)/len(estimates) for m in estimates[0]}


def with_b(records, legacy, mix):
    rows = []
    for r in records:
        score = legacy[r["population"], r["token"]]["scores"][mix]["B"]
        check(0 <= score <= 1, "B probability")
        rows.append(dict(r, scores={mix: dict(r["scores"][mix], B=score)}))
    return rows


def analyze(parent):
    base, prior, groups, report = validated(parent)
    legacy = {(r["population"], r["token"]): r for r in prior}
    out = {}
    for pop, records in groups.items():
        for mix in p.MIXES:
            key = pop + "/visual" + mix
            ref = report["results"][key]
            rows = with_b(records, legacy, mix)
            order = orders(rows, mix)
            point = p.ap_summary(rows, order, mix)
            ci = ref["paired"]["Crel-minus-B"]["AP"]
            check(math.isclose(point["B"], ref["models"]["B"]["AP"], abs_tol=1e-12)
                  and math.isclose(point[C] - point["B"], ci["estimate"], abs_tol=1e-12)
                  and ci["valid"] + ci["empty"] == 2000, "B AP")
            cities = local_ap(rows, mix, order)
            budgets = {}
            for name in base[key]["budgets"]:
                k = ref["budgets"][C][name]["k"]
                boundary = ref["budgets"]["B"][name]
                scores = [rows[i]["scores"][mix]["B"] for i in order["B"]]
                edge = scores[k-1]
                check(edge == boundary["boundary_score"] and scores.count(edge) == boundary["boundary_tie_n"]
                      and scores[:k].count(edge) == boundary["boundary_tie_selected"], "B boundary")
                parts = {m: split_hits(rows, order[C], order[m], k) for m in CONTROLS}
                for m, part in parts.items():
                    for field, model in (("cc", C), ("xx", m)):
                        b = ref["budgets"][model][name]
                        check(b["k"] == k and part["total"][field] == b["cohorts"]["R256_gt20"]["selected"],
                              "H1.3a budget parity")
                budgets[name] = parts
            out[key] = dict(AP=point, B_CI=ci, maps=cities, macro=macro(cities),
                            exclusions={g: macro(cities, g) for g in sorted({r["prefix"] for r in rows})},
                            budgets=budgets)
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), allow_nan=False))
