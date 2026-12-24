"""Descriptive R1/R2 on already authenticated H1.3a records. No file or model access."""
import math


REPEATS = tuple("Drel%d" % i for i in range(5))
MODELS = ("Crel", "Acompact") + REPEATS
MIXES = ("0.5", "0.75")


def populations(records):
    """Validate identities across populations; never substitute full scores for without_sg."""
    groups = {"full": {}, "without_sg": {}}
    for r in records:
        group = groups[r["population"]]
        token = r["token"]
        if token in group or not all(isinstance(r[k], str) and r[k] for k in ("token", "prefix", "map")):
            raise ValueError("Invalid or duplicate OOF identity")
        if not all(math.isfinite(r[k]) for k in ("R256_pp", "baseline_pp")) or r["y"] != int(r["R256_pp"] > 20):
            raise ValueError("Invalid evaluation labels")
        scores = r["scores"]
        if set(scores) != set(MIXES) or any(
                set(mode) != set(MODELS) or not all(type(v) in (float, int) and 0 <= v <= 1
                                                    for v in mode.values()) for mode in scores.values()):
            raise ValueError("Incomplete or invalid probabilities")
        if scores["0.5"]["Acompact"] != scores["0.75"]["Acompact"]:
            raise ValueError("Acompact mixture mismatch")
        group[token] = r
    fields = ("prefix", "map", "command", "y", "R256_pp", "baseline_pp")
    aligned = {p: {t: tuple(r[k] for k in fields) for t, r in group.items()
                   if p != "full" or r["map"] != "sg-one-north"} for p, group in groups.items()}
    if not aligned["full"] or aligned["full"] != aligned["without_sg"]:
        raise ValueError("Population alignment mismatch")
    return {p: list(group.values()) for p, group in groups.items()}


def ap(order, rows, mix, model):
    """Non-interpolated average precision. A tie contributes at its final precision."""
    hits = pending = 0
    total = 0.0
    for n, i in enumerate(order, 1):
        hits += rows[i]["y"]
        pending += rows[i]["y"]
        if n == len(order) or rows[i]["scores"][mix][model] != rows[order[n]]["scores"][mix][model]:
            total += pending * hits / n
            pending = 0
    return total / hits if hits else None


def ap_summary(rows, orders, mix, excluded=None):
    values = {m: ap([i for i in order if rows[i]["prefix"] != excluded], rows, mix, m)
              for m, order in orders.items()}
    if values["Crel"] is None:
        return None
    values["Drel_mean"] = sum(values[m] for m in REPEATS) / len(REPEATS)
    return values


def partition(rows, selected, control):
    """Eight disjoint Crel/Acompact/Drel_i cells. Slice pooled selections, never re-rank."""
    cells = {"all": {}, "prefix": {}, "map": {}}
    for i, row in enumerate(rows):
        key = "".join("1" if i in selected[m] else "0" for m in ("Crel", "Acompact", control))
        for field in cells:
            group = "all" if field == "all" else row[field]
            counts = cells[field].setdefault(group, {}).setdefault(
                key, dict(n=0, large=0, large_pp=0.0, good=0))
            counts["n"] += 1
            counts["large"] += row["y"]
            counts["large_pp"] += row["R256_pp"] if row["y"] else 0
            counts["good"] += int(row["baseline_pp"] >= 95)
    return cells


def analyze(rows, mix, reference):
    """One validated population/mixture. Require parity with its pinned report result."""
    orders = {m: sorted(range(len(rows)), key=lambda i: (-rows[i]["scores"][mix][m], rows[i]["token"]))
              for m in MODELS}
    point = ap_summary(rows, orders, mix)
    if point is None or any(not math.isclose(point[m], reference["models"][m]["AP"],
                                            rel_tol=0, abs_tol=1e-12) for m in MODELS):
        raise ValueError("AP mismatch or undefined")
    result = {"AP": point, "AP_excluding_prefix": {
        p: ap_summary(rows, orders, mix, p) for p in sorted({r["prefix"] for r in rows})}, "budgets": {}}
    budgets = {"top%dpct" % pct: (len(rows)*pct + 99)//100 for pct in (5, 10, 20)}
    if rows[0]["population"] == "full":
        budgets["top208"] = min(208, len(rows))
    for name, k in budgets.items():
        selected = {m: set(order[:k]) for m, order in orders.items()}
        for m, indices in selected.items():
            ref = reference["budgets"][m][name]
            large = [rows[i] for i in indices if rows[i]["y"]]
            boundary = rows[orders[m][k-1]]["scores"][mix][m]
            tied = {i for i in orders[m] if rows[i]["scores"][mix][m] == boundary}
            if (ref["k"] != k or ref["boundary_score"] != boundary
                    or ref["boundary_tie_n"] != len(tied)
                    or ref["boundary_tie_selected"] != len(indices & tied)
                    or ref["cohorts"]["R256_gt20"]["selected"] != len(large)
                    or ref["cohorts"]["baseline_ge95"]["selected"] !=
                    sum(rows[i]["baseline_pp"] >= 95 for i in indices)
                    or not math.isclose(ref["captured_large_regret_pp"],
                                        math.fsum(r["R256_pp"] for r in large), rel_tol=1e-12)):
                raise ValueError("Budget mismatch: %s/%s" % (m, name))
        result["budgets"][name] = {m: partition(rows, selected, m) for m in REPEATS}
    return result
