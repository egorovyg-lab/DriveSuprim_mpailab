"""H1.3a fixed pooled-OOF comparisons; no refit or operating-point selection."""
import html
import math

import numpy as np

import cpu_h12 as h
import h12_metrics as m

c = h.c
CONTRASTS = (("Crel", "C"), ("Crel", "B"), ("Crel", "Drel_mean"),
             ("Acompact", "A"), ("Crel", "Acompact"))


def budgets(rows, scores, population):
    """Exact k, descending risk then token ascending; ties NEVER expand the budget."""
    tokens = np.array([row["token"] for row in rows])
    order = np.lexsort((tokens, -scores))
    choices = [("top5pct", int(math.ceil(len(rows)*.05))),
               ("top10pct", int(math.ceil(len(rows)*.10))),
               ("top20pct", int(math.ceil(len(rows)*.20)))]
    if population == "full":
        choices.append(("top208", min(208, len(rows))))
    large = c.cohort_mask(rows, "R256_gt20")
    regret = np.array([row["R256_pp"] for row in rows], dtype=float)
    result = {}
    for name, k in choices:
        selected = np.zeros(len(rows), dtype=bool)
        selected[order[:k]] = True
        captured = float(regret[selected & large].sum())
        boundary = float(scores[order[k-1]])
        result[name] = dict(n=len(rows), k=k, alert_fraction=k/len(rows),
            boundary_score=boundary, boundary_tie_n=int((scores == boundary).sum()),
            boundary_tie_selected=int((selected & (scores == boundary)).sum()),
            captured_large_regret_pp=captured, total_large_regret_pp=float(regret[large].sum()),
            captured_large_regret_fraction=c.ratio(captured, float(regret[large].sum())),
            missed_large_regret_pp=float(regret[large].sum())-captured,
            captured_all_regret_pp=float(regret[selected].sum()), cohorts={})
        for cohort in c.COHORTS:
            mask = c.cohort_mask(rows, cohort)
            hit, denominator = int((mask & selected).sum()), int(mask.sum())
            tp = int((mask & selected & large).sum())
            result[name]["cohorts"][cohort] = dict(n=denominator, selected=hit,
                selected_fraction=c.ratio(hit, denominator), true_positive=tp,
                positives=int((mask & large).sum()), precision=c.ratio(tp, hit))
    return result


def evaluate(rows, predictions, support, population, draws=2000):
    diag = {key: m.diagnostics(rows, score, support=support[key])
            for key, score in predictions.items()}
    weights = m.prefix_draws(rows, draws)
    boot = {key: m.bootstrap_values(rows, score, weights) for key, score in predictions.items()}
    point = {key: m.point_values(value) for key, value in diag.items()}
    top = {key: budgets(rows, score, population) for key, score in predictions.items()}
    means = {}
    for family in ("D", "Drel"):
        keys = sorted(k for k in predictions if k.startswith(family) and k[len(family):].isdigit())
        h.require(bool(keys), "Missing shuffled repeats")
        name = family + "_mean"
        boot[name] = {metric: np.mean([boot[key][metric] for key in keys], axis=0)
                      for metric in boot[keys[0]]}
        point[name] = {metric: float(np.mean([point[key][metric] for key in keys]))
            if all(point[key][metric] is not None for key in keys) else None
            for metric in point[keys[0]]}
        means[name] = dict(metrics=point[name], repeats=keys, budgets={})
        for budget in top[keys[0]]:
            means[name]["budgets"][budget] = {
                metric: float(np.mean([top[key][budget][metric] for key in keys]))
                if all(top[key][budget][metric] is not None for key in keys) else None
                for metric in ("captured_large_regret_pp", "captured_large_regret_fraction",
                               "missed_large_regret_pp")}
            means[name]["budgets"][budget]["cohorts"] = {cohort: dict(
                n=top[keys[0]][budget]["cohorts"][cohort]["n"],
                selected_mean=float(np.mean([top[key][budget]["cohorts"][cohort]["selected"]
                                             for key in keys]))) for cohort in c.COHORTS}
    uncertainty = {key: m.intervals(values, point[key]) for key, values in boot.items()}
    contrasts = {}
    for left, right in CONTRASTS:
        values = {metric: boot[left][metric]-boot[right][metric] for metric in boot[left]}
        points = {metric: point[left][metric]-point[right][metric]
                  if point[left][metric] is not None and point[right][metric] is not None else None
                  for metric in point[left]}
        contrasts[left+"-minus-"+right] = m.intervals(values, points)
    return dict(models=diag, uncertainty=uncertainty, paired=contrasts, budgets=top,
        shuffled_mean_metrics=means, bootstrap=dict(seed=42, draws=draws, unit="whole prefix",
            paired=True, refit=False, conditional_on_fitted_OOF=True),
        budget_policy="pooled population OOF; ceil(fraction*N), exact k; descending score, "
            "token ascending ties; full-only 208; descriptive, NOT a working threshold; no budget CI")


def summary(report):
    lines = ["H1.3a CPU; bank-only pooled OOF; no intervention or practical-success claim",
             "Primary: full Crel-C AP (both predeclared mixtures); no mixture selection",
             "Drel_mean: mean of separate metrics, NOT averaged probabilities",
             "Budgets descriptive exact-k, token ascending ties; .5 not a working point"]
    for key, result in report["results"].items():
        lines.append(key + " | model | AP [95% CI] | top10% large/n;good/n | captured large R pp/fraction")
        for model, diag in result["models"].items():
            top = result["budgets"][model]["top10pct"]
            large, good = (top["cohorts"][name] for name in ("R256_gt20", "baseline_ge95"))
            lines.append("%s | %s %s | %d/%d;%d/%d | %.3f/%s" %
                (model, m.display_number(diag["AP"]),
                 result["uncertainty"][model]["AP"]["percentile_95"],
                 large["selected"], large["n"], good["selected"], good["n"],
                 top["captured_large_regret_pp"],
                 m.display_number(top["captured_large_regret_fraction"])))
        for contrast, values in result["paired"].items():
            lines.append("PAIRED %s AP %s" % (contrast, values["AP"]))
    return "\n".join(lines)+"\n"


def render(report):
    # Preserve the accepted H1.2 PR, .5 diagnostics and paired interval renderer.
    base = m.render(report).replace("H1.2", "H1.3a")
    base = base.replace("D: среднее метрик 5 отдельных fits, не ensemble.",
                        "D и Drel: раздельные средние метрик 5 fits, не ensemble.")
    lines = base.splitlines()
    for i, line in enumerate(lines):
        for model, color in (("Acompact", "#a93300"), ("Crel", "#bb0088")):
            if "<polyline " in line and ">"+model+"</text>" in line:
                lines[i] = line.replace("#bbbbbb", color)
    base = "\n".join(lines)
    parts = ["<h2>Описательные бюджеты по pooled OOF (не рабочий порог)</h2>",
             "<p>k=ceil(fraction×N), ровно k; риск по убыванию, token по возрастанию "
             "при ties. 208 только full. Срезы: фактические знаменатели каждой популяции; "
             "охваченный R — сумма R&gt;20 в п.п., не выигрыш PDM. Здесь нет CI.</p>"]
    for key, result in report["results"].items():
        parts.append("<h3>"+html.escape(key)+"</h3><table><tr><th>Модель/бюджет</th>"
            "<th>k/N; boundary tie chosen/total</th><th>R&gt;20; &lt;50; =0; 0→100; ≥95: selected/n</th>"
            "<th>Охвачено большого R, п.п. / доля</th></tr>")
        for model, choices in result["budgets"].items():
            for budget, item in choices.items():
                slices = " · ".join("%d/%d" % (item["cohorts"][co]["selected"],
                    item["cohorts"][co]["n"]) for co in c.COHORTS[1:])
                parts.append("<tr><td>%s/%s</td><td>%d/%d; %d/%d</td><td>%s</td>"
                    "<td>%.3f / %s</td></tr>" % (html.escape(model), budget, item["k"], item["n"],
                    item["boundary_tie_selected"], item["boundary_tie_n"], slices,
                    item["captured_large_regret_pp"],
                    m.display_number(item["captured_large_regret_fraction"])))
        parts.append("</table><h4>Средние метрик shuffled repeats (не ансамбль)</h4><pre>"+
            html.escape(c.json.dumps(result["shuffled_mean_metrics"], ensure_ascii=False, indent=2))+
            "</pre>")
    return base.replace("<h2>Provenance / protocol</h2>",
                        "\n".join(parts)+"<h2>Provenance / protocol</h2>")
