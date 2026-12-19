"""Fixed-OOF diagnostics and paired prefix bootstrap; no threshold selection."""
import html
import random

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

import cpu_pilot as c


def diagnostics(rows, scores, threshold=.5, support=None):
    scores = np.asarray(scores)
    c.require(scores.shape == (len(rows),) and np.isfinite(scores).all()
              and ((scores >= 0) & (scores <= 1)).all(), "Invalid OOF scores")
    y = c.cohort_mask(rows, "R256_gt20")
    positive = int(y.sum())
    precision, recall, thresholds = precision_recall_curve(y, scores) if positive else (
        np.array([0., 1.]), np.array([1., 0.]), np.array([0.]))
    result = dict(AP=float(average_precision_score(y, scores)) if positive else None,
                  prevalence=c.ratio(positive, len(rows)), n=len(rows),
                  PR=dict(precision=precision.tolist(), recall=recall.tolist(),
                          thresholds=thresholds.tolist()), diagnostic_threshold=threshold)
    for cohort in c.COHORTS:
        mask = c.cohort_mask(rows, cohort)
        alarm = scores >= threshold
        n, tp = int(mask.sum()), int((mask & alarm & y).sum())
        alerts, pos = int((mask & alarm).sum()), int((mask & y).sum())
        good = mask & c.cohort_mask(rows, "baseline_ge95")
        result[cohort] = dict(n=n, covered=n, coverage=c.ratio(n, n),
            positives=pos, true_positive=tp, alerts=alerts, recall=c.ratio(tp, pos),
            precision=c.ratio(tp, alerts), good_alerts=int((good & alarm).sum()),
            good_denominator=int(good.sum()), good_alert_fraction=c.ratio(int((good & alarm).sum()),
                                                                         int(good.sum())),
            missed_regret_pp=sum(r["R256_pp"] for i, r in enumerate(rows)
                                 if mask[i] and y[i] and not alarm[i]))
        if support is not None:
            count = int((mask & (support > 0)).sum())
            result[cohort].update(retrieval_covered=count, retrieval_coverage=c.ratio(count, n),
                                 full_top5=int((mask & (support == 5)).sum()))
    # Full curve with all cohort diagnostics, computed cumulatively (no O(N^2)).
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
    curve = dict(thresholds=scores[order][ends].tolist(), cohorts={})
    for cohort in c.COHORTS:
        mask = c.cohort_mask(rows, cohort)
        good = mask & c.cohort_mask(rows, "baseline_ge95")
        regret = np.array([r["R256_pp"] for r in rows]) * mask * y
        tp = np.cumsum((mask & y)[order])[ends]
        alerts = np.cumsum(mask[order])[ends]
        ga = np.cumsum(good[order])[ends]
        got_r = np.cumsum(regret[order])[ends]
        curve["cohorts"][cohort] = dict(n=int(mask.sum()), positives=int((mask & y).sum()),
            good_denominator=int(good.sum()), true_positive=tp.tolist(), alerts=alerts.tolist(),
            good_alerts=ga.tolist(), missed_regret_pp=(regret.sum()-got_r).tolist(),
            covered=int(mask.sum()))
    result["threshold_curve"] = curve
    return result


def prefix_draws(rows, draws=2000):
    groups = sorted({r["session_id"] for r in rows})
    ids = {g: j for j, g in enumerate(groups)}
    gi = np.array([ids[r["session_id"]] for r in rows], dtype=int)
    counts = np.zeros((draws, len(groups)), dtype=float)
    rng = random.Random(42)
    for b in range(draws):
        for g in rng.choices(range(len(groups)), k=len(groups)):
            counts[b, g] += 1
    return counts[:, gi]


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b != 0)


def bootstrap_values(rows, scores, sample_weights):
    """Vectorized AP with ties; same prefix draws for all paired models."""
    y = c.cohort_mask(rows, "R256_gt20")
    alarm = scores >= .5
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
    # Bounded batches avoid several full [2000,1180] temporaries at once.
    aps = []
    for start in range(0, len(sample_weights), 128):
        w = sample_weights[start:start+128, order]
        tp = np.cumsum(w * y[order], axis=1)[:, ends]
        den = np.cumsum(w, axis=1)[:, ends]
        inc = np.diff(np.column_stack((np.zeros(len(w)), tp)), axis=1)
        precision = np.divide(tp, den, out=np.zeros_like(tp), where=den != 0)
        aps.append(divide((precision * inc).sum(axis=1), tp[:, -1]))
    values = {"AP": np.concatenate(aps)}
    for cohort in c.COHORTS:
        m = c.cohort_mask(rows, cohort)
        tp = sample_weights @ (m & y & alarm).astype(float)
        pos = sample_weights @ (m & y).astype(float)
        alerts = sample_weights @ (m & alarm).astype(float)
        good = m & c.cohort_mask(rows, "baseline_ge95")
        values[cohort + "/recall"] = divide(tp, pos)
        values[cohort + "/precision"] = divide(tp, alerts)
        values[cohort + "/good_alert_fraction"] = divide(
            sample_weights @ (good & alarm).astype(float), sample_weights @ good.astype(float))
        r = np.array([r["R256_pp"] for r in rows])
        values[cohort + "/missed_regret_pp"] = sample_weights @ (r * m * y * ~alarm)
    return values


def point_values(diag):
    return dict(AP=diag["AP"], **{cohort + "/" + key: diag[cohort][key]
        for cohort in c.COHORTS
        for key in ("recall", "precision", "good_alert_fraction", "missed_regret_pp")})


def intervals(values, points):
    result = {}
    for k, v in values.items():
        ok = np.isfinite(v)
        result[k] = dict(estimate=points[k], percentile_95=np.percentile(v[ok], [2.5, 97.5]).tolist()
                         if ok.any() else None, valid=int(ok.sum()), empty=int((~ok).sum()))
    return result


def evaluate(rows, predictions, draws=2000, support=None):
    """D repeats remain separate fits, never a privileged probability ensemble."""
    diagnostics_by_model = {k: diagnostics(rows, v, support=None if support is None else support[k])
                            for k, v in predictions.items()}
    weights = prefix_draws(rows, draws)
    boot = {k: bootstrap_values(rows, v, weights) for k, v in predictions.items()}
    points = {k: point_values(v) for k, v in diagnostics_by_model.items()}
    uncertainties = {k: intervals(boot[k], points[k]) for k in predictions}
    ds = sorted(k for k in predictions if k.startswith("D"))
    dboot, dpoint = {}, {}
    for metric in boot["C"]:
        # Undefined per-repeat precision remains undefined; report excluded draws.
        dboot[metric] = np.mean([boot[k][metric] for k in ds], axis=0)
        pp = [points[k][metric] for k in ds]
        dpoint[metric] = float(np.mean(pp)) if all(p is not None for p in pp) else None
    boot["D_mean"], points["D_mean"] = dboot, dpoint
    uncertainties["D_mean"] = intervals(dboot, dpoint)
    contrasts = {}
    for left, right in (("C", "A"), ("C", "B"), ("C", "D_mean"), ("E", "C")):
        delta = {m: boot[left][m]-boot[right][m] for m in boot[left]}
        estimate = {m: points[left][m]-points[right][m]
                    if points[left][m] is not None and points[right][m] is not None else None
                    for m in points[left]}
        contrasts[left + "-minus-" + right] = intervals(delta, estimate)
    return dict(models=diagnostics_by_model, uncertainty=uncertainties, paired=contrasts,
                D_mean_metrics=dpoint, bootstrap=dict(seed=42, draws=draws,
                    unit="whole prefix", refit=False, method="paired percentile 95%"))


def display_number(value):
    return "—" if value is None else "%.4f" % value


def render(report):
    """Dependency-free, offline HTML/SVG with PR axes and explicit denominators."""
    parts = ['<!doctype html><meta charset="utf-8"><title>H1.2 OOF</title>',
        '<style>body{font:15px sans-serif;max-width:1250px;margin:2em auto}table{border-collapse:'
        'collapse}td,th{border:1px solid #bbb;padding:5px}svg{background:#fafafa}'
        'code{white-space:pre-wrap}</style><h1>H1.2 — bank-only OOF</h1>',
        '<p>Цель R256 &gt; 20 п.п. Не коррекция траектории. Query закрыт. '
        'AP/PR — без выбора рабочей точки; 0.5 ниже — фиксированная диагностика. '
        '95% CI: 2000 парных bootstrap целыми prefix, seed42, без refit; '
        'не учитывают неопределённость обучения. D: среднее метрик 5 отдельных fits, не ensemble.</p>']
    colors = dict(A="#333333", B="#a87810", C="#0077bb", E="#008850")
    for key, result in report["results"].items():
        parts.append("<h2>" + html.escape(key) + "</h2><table><tr><th>Модель</th>"
            "<th>AP [95% CI]</th><th>TP / R&gt;20</th><th>Precision</th><th>Good alerts / good</th>"
            "<th>61 / 48 / 20: TP/n</th><th>Coverage pred; retrieval</th><th>Missed R, п.п.</th></tr>")
        for model, diag in result["models"].items():
            all_, large, good = (diag[n] for n in ("all", "R256_gt20", "baseline_ge95"))
            ci = result["uncertainty"][model]["AP"]["percentile_95"]
            parts.append("<tr><td>%s</td><td>%s [%s]</td><td>%d/%d</td><td>%s</td>"
                "<td>%d/%d</td><td>%s</td><td>%d/%d; %s</td><td>%.2f</td></tr>" %
                (model, display_number(diag["AP"]), "—" if ci is None else
                 ", ".join(display_number(x) for x in ci), large["true_positive"], large["positives"],
                 display_number(all_["precision"]), good["good_alerts"], good["n"],
                 " · ".join("%d/%d" % (diag[k]["true_positive"], diag[k]["n"]) for k in
                            ("baseline_lt50", "baseline_eq0", "zero_to100")),
                 all_["covered"], all_["n"],
                 "n/a" if "retrieval_covered" not in all_ else
                 "%d/%d" % (all_["retrieval_covered"], all_["n"]), large["missed_regret_pp"]))
        parts.append("</table><svg viewBox='0 0 640 410' width='640' role='img' "
                     "aria-label='OOF precision recall curve'><path d='M55 20V350H570' "
                     "fill='none' stroke='black'/>")
        for tick in (0, .25, .5, .75, 1):
            parts.append("<text x='%g' y='372' text-anchor='middle'>%g</text>"
                         "<text x='45' y='%g' text-anchor='end'>%g</text>" %
                         (55+515*tick, tick, 355-330*tick, tick))
        parts.append("<text x='280' y='403'>Recall (all positive bank centers)</text>"
                     "<text x='5' y='15'>Precision</text>")
        for j, (model, diag) in enumerate(result["models"].items()):
            pr = diag["PR"]
            points = " ".join("%.2f,%.2f" % (55+515*r, 350-330*p)
                              for p, r in zip(pr["precision"], pr["recall"]))
            color = colors.get(model, "#bbbbbb")
            parts.append("<polyline points='%s' fill='none' stroke='%s' stroke-width='1.5'/>"
                         "<text x='580' y='%d' fill='%s'>%s</text>" %
                         (points, color, 30+20*j, color, model))
        parts.append("</svg><h3>Парные Δ [95% CI]</h3><table><tr><th>Контраст</th>"
                     "<th>AP</th><th>Recall R&gt;20 при 0.5</th><th>Good alert fraction при 0.5</th></tr>")
        for contrast, metrics in result["paired"].items():
            cells = []
            for metric in ("AP", "R256_gt20/recall", "baseline_ge95/good_alert_fraction"):
                item = metrics[metric]
                ci = item["percentile_95"]
                cells.append("%s [%s]; empty=%d" % (display_number(item["estimate"]),
                    "—" if ci is None else ", ".join(display_number(x) for x in ci), item["empty"]))
            parts.append("<tr><td>" + contrast + "</td><td>" + "</td><td>".join(cells) + "</td></tr>")
        parts.append("</table>")
    parts.append("<h2>Provenance / protocol</h2><code>" + html.escape(
        c.json.dumps({k: v for k, v in report.items() if k != "results"},
                     indent=2, ensure_ascii=False)) + "</code>")
    return "\n".join(parts)
