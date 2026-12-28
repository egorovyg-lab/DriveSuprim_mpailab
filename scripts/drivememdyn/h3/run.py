"""Old-only H3.1. Freeze out-of-fold actions before evaluating any policy."""
from collections import Counter
from decimal import Decimal
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.h2 import old, run, transfer as t
from scripts.drivememdyn.h2.e10 import RUNTIME, read, require
from scripts.drivememdyn.h22 import xy
from scripts.drivememdyn.h3 import selector as sel


PARENT = RUNTIME / "core-h22-381629.6_vn149t"
PIN = "1ddfde9d3bb6c941e8d7762aa55acf4af5e3c4daeedcde5587c98c39a8d60701"
CONTROLS = ("baseline", "no_memory", "uniform")


def export_features(view, vocab, row, export):
    ids, scores = export["candidate_ids"], export["selection_scores"]
    b, paths = export["selected_local"], export["trajectories"]
    require(export["token"] == row["token"] and ids == row["absolute_ids"]
            and len(ids) == len(scores) == len(paths) == 256
            and all(type(k) is int for k in ids) and all(map(old.finite, scores))
            and all(path == vocab[k] for k, path in zip(ids, paths)), "A9 export identity")
    order = sorted(range(256), key=scores.__getitem__, reverse=True)
    require(type(b) is int and b == order[0] and ids[b] == view["baseline"] == export["baseline_id"]
            and [ids[j] for j in order] == sel.ranked(view), "A9 export rank order")
    return sel.features(scores, export["logits"], paths, order)


def inputs():
    marker = read(PARENT/"verified.json", PIN)
    require(marker["status"] == "PASS" and marker["job"] == "381629"
            and marker["query_authorized"] is False, "H2.2 seal")
    frozen = read(PARENT/"offers.json", marker["artifacts"]["offers.json"])
    require(frozen["parent_sha256"] == xy.PIN and frozen["ranks_sha256"] == old.RANK_PIN,
            "H2.2 provenance")
    parent = read(xy.PARENT/"verified.json", xy.PIN)
    centers = read(xy.PARENT/"e10.json", parent["artifacts"]["e10.json"])["old"]
    offers = frozen["rows"]["relative"]
    pools = old.rankings(centers)
    require(len(offers) == len(pools) == 1180 and all(
        len(r) == len(p) for r, p in zip(offers, pools)), "Frozen donor layout")
    views, outcomes, _, vocab, _ = old.prepare(centers, False)
    rows = s1.bank(s1.SOURCE/"verified.json", s1.SOURCE/"index.json")
    x, by_prefix = [], {}
    for i, (row, c, view) in enumerate(zip(rows, centers, views)):
        by_prefix.setdefault(c["prefix"], []).append(i)
        ref = row["files"]["export" if row["origin"] == "a8" else "score/export.json"]
        path = Path(ref["path"])
        require(s1.ROOT in path.parents, "Unexpected A9 export path")
        x.append(export_features(view, vocab, row, read(path, ref["sha256"])))
    groups = [by_prefix[p] for p in sorted(by_prefix)]
    require(len(groups) == 29 and sum(r[0] is not None and r[0] != v["baseline"]
            for r, v in zip(offers, views)) == 540, "H2.2 Current support")
    return views, np.stack(x), outcomes, groups, offers


def freeze(views, x, outcomes, groups, offers):
    require(len(views) == len(x) == len(outcomes) == len(offers), "Center order")
    y = np.stack([sel.targets(v, labels) for v, labels in zip(views, outcomes)])
    prediction, folds = sel.crossfit(x, y, groups)
    rows = [sel.decide(v, pred, trials) for v, pred, trials in zip(views, prediction, offers)]
    return dict(rows=rows, folds=folds, features=list(sel.FEATURES), targets=list(sel.TARGETS),
                penalty=sel.PENALTY, parent_sha256=PIN)


def measure(view, actions, labels):
    b = view["baseline"]
    trial = t.proposals(view, actions)
    r = t.score(trial, b, labels, 256)
    require(r["missing"] == r["no_fix"] == 0, "Invalid final action")
    # Evaluate the harm event per action, not the expected PDM of a random donor.
    # A drop from 0.8 to 0.6 is exactly 20 pp, not a severe loss.
    cutoff = Decimal(str(labels[b]["pdm_score"])) - Decimal("0.20")
    r["severe_loss"] = sum(count for k, _, count in trial["hits"]
                           if Decimal(str(labels[k]["pdm_score"])) < cutoff) / trial["n"]
    for key in ("no_fix", "same", "exact", "missing"):
        del r[key]
    r["positive_pp"] = r.pop("ceiling_pp")
    return r


def criteria(current, contrasts):
    checks = {"gain_ge_0.10": contrasts["baseline"]["delta_pp"] >= .10,
              "no_component_drop": current["safety_loss"] == 0,
              "no_loss_gt_20": current["severe_loss"] == 0}
    for name in CONTROLS:
        checks["lower_gt_0_vs_"+name] = contrasts[name]["ci95_pp"][0] > 0
    return dict(checks=checks, decision="CONTINUE" if all(checks.values()) else "STOP")


def evaluate(views, rows, outcomes, groups):
    require(len(views) == len(rows) == len(outcomes), "Evaluation length")
    cohorts = dict(all=list(range(len(rows))), good=[], large=[])
    details = {name: [] for name in ("current",) + CONTROLS}
    for i, (view, r, labels) in enumerate(zip(views, rows, outcomes)):
        require(r["baseline"] == view["baseline"] and r["current"] == r["uniform"][0],
                "Frozen actions")
        q = labels[view["baseline"]]["pdm_score"]
        if 100*q >= 95:
            cohorts["good"].append(i)
        if 100*(max(m["pdm_score"] for m in labels.values()) - q) > 20:
            cohorts["large"].append(i)
        for name, items in details.items():
            items.append(measure(view, r[name] if name == "uniform" else [r[name]], labels))
    summaries = {k: {s: t.summary(v, ids) for s, ids in cohorts.items()} for k, v in details.items()}
    draws = np.random.default_rng(42).integers(0, len(groups), size=(2000, len(groups)))
    contrasts = {name: t.contrast(details["current"], details[name], groups, draws)
                 for name in CONTROLS}
    result = criteria(summaries["current"]["all"], contrasts)
    report = dict(variants=summaries, current_minus=contrasts, prefixes=len(groups),
                  bootstrap=dict(draws=2000, seed=42), reasons=dict(Counter(r["reason"] for r in rows)),
                  **result)
    return report, details


def main():
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["H3_REV"]
    run.check_revision(rev)
    require(job.isdigit() and not os.getenv("SLURM_JOB_GPUS")
            and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and all(os.environ[k] == "1" for k in
                    ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")), "CPU only")
    views, x, outcomes, groups, offers = inputs()
    out = Path(tempfile.mkdtemp(dir=RUNTIME, prefix="core-h31-"+job+"."))
    print("RUN_DIR="+str(out))
    pins = {}
    frozen = run.publish(out, pins, "decisions.json", freeze(views, x, outcomes, groups, offers))
    print("DECISIONS_SHA256="+pins["decisions.json"])
    report, details = evaluate(views, frozen["rows"], outcomes, groups)
    require(report["prefixes"] == 29 and [report["variants"]["current"][k]["n"]
            for k in ("all", "good", "large")] == [1180, 716, 75], "S1 cohorts")
    run.publish(out, pins, "centers.json", details)
    run.publish(out, pins, "report.json", dict(report, decisions_sha256=pins["decisions.json"]))
    run.publish(out, pins, "execution.json", dict(revision=rev, dirty=False, job=job,
                host=platform.node(), python=sys.version, numpy=np.__version__, seed=42,
                command=[sys.executable, "-IBu"]+sys.argv, parent_sha256=PIN,
                protocol_sha256=s1.digest((HERE/"PROTOCOL.md").read_bytes()),
                metric="saved local PDM A9.7 (mixed legacy/fixed TTC)", training="ridge LOPO",
                inference=False, rescoring=False, new_outcomes=False, query_authorized=False))
    print("CURRENT_REASONS", report["reasons"])
    print("method switch win tie loss gain_pp safety_loss severe_loss good_loss large_win")
    for name, data in report["variants"].items():
        print(name, *(round(data["all"][k], 6) for k in
              ("switch", "win", "tie", "loss", "gain_pp", "safety_loss", "severe_loss")),
              round(data["good"]["loss"], 4), round(data["large"]["win"], 4))
        print("DROPS NC DAC DDC TLC TTC", *(round(data["all"][k], 6) for k in s1.SAFETY))
    for name, contrast in report["current_minus"].items():
        print("CURRENT_MINUS", name, contrast)
    print("H3.1 DECISION", report["decision"], report["checks"])
    pin = run.seal(out, "verified.json", "core-h31-ridge-v1", pins, rev, job)
    print("VERIFIED_SHA256="+pin)
    print("CORE H3.1 PASS; engineering only")


if __name__ == "__main__":
    main()
