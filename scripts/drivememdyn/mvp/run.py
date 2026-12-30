"""M2–M4 offline smoke: two decisions first, current outcomes second."""
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.drivememdyn.h2 import run as io
from scripts.drivememdyn.h2.e10 import RUNTIME, require
from scripts.drivememdyn.h3 import run as h31
from scripts.drivememdyn.h3.selector import TARGETS
from scripts.drivememdyn.mvp import replay, selector


POLICIES = ("baseline", "no_memory", "mvp")


def freeze(cases):
    """No current scores.json is opened here, including when both policies abstain."""
    require(len(cases) == 2 and len({c[k]["token"] for c in cases for k in ("q", "d")}) == 4,
            "Expected two disjoint pairs")
    rows = []
    for c in cases:
        q, d = c["q"], c["d"]
        row = selector.decide(c["export"], c["prediction"], c["matches"], replay.outcomes(d))
        require(all(row[k] == c["control"][k] for k in ("baseline", "no_memory", "eligible")),
                "Frozen H3.1 control mismatch")
        row.update(current=q["token"], donor=d["token"], center_row=q["center_row"],
                   donor_row=d["center_row"], held_out_prefix=q["prefix"],
                   donor_scores_sha256=d["scores"]["sha256"], donor_protocol=d["protocol"])
        rows.append(row)
    return dict(rows=rows, prediction_columns=list(TARGETS), prediction_units="pp",
                assignment="Q1D1", sources=replay.PINS)


def evaluate(cases, decisions, pin):
    rows = []
    for c, decision in zip(cases, decisions["rows"]):
        q = c["q"]
        view = selector.view(c["export"])
        require(q["token"] == decision["current"] and view["baseline"] == decision["baseline"],
                "Decision identity")
        scores = replay.outcomes(q)
        policies = {}
        for name in POLICIES:
            k = decision[name]
            result = h31.measure(view, [k], scores)
            policies[name] = dict(id=k, pdm_pp=100 * scores[k]["pdm_score"], **result)
        rows.append(dict(current=q["token"], protocol=q["protocol"],
                         scores_sha256=q["scores"]["sha256"], policies=policies))
    require(len(rows) == len(decisions["rows"]) == 2, "Incomplete replay")
    summary = {}
    for name in POLICIES:
        results = [r["policies"][name] for r in rows]
        counts = {k: int(sum(v[k] for v in results))
                  for k in ("switch", "win", "tie", "loss", "safety_loss", "severe_loss")}
        summary[name] = dict(n=len(rows), **counts,
                             pdm_pp=sum(v["pdm_pp"] for v in results) / len(rows),
                             gain_pp=sum(v["gain_pp"] for v in results) / len(rows))
    return dict(decisions_sha256=pin, rows=rows, summary=summary,
                mvp_minus_no_memory_pp=summary["mvp"]["gain_pp"] - summary["no_memory"]["gain_pp"],
                changed_vs_no_memory=sum(r["mvp"] != r["no_memory"] for r in decisions["rows"]),
                scope="engineering only; two fixed Current pairs; not an efficacy estimate")


def execute(out, cases):
    pins = {}
    frozen = io.publish(out, pins, "decisions.json", freeze(cases))
    print("DECISIONS_SHA256=" + pins["decisions.json"])
    report = evaluate(cases, frozen, pins["decisions.json"])
    io.publish(out, pins, "report.json", report)
    for d, r in zip(frozen["rows"], report["rows"]):
        print("PAIR", d["current"], d["donor"], "eligible", d["eligible"],
              "supported", d["supported"], "reason", d["reason"])
        evidence = {v["current_id"]: v for v in d["evidence"]}
        print("policy id analogue donor_PDM_pp donor_delta_pp current_PDM_pp gain_pp drop5 loss_gt20")
        for name in POLICIES:
            v = r["policies"][name]
            e = evidence[v["id"]]
            print(name, v["id"], e["donor_id"], 100 * e["donor_metrics"]["pdm_score"],
                  e["delta_pp"], v["pdm_pp"], v["gain_pp"], v["safety_loss"], v["severe_loss"])
    print("SUMMARY", report["summary"])
    print("MVP_MINUS_NO_MEMORY_PP", report["mvp_minus_no_memory_pp"],
          "CHANGED_VS_NO_MEMORY", report["changed_vs_no_memory"])
    return pins


def main():
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["MVP_REV"]
    io.check_revision(rev)
    require(job.isdigit() and os.environ["MVP_AUDIT_OK"] == "yes"
            and os.environ["CUDA_VISIBLE_DEVICES"] == "" and not os.getenv("SLURM_JOB_GPUS")
            and all(os.environ[k] == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK"))
            and RUNTIME.resolve(strict=True) == RUNTIME, "Expected audited CPU replay")
    cases = replay.prepare()
    out = Path(tempfile.mkdtemp(dir=RUNTIME, prefix=f"core-mvp01-{job}."))
    print("RUN_DIR=" + str(out))
    pins = execute(out, cases)
    io.publish(out, pins, "execution.json", dict(
        job=job, revision=rev, dirty=False, host=platform.node(), python=sys.version,
        numpy=np.__version__, command=[sys.executable, "-IBu"] + sys.argv, sources=replay.PINS,
        metric="saved local PDM A9.7", seed=None, training=False, teacher_forward=False,
        rescoring=False, new_outcomes=False, query_authorized=False))
    pin = io.seal(out, "verified.json", "core-mvp01-two-pairs-v1", pins, rev, job)
    print("VERIFIED_SHA256=" + pin)
    print("CORE MVP v0.1 PASS; engineering only")


if __name__ == "__main__":
    main()
