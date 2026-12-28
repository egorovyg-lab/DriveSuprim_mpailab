"""Old-only H2.2: project two XY references, reusing frozen D1 and ExactTransfer."""
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))

from scripts.drivememdyn.h2 import old, run, transfer as t
from scripts.drivememdyn.h2.e10 import RUNTIME, read, require


PARENT = RUNTIME / "core-h2-381567.7p9w0tbd"
PIN = "6e5e538fac48e34898f8dd50a7a7ffb259568c1308b332addca1b4fef1ad315e"
METHODS = ("absolute", "relative")
PRIMARY = "relative_current-minus-absolute_current"


def nearest(plans, refs):
    """Plans in model rank order. Float64 mean Euclidean XY, not RMS."""
    dx = refs[:, None, :, 0] - plans[None, :, :, 0]
    dy = refs[:, None, :, 1] - plans[None, :, :, 1]
    dist = np.hypot(dx, dy).mean(axis=-1)
    require(np.isfinite(dist).all(), "Nonfinite XY distance")
    ties = (dist == dist.min(axis=1, keepdims=True)).sum(axis=1) > 1
    return dist.argmin(axis=1), ties


def select(views, pools, d1, vocab):
    """One ID or None per donor, in frozen pool order. No center scores/labels."""
    require(len(views) == len(pools) == len(d1), "Role lengths")
    xy = {k: np.asarray(path, dtype=np.float64)[:, :2] for k, path in vocab.items()}
    base = np.stack([xy[v["baseline"]] for v in views])
    rows = {m: [] for m in METHODS}
    ties = {m: dict(current=0, pairs=0) for m in METHODS}
    for i, (view, pool) in enumerate(zip(views, pools)):
        require(pool and i not in pool and len(pool) == len(set(pool))
                and all(0 <= j < len(views) for j in pool), "Invalid donor role")
        ids = sorted(view["ranks"], key=view["ranks"].get)
        require(ids[0] == view["baseline"], "Baseline order")
        plans = np.stack([xy[k] for k in ids])
        active = [p for p, j in enumerate(pool) if d1[j] is not None]
        for m in METHODS:
            rows[m].append([None] * len(pool))
        for start in range(0, len(active), 32):
            pos = active[start:start+32]
            donors = [pool[p] for p in pos]
            best = np.stack([xy[d1[j]] for j in donors])
            refs = {"absolute": best, "relative": base[i] + (best - base[donors])}
            for m, ref in refs.items():
                winners, tied = nearest(plans, ref)
                for p, k in zip(pos, winners):
                    rows[m][i][p] = ids[k]
                ties[m]["pairs"] += int(tied.sum())
                ties[m]["current"] += int(pos[0] == 0 and tied[0])
    return dict(rows=rows, tied_trials=ties, parent_sha256=PIN, ranks_sha256=old.RANK_PIN)


def evaluate(centers, views, frozen, outcomes, exact):
    n = len(centers)
    variants = {"exact_"+s: exact["D1_"+s] for s in ("current", "uniform")}
    require(len(views) == len(outcomes) == n and all(len(v) == n for v in variants.values())
            and all(len(frozen["rows"][m]) == n for m in METHODS), "Center order")
    groups, cohorts = {}, dict(all=list(range(n)), good=[], large=[])
    for i, (c, view, labels) in enumerate(zip(centers, views, outcomes)):
        groups.setdefault(c["prefix"], []).append(i)
        b = view["baseline"]
        q = labels[b]["pdm_score"]
        if 100*q >= 95:
            cohorts["good"].append(i)
        if 100*(max(x["pdm_score"] for x in labels.values()) - q) > 20:
            cohorts["large"].append(i)
        for m in METHODS:
            ids = frozen["rows"][m][i]
            for s, offers in (("current", ids[:1]), ("uniform", ids)):
                r = t.score(t.proposals(view, offers), b, labels, 256)
                require(r["missing"] == 0 and r["no_fix"] == variants["exact_"+s][i]["no_fix"],
                        "Projection coverage or abstention changed")
                # This is not a match of the original absolute ID.
                r["projected"] = r.pop("exact")
                variants.setdefault(m+"_"+s, []).append(r)
    groups = [groups[p] for p in sorted(groups)]
    draws = np.random.default_rng(42).integers(0, len(groups), size=(2000, len(groups)))
    comparisons = {}
    for s in ("current", "uniform"):
        for a, b in (("relative", "absolute"), ("relative", "exact"), ("absolute", "exact")):
            left, right = a+"_"+s, b+"_"+s
            comparisons[left+"-minus-"+right] = t.contrast(variants[left], variants[right], groups, draws)
    for m in METHODS:
        comparisons[m+"_current-minus-"+m+"_uniform"] = t.contrast(
            variants[m+"_current"], variants[m+"_uniform"], groups, draws)
    summaries = {k: {s: t.summary(v, ids) for s, ids in cohorts.items()} for k, v in variants.items()}
    return dict(primary=PRIMARY, comparisons=comparisons, variants=summaries,
                tied_trials=frozen["tied_trials"], prefixes=len(groups),
                bootstrap=dict(draws=2000, seed=42)), variants


def main():
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["H22_REV"]
    run.check_revision(rev)
    require(job.isdigit() and not os.getenv("SLURM_JOB_GPUS")
            and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and all(os.environ[k] == "1" for k in
                    ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")), "CPU only")
    marker = read(PARENT/"verified.json", PIN)
    pins = marker["artifacts"]
    require(marker["status"] == "PASS" and marker["job"] == "381567"
            and marker["query_authorized"] is False, "Parent run")
    centers = read(PARENT/"e10.json", pins["e10.json"])["old"]
    src = read(PARENT/"offers.json", pins["offers.json"])
    pools = old.rankings(centers)
    views, outcomes, targets, vocab, _ = old.prepare(centers, False)
    require(src["index_sha256"] == pins["e10.json"] and src["ranks_sha256"] == old.RANK_PIN
            and src["targets"]["B"] == targets["B"] and len(src["rows"]) == len(views)
            and all(r["first"] == p[0] and r["baseline"] == v["baseline"]
                    for r, p, v in zip(src["rows"], pools, views)), "Parent alignment")
    out = Path(tempfile.mkdtemp(dir=RUNTIME, prefix="core-h22-"+job+"."))
    print("RUN_DIR="+str(out))
    artifacts = {}
    offers = run.publish(out, artifacts, "offers.json", select(views, pools, src["targets"]["D1"], vocab))
    print("OFFERS_SHA256="+artifacts["offers.json"])
    exact = read(PARENT/"centers.json", pins["centers.json"])["256"]
    report, details = evaluate(centers, views, offers, outcomes, exact)
    require(report["prefixes"] == 29 and [report["variants"]["exact_current"][k]["n"]
            for k in ("all", "good", "large")] == [1180, 716, 75], "S1 cohorts")
    run.publish(out, artifacts, "centers.json", details)
    run.publish(out, artifacts, "report.json", dict(report, offers_sha256=artifacts["offers.json"]))
    run.publish(out, artifacts, "execution.json", dict(revision=rev, dirty=False, job=job,
                host=platform.node(), python=sys.version, numpy=np.__version__, seed=42,
                command=[sys.executable, "-IBu"]+sys.argv, parent_sha256=PIN,
                protocol_sha256=run.s1.digest((HERE/"PROTOCOL.md").read_bytes()),
                metric="saved local PDM A9.7 (mixed legacy/fixed TTC)", training=False,
                rescoring=False, new_outcomes=False, query_authorized=False))
    print("TIED_TRIALS", report["tied_trials"])
    print("method switch win tie loss delta_pp ceiling_pp safety_loss good_loss large_win")
    for name, slices in report["variants"].items():
        print(name, *(round(slices["all"][k], 6) for k in
              ("switch", "win", "tie", "loss", "gain_pp", "ceiling_pp", "safety_loss")),
              round(slices["good"]["loss"], 4), round(slices["large"]["win"], 4))
    for name, result in report["comparisons"].items():
        print("PRIMARY" if name == PRIMARY else "SECONDARY", name, result)
    pin = run.seal(out, "verified.json", "core-h22-xy-v1", artifacts, rev, job)
    print("VERIFIED_SHA256="+pin)
    print("CORE H2.2 XY PASS; engineering only")


if __name__ == "__main__":
    main()
