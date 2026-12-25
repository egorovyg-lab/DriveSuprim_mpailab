"""Read-only paired H1 v1 S5 contrasts. No model, new rankings or E9 data."""
import io
import json
import os
import platform
import socket
import sys

import cpu_temporal as t1
import t2_s5 as t2


ROOT = t1.c.BASE / "temporal-h1-379460.p9kXSe5h"
PIN = "7c00f9270a884a33fef80021f87ee0120844ee86cb801c8ef4522aa0513c04a7"
REV = "2d5baaeef95f9b9d0a41bd8d1f2ac746f5859194"
COUNTS = [79, 31, 75, 551, 29, 20, 1757]
PRIMARY = "distant_minus_current"


def past_scores(root, marker, rows, mode):
    arrays = []
    for field in ("offsets", "donors", "scores"):
        name = "full-" + mode + "-" + field + ".npy"
        data = t2.verified(root / name, marker["artifacts"][name])
        arrays.append(t2.np.load(io.BytesIO(data), allow_pickle=False))
    t2.check(len(arrays[1]) == 638204, "T1 pair count")
    return t2.fifth(rows, *arrays)


def inputs():
    marker = t1.verify_output(ROOT, PIN)
    execution = json.loads(t2.verified(ROOT / "execution.json", marker["artifacts"]["execution.json"]))
    ref = marker["provenance"]["h1_1"]
    t2.check(execution["job_id"] == "379460" and execution["revision"] == REV
             and execution["dirty"] is False and execution["exit_status"] == 0
             and execution["query_authorized"] is False and ref["verified_sha256"] == t2.PIN
             and ref["execution_revision"] == "66a7ca3f28191cde32b34f8685eedfbfadaeb5e5",
             "T1/H1.1 provenance")
    rows, current, recent = t2.load(t1.AUDIT)
    centers = t2.verified(ROOT / "centers.jsonl", marker["artifacts"]["centers.jsonl"])
    t2.check([json.loads(line) for line in centers.splitlines()] == rows, "T1 center mismatch")
    # Recent is the frozen Linear11 reference; T1 checked both top5 and scale parity.
    return rows, dict(current=current, recent=recent,
                      distant=past_scores(ROOT, marker, rows, "distant"),
                      uniform_past=past_scores(ROOT, marker, rows, "uniform_past"))


def compare(rows, scores):
    modes, contrasts = {}, {}
    for a, b in (("distant", "current"), ("uniform_past", "current"), ("distant", "recent")):
        # T2's positional names mean first=baseline, second=challenger.
        pair = t2.paired(rows, scores[b], scores[a])
        t2.check(pair["counts"] == COUNTS and pair["valid"] == 2000, "T2 sample changed")
        for name, pos, label in ((b, 0, "current"), (a, 1, "linear11")):
            stat = dict(pair[label], ties=pair["ties"][pos])
            t2.check(modes.setdefault(name, stat) == stat, "inconsistent mode")
        contrasts[a+"_minus_"+b] = dict(pair["linear11_minus_current"],
            pair_changes=pair["pair_changes"], prefix_gain_equal_loss=pair["prefix_gain_equal_loss"])
    low, high = contrasts[PRIMARY]["ci95"]
    direction = "distant" if low > 0 else "current" if high < 0 else "unresolved"
    return dict(primary=PRIMARY, exploratory_direction=direction, modes=modes, contrasts=contrasts,
                counts=COUNTS, units="fractions", bootstrap=dict(seed=42, valid=2000))


def parity(modes):
    for name, wins, mean in (("current", 1165, 0.6236040156497454),
                             ("recent", 1012, 0.5464432702421222)):
        stat = modes[name]
        t2.check(stat["ties"] == 0 and stat["pair_mean"] == wins/1757
                 and abs(stat["prefix_mean"]-mean) < 1e-12, "T2 parity: " + name)


if __name__ == "__main__":
    t1.c.allocation(os.environ, socket.gethostname(), sys.version_info)
    source = t1.source_identity()
    result = compare(*inputs())
    parity(result["modes"])
    t2.check(t1.source_identity() == source, "checkout changed")
    result.update(revision=source["revision"], dirty=source["dirty"], t1_pin=PIN, audit_pin=t2.PIN,
                  job=os.environ["SLURM_JOB_ID"], host=socket.gethostname(),
                  python=platform.python_version(), numpy=t2.np.__version__)
    print(json.dumps(result, indent=2, allow_nan=False))
    print("TEMPORAL T2B PASS")
