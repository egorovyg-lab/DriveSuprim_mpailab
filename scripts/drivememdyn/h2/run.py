"""One CPU job: publish a label-free logical index, then the old-only diagnostic."""
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.h2 import e10, old, transfer
from scripts.drivememdyn.h2.e10 import read, require


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_revision(rev):
    require(Path.cwd() == ROOT and git("rev-parse", "HEAD") == rev
            and not git("branch", "--show-current")
            and not git("status", "--porcelain", "--untracked-files=all"),
            "Need clean pinned detached Core")


def publish(out, artifacts, name, obj):
    path = out / name
    pin = s1.save(path, obj)
    restored = read(path, pin)
    require(restored == obj, "Roundtrip: " + name)
    artifacts[name] = pin
    return restored


def seal(out, name, schema, artifacts, rev, job):
    check_revision(rev)
    for key, pin in artifacts.items():
        e10.pinned_bytes(out / key, pin)
    pending = out / (name + ".pending")
    marker = dict(status="PASS", schema=schema, job=job, revision=rev,
                  query_authorized=False, artifacts=artifacts)
    pin = s1.save(pending, marker)
    require(read(pending, pin) == marker, "Marker roundtrip")
    os.link(pending, out / name)
    return pin


def print_results(report):
    for k, table in report["pools"].items():
        for variant, data in table["variants"].items():
            r, good, large = data["all"], data["good"], data["large"]
            print(k, variant, "exact/switch/win/loss=%.3f/%.3f/%.3f/%.3f" %
                  (r["exact"], r["switch"], r["win"], r["loss"]),
                  "delta/ceiling=%.6f/%.6fpp" % (r["gain_pp"], r["ceiling_pp"]),
                  "any_safety_loss=%.3f good_loss=%.3f/716 large_win=%.3f/75" %
                  (r["safety_loss"], good["loss"], large["win"]))
        for comparison, values in table["comparisons"].items():
            print(k, comparison, values)
    for name, result in report["vectors"].items():
        print("VECTOR", name, result)


def main():
    start = time.monotonic()
    os.umask(0o077)
    job, rev = os.environ["SLURM_JOB_ID"], os.environ["H2_REV"]
    mode = os.environ["H2_MODE"]
    require(mode in ("D1+B", "B") and sys.version_info[:2] == (3, 9)
            and job.isdigit() and not os.getenv("SLURM_JOB_GPUS")
            and os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and all(os.environ[k] == "1" for k in
                    ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")),
            "Expected old-only CPU allocation")
    check_revision(rev)
    require(e10.RUNTIME.resolve(strict=True) == e10.RUNTIME
            and shutil.disk_usage(e10.RUNTIME).free >= 2**30, "Runtime space")
    out = Path(tempfile.mkdtemp(dir=e10.RUNTIME, prefix="core-h2-" + job + "."))
    print("RUN_DIR=" + str(out))
    pins = {}
    catalog = publish(out, pins, "e10.json", e10.build())
    centers = catalog["old"]
    require(len(centers) == 1180 and len(catalog["new"]) == 1847 and
            [len({c["prefix"] for c in catalog[k]}) for k in ("old", "new")] == [29, 69],
            "E10 expected 3027 centers / 98 prefixes")
    e10_pin = seal(out, "e10.verified.json", "core-e10-logical-v1", pins, rev, job)
    print("E10 INDEX PASS 1180+1847, no new labels; E10_VERIFIED_SHA256=" + e10_pin)
    pins["e10.verified.json"] = e10_pin
    del catalog

    pools = old.rankings(centers)
    print("Current 1180 LOPO pools, 638204 edges PASS")
    views, outcomes, targets, vocab, audit = old.prepare(centers, mode == "D1+B")
    print("Old donor preparation:", audit)
    rows = transfer.select(views, pools, targets)
    frozen = publish(out, pins, "offers.json", dict(rows=rows, targets=targets,
                     index_sha256=pins["e10.json"], ranks_sha256=old.RANK_PIN,
                     a97_sha256=s1.MARKER, mode=mode, donor_audit=audit))
    print("OFFERS_SHA256=" + pins["offers.json"])
    report, details = transfer.evaluate(centers, pools, frozen, outcomes, vocab)
    require(report["counts"] == {"all": 1180, "large": 75, "good": 716}
            and report["prefixes"] == 29, "S1 cohorts")
    publish(out, pins, "centers.json", details)
    publish(out, pins, "report.json", dict(report, offers_sha256=pins["offers.json"]))
    print_results(report)
    packages = ["numpy"] + (["pyquaternion"] if mode == "D1+B" else [])
    publish(out, pins, "execution.json", dict(revision=rev, dirty=False, job=job,
            command=[sys.executable] + sys.orig_argv[1:] if hasattr(sys, "orig_argv")
            else [sys.executable, "-IBu"] + sys.argv, python=sys.version,
            host=platform.node(), platform=platform.platform(), cpu=platform.processor(),
            packages={n: importlib.metadata.version(n) for n in packages},
            allocation={n: os.getenv(n) for n in ("SLURM_JOB_PARTITION", "SLURM_NNODES",
                        "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE")},
            mode=mode, protocol_sha256=s1.digest((HERE / "PROTOCOL.md").read_bytes()),
            seed=42, old_source=str(s1.SOURCE), old_index_sha256=s1.INDEX,
            rank_source=str(old.RANK), metric="saved local PDM A9.7 (mixed legacy/fixed TTC)",
            elapsed_before_seal_s=time.monotonic()-start, training=False, rescoring=False,
            new_outcomes=False, query_authorized=False))
    pin = seal(out, "verified.json", "core-h2-old-v1", pins, rev, job)
    print("VERIFIED_SHA256=" + pin)
    print("CORE H2 OLD PASS; engineering checks, not a decision on H3")


if __name__ == "__main__":
    main()
