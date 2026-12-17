"""A9.7: read-only bank verification and offline reference index (stdlib only)."""
import argparse
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import a9_bulk as bulk
import a9_bulk_cpu as bulk_cpu
import a9_pilot as pilot
import a9_pilot_cpu as old
from catalog_tables import canonical, require, sha

REVISION = "fcd96db1c88c7b3da7b07e66c08da9f868b75950"
BULK = pilot.transfer.BASE / "runtime/a9-bulk-bank.pE7ITAXw"
BULK_SHA = "dcc4deab22f43b7d98b91178bd606fbbb86194426e1a126fbfc77b0ca4f39923"
CONTROL_SHA = "4fd9786f872dcc8e718200c4362ded885e972d8d889d10893ec85959366dddf7"
PREFIX = "scripts/drivememdyn/data_astra/"
SCOPE = "descriptive_offline_bank_not_memory_effect"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=str(HERE.parents[3]))


def historical_files(revision, launchers=False):
    """Hashes come from the historical immediate Git tree, never today's glob."""
    names = git("ls-tree", "--name-only", revision + ":" + PREFIX.rstrip("/")).decode().splitlines()
    names = ([n for n in names if n.startswith(("a9_bulk", "run_a9_bulk"))
              and Path(n).suffix in (".sh", ".sbatch")] if launchers else
             [n for n in names if n.endswith(".py")])
    require(bool(names), "Empty historical helper/launcher set")
    return {n: sha(git("show", revision + ":" + PREFIX + n)) for n in names}


def source_inventory():
    """Current parent must exactly preserve the audited fcd96db helper tree."""
    helpers = historical_files(REVISION)
    launchers = historical_files(REVISION, True)
    require({p.name for p in HERE.parent.glob("*.py")} == set(helpers),
            "Historical immediate Python helper set changed")
    refs = {}
    for name, pin in dict(helpers, **launchers).items():
        path = HERE.parent / name
        require(pilot.cpu.digest(path) == pin, "Changed audited source: " + name)
        refs[str(path)] = pin
    for path in HERE.iterdir():
        if path.suffix in (".py", ".sh", ".sbatch", ".md"):
            refs[str(path)] = pilot.cpu.digest(path)
    return refs


def identity(context, revision, helpers):
    """Literal historical a9_pilot.identity fields, without current Git state."""
    return dict(schema=pilot.SCHEMA, revision=revision, dirty=False, helpers=helpers,
                package_index_sha256=pilot.transfer.INDEX,
                package_marker_sha256=pilot.transfer.MARKER,
                protocol_id=pilot.cpu.PROTOCOL, seed=42, dtype="float32", batch_size=1,
                checkpoint_sha256=pilot.gpu.pre.WEIGHTS, vocabulary_sha256=pilot.a8.TEACHER_SHA,
                selection_rule="min(index-10, token) per map/command; true log end unavailable",
                query_authorized=False, episodes=context["episodes"], photos=context["photos"])


def bind_historical(out, context, report, revision, is_bulk=False):
    helpers = historical_files(revision)
    value = identity(context, revision, helpers)
    if is_bulk:
        value.update(schema=bulk.SCHEMA,
                     selection_rule="sorted pool minus A8 IDs minus accepted A9.5 IDs",
                     control_sha256=CONTROL_SHA, effective_protocol_id=bulk.EFFECTIVE,
                     launchers=historical_files(revision, True))
    require(pilot.cpu.digest(out / "manifest.json") == report["manifest_sha256"],
            "Historical manifest digest changed")
    pilot.bound_manifest(out, value)  # read-only, create=False
    return value


def pinned_report(path, pin):
    require(pilot.cpu.digest(path) == pin, "Unaccepted marker/control: " + str(path))
    value = pilot.contract.read_json(path)
    require(value.get("query_authorized") is False, "Query authorization changed")
    return value


def reference(refs, path, pin=None):
    path = Path(path)
    actual = pilot.cpu.digest(path)
    require(pin is None or actual == pin, "Source digest changed: " + str(path))
    name = str(path)
    require(name not in refs or refs[name] == actual, "Conflicting source provenance")
    refs[name] = actual
    return dict(path=name, sha256=actual)


def recheck(refs):
    for path, pin in refs.items():
        require(pilot.cpu.digest(Path(path)) == pin, "Source changed: " + path)


def record(token, episode, pool, result, cell, origin, protocol, files):
    require(episode["query_authorized"] is False, "Query input forbidden")
    ids = pool["candidate_ids"]
    require(len(ids) == len(set(ids)) == 256 and all(type(i) is int for i in ids),
            "Duplicate/invalid absolute IDs")
    base = result["baseline_metrics"]["pdm_score"]
    r, safe = result["oracle"]["regret"], result["constrained_oracle"]["regret"]
    oracle = result["offline"][ids.index(result["oracle"]["candidate_id"])]["pdm_score"]
    safe_oracle = result["offline"][ids.index(result["constrained_oracle"]["candidate_id"])]["pdm_score"]
    require(all(type(v) in (float, int) and math.isfinite(v) for v in (base, r, safe))
            and 0 <= safe <= r and all(0 <= v <= 1 for v in (base, oracle, safe_oracle)),
            "Invalid regret/score")
    city, command = cell.rsplit("/", 1)
    require(command in ("left", "forward", "right"), "Unknown command")
    return dict(token=token, absolute_ids=ids, map=city, command=command, origin=origin,
                protocol=protocol, baseline=base, oracle=oracle, safe_oracle=safe_oracle,
                R=r, R_safe=safe, R_minus_R_safe=r-safe,
                max_repeat_delta=result["max_repeat_delta"], files=files)


def coverage(rows, groups):
    require(bulk.partition(groups["pool"], sorted(set(groups["pool"])-set(groups["a8"])),
                           groups["pilot"]) == groups, "Invalid assignment partition")
    tokens = [r["token"] for r in rows]
    require(len(tokens) == len(set(tokens)) == 1180, "Duplicate/missing bank token")
    require(set(tokens) == set(groups["pool"]), "Assignment bank coverage changed")
    sizes = {"a8": 4, "pilot": 12, "remaining": 1164}
    for origin, count in sizes.items():
        subset = [r for r in rows if r["origin"] == origin]
        require(len(subset) == count and {r["token"] for r in subset} == set(groups[origin]),
                "Source/assignment coverage changed: " + origin)
    legacy = set(groups["a8"]) | (set(groups["pilot"])-set(old.MISSING))
    require(set(old.MISSING) <= set(groups["pilot"])
            and all(r["protocol"] == ("legacy" if r["token"] in legacy else "fixed") for r in rows),
            "Token protocol attribution changed")
    pairs = {(r["token"], i) for r in rows for i in r["absolute_ids"]}
    require(all(len(r["absolute_ids"]) == len(set(r["absolute_ids"])) == 256 for r in rows)
            and len(pairs) == 302080, "Duplicate/missing (token, absolute ID)")
    protocols = {p: sum(r["protocol"] == p for r in rows) for p in ("legacy", "fixed")}
    require(protocols == {"legacy": 14, "fixed": 1166}, "Wrong legacy/fixed provenance")
    return dict(episodes=1180, unique_pairs=len(pairs), logical_calls=1180*514,
                protocols=protocols, origins=sizes)


def describe(values, thresholds=False):
    require(bool(values) and all(math.isfinite(v) for v in values), "Empty/nonfinite statistics")
    result = dict(mean=statistics.mean(values), median=statistics.median(values), max=max(values))
    if thresholds:
        result["zero"] = dict(count=values.count(0), fraction=values.count(0)/len(values))
        result["strictly_greater_pp"] = {
            str(t): dict(count=sum(v > t for v in values),
                         fraction=sum(v > t for v in values)/len(values)) for t in (0, 5, 10, 20)}
    return result


def summarize(rows):
    def one(subset):
        return dict(n=len(subset),
                    scores_pp={k: describe([100*r[k] for r in subset])
                               for k in ("baseline", "oracle", "safe_oracle")},
                    regrets_pp={k: describe([100*r[k] for r in subset], True)
                                for k in ("R", "R_safe", "R_minus_R_safe")},
                    max_repeat_delta=max(r["max_repeat_delta"] for r in subset))
    cities = sorted({r["map"] for r in rows})
    commands = sorted({r["command"] for r in rows})
    return dict(all=one(rows),
                by_map={c: one([r for r in rows if r["map"] == c]) for c in cities},
                by_command={c: one([r for r in rows if r["command"] == c]) for c in commands},
                by_map_command={c+"/"+d: one([r for r in rows if r["map"] == c and r["command"] == d])
                                for c in cities for d in commands
                                if any(r["map"] == c and r["command"] == d for r in rows)},
                by_protocol={p: one([r for r in rows if r["protocol"] == p])
                             for p in sorted({r["protocol"] for r in rows})})


def compact(report):
    entries = [("all", report["all"])]
    for group in ("by_map", "by_command", "by_map_command", "by_protocol"):
        entries.extend((group + ":" + k, v) for k, v in report[group].items())
    lines = ["A9.7 descriptive offline bank; NOT a memory effect; query_authorized=false"]
    for label, item in entries:
        scores = item["scores_pp"]
        line = "%s n=%d scores mean/median/max pp " % (label, item["n"])
        line += " ".join("%s=%.6g/%.6g/%.6g" % (k, v["mean"], v["median"], v["max"])
                         for k, v in scores.items())
        for key, v in item["regrets_pp"].items():
            line += " %s pp=%.6g/%.6g/%.6g zero=%d >0/5/10/20=%s" % (
                key, v["mean"], v["median"], v["max"], v["zero"]["count"],
                ",".join("%d(%.6g)" % (v["strictly_greater_pp"][str(t)]["count"],
                                      v["strictly_greater_pp"][str(t)]["fraction"])
                         for t in (0, 5, 10, 20)))
        lines.append(line + " max_repeat=%.9g" % item["max_repeat_delta"])
    return "\n".join(lines) + "\n"


def collect():
    """Production disk validators only: no scorer, pickle loader or inference."""
    refs = source_inventory()
    package = pilot.gpu.PACKAGE
    metadata = pilot.transfer.metadata(package)
    require(not any("query" in n.lower() for n in metadata), "Query payload forbidden")
    full = pilot.cpu.package_context(package)  # includes A8 disk semantics, all package SHA
    require(metadata == full["files"], "Package metadata changed")
    for name, value in full["files"].items():
        reference(refs, package / name, value["sha256"])
    for name, pin in pilot.transfer.META.items():
        reference(refs, package / name, pin)
    source = pilot.cpu.source_pins(Path.cwd(), full)
    for name, pin in source.items():
        reference(refs, Path.cwd() / name, pin)
    for name, pin in pilot.cpu.map_pins(pilot.cpu.MAPS, full).items():
        reference(refs, Path(name), pin)
    info = pilot.gpu.read_pinned(package, full["files"], "control/provenance.json")
    control = pinned_report(BULK / "control.json", CONTROL_SHA)
    require(bulk.control_file(BULK) == control, "Bulk control changed")
    groups = control["groups"]
    pilot_report = pinned_report(bulk.PILOT / "verified.json", bulk.PILOT_SHA)
    pilot_context = dict(pilot.input_context(package), protocol=full["protocol"],
                         log_sha256=info["log_sha256"])
    legacy_manifest = bind_historical(bulk.PILOT, pilot_context, pilot_report, old.LEGACY)
    # Recovery adapter revision is authenticated by the pinned A9.5 marker.
    adapter_manifest = dict(legacy_manifest, revision=pilot_report["adapter"]["revision"])
    git("cat-file", "-e", adapter_manifest["revision"] + "^{commit}")
    pilot_context["adapter"] = old.provenance(
        pilot_context, adapter_manifest, pilot_report["manifest_sha256"])
    require(pilot_context["adapter"] == pilot_report["adapter"]
            and pilot_context["adapter"]["effective_protocol_id"] == bulk.EFFECTIVE,
            "Pilot adapter provenance changed")
    require(old.verify_all(bulk.PILOT, pilot_context, pilot_report["manifest_sha256"]) == pilot_report,
            "Pilot disk verification changed")
    bulk_report = pinned_report(BULK / "verified.json", BULK_SHA)
    bulk_context = dict(bulk.input_context(package, control), protocol=full["protocol"],
                        log_sha256=info["log_sha256"])
    manifest = bind_historical(BULK, bulk_context, bulk_report, REVISION, True)
    bulk_context["adapter"] = old.provenance(bulk_context, manifest, bulk_report["manifest_sha256"])
    require(bulk_context["adapter"]["effective_protocol_id"] == bulk.EFFECTIVE,
            "Bulk effective protocol changed")
    require(bulk_cpu.verify_all(BULK, bulk_context, bulk_report["manifest_sha256"]) == bulk_report,
            "Bulk disk verification changed")
    rows = []
    for request in full["request"]["episodes"]:
        token = request["point"]["token"]
        pool = full["pools"][token]
        scores, episode = full["references"][token]
        result = pilot.cpu.validate_scores(pool, scores)
        result = with_repeat(result, pool, scores)
        files = {kind: reference(refs, package / ("a8_reference/"+folder+"/"+token+".json"))
                 for kind, folder in (("export", "exports"), ("scores", "scores"), ("episode", "episodes"))}
        rows.append(record(token, episode, pool, result, request["point"]["cell"],
                           "a8", "legacy", files))
    for origin, out, context, report, report_sha in (
            ("pilot", bulk.PILOT, pilot_context, pilot_report, bulk.PILOT_SHA),
            ("remaining", BULK, bulk_context, bulk_report, BULK_SHA)):
        pin = report["manifest_sha256"]
        reference(refs, out / "manifest.json", pin)
        reference(refs, out / "verified.json", report_sha)
        reference(refs, out / "cpu_completion.json")
        completion = pilot.contract.read_json(out / "cpu_completion.json")
        require(completion == report["completion"], "Completion changed after verification")
        for name, digest in completion["invocation_artifacts"].items():
            reference(refs, out / "invocations" / name, digest)
        for request in context["episodes"]:
            token = request["point"]["token"]
            files = {}
            for stage in ("infer", "score"):
                marker = out / "accepted" / stage / (token + ".json")
                files[stage+"_marker"] = reference(
                    refs, marker, report["accepted_markers"][stage + "/" + token])
                accepted = pilot.accepted(out, stage, token, pin)
                require(accepted is not None, "Missing accepted source")
                saved = pilot.contract.read_json(marker)
                for name, digest in saved["artifacts"].items():
                    files[stage+"/"+name] = reference(refs, accepted / name, digest)
                if stage == "score":
                    dest = accepted
            episode = pilot.contract.read_json(dest / "episode.json")
            pool = pilot.contract.read_json(dest / "export.json")
            scores = pilot.contract.read_json(dest / "scores.json")
            result = pilot.validate_scores(pool, scores)
            result = with_repeat(result, pool, scores)
            protocol = "legacy" if origin == "pilot" and token not in old.MISSING else "fixed"
            rows.append(record(token, episode, pool, result, request["point"]["cell"],
                               origin, protocol, files))
    reference(refs, BULK / "control.json", CONTROL_SHA)
    return rows, groups, refs


def with_repeat(result, pool, scores):
    """Include standalone baseline/repeat probes, not just forward/reverse."""
    deltas = [result["max_repeat_delta"],
              pilot.contract.close(scores["baseline"], scores["baseline_repeat"]),
              pilot.contract.close(scores["baseline"], scores["forward"][str(pool["baseline_id"])]),
              pilot.contract.close(scores["baseline_repeat"], scores["reverse"][str(pool["baseline_id"])])]
    return dict(result, max_repeat_delta=max(deltas))


def publish(out, rows, groups, refs, execution):
    counts = coverage(rows, groups)
    recheck(refs)
    report = dict(schema="a9.7-offline-bank-v1", scope=SCOPE, query_authorized=False,
                  counts=counts, statistics=summarize(rows),
                  units="scores/regrets: percentage points; repeat: raw [0,1] metric",
                  caveat="Descriptive fixed bank, not memory effect, no inferential claim. "
                         "Legacy 14 and fixed 1166 have distinct TTC provenance; pooled statistics "
                         "are a mixed-protocol description, not a harmonized benchmark.")
    index = dict(schema=report["schema"], query_authorized=False, scope=SCOPE, counts=counts,
                 historical_bulk_revision=REVISION, sources=refs,
                 provenance=dict(
                     a8=dict(root=str(pilot.gpu.PACKAGE / "a8_reference"),
                             verified_sha256=pilot.cpu.A8_MARKER),
                     pilot=dict(root=str(bulk.PILOT), verified_sha256=bulk.PILOT_SHA),
                     remaining=dict(root=str(BULK), verified_sha256=BULK_SHA,
                                    control_sha256=CONTROL_SHA),
                     raw_protocol_id=pilot.cpu.PROTOCOL, fixed_effective_protocol_id=bulk.EFFECTIVE),
                 rows=sorted(rows, key=lambda r: r["token"]))
    artifacts = {}
    for name, value in (("index.json", index), ("report.json", report), ("execution.json", execution)):
        pilot.save_atomic(out / name, value)
        require(pilot.contract.read_json(out / name) == value, "Written artifact changed")
        artifacts[name] = pilot.cpu.digest(out / name)
    text = compact(report["statistics"])
    path = out / "summary.txt"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    artifacts[path.name] = pilot.cpu.digest(path)
    # Independent disk reconstruction before the no-replace acceptance marker.
    written = pilot.contract.read_json(out / "index.json")
    require(coverage(written["rows"], groups) == counts
            and summarize(written["rows"]) == report["statistics"], "Disk report mismatch")
    recheck(written["sources"])
    for name, pin in artifacts.items():
        require(pilot.cpu.digest(out / name) == pin, "Output corruption")
    marker = dict(status="PASS", schema=report["schema"], artifacts=artifacts, counts=counts,
                  query_authorized=False, scope=SCOPE)
    pilot.save_atomic(out / "verified.json", marker)
    require(pilot.contract.read_json(out / "verified.json") == marker, "Marker changed")
    for name, pin in artifacts.items():
        require(pilot.cpu.digest(out / name) == pin, "Published artifact changed")
    print(text, end="", flush=True)
    print("VERIFIED_SHA256=" + pilot.cpu.digest(out / "verified.json"), flush=True)
    print("A9.7 PASS: 1180 / 302080 / 606520 logical calls; legacy=14 fixed=1166", flush=True)
    return marker


def run(out, execution, collector=collect):
    """Normal pipeline; a synthetic collector can exercise publication without ML."""
    rows, groups, refs = collector()
    return publish(out, rows, groups, refs, execution)


def allocation(env, hostname, version):
    require(version[:2] == (3, 9), "Python 3.9 required")
    require(env.get("SLURM_JOB_ID") and hostname.split(".")[0] != "slurm-master01",
            "Slurm compute only")
    require(all(env.get(k) == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")),
            "Exactly one node/task/CPU required")
    require(env.get("CUDA_VISIBLE_DEVICES") == "" and not env.get("SLURM_JOB_GPUS")
            and not env.get("SLURM_STEP_GPUS")
            and all(env.get(k, "0") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE")),
            "GPU allocation forbidden")
    require(all(env.get(k) == "1" for k in THREADS), "Threads must be one")


def guard(out):
    allocation(os.environ, socket.gethostname(), sys.version_info)
    require(out.parent == pilot.transfer.BASE / "runtime" and out.name.startswith("a9-consolidated-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh private empty output required")
    require(Path(git("rev-parse", "--show-toplevel").decode().strip()) == Path.cwd(),
            "Run from checkout root")
    require(git("branch", "--show-current").decode().strip() in ("", "DriveMemDyn-DataAstra"),
            "Unexpected branch")
    require(not git("status", "--porcelain", "--untracked-files=all").strip(), "Clean checkout required")
    require("torch" not in sys.modules and "numpy" not in sys.modules, "No numerical runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    guard(args.out)
    os.umask(0o077)
    start = time.monotonic()
    execution = dict(command=sys.argv, revision=git("rev-parse", "HEAD").decode().strip(), dirty=False,
                     historical_bulk_revision=REVISION, host=socket.gethostname(),
                     job_id=os.environ["SLURM_JOB_ID"], python=sys.version, platform=platform.platform(),
                     inference=False, scoring=False, query_authorized=False,
                     allocation={k: os.environ.get(k) for k in (
                         "SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                         "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES") + THREADS},
                     seeds=None, sampling="fixed assignment, no sampling or tuning")
    # Locks are not opened on old runs: sources are strictly read-only. Source
    # immutability is required and hashes are re-read immediately before publication.
    try:
        def checked_collect():
            result = collect()
            execution.update(elapsed_before_publish_s=time.monotonic()-start, exit_status=0)
            require(git("rev-parse", "HEAD").decode().strip() == execution["revision"]
                    and not git("status", "--porcelain", "--untracked-files=all").strip(),
                    "Checkout changed during verification")
            return result
        run(args.out, execution, checked_collect)
    except BaseException as exc:
        pilot.save_atomic(args.out / "failure.json",
                          dict(exit_status=1, error=repr(exc), elapsed_s=time.monotonic()-start))
        raise


if __name__ == "__main__":
    main()
