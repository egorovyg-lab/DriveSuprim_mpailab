"""Frozen E9.4 CPU consumer. Production entry: run_e94.sbatch, no training or query."""
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import numpy as np

from s5 import concordance
from v1 import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = Path("/scratch/pr0201/drivememdyn/runtime")
OLD = RUNTIME / "h1-spatial-367173.GG2UKmlE"
NEW = RUNTIME / "e9-cross-379271.URT7IBGE"
PREFLIGHT = RUNTIME / "e9-preflight-379068.json"
CORE = "d2cb78362c1dc5fefd3cf1d66414576cfe79fb31"
REF = "7f1d938bac8140ab028ac540ecf9c8d1157efa20"
PINS = dict(
    freeze_revision="2a27bc2cf365c6d33771800e1db2c5efff4f4bab",
    freeze="eab3938593f67b0d7a0d6c2d7ee04608eccf462517a91eb3b89b1b4e33e744be",
    s5="7baa3493d6dc0ffdd54765aa33f953ae96e87f3006f4ffe1041e53ac623ff80f",
    old="701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31",
    cross="02d305603d8bc9ed0b6cdd46474c39fd291dccd9d43bef4b92215df66ddb1a5b",
    preflight="e485c334e1150b9826b815b63929e015901a5c0cff8096ad1068c6d615cfdf28",
    preflight_source="6015ff134741a56c24989049c3a53d96b7c937fd8af337fe076c460fdf08e591",
    evaluation="9c2ee05389df8a21c18210fb8fd3d381c68e954787c54ee57106d81867f43c0d",
    index="df711900465445a6456634483a225a84e29a5d899fbbc1c5b0d5c624fc93ba39")
MIXES = ("50", "75")


def identity(core, ref):
    def git(root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    revision = os.environ["RISK_REV"]
    for path, rev in ((core, CORE), (ref, REF), (ROOT, revision)):
        check(path.is_absolute() and path.resolve(strict=True) == path
              and Path(git(path, "rev-parse", "--show-toplevel")) == path
              and git(path, "rev-parse", "HEAD") == rev and not git(path, "branch", "--show-current")
              and not git(path, "status", "--porcelain", "--untracked-files=all"), "checkout: " + str(path))
    sources = {}
    for name in ("s5.py", "v1.py", "paired_oof.py", "e94.py", "e94_labels.py", "run_e94.sbatch"):
        sources[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    contract = ROOT / "docs/drivememdyn/risk/E9_4_S5_FREEZE_V1.md"
    check(hashlib.sha256(contract.read_bytes()).hexdigest() == PINS["freeze"]
          and sources["s5.py"] == PINS["s5"], "freeze changed")
    return dict(risk=revision, core=CORE, reference=REF, dirty=False, sources=sources)


def helpers(core, ref):
    e9 = core / "scripts/drivememdyn/e9"
    h1 = ref / "scripts/drivememdyn/data_astra/h1"
    sys.path[:0] = [str(e9), str(h1)]
    import cross
    import gpu_stage
    import cpu_pilot
    for module, path in ((cross, e9), (gpu_stage, h1), (cpu_pilot, h1)):
        check(Path(module.__file__).resolve() == path / (module.__name__ + ".py"), "foreign helper")
    return cross, gpu_stage, cpu_pilot


def verify_split(old, new, counts):
    for name, table, field, sizes in (
            ("prefix", "centers", "prefix", (29, 69)), ("center", "centers", "token", (1180, 1847)),
            ("frame", "frames", "token", (9652, 15262)), ("log", "frames", "log_name", (43, 91))):
        a, b = ({r[field] for r in meta[table]} for meta in (old, new))
        check((len(a), len(b)) == sizes and a.isdisjoint(b) and
              counts[name] == dict(donors=len(a), evaluation=len(b), intersection=0), "split " + name)


def caches(cross, stage):
    pre = cross.compare_preflight(PREFLIGHT, PINS["preflight"])
    check(pre["schema"] == "core-e9-disjoint-v1" and pre["status"] == "PASS"
          and pre["cache_sha256"] == PINS["old"] and pre["reference"] == REF
          and pre["evaluation_sha256"] == PINS["evaluation"] and pre["e5_index_sha256"] == PINS["index"]
          and pre["preflight_sha256"] == PINS["preflight_source"]
          and pre["counts"]["cross_pairs"] == 1059805
          and not any(pre[k] for k in ("bank_changed", "query_authorized", "evaluation_as_donors")), "E9.1")
    print("Verify frozen H1 and E9.3 caches (read only)", flush=True)
    m0, old, a0 = stage.load_cache(OLD, PINS["old"])
    m1, new, a1 = cross.load_cache(NEW, PINS["cross"], old, OLD, PINS["old"])
    check(m0["exit_status"] == m1["exit_status"] == 0 and a0["pairs"].shape == (319102, 2)
          and a1["pairs"].shape == (1059805, 2) and new["old_centers"] == old["centers"], "cache counts")
    exe = cross.read(NEW / "execution.json", m1["artifacts"]["execution.json"]["sha256"])
    check(exe["revision"] == CORE and exe["reference_revision"] == REF and exe["job_id"] == "379271"
          and exe["old_marker_sha256"] == PINS["old"] and exe["old_cache"] == str(OLD)
          and exe["preflight_sha256"] == PINS["preflight"] and exe["preflight_path"] == str(PREFLIGHT)
          and all(exe[k] is False for k in ("query_authorized", "bank_changed", "bank_authorized",
                                              "dirty", "scoring", "training")), "cross execution")
    check(cross.read(NEW / "preflight.json", m1["artifacts"]["preflight.json"]["sha256"]) == pre
          and hashlib.sha256(stage.canonical(dict(centers=new["centers"], frames=new["frames"]))).hexdigest()
          == PINS["evaluation"], "E9.1 projection mismatch")
    cross.validate_centers(old["centers"], old["frames"])
    verify_split(old, new, pre["counts"])
    return old, new, a0["pairs"], a1["pairs"], a1["cosines"]


def histories(meta):
    check(meta["ego_order"] == ["vx", "vy", "ax", "ay"]
          and meta["temporal_order"] == "oldest_to_current", "temporal order")
    frames = meta["frames"]
    for c in meta["centers"]:
        seq = [frames[i] for i in c["frame_rows"]]
        check(len(seq) == 11 and all(f["session_id"] == c["prefix"] for f in seq)
              and all(a["timestamp_us"] < b["timestamp_us"] for a, b in zip(seq, seq[1:])), "history")
    ego = np.asarray([f["ego_dynamic_state"] for f in frames], dtype=np.float32)
    check(ego.shape == (len(frames), 4) and np.isfinite(ego).all(), "ego")
    return ego[np.asarray([c["frame_rows"] for c in meta["centers"]], dtype=np.int64)]


def rank(cpu, old, new, old_pairs, pairs, cosines):
    """Canonical edge order from cross.load_cache. Persist row indices into pairs for both rankings."""
    donor, target = histories(old), histories(new)
    w = cpu.time_weights("linear11")
    dv, da = cpu.pair_distances(donor, old_pairs)
    sv2, sa2, n = cpu.fit_scales(old_pairs, np.ones(len(donor), dtype=bool), dv, da, w)
    check(n == len(old_pairs), "old-only scales")
    del dv, da
    donor = donor.astype(np.float64)
    target = target.astype(np.float64)
    tokens = np.array([c["token"] for c in old["centers"]])
    ranking = np.empty((len(pairs), 2), dtype=np.int64)
    table, lo = [], 0
    for i, c in enumerate(new["centers"]):
        ids = np.asarray([j for j, d in enumerate(old["centers"])
                          if c["command"] == d["command"] and c["prefix"] != d["prefix"]], dtype=np.int64)
        hi = lo + len(ids)
        check(len(ids) >= 5 and hi <= len(pairs) and (pairs[lo:hi, 0] == i).all()
              and np.array_equal(ids, pairs[lo:hi, 1]), "cross pool/order")
        delta = target[i] - donor[ids]
        sc = cpu.scores(cosines[lo:hi], (delta[..., :2]**2).sum(axis=-1),
                        (delta[..., 2:]**2).sum(axis=-1), sv2, sa2, w)
        row = dict(token=c["token"], prefix=c["prefix"], command=c["command"], pool_n=len(ids))
        for col, score in enumerate((sc[:, 2], .75*sc[:, 0] + .25*sc[:, 1])):
            order = np.lexsort((tokens[ids], -score))
            ranking[lo:hi, col] = lo + order
            row["S5_" + MIXES[col]] = float(score[order[4]])
        table.append(row)
        lo = hi
    check(lo == len(pairs) == len(cosines), "unconsumed edges")
    return table, ranking, dict(sv2=sv2, sa2=sa2, old_pairs=n, cross_pairs=lo)


def evaluate(table, labels):
    check(len(labels) == len(table) == len({r["token"] for r in table}) == 1847
          and set(labels) == {r["token"] for r in table}, "label join")
    rows = []
    for r in table:
        label = labels[r["token"]]
        check(np.isfinite(label["R256_pp"]) and label["map"], "label")
        rows.append(dict(prefix=r["prefix"], map=label["map"], command=r["command"],
                         y=int(label["R256_pp"] > 20)))
    check(sum(r["y"] for r in rows) == 99 and len({r["prefix"] for r in rows}) == 69
          and len({r["prefix"] for r in rows if r["y"]}) == 40
          and all(r["pool_n"] >= 5 for r in table), "frozen E8/Top5 counts")
    metrics = {m: concordance(rows, [r["S5_" + m] for r in table]) for m in MIXES}
    a, b = (metrics[m] for m in MIXES)
    check(all(a[k] == b[k] for k in ("cells", "mixed", "positives", "negatives", "prefixes",
                                     "informative", "pairs", "empty")), "denominators")
    for r in metrics.values():
        r["valid"] = 2000 - r["empty"]
    lo, hi = a["ci95"]
    return dict(primary="50", metrics=metrics, decision="supported" if lo > .5 else
                ("opposite" if hi < .5 else "not_established"), coverage=dict(
                    top5=[len(table), 1847], mixed=[a["positives"]+a["negatives"], 1847],
                    positive=[a["positives"], 99], negative=[a["negatives"], 1748],
                    prefixes=[a["informative"], 69], positive_prefixes=40))


def score_then_evaluate(out, cross, inputs, identity_record, labels_module):
    table, ranking, scales = inputs
    with (out / "ranks.npy").open("xb") as stream:
        np.save(stream, ranking, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    cross.save(out / "scores.json", table)
    seal = dict(schema="risk-e94-scores-v1", identity=identity_record, pins=PINS,
                offline_pins=labels_module.PINS, scales=scales, labels_read=False,
                ranks="global cross pair row indices grouped by new row; columns 50,75; offsets by pool_n",
                artifacts={k: cross.digest(out / k) for k in ("ranks.npy", "scores.json")})
    cross.save(out / "score_seal.json", seal)
    pin = cross.digest(out / "score_seal.json")
    sealed = cross.read(out / "score_seal.json", pin)
    rows = cross.read(out / "scores.json", sealed["artifacts"]["scores.json"])
    check(rows == table and cross.digest(out / "ranks.npy") == seal["artifacts"]["ranks.npy"], "seal")
    print("SCORE_SHA256=" + seal["artifacts"]["scores.json"] + " SEAL_SHA256=" + pin, flush=True)
    labels, provenance = labels_module.load_labels(RUNTIME, {r["token"]: r["prefix"] for r in rows})
    result = evaluate(rows, labels)
    result.update(score_seal_sha256=pin, offline=provenance, scope="E5 vs frozen H1; local PDM",
                  query_authorized=False, bank_changed=False)
    cross.save(out / "report.json", result)
    check(cross.digest(out / "score_seal.json") == pin and
          all(cross.digest(out / f) == h for f, h in seal["artifacts"].items()), "score mutation")
    return result, dict(seal["artifacts"], **{"score_seal.json": pin,
                                            "report.json": cross.digest(out / "report.json")})


def check_budget(out, other):
    check(68_000_000_000 <= other <= 299_000_000_000, "other-data bound")
    total = 0
    for path in [out] + list(out.rglob("*")):
        check(not path.is_symlink(), "symlink in output")
        stat = path.stat()
        total += max(stat.st_size, stat.st_blocks * 512)
    # Leave 100 MB for bootstrap log/metadata in the 1 GB admission reserve.
    check(total <= 900_000_000, "allocated output budget")
    return total


def run(out):
    import resource
    import e94_labels
    start = time.monotonic()
    env = os.environ
    job = env["SLURM_JOB_ID"]
    check(job.isdigit() and socket.gethostname().split(".")[0] != "slurm-master01"
          and sys.version_info[:2] == (3, 9) and env.get("CUDA_VISIBLE_DEVICES") == ""
          and not env.get("SLURM_JOB_GPUS") and env.get("E94_AUDIT_OK") == "yes"
          and all(env.get(k) == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                                               "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "NUMEXPR_NUM_THREADS")), "use CPU launcher")
    check(out.parent == RUNTIME and out.name.startswith("e94-" + job + ".")
          and out.resolve(strict=True) == out and out.stat().st_uid == os.getuid()
          and not out.stat().st_mode & 0o077 and not list(out.iterdir()), "fresh private output")
    core, ref = Path(env["E94_CORE"]), Path(env["E7_REFERENCE"])
    source = identity(core, ref)
    cross, stage, cpu = helpers(core, ref)
    other = int(env["E94_OTHER_UPPER_BYTES"])
    check_budget(out, other)
    cross.save(out / "inputs.json", dict(identity=source, pins=PINS, offline_pins=e94_labels.PINS,
               roots=[str(OLD), str(NEW), str(PREFLIGHT)], preflight_job="379068",
               preflight_revision="4117bd61c2ae0f3f33ac402f38f3eb629ec54c7a",
               old_revision="cae748c6e9f1b9700506889fba624827da2a1d0a",
               cross_job="379271", cross_verify_job="379307", labels_verify_job="378641"))
    inputs_pin = cross.digest(out / "inputs.json")
    print("INPUTS_SHA256=" + inputs_pin, flush=True)
    inputs = rank(cpu, *caches(cross, stage))
    result, artifacts = score_then_evaluate(out, cross, inputs, source, e94_labels)
    artifacts["inputs.json"] = inputs_pin
    check(identity(core, ref) == source, "checkout changed")
    for path, name in ((OLD / "verified.json", "old"), (NEW / "verified.json", "cross"), (PREFLIGHT, "preflight")):
        check(cross.digest(path) == PINS[name], "input changed")
    execution = dict(identity=source, job_id=job, command=sys.argv, python=sys.version, numpy=np.__version__,
                     platform=platform.platform(), host=socket.gethostname(), cpus=1, gpu=False, training=False,
                     scoring=False, query_authorized=False, exit_status=0, elapsed_before_publish_s=time.monotonic()-start,
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     other_upper_bytes=other)
    cross.save(out / "execution.json", execution)
    artifacts["execution.json"] = cross.digest(out / "execution.json")
    check(all(cross.digest(out / k) == v for k, v in artifacts.items()), "output corruption")
    cross.save(out / "verification.pending.json", dict(status="PASS", schema="risk-e94-v1",
               query_authorized=False, artifacts=artifacts, decision=result["decision"]))
    print("ALLOCATED_UPPER_BYTES=" + str(check_budget(out, other)), flush=True)
    os.link(out / "verification.pending.json", out / "verified.json")
    print(json.dumps({k: result[k] for k in ("metrics", "coverage", "decision")}, sort_keys=True))
    print("REPORT_SHA256=" + artifacts["report.json"])
    print("VERIFIED_SHA256=" + cross.digest(out / "verified.json"))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
