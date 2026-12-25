"""T5 CPU-only consumer. Production: run_t5.sbatch; local: --check-sources.

No training, query, extraction, new cosines, E7 scoring or Recent recomputation.
Only Current/Distant are fitted/ranked, on the full frozen old donor bank.
"""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time
import traceback

import numpy as np

from t5_sources import (CORE, REF, RISK, ROOT, RUNTIME, RECENT, RECENT_PINS,
                        REPORT_PIN, PROJECTION_PIN, FREEZE_SHA, FREEZE_REV,
                        SOURCE_PINS, Seal, Snapshot, canonical, check, decode,
                        digest, identity, pinned_sources, read, risk_modules, save, sha)
from t5_eval import evaluate, summary

WEIGHTS = {
    "Current": np.asarray([0]*10 + [1], dtype=np.float64),
    "Distant": np.asarray(list(range(10, 0, -1)) + [11], dtype=np.float64)/66,
}


def histories(meta):
    """Validate causal metadata without map, baseline or label access."""
    check(meta["ego_order"] == ["vx", "vy", "ax", "ay"]
          and meta["temporal_order"] == "oldest_to_current", "history conventions")
    centers, frames = meta["centers"], meta["frames"]
    for rows in (centers, frames):
        check([r["token"] for r in rows] == sorted({r["token"] for r in rows}), "token order")
    used = set()
    commands = {"left": [1, 0, 0, 0], "forward": [0, 1, 0, 0], "right": [0, 0, 1, 0]}
    for c in centers:
        rows = c["frame_rows"]
        check(len(rows) == len(set(rows)) == 11 and
              all(type(i) is int and 0 <= i < len(frames) for i in rows), "history rows")
        seq = [frames[i] for i in rows]
        check([f["token"] for f in seq] == c["frame_ids"] and seq[-1]["token"] == c["token"],
              "frame IDs/row linkage")
        times = [f["timestamp_us"] for f in seq]
        check(all(type(t) is int and t >= 0 for t in times)
              and all(450000 <= b-a <= 550000 for a, b in zip(times, times[1:]))
              and abs(times[-1]-times[0]-5000000) <= 100000, "causal 2Hz -5..0s")
        check(all(f["session_id"] == c["prefix"] and f["log_name"] == seq[-1]["log_name"]
                  and f["index"] == seq[-1]["index"]-10+k for k, f in enumerate(seq))
              and c["command"] in commands and seq[-1]["driving_command"] == commands[c["command"]],
              "history log/prefix/command")
        used.update(rows)
    check(used == set(range(len(frames))), "history frame coverage")
    ego = np.asarray([f["ego_dynamic_state"] for f in frames], dtype=np.float32)
    check(ego.shape == (len(frames), 4) and np.isfinite(ego).all(), "FP32 causal ego")
    return ego[np.asarray([c["frame_rows"] for c in centers], dtype=np.int64)]


def pools(old, new, pairs, cosines):
    check(pairs.dtype == np.int64 and pairs.ndim == 2 and pairs.shape[1] == 2
          and cosines.dtype == np.float32 and cosines.shape == (len(pairs), 11)
          and np.isfinite(cosines).all() and (np.abs(cosines) <= 1.0001).all(), "cross shape/type/finite")
    spans, lo = [], 0
    for i, c in enumerate(new["centers"]):
        ids = np.asarray([j for j, d in enumerate(old["centers"])
                          if c["command"] == d["command"] and c["prefix"] != d["prefix"]],
                         dtype=np.int64)
        hi = lo + len(ids)
        check(len(ids) >= 5 and hi <= len(pairs) and (pairs[lo:hi, 0] == i).all()
              and np.array_equal(pairs[lo:hi, 1], ids), "cross pool/order/index spaces")
        spans.append((lo, hi))
        lo = hi
    check(lo == len(pairs), "cross coverage")
    return spans


def validate_rank(table, ranks, new, spans, columns):
    check(len(table) == len(new["centers"]) == len(spans) and ranks.dtype == np.int64
          and ranks.shape == (spans[-1][1], columns), "rank shape/type")
    for c, row, (lo, hi) in zip(new["centers"], table, spans):
        check(all(row[k] == c[k] for k in ("token", "prefix", "command"))
              and type(row["pool_n"]) is int and row["pool_n"] == hi-lo, "rank metadata alignment")
        for col in range(columns):
            check(np.array_equal(np.sort(ranks[lo:hi, col]), np.arange(lo, hi)),
                  "rank global cross-row permutation")


def load_recent(old, new, pairs, cosines, snapshot):
    """Never iterate/hash all marker artifacts: report is outcome-gated."""
    for name in RECENT_PINS:
        snapshot.add(RECENT / name)
        check(digest(RECENT / name) == RECENT_PINS[name], "Recent external SHA")
    marker = read(RECENT / "verified.json", RECENT_PINS["verified.json"])
    inputs = read(RECENT / "inputs.json", RECENT_PINS["inputs.json"])
    seal = read(RECENT / "score_seal.json", RECENT_PINS["score_seal.json"])
    check(marker["status"] == "PASS" and marker["schema"] == "risk-e94-v1"
          and marker["query_authorized"] is False, "Recent accepted marker")
    for name in ("inputs.json", "scores.json", "ranks.npy", "score_seal.json"):
        check(marker["artifacts"][name] == RECENT_PINS[name], "Recent artifact chain")
    # Checking a SHA string is not opening/hashing report.json.
    check(marker["artifacts"]["report.json"] == REPORT_PIN, "Recent report reference")
    check(seal["schema"] == "risk-e94-scores-v1" and seal["labels_read"] is False
          and seal["identity"] == inputs["identity"]
          and seal["pins"] == inputs["pins"] and seal["offline_pins"] == inputs["offline_pins"],
          "Recent seal/inputs links")
    ident = seal["identity"]
    check(ident["risk"] == RISK and ident["core"] == CORE and ident["reference"] == REF
          and ident["dirty"] is False
          and all(ident["sources"][name] == pin for name, pin in SOURCE_PINS.items()),
          "Recent producer")
    for name in ("scores.json", "ranks.npy"):
        check(seal["artifacts"][name] == RECENT_PINS[name], "Recent score links")
    table = read(RECENT / "scores.json", RECENT_PINS["scores.json"])
    ranks = np.load(RECENT / "ranks.npy", allow_pickle=False)
    check(digest(RECENT / "ranks.npy") == RECENT_PINS["ranks.npy"], "Recent ranks changed")
    spans = pools(old, new, pairs, cosines)
    # Both columns stored, only column zero is used. Do not copy Recent artifacts.
    check(ranks.dtype == np.int64 and ranks.shape == (len(pairs), 2), "Recent ranks schema")
    validate_rank(table, ranks[:, :1], new, spans, 1)
    check(all(type(r["S5_50"]) in (int, float) and math.isfinite(r["S5_50"]) for r in table),
          "Recent S5 finite")
    return table, ranks[:, 0], dict(root=str(RECENT), pins=RECENT_PINS,
                                  column=0, weights="linear11=(1,...,11)/66",
                                  meaning="global cross pairs row indices; never donor IDs",
                                  report_reference=REPORT_PIN, scales=seal["scales"])


def rank_new(cpu, old, new, old_pairs, pairs, cosines):
    donor, target = histories(old), histories(new)
    expected = np.asarray([(i, j) for i, c in enumerate(old["centers"])
                           for j, d in enumerate(old["centers"]) if i < j
                           and c["command"] == d["command"] and c["prefix"] != d["prefix"]],
                          dtype=np.int64).reshape(-1, 2)
    check(old_pairs.dtype == np.int64 and np.array_equal(old_pairs, expected), "old-only unordered pairs")
    spans = pools(old, new, pairs, cosines)
    dv, da = cpu.pair_distances(donor, old_pairs)
    scales = {}
    for mode, weights in WEIGHTS.items():
        sv2, sa2, n = cpu.fit_scales(old_pairs, np.ones(len(donor), dtype=bool), dv, da, weights)
        check(n == len(old_pairs) and all(math.isfinite(x) and x > 0 for x in (sv2, sa2)),
              "full old-only scales")
        scales[mode] = dict(sv2=sv2, sa2=sa2, old_pairs=n, weights=weights.tolist())
    del dv, da, expected
    donor, target = donor.astype(np.float64), target.astype(np.float64)
    tokens = np.asarray([r["token"] for r in old["centers"]])
    ranks = np.empty((len(pairs), 2), dtype=np.int64)
    table = []
    for i, (c, (lo, hi)) in enumerate(zip(new["centers"], spans)):
        ids = pairs[lo:hi, 1]
        delta = target[i]-donor[ids]  # FP64 BEFORE subtraction.
        dv, da = (delta[..., :2]**2).sum(axis=-1), (delta[..., 2:]**2).sum(axis=-1)
        check(np.isfinite(dv).all() and np.isfinite(da).all(), "new-old distance overflow")
        row = dict(token=c["token"], prefix=c["prefix"], command=c["command"], pool_n=hi-lo)
        for col, (mode, weights) in enumerate(WEIGHTS.items()):
            sc = scales[mode]
            score = cpu.scores(cosines[lo:hi], dv, da, sc["sv2"], sc["sa2"], weights)[:, 2]
            check(np.isfinite(score).all(), "new scores finite")
            order = np.lexsort((tokens[ids], -score))
            ranks[lo:hi, col] = lo+order
            row["S5_" + mode] = float(score[order[4]])
        table.append(row)
    validate_rank(table, ranks, new, spans, 2)
    return table, ranks, scales, spans


def seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent):
    with (out / "ranks.npy").open("xb") as stream:
        np.save(stream, ranks, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    save(out / "scores.json", table)
    save(out / "inputs.json", inputs)
    # Read saved, not merely in-memory, values before common seal.
    saved = decode((out / "scores.json").read_bytes())
    saved_ranks = np.load(out / "ranks.npy", allow_pickle=False)
    validate_rank(saved, saved_ranks, new, spans, 2)
    check(saved == table and np.array_equal(saved_ranks, ranks), "saved score/rank roundtrip")
    value = dict(schema="temporal-t5-scores-v1", labels_read=False, identity=source,
                 freeze_revision=FREEZE_REV, freeze_sha256=FREEZE_SHA,
                 scales=scales, recent=recent, columns=["Current", "Distant"],
                 rank_meaning="global cross pairs row indices; offsets by pool_n",
                 artifacts={n: digest(out / n) for n in ("scores.json", "ranks.npy", "inputs.json")})
    save(out / "score_seal.json", value)
    pin = digest(out / "score_seal.json")
    capability = Seal(out, pin)
    print("COMMON_SEAL_SHA256=" + pin, flush=True)
    return capability


def outcomes(capability, labels_module, cpu, old, new, snapshot):
    """All outcome reads/hashes occur inside this post-seal boundary."""
    sealed = capability.verify()
    sealed_table = read(capability.out / "scores.json", sealed["artifacts"]["scores.json"])
    check([{k: row[k] for k in ("token", "prefix", "command")} for row in sealed_table] ==
          [{k: row[k] for k in ("token", "prefix", "command")} for row in new["centers"]],
          "outcome population differs from common seal")
    expected = {r["token"]: r["prefix"] for r in new["centers"]}
    labels, provenance = labels_module.load_labels(RUNTIME, expected)
    check(provenance["projection_sha256"] == PROJECTION_PIN, "E7->E8 projection")
    baseline, used = {}, {}
    # Same accepted transactions, same externally pinned reports/markers, no scorer.
    for run, _, _, marker_pin, report_pin in labels_module.RUNS:
        root = RUNTIME / run
        marker = labels_module._read_pinned(RUNTIME, run + "/verified.json", marker_pin)
        report = labels_module._read_pinned(root, "report.json", report_pin)
        snapshot.add(root / "verified.json")
        snapshot.add(root / "report.json")
        used[str(root / "verified.json")] = marker_pin
        used[str(root / "report.json")] = report_pin
        for row in report["summary"]:
            token = row["token"]
            accepted_name = "accepted/score/" + token + ".json"
            accepted = labels_module._artifact(root, marker, accepted_name)
            attempt = labels_module._accepted_attempt(accepted, token, marker["manifest_sha256"])
            episode_name = attempt + "/episode.json"
            episode = labels_module._artifact(root, marker, episode_name)
            check(token not in baseline and episode["token"] == token
                  and episode["session_id"] == expected[token]
                  and accepted["artifacts"]["episode.json"] == marker["artifacts"][episode_name],
                  "baseline transaction/join")
            value = episode["baseline_metrics"]["pdm_score"]
            check(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                  "baseline local PDM")
            baseline[token] = 100.0*value
            snapshot.add(root / accepted_name)
            snapshot.add(root / episode_name)
            used[str(root / accepted_name)] = marker["artifacts"][accepted_name]
            used[str(root / episode_name)] = marker["artifacts"][episode_name]
    check(set(baseline) == set(labels) == set(expected), "baseline coverage")
    baseline_rows = [dict(token=t, baseline_pp=baseline[t]) for t in sorted(baseline)]
    baseline_pin = sha(canonical(baseline_rows))
    # Independently sealed baseline projection: never reuse no-baseline Risk projection SHA.
    save(capability.out / "baseline.json", baseline_rows)
    check(digest(capability.out / "baseline.json") == baseline_pin, "baseline separate SHA")
    old_labels, reader = cpu.authenticate_labels()
    old_rows = cpu.join(old, old_labels)
    check(len(old_rows) == len({r["token"] for r in old_rows}) == 1180
          and sum(r["R256_pp"] > 20 for r in old_rows) == 75, "old Any-only labels")
    report = read(RECENT / "report.json", REPORT_PIN)
    snapshot.add(RECENT / "report.json")
    used[str(RECENT / "report.json")] = REPORT_PIN
    check(report["score_seal_sha256"] == RECENT_PINS["score_seal.json"]
          and report["offline"]["projection_sha256"] == PROJECTION_PIN
          and report["query_authorized"] is False and report["bank_changed"] is False,
          "Recent report/seal/outcome parity")
    rows = []
    for center in new["centers"]:
        t = center["token"]
        rows.append(dict(token=t, prefix=center["prefix"], command=center["command"],
                         map=labels[t]["map"], y=int(labels[t]["R256_pp"] > 20),
                         R256_pp=labels[t]["R256_pp"], baseline_pp=baseline[t]))
    old_y = {r["token"]: bool(r["R256_pp"] > 20) for r in old_rows}
    old_flags = [old_y[r["token"]] for r in old["centers"]]
    return rows, old_flags, report, reader, dict(new=provenance,
           used_sha256=used,
           baseline_sha256=baseline_pin, baseline_encoding="sorted token; canonical JSON + LF",
           baseline_source="same authenticated E7 accepted episode; baseline_metrics.pdm_score * 100",
           old=dict(identity=reader.identity, used=reader.used))


def top5_hits(ranks, pairs, spans, old_flags):
    check(len(old_flags) > 0 and all(type(v) is bool for v in old_flags), "old labels")
    hits = {m: [] for m in WEIGHTS}
    for lo, hi in spans:
        for col, mode in enumerate(WEIGHTS):
            rows = ranks[lo:lo+5, col]
            check(len(rows) == 5 and ((rows >= lo) & (rows < hi)).all(), "Top5 global cross rows")
            donors = pairs[rows, 1]  # NOT ranks themselves; separate rectangular spaces.
            check(((donors >= 0) & (donors < len(old_flags))).all(), "Top5 donor bounds")
            hits[mode].append(any(old_flags[int(j)] for j in donors))
    return hits


def budget(out, other):
    check(68_000_000_000 <= other <= 299_000_000_000, "audited other allocated-byte bound")
    total = 0
    for path in [out] + list(out.rglob("*")):
        check(not path.is_symlink() and path.resolve(strict=True) == path, "output symlink")
        s = path.stat()
        total += max(s.st_size, getattr(s, "st_blocks", 0)*512)
    check(total <= 900_000_000 and other+total+100_000_000 <= 300_000_000_000, "300GB budget")
    return total


def allocation(out):
    env = os.environ
    job = env["SLURM_JOB_ID"]
    check(job.isdigit() and socket.gethostname().split(".")[0] != "slurm-master01"
          and sys.version_info[:2] == (3, 9) and env.get("T5_AUDIT_OK") == "yes"
          and env.get("SLURM_NNODES") == env.get("SLURM_NTASKS") == "1"
          and env.get("SLURM_CPUS_PER_TASK") == "1", "audited CPU batch launcher required")
    check(env.get("CUDA_VISIBLE_DEVICES") == ""
          and not any(env.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
          and all(env.get(k, "0") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE"))
          and all(env.get(k) == "1" for k in
                  ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")),
          "CPU/no GPU/single thread")
    check(out.parent == RUNTIME and out.name.startswith("t5-" + job + ".")
          and out.resolve(strict=True) == out and out.is_dir()
          and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
          and not list(out.iterdir()), "fresh private output")


def watch_cache(root, marker_pin, snapshot):
    """Snapshot input-only manifests/artifacts before normal integrity loader."""
    marker = read(root / "verified.json", marker_pin)
    snapshot.add(root / "verified.json")
    manifest = read(root / "manifest.json", marker["manifest_sha256"])
    snapshot.add(root / "manifest.json")
    for name in manifest["artifacts"]:
        check(not Path(name).is_absolute() and ".." not in Path(name).parts, "cache artifact path")
        snapshot.add(root / name)
    return manifest


def publication_pins(capability, offline):
    """Keep write-time anchors; never bless current bytes via an output glob."""
    sealed = capability.verify()
    return dict(sealed["artifacts"], **{
        "score_seal.json": capability.pin, "baseline.json": offline["baseline_sha256"]})


def sync_directory(out):
    if os.name == "posix":
        fd = os.open(str(out), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(out, artifacts):
    check(set(artifacts) == {"inputs.json", "scores.json", "ranks.npy", "score_seal.json",
                             "baseline.json", "report.json", "summary.json", "execution.json"},
          "publication artifacts contract")
    check(all(digest(out / n) == h for n, h in artifacts.items()), "publication corruption")
    sealed = Seal(out, artifacts["score_seal.json"]).verify()
    check(all(artifacts[n] == h for n, h in sealed["artifacts"].items()), "publication seal links")
    report = read(out / "report.json", artifacts["report.json"])
    check(report["common_seal_sha256"] == artifacts["score_seal.json"]
          and report["offline"]["baseline_sha256"] == artifacts["baseline.json"],
          "publication baseline/report links")
    save(out / "verification.pending.json", dict(schema="temporal-t5-v1", status="PASS",
         artifacts=artifacts, query_authorized=False, bank_changed=False, labels_after_seal=True))
    os.link(out / "verification.pending.json", out / "verified.json")  # no-clobber, LAST
    try:
        sync_directory(out)
    except BaseException:
        # Roll back only our successful no-clobber link, never a pre-existing marker.
        pending, accepted = (out / n for n in ("verification.pending.json", "verified.json"))
        a, b = pending.stat(), accepted.stat()
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            accepted.unlink()
        raise


def run(out):
    import resource
    allocation(out)
    os.umask(0o077)
    start = time.monotonic()
    try:
        core, ref = Path(os.environ["T5_CORE"]), Path(os.environ["E7_REFERENCE"])
        source = identity(core, ref)
        legacy, labels_module = risk_modules()
        cross, stage, cpu = legacy.helpers(core, ref)
        other = int(os.environ["T5_OTHER_UPPER_BYTES"])
        budget(out, other)
        snapshot = Snapshot()
        m0 = watch_cache(legacy.OLD, legacy.PINS["old"], snapshot)
        m1 = watch_cache(legacy.NEW, legacy.PINS["cross"], snapshot)
        snapshot.add(legacy.PREFLIGHT)
        # Exact accepted E9.1/cache/split/execution chain, never prepare or re-verify E9.
        old, new, old_pairs, pairs, cosines = legacy.caches(cross, stage)
        check(dict(Counter(c["command"] for c in old["centers"])) ==
              dict(forward=755, left=285, right=140)
              and dict(Counter(c["command"] for c in new["centers"])) ==
              dict(forward=1196, left=453, right=198), "frozen command counts")
        recent_table, recent_rank, recent_link = load_recent(old, new, pairs, cosines, snapshot)
        recent_inputs = read(RECENT / "inputs.json", RECENT_PINS["inputs.json"])
        check(recent_inputs["pins"] == legacy.PINS and
              recent_inputs["offline_pins"] == labels_module.PINS,
              "Recent upstream pins")
        table, ranks, scales, spans = rank_new(cpu, old, new, old_pairs, pairs, cosines)
        check(all(s["old_pairs"] == 319102 for s in scales.values()), "frozen scale pairs")
        inputs = dict(identity=source, pins=legacy.PINS, offline_pins=labels_module.PINS,
                      recent=recent_link, roots=[str(legacy.OLD), str(legacy.NEW), str(legacy.PREFLIGHT)],
                      row_order=dict(old_observations=m0["artifacts"]["observations.json"],
                                     new_observations=m1["artifacts"]["observations.json"],
                                     cross_pairs=m1["artifacts"]["arrays/pairs.npy"]),
                      bank_changed=False, query_authorized=False)
        snapshot.recheck()
        capability = seal_scores(out, table, ranks, scales, new, spans, source, inputs, recent_link)
        # No outcome file has been opened or hashed above this line.
        rows, old_flags, report, reader, offline = outcomes(
            capability, labels_module, cpu, old, new, snapshot)
        artifacts = publication_pins(capability, offline)
        scores = {m: [r["S5_" + m] for r in table] for m in WEIGHTS}
        scores["Recent"] = [r["S5_50"] for r in recent_table]
        hits = top5_hits(ranks, pairs, spans, old_flags)
        result = evaluate(rows, scores, hits, report)
        result.update(common_seal_sha256=capability.pin, offline=offline,
                      revisions=source, units="fractions in JSON; percentage points in summary",
                      query_authorized=False, bank_changed=False)
        text = summary(result)
        artifacts["report.json"] = save(out / "report.json", result)
        artifacts["summary.json"] = save(out / "summary.json", dict(text=text))
        reader.recheck()
        snapshot.recheck()
        capability.verify()
        for path, pin in offline["used_sha256"].items():
            check(digest(Path(path)) == pin, "outcome source mutation " + path)
        check(identity(core, ref) == source, "checkout/source mutation")
        for name, pin in RECENT_PINS.items():
            check(digest(RECENT / name) == pin, "Recent mutation")
        check(digest(RECENT / "report.json") == REPORT_PIN, "Recent report mutation")
        check(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
              "forbidden model/scorer import")
        torch = sys.modules.get("torch")
        check(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
        execution = dict(identity=source, command=sys.argv, executable=sys.executable,
             python=sys.version, numpy=np.__version__, platform=platform.platform(),
             torch=None if torch is None else torch.__version__,
             host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
             exit_status=0, elapsed_before_publish_s=time.monotonic()-start,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             allocation={k: os.environ.get(k) for k in
                         ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                          "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                          "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
             other_upper_bytes=other, output_allocated_upper_bytes=budget(out, other),
             gpu=False, training=False, scoring=False, query_authorized=False,
             accepted_computations_repeated=False)
        artifacts["execution.json"] = save(out / "execution.json", execution)
        budget(out, other)
        publish(out, artifacts)
        print(text, end="", flush=True)
        print("REPORT_SHA256=" + artifacts["report.json"])
        print("VERIFIED_SHA256=" + digest(out / "verified.json"))
    except BaseException:
        # No accepted marker on STOP; no automatic retry/fallback/subpopulation.
        if not (out / "verified.json").exists() and not (out / "failure.json").exists():
            save(out / "failure.json", dict(status="STOP", exit_status=1,
                 elapsed_s=time.monotonic()-start, error=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if args.check_sources:
        check(args.out is None, "--check-sources takes no output")
        sources = pinned_sources()
        risk_modules()
        print("PINNED_GIT_SOURCES_PASS", len(sources), "numpy", np.__version__)
    else:
        check(args.out is not None, "output required")
        run(args.out)


if __name__ == "__main__":
    main()
