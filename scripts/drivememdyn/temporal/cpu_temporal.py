"""Fixed H1-v1 5s recency contrast; CPU, bank-only, ungated 50/50.

Production: run_temporal.sbatch (accepted clean Temporal checkout).
No inference, query access, fitting of model parameters or gate selection.
"""
import argparse
import importlib.metadata
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
H1 = HERE.parent / "data_astra" / "h1"
sys.path.insert(0, str(H1))
import rank_audit as h

c, np, d, require = h.c, h.np, h.d, h.require
AUDIT = c.BASE / "h1-rank-audit-367493.Kyh8bfro"
AUDIT_PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
SCHEMA = "temporal-h1-v1-fixed-current-recency-v1"
SCOPE = h.SCOPE
MODES = ("recent", "uniform_past", "distant")
SLICES = ("full", "without_sg")
COHORTS = ("all", "R256_gt20", "baseline_ge95")
# (minuend, subtrahend): positive is more hits for the first mode.
COMPARISONS = (("recent", "distant"), ("recent", "uniform_past"),
               ("uniform_past", "distant"))
RANK_KEYS = ("offsets", "donors", "scores")
ARTIFACTS = {"folds.jsonl", "centers.jsonl", "per_center.jsonl", "report.json",
             "summary.txt", "execution.json", "provenance.json"} | {
                 s + "-" + m + "-" + k + ".npy"
                 for s in SLICES for m in MODES for k in RANK_KEYS}


def weights(mode):
    require(mode in MODES, "Unknown temporal mode")
    past = {"recent": list(range(1, 11)), "uniform_past": [5.5] * 10,
            "distant": list(range(10, 0, -1))}[mode]
    return np.array(past + [11], dtype=np.float64) / 66.


def protocol():
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
        hypothesis="Does allocation of fixed past mass toward recent vs distant frames change donor support?",
        baseline="recent = frozen H1.1 linear11",
        controlled_change="past weights only; fixed current 11/66 and past 55/66; 5s/11 aligned frames",
        weights={m: weights(m).tolist() for m in MODES},
        split=c.protocol()["split"], eligibility=c.protocol()["eligibility"],
        ranking=c.protocol()["ranking"], scale=c.protocol()["scale"],
        similarity=c.protocol()["similarity"], visual_dynamic=[0.5, 0.5],
        gates=None, k=5, outcomes="H1.1 verified centers; joined for evaluation AFTER ranking",
        metric="any donor R256_pp>20 in first min(5,n); empty=false; no sign/vote abstention",
        cohorts=list(COHORTS), denominator="all active centers in cohort, including empty/no support",
        independent_unit="whole prefix (LOPO); physical independence unproven",
        acceptance="Recent top5 IDs, visual/dynamic/total within 2e-12 absolute/relative, counts, "
                   "fold scales and center identities match pinned H1.1; otherwise STOP without marker",
        stop="No tuning or additional modes/mixtures; failed parity is not an experiment result",
        primary="recent_minus_distant on R256_gt20; gains are hits only for Recent",
        uncertainty="omit one center prefix from paired outcomes, ranks unchanged; not a CI",
        limitations=["Donor experience, NOT query gain or trajectory correction.",
                     "Bank-only descriptive contrast, not prospective evaluation.",
                     "No model/scorer/query/raw data/future-track access.",
                     "No proof of causal provenance of precomputed ego.",
                     "Synthetic tests are engineering evidence only.",
                     "Spatial maps verified by H1 loader then released; stat rechecked at exit."])


class Reference:
    """Only whitelisted H1.1 payloads, pinned SHA and exact spatial provenance."""
    def __init__(self, root=AUDIT, pin=AUDIT_PIN):
        self.root, self.pin = root, pin
        self.reader, self.used, self.used_folds = d.Reader({}), {}, set()
        self.marker = d.decode(self.reader.raw(root / "verified.json", pin))
        m = self.marker
        require(m["status"] == "PASS" and m["schema"] == h.SCHEMA and m["scope"] == h.SCOPE
                and m["query_authorized"] is False, "Unaccepted H1.1 marker")
        self.report = self.json("report.json")
        h.close({k: self.report[k] for k in h.protocol()}, h.protocol(), "H1.1 protocol")
        self.provenance = self.json("provenance.json")
        require(self.provenance == m["provenance"] == self.report["provenance"],
                "H1.1 provenance links")
        self.execution = self.json("execution.json")
        require(self.execution["exit_status"] == 0 and self.execution["dirty"] is False
                and all(self.execution[k] is False for k in
                        ("gpu", "inference", "scoring", "training", "tuning", "query_authorized")),
                "H1.1 execution not accepted")
        self.centers = list(self.lines("centers.jsonl"))
        self.folds = {}
        for row in self.lines("folds.jsonl"):
            key = row["slice"], row["held_prefix"]
            require(key not in self.folds, "Duplicate H1.1 fold")
            self.folds[key] = row

    def path(self, name):
        allowed = {"report.json", "provenance.json", "execution.json", "centers.jsonl",
                   "folds.jsonl"} | {
                       s + "-linear11-" + k + ".npy" for s in SLICES for k in RANK_KEYS}
        require(name in allowed, "Unexpected H1.1 payload")
        pin = self.marker["artifacts"][name]
        self.used[name] = pin
        return self.root / name, pin

    def json(self, name):
        path, pin = self.path(name)
        return d.decode(self.reader.raw(path, pin))

    def lines(self, name):
        path, pin = self.path(name)
        yield from h.stream_jsonl(path, pin)

    def bind(self, manifest, metadata, expected=True):
        require(self.provenance["cache"] == dict(root=str(c.CACHE),
                    verified_sha256=c.CACHE_PIN, manifest_sha256=d.digest(c.CACHE / "manifest.json"),
                    artifacts=manifest["artifacts"]), "H1.1/spatial binding")
        require(len(self.centers) == len(metadata["centers"]), "H1.1 center count")
        labels = []
        for i, (ref, center) in enumerate(zip(self.centers, metadata["centers"])):
            require(type(ref["center_index"]) is int and ref["center_index"] == i
                    and ref["token"] == center["token"] and ref["prefix"] == center["prefix"]
                    and ref["command"] == center["command"]
                    and type(ref["y"]) is int and ref["y"] == int(ref["R256_pp"] > 20),
                    "H1.1 center identity/index/label mismatch")
            fs = [metadata["frames"][j] for j in center["frame_rows"]]
            # H1.1 centers omit temporal fields. Get these ONLY from verified spatial
            # metadata; c.join checks exact 11 IDs, 5s timing, log/prefix/command links.
            labels.append(dict(token=ref["token"], session_id=ref["prefix"],
                command=ref["command"], map=ref["map"], baseline_pp=ref["baseline_pp"],
                R256_pp=ref["R256_pp"], frame_ids=center["frame_ids"],
                log_name=fs[-1]["log_name"], timestamp_us=fs[-1]["timestamp_us"],
                end_us=fs[-1]["timestamp_us"], start_us=fs[0]["timestamp_us"]))
        return c.join(metadata, labels, expected)

    def fold(self, name, held, train_n, test_n, mode, scales):
        if mode != "recent":
            return
        key = name, held
        require(key in self.folds and key not in self.used_folds, "Missing/duplicate H1.1 fold")
        row = self.folds[key]
        require(row["train_n"] == train_n and row["test_n"] == test_n, "H1.1 fold counts")
        h.close(scales, row["scales"]["linear11"], "H1.1 Recent fold scales")
        self.used_folds.add(key)

    def ranks(self, name, active):
        arrays = {}
        for k in RANK_KEYS:
            path, pin = self.path(name + "-linear11-" + k + ".npy")
            require(d.digest(path) == pin, "H1.1 ranking corruption")
            arrays[k] = np.load(path, mmap_mode="r", allow_pickle=False)
        offsets, donors, scores = (arrays[k] for k in RANK_KEYS)
        require(str(offsets.dtype) == str(donors.dtype) == "int64"
                and str(scores.dtype) == "float64"
                and offsets.shape == (len(active)+1,) and donors.ndim == 1
                and scores.shape == (len(donors), 3) and offsets[0] == 0
                and offsets[-1] == len(donors) and (np.diff(offsets) >= 0).all()
                and (np.diff(offsets)[~active] == 0).all()
                and ((donors >= 0) & (donors < len(active))).all()
                and np.isfinite(scores).all(), "H1.1 rank array schema")
        return dict(arrays, active=active)

    def recheck(self):
        require(self.used_folds == set(self.folds), "Unused/extra H1.1 folds")
        self.reader.recheck()
        for name, pin in self.used.items():
            require(d.digest(self.root / name) == pin, "H1.1 input changed: " + name)


def build_rankings(rows, pairs, visual, dv, da, active, name, reference, stream, modes=MODES):
    """Identity-only rows: outcomes cannot enter ranking or scale estimation."""
    require(all(set(r) == {"token", "session_id", "command", "map"} for r in rows),
            "Ranking accepts identity/slice metadata only, no outcomes")
    tokens = [r["token"] for r in rows]
    prefixes = np.array([r["session_id"] for r in rows])
    edges = c.adjacency(pairs, len(rows))
    lengths = np.zeros(len(rows), dtype=np.int64)
    for i in np.flatnonzero(active):
        slots = edges[i]
        donor = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
        lengths[i] = int(active[donor].sum())
    offsets = np.zeros(len(rows)+1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total = int(offsets[-1])
    result = {m: dict(offsets=offsets.copy(), donors=np.empty(total, dtype=np.int64),
                      scores=np.empty((total, 3), dtype=np.float64), active=active.copy())
              for m in modes}
    for held in sorted(set(prefixes[active])):
        train = active & (prefixes != held)
        test = np.flatnonzero(active & (prefixes == held))
        for mode, dataset in result.items():
            w = weights(mode)
            sv2, sa2, n_pairs = c.fit_scales(pairs, train, dv, da, w)
            scales = dict(sigma_v2=sv2, sigma_a2=sa2, eligible_train_pairs=n_pairs,
                          weights=w.tolist())
            reference.fold(name, str(held), int(train.sum()), len(test), mode, scales)
            c.write_line(stream, dict(slice=name, held_prefix=str(held), mode=mode,
                train_n=int(train.sum()), test_n=len(test), scales=scales))
            for i in test:
                slots = edges[i]
                donor = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
                keep = train[donor]
                slots, donor = slots[keep], donor[keep]
                sc = c.scores(visual[slots], dv[slots], da[slots], sv2, sa2, w)
                pool, ranked = c.rank_pool(donor, sc, tokens, None)
                lo, hi = int(offsets[i]), int(offsets[i+1])
                require(len(pool) == hi-lo and len(set(pool.tolist())) == len(pool)
                        and all(rows[j]["session_id"] != held and active[j]
                                and rows[j]["command"] == rows[i]["command"] for j in pool),
                        "Donor count/LOPO/command/slice mismatch")
                dataset["donors"][lo:hi], dataset["scores"][lo:hi] = pool, ranked
    return result


def compare_recent(rows, name, actual, reference):
    ref = reference.ranks(name, actual["active"])
    require(np.array_equal(actual["offsets"], ref["offsets"]), "Recent donor counts mismatch")
    max_delta = 0.
    for i in np.flatnonzero(actual["active"]):
        pool, sc = h.get_rank(actual, i)
        other, osc = h.get_rank(ref, i)
        require(np.array_equal(np.sort(pool), np.sort(other)), "Recent eligible donors mismatch")
        require(np.array_equal(pool[:5], other[:5]), "Recent top5 IDs mismatch")
        # Match H1.1 math.isclose's max(abs, rel), not allclose's sum(abs, rel).
        h.close(sc[:5].tolist(), osc[:5].tolist(), "Recent top5 scores")
        if len(pool):
            max_delta = max(max_delta, float(np.max(np.abs(sc[:5]-osc[:5]))))
    population = reference.report["populations"][name]["linear11"]
    require(population["directed_pairs"] == len(actual["donors"])
            and population["centers"] == int(actual["active"].sum()), "H1.1 population counts")
    hits = evaluate(rows, actual)
    for cohort in COHORTS:
        mask = actual["active"] & c.cohort_mask(rows, cohort)
        ref_metric = population["ungated"][cohort]["at_k"]["5"]
        require(ref_metric["queries"] == int(mask.sum()), "H1.1 cohort counts")
        h.close(c.ratio(int(hits["hit"][mask].sum()), int(mask.sum())),
                ref_metric["actual"]["hit"], "H1.1 Recent Any-Top5")
    return dict(centers=int(actual["active"].sum()), directed_pairs=len(actual["donors"]),
                top5_max_abs_delta=max_delta, tolerance=h.TOL)


def evaluate(rows, dataset):
    n = np.diff(dataset["offsets"])
    hit, support = np.zeros(len(rows), dtype=bool), np.zeros(len(rows), dtype=bool)
    for i in np.flatnonzero(dataset["active"]):
        pool, _ = h.get_rank(dataset, i)
        y = np.array([rows[j]["R256_pp"] > 20 for j in pool], dtype=bool)
        hit[i], support[i] = bool(y[:5].any()), bool(y.any())
    return dict(n=n, hit=hit, support=support)


def paired(before, after, mask):
    n = int(mask.sum())
    b, a = before[mask], after[mask]
    gains, losses = int((~b & a).sum()), int((b & ~a).sum())
    return dict(denominator=n, before_hits=int(b.sum()), after_hits=int(a.sum()),
                gains=gains, losses=losses, both=int((b & a).sum()),
                neither=int((~b & ~a).sum()), net=gains-losses,
                delta_pp=100*c.ratio(gains-losses, n) if n else None)


def prefix_range(groups, cohort, key):
    """Jackknife-style sensitivity on the existing center outcomes, not a refit."""
    total = groups["all_prefixes"][cohort]["paired"][key]
    deltas = []
    for prefix, group in groups.items():
        if prefix == "all_prefixes":
            continue
        excluded = group[cohort]["paired"][key]
        n = total["denominator"] - excluded["denominator"]
        if n:
            deltas.append(100 * (total["net"] - excluded["net"]) / n)
    return dict(valid=len(deltas), omitted_empty=len(groups)-1-len(deltas),
                min_pp=min(deltas, default=None), max_pp=max(deltas, default=None))


def analyze(rows, datasets, stream):
    report = {}
    for name, modes in datasets.items():
        active = modes["recent"]["active"]
        ev = {m: evaluate(rows, ds) for m, ds in modes.items()}
        for m in MODES:
            require(np.array_equal(ev[m]["n"], ev["recent"]["n"])
                    and np.array_equal(ev[m]["support"], ev["recent"]["support"]),
                    "Temporal donor support/count pairing changed")
        groups = {}
        for prefix in [None] + sorted({rows[i]["session_id"] for i in np.flatnonzero(active)}):
            prefix_mask = np.array([prefix is None or r["session_id"] == prefix for r in rows])
            cohorts = {}
            for cohort in COHORTS:
                mask = active & prefix_mask & c.cohort_mask(rows, cohort)
                n = int(mask.sum())
                metrics = {m: dict(denominator=n, hits=int(ev[m]["hit"][mask].sum()),
                    fraction=c.ratio(int(ev[m]["hit"][mask].sum()), n),
                    empty_pool=int((ev[m]["n"][mask] == 0).sum()),
                    support=int(ev[m]["support"][mask].sum())) for m in MODES}
                contrasts = {a + "_minus_" + b: paired(ev[b]["hit"], ev[a]["hit"], mask)
                             for a, b in COMPARISONS}
                cohorts[cohort] = dict(modes=metrics, paired=contrasts)
            groups["all_prefixes" if prefix is None else prefix] = cohorts
        for cohort, item in groups["all_prefixes"].items():
            item["omit_one_prefix"] = {k: prefix_range(groups, cohort, k) for k in item["paired"]}
        report[name] = dict(directed_pairs=len(modes["recent"]["donors"]), groups=groups)
        for i in np.flatnonzero(active):
            center_modes = {}
            recent_pool, _ = h.get_rank(modes["recent"], i)
            for m, ds in modes.items():
                pool, sc = h.get_rank(ds, i)
                require(np.array_equal(np.sort(pool), np.sort(recent_pool)), "Donor set changed")
                center_modes[m] = dict(n=int(ev[m]["n"][i]), k=min(5, len(pool)),
                    any_top5=bool(ev[m]["hit"][i]), support=bool(ev[m]["support"][i]),
                    neighbors=[dict(center_index=int(j), token=rows[j]["token"],
                        y=int(rows[j]["R256_pp"] > 20), visual=float(s[0]),
                        dynamic=float(s[1]), total=float(s[2])) for j, s in zip(pool[:5], sc[:5])])
            c.write_line(stream, dict(slice=name, center_index=int(i), token=rows[i]["token"],
                prefix=rows[i]["session_id"], baseline_pp=rows[i]["baseline_pp"],
                R256_pp=rows[i]["R256_pp"], modes=center_modes,
                paired_hit_delta={a + "_minus_" + b: int(ev[a]["hit"][i])-int(ev[b]["hit"][i])
                                   for a, b in COMPARISONS}))
    return report


def decision(populations):
    """Descriptive follow-up rule, deliberately independent of technical PASS."""
    checks = {}
    for name in SLICES:
        groups = populations[name]["groups"]["all_prefixes"]
        large = groups["R256_gt20"]
        bounds = large["omit_one_prefix"]["recent_minus_distant"]
        checks[name] = dict(
            beats_distant=large["paired"]["recent_minus_distant"]["net"] > 0,
            beats_uniform_past=large["paired"]["recent_minus_uniform_past"]["net"] > 0,
            stable_positive=(bounds["omitted_empty"] == 0 and bounds["min_pp"] is not None
                             and bounds["min_pp"] > 0))
    increased = {name: [key for key, counts in populations[name]["groups"]["all_prefixes"]
                         ["baseline_ge95"]["paired"].items()
                         if key.startswith("recent_minus_") and counts["net"] > 0]
                 for name in SLICES}
    return dict(continue_recency_check=all(all(v.values()) for v in checks.values()),
                checks=checks, increased_good_center_signals=increased,
                review_tradeoff=any(increased.values()))


def source_identity():
    require(Path(c.git("rev-parse", "--show-toplevel")) == Path.cwd(), "Checkout root required")
    require(c.git("branch", "--show-current") in ("", "DriveMemDyn-Temporal"), "Wrong branch")
    require(not c.git("status", "--porcelain", "--untracked-files=all"),
            "Clean accepted checkout required")
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.sbatch"))
    files += list(H1.glob("*.py")) + list(H1.glob("*.sbatch")) + list(H1.glob("*.md"))
    files += [H1.parent / n for n in ("a9_gpu_replay.py", "a9_replay.py", "a9_transfer.py",
              "a8_runtime.py", "a8_preflight.py", "a8_contract.py", "catalog_tables.py")]
    files += [H1.parent / "a9_8/diagnose.py", H1.parent.parent / "replay_temporal.py"]
    revision = c.git("rev-parse", "HEAD")
    require(revision == os.environ.get("TEMPORAL_REVISION"), "Unexpected Temporal revision")
    return dict(revision=revision, dirty=False,
                sources={str(p.relative_to(Path.cwd())): d.digest(p) for p in files})


def output_guard(out):
    require(out.parent == c.BASE and out.name.startswith("temporal-h1-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private RUN_DIR required")


def publish_marker(out, artifacts, provenance):
    require(set(artifacts) == ARTIFACTS
            and all(d.digest(out / n) == pin for n, pin in artifacts.items()), "Output corruption")
    marker = dict(status="PASS", schema=SCHEMA, scope=SCOPE, query_authorized=False,
                  artifacts=artifacts, provenance=provenance)
    d.save(out / "verification.pending.json", d.canonical(marker))
    os.link(out / "verification.pending.json", out / "verified.json")
    if os.name == "posix":
        fd = os.open(str(out), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def verify_output(out, pin):
    reader = d.Reader({})
    marker = d.decode(reader.raw(out / "verified.json", pin))
    require(marker["status"] == "PASS" and marker["schema"] == SCHEMA
            and marker["scope"] == SCOPE and marker["query_authorized"] is False
            and set(marker["artifacts"]) == ARTIFACTS, "Unaccepted Temporal output")
    require({p.name for p in out.iterdir()} <= ARTIFACTS | {
        "verified.json", "verification.pending.json"}, "Unexpected output files")
    for name, sha in marker["artifacts"].items():
        require(d.digest(out / name) == sha, "Output corruption: " + name)
    report = d.decode(reader.raw(out / "report.json", marker["artifacts"]["report.json"]))
    provenance = d.decode(reader.raw(out / "provenance.json", marker["artifacts"]["provenance.json"]))
    require(report["provenance"] == marker["provenance"] == provenance, "Output provenance link")
    h.close({k: report[k] for k in protocol()}, protocol(), "Temporal output protocol")
    reader.recheck()
    return marker


def run(out):
    c.allocation(os.environ, socket.gethostname(), sys.version_info)
    output_guard(out)
    os.umask(0o077)
    identity, start = source_identity(), time.monotonic()
    try:
        ref = Reference()
        import gpu_stage as g
        manifest, metadata, arrays = g.load_cache(c.CACHE, c.CACHE_PIN)
        h.frozen_sizes(manifest)
        paths = [c.CACHE / n for n in manifest["artifacts"]]
        paths += [c.CACHE / "verified.json", c.CACHE / "manifest.json"]
        stats = {str(p): c.stable_stat(p) for p in paths}
        del arrays["features"]
        rows = ref.bind(manifest, metadata)
        identities = [{k: r[k] for k in ("token", "session_id", "command", "map")} for r in rows]
        pairs, visual = np.array(arrays["pairs"], copy=True), np.array(arrays["cosines"], copy=True)
        del arrays
        frames = np.array([f["ego_dynamic_state"] for f in metadata["frames"]], dtype=np.float32)
        ego = frames[np.array([cc["frame_rows"] for cc in metadata["centers"]], dtype=np.int64)]
        dv, da = c.pair_distances(ego, pairs)
        datasets, parity = {}, {}
        with (out / "folds.jsonl").open("xb") as stream:
            # Complete and validate Recent BEFORE computing the changed modes.
            for name in SLICES:
                active = np.array([name == "full" or r["map"] != c.SG for r in rows], dtype=bool)
                datasets[name] = build_rankings(identities, pairs, visual, dv, da, active, name,
                                                ref, stream, ("recent",))
                h.directed_sizes(name, datasets[name])
                parity[name] = compare_recent(rows, name, datasets[name]["recent"], ref)
            for name in SLICES:
                active = datasets[name]["recent"]["active"]
                datasets[name].update(build_rankings(identities, pairs, visual, dv, da, active,
                    name, ref, stream, ("uniform_past", "distant")))
                h.directed_sizes(name, datasets[name])
                h.save_rankings(out, name, datasets[name])
            stream.flush()
            os.fsync(stream.fileno())
        with (out / "centers.jsonl").open("xb") as stream:
            for center in ref.centers:
                c.write_line(stream, center)
            stream.flush()
            os.fsync(stream.fileno())
        with (out / "per_center.jsonl").open("xb") as stream:
            populations = analyze(rows, datasets, stream)
            stream.flush()
            os.fsync(stream.fileno())
        require(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
                "Model/scorer imports forbidden")
        torch = sys.modules.get("torch")
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
        ref.recheck()
        for path, before in stats.items():
            require(c.stable_stat(Path(path)) == before, "Spatial cache changed")
        for name in ("observations.json", "arrays/pairs.npy", "arrays/cosines.npy"):
            require(d.digest(c.CACHE / name) == manifest["artifacts"][name]["sha256"], "Payload changed")
        require(d.digest(c.CACHE / "verified.json") == c.CACHE_PIN, "Spatial marker changed")
        require(source_identity() == identity, "Checkout changed during run")
        provenance = dict(cache=ref.provenance["cache"], labels="verified H1.1 centers, evaluation only",
            h1_1=dict(root=str(ref.root), verified_sha256=ref.pin, used_artifacts=ref.used,
                      execution_revision=ref.execution["revision"]))
        import resource
        execution = dict(identity, command=sys.argv, executable=sys.executable, python=sys.version,
            platform=platform.platform(), host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
            packages={n: importlib.metadata.version(n) for n in ("numpy", "torch")},
            elapsed_before_publish_s=time.monotonic()-start, exit_status=0,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=False, inference=False, scoring=False, training=False, tuning=False,
            query_authorized=False, allocation={k: os.environ.get(k) for k in
                ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                 "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES") + d.THREADS})
        follow_up = decision(populations)
        report = dict(protocol(), populations=populations, recent_parity=parity, provenance=provenance,
                      descriptive_decision=follow_up)
        lines = ["slice | cohort | denominator | Recent | Uniform Past | Distant (Any-Top5 counts)"]
        for name in SLICES:
            for cohort in COHORTS:
                item = populations[name]["groups"]["all_prefixes"][cohort]["modes"]
                lines.append("%s | %s | %d | %d | %d | %d" % (name, cohort,
                    item["recent"]["denominator"], *(item[m]["hits"] for m in MODES)))
        lines.append("slice | cohort | contrast | gains | losses | delta pp | omit-one-prefix min/max pp")
        for name in SLICES:
            for cohort in ("R256_gt20", "baseline_ge95"):
                item = populations[name]["groups"]["all_prefixes"][cohort]
                for key, counts in item["paired"].items():
                    bounds = item["omit_one_prefix"][key]
                    lines.append(" | ".join(map(str, (name, cohort, key, counts["gains"],
                        counts["losses"], counts["delta_pp"], bounds["min_pp"], bounds["max_pp"]))))
        lines.append("Descriptive decision: " + str(follow_up))
        text = "\n".join(lines) + "\nDonor support only; no significance/query-gain claim.\n"
        for name, value in (("report.json", report), ("execution.json", execution),
                            ("provenance.json", provenance)):
            d.save(out / name, d.canonical(value))
        d.save(out / "summary.txt", text.encode("utf-8"))
        artifacts = {name: d.digest(out / name) for name in ARTIFACTS}
        publish_marker(out, artifacts, provenance)
        print(text, end="", flush=True)
        print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
        print("TEMPORAL H1 FIXED-CURRENT CPU PASS", flush=True)
    except BaseException:
        if not (out / "verified.json").exists():
            d.save(out / "failure.json", d.canonical(
                dict(exit_status=1, elapsed_s=time.monotonic()-start, error=traceback.format_exc())))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("run").add_argument("out", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("out", type=Path)
    verify.add_argument("--marker-sha256", required=True)
    args = parser.parse_args()
    if args.phase == "run":
        run(args.out)
    else:
        verify_output(args.out, args.marker_sha256)
        print("TEMPORAL OUTPUT INTEGRITY PASS")


if __name__ == "__main__":
    main()
