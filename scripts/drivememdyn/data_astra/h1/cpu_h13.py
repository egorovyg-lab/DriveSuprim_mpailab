"""H1.3a CPU extension of immutable H1.2. Normal entry: run_h13.sbatch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import os
from pathlib import Path
import platform
import socket
import sys
import time
import traceback
import warnings

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import cpu_h12 as h
import h12_features as f
import h13_features as features
import h13_metrics as metrics
import h13_baseline as baseline

c, d, r, require = h.c, h.d, h.r, h.require
SCHEMA = "h1.3a-cpu-risk-logistic-v1"
SCOPE = "bank_only_compact_history_and_centered_similarity_regret_interactions"


def protocol():
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
        inherited_H1_2=h.protocol(),
        hypothesis="Acompact tests history compression; Crel tests relative similarity x regret "
                   "beyond pinned C and conditionally shuffled Drel. Benefit is unproven.",
        methods=dict(Acompact="560: sum_i pooled_visual_i*i/66, i=1..11 oldest to current; "
                     "unchanged 44 ego + 4 command; no retrieval; fitted once per fold",
            Crel="original C (40) + five (total_j - mean(real selected Top5 totals))*R_j_pp "
                 "on RAW values before StandardScaler; padding zero",
            Drel="same five H1.2 joint outcome permutations, same ordinary Top5; 45 columns"),
        comparison_H1_2=dict(root=str(baseline.ROOT), verified_sha256=baseline.PIN,
            revision=baseline.REVISION, use="A/B/C/D OOF comparisons ONLY; never model inputs"),
        primary="full AP Crel-C, both predeclared mixtures .5/.75, no mixture selection",
        additional=["Crel-B", "Crel-mean(Drel metrics)", "Acompact-A", "Crel-Acompact"],
        evaluation="inherited AP/PR, cohorts, .5 diagnostics; paired prefix bootstrap 2000 "
                   "seed42, no refit; pooled OOF budgets ceil(5/10/20% N), exact k with "
                   "descending score/token ascending ties; 208 full only; descriptive budgets",
        acceptance="immutable H1.2 sources/protocol/revision/inputs/folds/OOF alignment, "
            "H1.1 ranks and every H1.2 scale/permutation context parity; finite converged fits; "
            "complete OOF; marker last. Runner PASS is not scientific/practical success.",
        stop="inherited H1.2 fail-closed; ANY baseline/parity mismatch => no accepted marker",
        limitations=h.protocol()["limitations"] + [
            "No agreed minimum practical effect: do not claim practical success.",
            "Descriptive exact-k budgets may split exact score ties; not a score threshold."])


def outer_fold(bank, active, population, held, grid=h.C_GRID, splits=h.INNER_SPLITS):
    train, test = active & (bank.prefixes != held), active & (bank.prefixes == held)
    y = (bank.outcomes[:, 0] > 20).astype(int)
    inner = f.group_folds(bank.rows, train, splits)
    keys = [(a, model) for a in f.WEIGHTS for model in features.methods(bank.repeats)
            if model != "Acompact" or a == .5]
    candidates = {key: np.full((len(grid), bank.n), np.nan) for key in keys}
    evidence = dict(held_prefix=str(held), population=population,
        train_prefixes=sorted(set(bank.prefixes[train].tolist())),
        test_tokens=bank.tokens[test].tolist(), inner_validation_prefixes=inner,
        inner=[], selection={})
    for validation in inner:
        val = train & np.isin(bank.prefixes, validation)
        fit = train & ~val
        trace = []
        x = bank.context(fit, val, population, trace)
        normalizers = {}
        for key in keys:
            a, model = key
            xt, xv, norm = h.normalized(x[a][model], fit, val)
            normalizers[str(key)] = norm
            for g, regularization in enumerate(grid):
                pred, _ = h.fit_predict(xt, y[fit], xv, regularization)
                candidates[key][g, val] = pred
        evidence["inner"].append(dict(validation_prefixes=validation,
                                     contexts=trace, normalizers=normalizers))
    trace = []
    x = bank.context(train, test, population, trace)
    evidence["final_contexts"] = trace
    evidence["H1.2_context_parity"] = "PASS" if bank.baseline is not None else "synthetic-unbound"
    forecasts = {a: {} for a in f.WEIGHTS}
    for key in keys:
        a, model = key
        require(np.isfinite(candidates[key][:, train]).all() and len(set(y[train])) == 2,
                "Incomplete/single-class inner OOF")
        ap = [float(h.average_precision_score(y[train], pred[train])) for pred in candidates[key]]
        best = min(range(len(grid)), key=lambda g: (-ap[g], grid[g]))
        xt, xe, norm = h.normalized(x[a][model], train, test)
        pred, fit_evidence = h.fit_predict(xt, y[train], xe, grid[best])
        forecasts[a][model] = pred
        evidence["selection"][str(key)] = dict(C=grid[best], inner_AP=ap,
            normalizer=norm, fit=fit_evidence)
    forecasts[.75]["Acompact"] = forecasts[.5]["Acompact"].copy()
    evidence["test_support"] = {str(a): {
        model: None if model == "Acompact" else x[a]["Crel"][test, 27].astype(int).tolist()
        for model in features.methods(bank.repeats)} for a in f.WEIGHTS}
    return np.flatnonzero(test), forecasts, evidence


def train_population(bank, active, population, fold_stream, oof_stream, workers=1,
                     grid=h.C_GRID, splits=h.INNER_SPLITS):
    groups = sorted(set(bank.prefixes[active]))
    pred = {a: {model: np.full(bank.n, np.nan) for model in features.methods(bank.repeats)}
            for a in f.WEIGHTS}
    support = {a: {model: np.zeros(bank.n, dtype=int) for model in features.methods(bank.repeats)}
               for a in f.WEIGHTS}
    def work(held):
        return outer_fold(bank, active, population, held, grid, splits)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (indices, forecasts, evidence) in enumerate(pool.map(work, groups)):
            for a, mode in forecasts.items():
                for model, values in mode.items():
                    pred[a][model][indices] = values
                    if model != "Acompact":
                        support[a][model][indices] = evidence["test_support"][str(a)][model]
            c.write_line(fold_stream, evidence)
            print("H1.3a FOLD %s %d/%d held=%s" %
                  (population, k+1, len(groups), evidence["held_prefix"]), flush=True)
    for i in np.flatnonzero(active):
        row = bank.rows[i]
        c.write_line(oof_stream, dict(population=population, token=row["token"],
            prefix=row["session_id"], map=row["map"], command=row["command"],
            y=int(row["R256_pp"] > 20), R256_pp=row["R256_pp"], baseline_pp=row["baseline_pp"],
            scores={str(a): {model: float(p[i]) for model, p in mode.items()}
                    for a, mode in pred.items()}, retrieval_selected_n={str(a): {
                model: None if model == "Acompact" else int(k[i]) for model, k in mode.items()}
                for a, mode in support.items()}))
    require(all(np.isfinite(p[active]).all() and np.isnan(p[~active]).all()
                for mode in pred.values() for p in mode.values()), "Incomplete/outside OOF")
    return ({a: {model: p[active] for model, p in mode.items()} for a, mode in pred.items()},
            {a: {model: None if model == "Acompact" else k[active] for model, k in mode.items()}
             for a, mode in support.items()})


def output_guard(out):
    require(out.parent == c.BASE and out.name.startswith("h1.3a-cpu-")
        and out.resolve(strict=True) == out and out.is_dir()
        and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
        and not list(out.iterdir()), "Fresh empty private H1.3a RUN_DIR required")


def publish_marker(out, artifacts, provenance):
    require(all(d.digest(out / n) == sha for n, sha in artifacts.items()), "Output corruption")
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


def run(out):
    h.allocation(os.environ, socket.gethostname(), sys.version_info)
    require(os.environ["SLURM_CPUS_PER_TASK"] == "8", "H1.3a requires exactly eight CPUs")
    output_guard(out)
    os.umask(0o077)
    identity = c.source_identity()
    start = time.monotonic()
    warnings.filterwarnings("error", category=h.ConvergenceWarning)
    try:
        import gpu_stage as g
        manifest, metadata, arrays = g.load_cache(c.CACHE, c.CACHE_PIN)
        r.frozen_sizes(manifest)
        paths = [c.CACHE / n for n in manifest["artifacts"]]
        paths += [c.CACHE / "verified.json", c.CACHE / "manifest.json"]
        stats = {str(p): c.stable_stat(p) for p in paths}
        labels, reader = c.authenticate_labels()
        rows = c.join(metadata, labels)
        audit = h.Audit(manifest, reader, rows)
        input_provenance = dict(cache=dict(root=str(c.CACHE), verified_sha256=c.CACHE_PIN,
            manifest_sha256=d.digest(c.CACHE / "manifest.json"), artifacts=manifest["artifacts"]),
            labels=reader.identity, used_label_files=reader.used, H1_1=audit.provenance)
        reference = baseline.Baseline(rows, input_provenance)
        compact = features.compact_history(h.history_features(metadata, arrays["features"]))
        del arrays["features"]
        pairs, visual = np.array(arrays["pairs"], copy=True), np.array(arrays["cosines"], copy=True)
        del arrays
        ego_frames = np.array([ff["ego_dynamic_state"] for ff in metadata["frames"]], dtype=np.float32)
        ego = ego_frames[np.array([cc["frame_rows"] for cc in metadata["centers"]], dtype=int)]
        dv, da = c.pair_distances(ego, pairs)
        bank = features.FeatureBank(rows, pairs, visual, dv, da, compact)
        bank.baseline = reference
        active = {name: np.array([name == "full" or row["map"] != c.SG for row in rows], bool)
                  for name in ("full", "without_sg")}
        parity = {name: h.parity(bank, mask, audit.arrays[name]) for name, mask in active.items()}
        h.frozen_parity(parity)
        print("H1.3a H1.1 PARITY PASS " + str(parity), flush=True)
        print("H1.3a H1.2 INPUT/OOF/FOLD PASS " + str(reference.identity), flush=True)
        results = {}
        workers = 8
        with (out / "folds.jsonl").open("xb") as fs, (out / "oof.jsonl").open("xb") as os_:
            for name, mask in active.items():
                pred, support = train_population(bank, mask, name, fs, os_, workers)
                population = [row for i, row in enumerate(rows) if mask[i]]
                for alpha, mode in pred.items():
                    old_pred, old_support = reference.comparisons(name, alpha)
                    results[name+"/visual"+str(alpha)] = metrics.evaluate(population,
                        dict(mode, **old_pred), dict(support[alpha], **old_support), name)
            for stream in (fs, os_):
                stream.flush()
                os.fsync(stream.fileno())
        provenance = dict(input_provenance, H1_2=reference.identity)
        report = dict(protocol(), results=results, provenance=provenance, **{"H1.1_parity": parity})
        require(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
                "Scorer/model imports forbidden")
        torch = sys.modules.get("torch")
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
        reader.recheck()
        audit.recheck()
        reference.recheck()
        for path, before in stats.items():
            require(c.stable_stat(Path(path)) == before, "Spatial cache changed")
        for name in ("observations.json", "arrays/pairs.npy", "arrays/cosines.npy"):
            require(d.digest(c.CACHE / name) == manifest["artifacts"][name]["sha256"], "Payload changed")
        require(d.digest(c.CACHE / "verified.json") == c.CACHE_PIN, "Spatial marker changed")
        require(c.source_identity() == identity, "Checkout changed during H1.3a")
        import resource
        execution = dict(identity, command=sys.argv, executable=sys.executable, python=sys.version,
            platform=platform.platform(), host=socket.gethostname(), processor=platform.processor(),
            packages={n: importlib.metadata.version(n) for n in ("numpy", "scipy", "scikit-learn", "torch")},
            job_id=os.environ["SLURM_JOB_ID"], workers=workers, exit_status=0,
            elapsed_before_publish_s=time.monotonic()-start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            training=True, tuning=True, inference=False, scoring=False, gpu=False,
            query_authorized=False, allocation={k: os.environ.get(k) for k in
                ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                 "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES") + d.THREADS})
        for name, value in (("report.json", report), ("execution.json", execution),
                            ("provenance.json", provenance)):
            d.save(out / name, d.canonical(value))
        text = metrics.summary(report)
        d.save(out / "summary.txt", text.encode("utf-8"))
        d.save(out / "report.html", metrics.render(report).encode("utf-8"))
        artifacts = {p.name: d.digest(p) for p in out.iterdir() if p.is_file()}
        publish_marker(out, artifacts, provenance)
        print(text, end="", flush=True)
        print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
        print("H1.3a CPU PASS; not evidence of a scientific win", flush=True)
    except BaseException:
        if not (out / "verified.json").exists():
            d.save(out / "failure.json", d.canonical(
                dict(exit_status=1, elapsed_s=time.monotonic()-start, error=traceback.format_exc())))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
