"""CPU H1.2 A-E logistic risk prediction. Normal entry: run_h12.sbatch.

Pinned bank caches only; no raw payload, scorer, future track or query split.
No accepted output on a parity, isolation, provenance or convergence failure.
"""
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

import cpu_pilot as c
import rank_audit as r
import h12_features as f
import h12_metrics as m
from history_features import history_features

d, require = c.d, c.require
SCHEMA = "h1.2-cpu-risk-logistic-v1"
SCOPE = "bank_only_group_crossfit_history_similarity_real_and_shuffled_experience"
AUDIT = c.BASE / "h1-rank-audit-367493.Kyh8bfro"
AUDIT_PIN = "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b"
C_GRID = (.001, .01, .1, 1., 10.)
INNER_SPLITS = 3
MAX_ITER, TOL = 2000, 1e-6


def protocol():
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
        hypothesis="Train-donor outcomes improve cross-prefix prediction of 1[R256_pp>20] "
                   "beyond history A, similarity B and conditional shuffled D.",
        populations=["full", "without_sg"], mixtures=list(f.WEIGHTS), time_window="linear11",
        methods=dict(A="5680 own-history inputs: 11x512 pooled patches + 11x4 ego + 4 command",
            B=f.B_NAMES, C=f.B_NAMES+f.R_NAMES, E="C on first five DISTINCT donor prefixes",
            D="C with JOINT (R256_pp,baseline_pp) train-donor outcomes permuted within map x "
              "current command; five independent complete fits, not a probability ensemble"),
        retrieval="same current command, different prefix; ungated; no map feature/filter, "
                  "no balancing; total=alpha*V+(1-alpha)*D; descending total, token tie break",
        padding="up to 5; missing slots zero; selected_n/available explicit; no donor => "
                "zero retrieval features plus availability=0, logistic prediction retained",
        split="outer leave WHOLE prefix out; inner 3 whole-prefix folds balanced by row counts "
              "(largest first, lexicographic ties), outcome blind; outer/validation prefix "
              "excluded from ALL fitting, donors, permutations and scaling",
        training_row="own whole prefix additionally excluded from donors AND permutations AND "
                     "retrieval scales; labels of model training rows remain supervised targets",
        scales="separate sigma_v2/sigma_a2 median linear11 weighted squared distances over "
               "eligible unordered allowed train-train pairs; empty/nonpositive => STOP",
        model=dict(family="L2 logistic", solver="lbfgs", C_grid=list(C_GRID),
            class_weight=None, sample_weight=None, intercept=True, max_iter=MAX_ITER, tol=TOL,
            standardization="StandardScaler fitted on actual model train rows only, "
                            "inner freshly fit; same for all methods; zero variance scale=1",
            selection="max pooled inner-OOF AP; exact ties smaller C; fixed grid and folds "
                      "for every method/repeat; no outer metric selection",
            single_class="STOP, no constant model fallback", convergence="warning/invalid => STOP"),
        shuffle=dict(seed=42, repeats=f.D_REPEATS,
            RNG="stdlib random.Random seeded SHA256 JSON([42,'h12_joint_outcomes',"
                "population,sorted_allowed_prefixes,repeat]); cells/indices sorted",
            independence="one joint assignment per allowed donor context/repeat; "
                         "shared by both mixtures and every query in that context; "
                         "own prefix never a permutation source or destination",
            caveat="Different allowed contexts have different permutations; no cross-context "
                   "outcome conservation claimed. Constant/singleton cells recorded."),
        evaluation="OOF AP and full PR/threshold curves; fixed 0.5 diagnostics ONLY, no selected "
                   "operating point; all/large/<50/=0/0->100/good slices, coverage and missed R",
        bootstrap=dict(draws=2000, seed=42, unit="prefix", paired=True, refit=False,
            contrasts=["C-A", "C-B", "C-mean(D repeat metrics)", "E-C"],
            method="percentile 95%; undefined replicate denominators excluded and counted"),
        acceptance="pinned cache/A9.9 integrity, full ordinary 50/50 H1.1 rank/score parity "
                   "BEFORE training, finite converged fits and complete OOF; no claimed win "
                   "merely from runner PASS; AP contrasts and good-alert tradeoff inspected",
        stop="bad pin/link/parity, insufficient groups/classes, zero scales, nonfinite or "
             "nonconvergence => failure.json and no accepted marker",
        limitations=["Synthetic checks are engineering evidence, not H1 evidence.",
            "Fixed offline bank only; not trajectory replacement or causal benefit.",
            "Prefix clustering does not establish physical independence.",
            "Intervals condition on fitted OOF predictions; no training/refit uncertainty.",
            "No working-point selection; fixed .5 is not deployment calibration.",
            "Multiple comparisons and correlated LOPO training folds; no winner selection."])


class Audit:
    """Whitelisted H1.1 payloads for OUTER parity only, never inner features."""
    def __init__(self, manifest, label_reader, rows, root=AUDIT, pin=AUDIT_PIN):
        self.root, self.pin = root, pin
        self.reader = d.Reader({})
        self.marker = d.decode(self.reader.raw(root / "verified.json", pin))
        mark = self.marker
        require(mark["status"] == "PASS" and mark["schema"] == r.SCHEMA
                and mark["scope"] == r.SCOPE and mark["query_authorized"] is False,
                "Unaccepted H1.1 marker")
        report = self.json("report.json")
        execution = self.json("execution.json")
        provenance = self.json("provenance.json")
        require(report["provenance"] == mark["provenance"] == provenance, "H1.1 provenance")
        for key, value in r.protocol().items():
            r.close(report[key], value, "H1.1 protocol/" + key)
        p = provenance
        require(p["cache"]["root"] == str(c.CACHE)
                and p["cache"]["verified_sha256"] == c.CACHE_PIN
                and p["cache"]["manifest_sha256"] == d.digest(c.CACHE / "manifest.json")
                and p["cache"]["artifacts"] == manifest["artifacts"]
                and p["labels"] == label_reader.identity
                and p["used_label_files"] == label_reader.used, "H1.1 input binding")
        require(execution["exit_status"] == 0 and execution["dirty"] is False
                and all(execution[k] is False for k in
                        ("gpu", "inference", "scoring", "training", "tuning", "query_authorized")),
                "Unaccepted H1.1 execution")
        require(report["pilot_parity"]["folds"] == 55, "H1.1 pilot parity missing")
        self.streams = {}
        centers = list(self.lines("centers.jsonl"))
        expected = [dict(center_index=i, token=row["token"], prefix=row["session_id"],
            map=row["map"], command=row["command"], baseline_pp=row["baseline_pp"],
            R256_pp=row["R256_pp"], y=int(row["R256_pp"] > 20)) for i, row in enumerate(rows)]
        r.close(centers, expected, "H1.1 center alignment")
        self.arrays = {}
        self.stats = {}
        for name in ("full", "without_sg"):
            dataset = {}
            for key in ("offsets", "donors", "scores"):
                filename = name + "-linear11-" + key + ".npy"
                path = root / filename
                require(d.digest(path) == mark["artifacts"][filename], "H1.1 array SHA")
                self.stats[filename] = c.stable_stat(path)
                dataset[key] = np.load(path, mmap_mode="r", allow_pickle=False)
            offsets, donors, scores = (dataset[k] for k in ("offsets", "donors", "scores"))
            require(offsets.dtype == donors.dtype == np.int64 and scores.dtype == np.float64
                and offsets.shape == (len(rows)+1,) and donors.ndim == 1
                and scores.shape == (len(donors), 3) and np.isfinite(scores).all()
                and offsets[0] == 0 and offsets[-1] == len(donors)
                and (np.diff(offsets) >= 0).all() and (donors >= 0).all()
                and (donors < len(rows)).all(), "Invalid H1.1 NPY structure")
            self.arrays[name] = dataset
        self.provenance = dict(root=str(root), verified_sha256=pin,
                               execution_revision=execution["revision"])

    def json(self, name):
        require(name in ("report.json", "execution.json", "provenance.json"), "Audit JSON whitelist")
        return d.decode(self.reader.raw(self.root / name, self.marker["artifacts"][name]))

    def lines(self, name):
        require(name == "centers.jsonl", "Audit stream whitelist")
        self.streams[name] = self.marker["artifacts"][name]
        yield from r.stream_jsonl(self.root / name, self.streams[name])

    def recheck(self):
        self.reader.recheck()
        for name, pin in self.streams.items():
            require(d.digest(self.root / name) == pin, "H1.1 centers changed")
        for name, stat in self.stats.items():
            require(c.stable_stat(self.root / name) == stat
                    and d.digest(self.root / name) == self.marker["artifacts"][name],
                    "H1.1 array changed")


def parity(bank, active, expected):
    """Recompute all ordinary 50/50 outer rankings, not just outcome hit counts."""
    require(expected["offsets"].shape == (bank.n+1,), "Parity offset shape")
    maximum, directed = 0., 0
    for group in sorted(set(bank.prefixes[active])):
        allowed = active & (bank.prefixes != group)
        # Use the established reduction path for exact H1.1 scale/score parity.
        scales = c.fit_scales(bank.pairs, allowed, bank.dv, bank.da, bank.w)
        require(np.allclose(scales, bank.scales(allowed), rtol=r.TOL, atol=r.TOL), "Scale parity")
        for i in np.flatnonzero(active & (bank.prefixes == group)):
            pool, sc = bank.ranked(i, allowed, scales, .5)
            ref_pool, ref_sc = r.get_rank(expected, i)
            require(np.array_equal(pool, ref_pool) and sc.shape == ref_sc.shape,
                    "H1.1 ordinary 50/50 rank mismatch")
            error = float(np.abs(sc-ref_sc).max()) if len(sc) else 0.
            maximum = max(maximum, error)
            require(np.allclose(sc, ref_sc, rtol=r.TOL, atol=r.TOL), "H1.1 score mismatch")
            directed += len(pool)
    for i in np.flatnonzero(~active):
        require(expected["offsets"][i] == expected["offsets"][i+1], "Excluded H1.1 center")
    return dict(status="PASS", centers=int(active.sum()), directed_pairs=directed,
                max_score_abs_delta=maximum, tolerance=r.TOL)


def normalized(x, train, evaluate):
    require(train.any() and evaluate.any(), "Empty model split")
    scaler = StandardScaler()
    xt = scaler.fit_transform(x[train])
    xe = scaler.transform(x[evaluate])
    require(np.isfinite(xt).all() and np.isfinite(xe).all(), "Invalid normalized features")
    return xt, xe, dict(mean_sha256=f.array_sha(scaler.mean_),
                       scale_sha256=f.array_sha(scaler.scale_),
                       n_train=int(train.sum()), dimension=x.shape[1])


def fit_predict(xt, y, xe, regularization):
    require(set(np.asarray(y).tolist()) == {0, 1}, "Single-class model training: STOP")
    model = LogisticRegression(C=regularization, penalty="l2", solver="lbfgs",
        fit_intercept=True, class_weight=None, max_iter=MAX_ITER, tol=TOL, random_state=42)
    # Do NOT modify process-global warnings filters in concurrent workers.
    # n_iter_ check catches the boundary even when warnings are configured externally.
    model.fit(xt, y)
    require(int(model.n_iter_.max()) < MAX_ITER, "Logistic convergence iteration limit")
    prediction = model.predict_proba(xe)[:, 1]
    require(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
            and np.isfinite(prediction).all() and ((0 <= prediction) & (prediction <= 1)).all(),
            "Nonfinite logistic fit")
    return prediction, dict(n_iter=int(model.n_iter_.max()),
        coefficient_sha256=f.array_sha(model.coef_), intercept=model.intercept_.tolist())


def outer_fold(bank, active, population, held, grid=C_GRID, splits=INNER_SPLITS):
    train = active & (bank.prefixes != held)
    test = active & (bank.prefixes == held)
    y = (bank.outcomes[:, 0] > 20).astype(int)
    inner = f.group_folds(bank.rows, train, splits)
    # A identical for both mixtures; train/predict once and share exact probabilities.
    keys = [(a, model) for a in f.WEIGHTS for model in f.methods(bank.repeats)
            if model != "A" or a == .5]
    candidates = {key: np.full((len(grid), bank.n), np.nan) for key in keys}
    evidence = dict(held_prefix=str(held), population=population,
        train_prefixes=sorted(set(bank.prefixes[train].tolist())),
        test_tokens=bank.tokens[test].tolist(), inner_validation_prefixes=inner,
        inner=[], selection={})
    for validation in inner:
        val = train & np.isin(bank.prefixes, validation)
        fit = train & ~val
        trace = []
        features = bank.context(fit, val, population, trace)
        normalizers = {}
        for key in keys:
            a, model = key
            xt, xv, norm = normalized(features[a][model], fit, val)
            normalizers[str(key)] = norm
            for g, regularization in enumerate(grid):
                pred, _ = fit_predict(xt, y[fit], xv, regularization)
                candidates[key][g, val] = pred
        evidence["inner"].append(dict(validation_prefixes=validation,
                                     contexts=trace, normalizers=normalizers))
        del features
    final_trace = []
    features = bank.context(train, test, population, final_trace)
    evidence["final_contexts"] = final_trace
    forecasts = {a: {} for a in f.WEIGHTS}
    for key in keys:
        a, model = key
        require(np.isfinite(candidates[key][:, train]).all(), "Incomplete inner OOF")
        require(len(set(y[train])) == 2, "Single-class tuning target")
        ap = [float(average_precision_score(y[train], pred[train])) for pred in candidates[key]]
        best = min(range(len(grid)), key=lambda g: (-ap[g], grid[g]))
        xt, xe, norm = normalized(features[a][model], train, test)
        pred, model_evidence = fit_predict(xt, y[train], xe, grid[best])
        forecasts[a][model] = pred
        evidence["selection"][str(key)] = dict(C=grid[best], inner_AP=ap,
            normalizer=norm, fit=model_evidence)
    forecasts[.75]["A"] = forecasts[.5]["A"].copy()
    evidence["test_support"] = {str(a): {
        model: (features[a]["E"][test, -len(f.R_NAMES)-2].astype(int).tolist()
                if model == "E" else [5]*int(test.sum()) if model == "A" else
                features[a]["B"][test, -2].astype(int).tolist())
        for model in f.methods(bank.repeats)} for a in f.WEIGHTS}
    return np.flatnonzero(test), forecasts, evidence


def train_population(bank, active, population, fold_stream, oof_stream,
                     workers=1, grid=C_GRID, splits=INNER_SPLITS):
    groups = sorted(set(bank.prefixes[active]))
    predictions = {a: {model: np.full(bank.n, np.nan) for model in f.methods(bank.repeats)}
                   for a in f.WEIGHTS}
    support = {a: {model: np.zeros(bank.n, dtype=int) for model in f.methods(bank.repeats)}
               for a in f.WEIGHTS}
    # BLAS single thread. Shared immutable bank; each worker owns its fold arrays.
    def work(held):
        return outer_fold(bank, active, population, held, grid, splits)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (indices, forecasts, evidence) in enumerate(pool.map(work, groups)):
            for a in f.WEIGHTS:
                for model, p in forecasts[a].items():
                    predictions[a][model][indices] = p
                    support[a][model][indices] = evidence["test_support"][str(a)][model]
            c.write_line(fold_stream, evidence)
            print("H1.2 FOLD %s %d/%d held=%s test=%d" %
                  (population, k+1, len(groups), evidence["held_prefix"], len(indices)), flush=True)
    for i in np.flatnonzero(active):
        row = bank.rows[i]
        c.write_line(oof_stream, dict(population=population, token=row["token"],
            prefix=row["session_id"], map=row["map"], command=row["command"],
            y=int(row["R256_pp"] > 20), R256_pp=row["R256_pp"], baseline_pp=row["baseline_pp"],
            scores={str(a): {model: float(p[i]) for model, p in predictions[a].items()}
                    for a in f.WEIGHTS}, retrieval_selected_n={str(a): {
                        model: None if model == "A" else int(k[i])
                        for model, k in support[a].items()} for a in f.WEIGHTS}))
    for mode in predictions.values():
        require(all(np.isfinite(p[active]).all() and np.isnan(p[~active]).all()
                    for p in mode.values()), "Incomplete or out-of-population OOF")
    return ({a: {model: p[active] for model, p in mode.items()}
             for a, mode in predictions.items()},
            {a: {model: None if model == "A" else k[active] for model, k in mode.items()}
             for a, mode in support.items()})


def allocation(env, host, version):
    require(version[:2] == (3, 9), "Production Python 3.9 required")
    require(env.get("SLURM_JOB_ID") and host.split(".")[0] != "slurm-master01", "Slurm compute only")
    require(env.get("SLURM_NNODES") == env.get("SLURM_NTASKS") == "1"
        and env.get("SLURM_CPUS_PER_TASK", "").isdigit()
        and 1 <= int(env["SLURM_CPUS_PER_TASK"]) <= 64, "One node/task, <=64 CPUs")
    require(env.get("SLURM_MEM_PER_NODE", "").isdigit()
        and 0 < int(env["SLURM_MEM_PER_NODE"]) <= 64*1024, "RAM <=64G")
    require(not env.get("SLURM_JOB_GPUS") and not env.get("SLURM_STEP_GPUS")
        and env.get("SLURM_GPUS", "0") in ("", "0")
        and env.get("SLURM_GPUS_ON_NODE", "0") in ("", "0")
        and env.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only allocation required")
    require(all(env.get(k) == "1" for k in d.THREADS), "Single-thread BLAS/OpenMP required")


def output_guard(out):
    require(out.parent == c.BASE and out.name.startswith("h1.2-cpu-")
        and out.resolve(strict=True) == out and out.is_dir()
        and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
        and not list(out.iterdir()), "Fresh empty private RUN_DIR required")


def frozen_parity(result):
    require(result["full"]["directed_pairs"] == 638204
            and result["without_sg"]["directed_pairs"] == 448414, "Frozen directed sizes")


def publish_marker(out, artifacts, provenance):
    require(all(d.digest(out / n) == h for n, h in artifacts.items()), "Output corruption")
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


def summary(report):
    lines = ["H1.2 CPU risk, bank-only OOF; no trajectory intervention; query=false",
             "0.5 fixed diagnostic only; no working point selected; D separate repeat metrics",
             "PARITY " + str(report["H1.1_parity"])]
    for key, result in report["results"].items():
        lines.append(key + " | model | AP | TP/large | precision | good alerts/good | "
                     "critical TP/n | pred;retrieval coverage | missed R pp")
        for model, diag in result["models"].items():
            large, good = diag["R256_gt20"], diag["baseline_ge95"]
            all_ = diag["all"]
            lines.append("%s | %s | %d/%d | %s | %d/%d | %s | %d/%d;%s | %.4f" %
                (model, m.display_number(diag["AP"]), large["true_positive"], large["n"],
                 m.display_number(all_["precision"]), good["good_alerts"], good["n"], " ".join(
                    "%d/%d" % (diag[k]["true_positive"], diag[k]["n"]) for k in
                    ("baseline_lt50", "baseline_eq0", "zero_to100")),
                 all_["covered"], all_["n"], "n/a" if "retrieval_covered" not in all_ else
                 "%d/%d" % (all_["retrieval_covered"], all_["n"]), large["missed_regret_pp"]))
        for contrast, metric in result["paired"].items():
            lines.append("PAIRED %s AP %s; large recall@.5 %s; good alert fraction@.5 %s" %
                (contrast, metric["AP"], metric["R256_gt20/recall"],
                 metric["baseline_ge95/good_alert_fraction"]))
    return "\n".join(lines) + "\n"


def run(out):
    allocation(os.environ, socket.gethostname(), sys.version_info)
    output_guard(out)
    os.umask(0o077)
    identity = c.source_identity()
    start = time.monotonic()
    # warnings filter installed once before any worker; a failure stops publication.
    warnings.filterwarnings("error", category=ConvergenceWarning)
    try:
        import gpu_stage as g
        print("H1.2 verifying pinned bank cache; CPU only", flush=True)
        manifest, metadata, arrays = g.load_cache(c.CACHE, c.CACHE_PIN)
        r.frozen_sizes(manifest)
        paths = [c.CACHE / n for n in manifest["artifacts"]]
        paths += [c.CACHE / "verified.json", c.CACHE / "manifest.json"]
        stats = {str(p): c.stable_stat(p) for p in paths}
        labels, reader = c.authenticate_labels()
        rows = c.join(metadata, labels)
        audit = Audit(manifest, reader, rows)
        history = history_features(metadata, arrays["features"])
        require(history.shape == (len(rows), 5680), "Frozen A shape")
        del arrays["features"]
        pairs, visual = np.array(arrays["pairs"], copy=True), np.array(arrays["cosines"], copy=True)
        del arrays
        ego_frames = np.array([ff["ego_dynamic_state"] for ff in metadata["frames"]], dtype=np.float32)
        ego = ego_frames[np.array([cc["frame_rows"] for cc in metadata["centers"]], dtype=int)]
        dv, da = c.pair_distances(ego, pairs)
        bank = f.FeatureBank(rows, pairs, visual, dv, da, history)
        active = {name: np.array([name == "full" or row["map"] != c.SG for row in rows], bool)
                  for name in ("full", "without_sg")}
        parity_result = {name: parity(bank, mask, audit.arrays[name]) for name, mask in active.items()}
        frozen_parity(parity_result)
        print("H1.2 H1.1 PARITY PASS " + str(parity_result), flush=True)
        results = {}
        workers = min(8, int(os.environ["SLURM_CPUS_PER_TASK"]))
        with (out / "folds.jsonl").open("xb") as fs, (out / "oof.jsonl").open("xb") as os_:
            for name, mask in active.items():
                pred, support = train_population(bank, mask, name, fs, os_, workers)
                population = [row for i, row in enumerate(rows) if mask[i]]
                for alpha, mode in pred.items():
                    results[name + "/visual" + str(alpha)] = m.evaluate(
                        population, mode, support=support[alpha])
            for stream in (fs, os_):
                stream.flush()
                os.fsync(stream.fileno())
        provenance = dict(cache=dict(root=str(c.CACHE), verified_sha256=c.CACHE_PIN,
            manifest_sha256=d.digest(c.CACHE / "manifest.json"), artifacts=manifest["artifacts"]),
            labels=reader.identity, used_label_files=reader.used, H1_1=audit.provenance)
        report = dict(protocol(), results=results, provenance=provenance, H1_1_parity=parity_result)
        # H1.1 notation in the compact output is deliberately separate from schema keys.
        report["H1.1_parity"] = report.pop("H1_1_parity")
        require(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
                "Scorer/model imports forbidden")
        torch = sys.modules.get("torch")
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
        reader.recheck()
        audit.recheck()
        for path, before in stats.items():
            require(c.stable_stat(Path(path)) == before, "Spatial cache changed")
        for name in ("observations.json", "arrays/pairs.npy", "arrays/cosines.npy"):
            require(d.digest(c.CACHE / name) == manifest["artifacts"][name]["sha256"], "Payload changed")
        require(d.digest(c.CACHE / "verified.json") == c.CACHE_PIN, "Spatial marker changed")
        require(c.source_identity() == identity, "Checkout changed during H1.2")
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
        text = summary(report)
        d.save(out / "summary.txt", text.encode("utf-8"))
        d.save(out / "report.html", m.render(report).encode("utf-8"))
        artifacts = {p.name: d.digest(p) for p in out.iterdir() if p.is_file()}
        publish_marker(out, artifacts, provenance)
        print(text, end="", flush=True)
        print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
        print("H1.2 CPU PASS; bank-only risk OOF, no intervention claim", flush=True)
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
