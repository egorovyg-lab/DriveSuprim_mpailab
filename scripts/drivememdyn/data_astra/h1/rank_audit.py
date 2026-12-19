"""H1.1 descriptive audit of EVERY compatible ranked bank donor (CPU only).

Entry: run_rank_audit.sbatch. No fitting/tuning beyond the frozen pilot's
train-only scales; outcomes are looked up only AFTER each ranking is complete.
"""
import argparse
import hashlib
import importlib.metadata
import math
import os
import platform
import socket
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cpu_pilot as c

np, d, require = c.np, c.d, c.require
PILOT = c.BASE / "h1-cpu-367187.49PJj7FL"
PILOT_PIN = "fcd37141c6c3c6b912e2d274aebf245b66cc65c4c08b86e23f383c9ad81142ec"
SCHEMA = "h1.1-full-ranking-descriptive-v1"
SCOPE = "descriptive_bank_donor_support_not_query_gain_or_correction"
KS = (1, 3, 5, 10, 20, 50, 100)
TOL = 2e-12  # Numerical reproducibility only, NOT a tunable similarity threshold.
PILOT_ARTIFACTS = {"report.json", "summary.txt", "per_query.jsonl", "per_prefix.jsonl",
                   "folds.jsonl", "execution.json", "provenance.json"}


def close(actual, expected, context):
    """Recursive comparison: exact discrete fields, fixed FP64 numerical tolerance."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), context + ": keys")
        for key in expected:
            close(actual[key], expected[key], context + "/" + str(key))
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), context + ": length")
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, context + "/" + str(i))
    elif type(expected) is float:
        require(type(actual) in (float, int) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=TOL, abs_tol=TOL),
                context + ": numeric mismatch")
    else:
        require(actual == expected, context + ": mismatch")


def stream_jsonl(path, pin):
    """Whitelist callers select bank artifacts; hash before and DURING streaming.

    The historical file name per_query.jsonl denotes bank OOF centers, NOT the
    forbidden query split. Do not send it through Reader.raw (nor read_bytes).
    """
    before = c.stable_stat(path)
    require(d.digest(path) == pin, "Changed streaming input: " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            h.update(line)
            require(bool(line.strip()), "Blank JSONL record")
            yield d.decode(line)
    require(h.hexdigest() == pin and c.stable_stat(path) == before,
            "Streaming input changed while reading")


class Pilot:
    def __init__(self, root=PILOT, pin=PILOT_PIN):
        self.root, self.pin = root, pin
        self.reader = d.Reader({})
        self.marker = d.decode(self.reader.raw(root / "verified.json", pin))
        m = self.marker
        require(m["status"] == "PASS" and m["schema"] == c.SCHEMA and m["scope"] == c.SCOPE
                and m["query_authorized"] is False
                and set(m["artifacts"]) == PILOT_ARTIFACTS, "Unaccepted CPU pilot")
        self.report = self.json("report.json")
        for key, value in c.protocol().items():
            close(self.report[key], value, "pilot protocol/" + key)
        provenance = self.json("provenance.json")
        require(provenance == m["provenance"] == self.report["provenance"], "Pilot provenance link")
        require(provenance["cache"]["root"] == str(c.CACHE)
                and provenance["cache"]["verified_sha256"] == c.CACHE_PIN
                and provenance["labels"]["root"] == str(c.LABELS)
                and provenance["labels"]["verified_sha256"] == c.LABEL_PIN,
                "Pilot uses different pinned inputs")
        execution = self.json("execution.json")
        require(execution["exit_status"] == 0 and execution["dirty"] is False
                and all(execution[k] is False for k in
                        ("gpu", "inference", "scoring", "training", "tuning", "query_authorized")),
                "Pilot execution not accepted")
        self.execution = execution
        self.folds = {}
        for row in self.lines("folds.jsonl"):
            key = row["slice"], row["held_prefix"]
            require(key not in self.folds, "Duplicate pilot fold")
            self.folds[key] = row
        self.used_folds = set()

    def json(self, name):
        require(name in PILOT_ARTIFACTS, "Unexpected pilot artifact")
        return d.decode(self.reader.raw(self.root / name, self.marker["artifacts"][name]))

    def lines(self, name):
        require(name in ("folds.jsonl", "per_query.jsonl"), "Unexpected streaming artifact")
        yield from stream_jsonl(self.root / name, self.marker["artifacts"][name])

    def bind(self, manifest, label_reader):
        p = self.marker["provenance"]
        require(p["cache"]["manifest_sha256"] == d.digest(c.CACHE / "manifest.json")
                and p["cache"]["artifacts"] == manifest["artifacts"]
                and p["labels"] == label_reader.identity
                and p["used_label_files"] == label_reader.used, "Pilot/input payload binding")

    def fold(self, name, held, train_n, test_n, window, scales):
        key = name, held
        require(key in self.folds, "Missing pilot fold")
        row = self.folds[key]
        require(row["train_n"] == train_n and row["test_n"] == test_n, "Pilot fold sizes")
        close(scales, row["scales"][window], "pilot scales/" + name + "/" + held + "/" + window)
        self.used_folds.add(key)

    def recheck(self):
        require(self.used_folds == set(self.folds), "Unused/extra pilot folds")
        self.reader.recheck()
        for name in ("folds.jsonl", "per_query.jsonl"):
            require(d.digest(self.root / name) == self.marker["artifacts"][name],
                    "Pilot streaming artifact changed")


def uniform_hit(n, m):
    """P(hit) for EVERY k=0..n, exact finite-population law, stable log survival."""
    require(type(n) is int and type(m) is int and 0 <= m <= n, "Invalid n,m")
    out = np.zeros(n + 1, dtype=np.float64)
    if not m:
        return out
    log_miss = 0.
    for k in range(1, n + 1):
        if k > n - m:
            out[k] = 1.
        else:
            log_miss += math.log1p(-m / (n-k+1))
            out[k] = -math.expm1(log_miss)
    return out


def filter_mask(sc, mode, gate):
    if gate is None:
        return np.ones(len(sc), dtype=bool)
    v, a = gate
    require(mode in ("joint", "visual_only", "dynamic_only"), "Unknown filter")
    if mode == "visual_only":
        return sc[:, 0] >= v
    if mode == "dynamic_only":
        return sc[:, 1] >= a
    return (sc[:, 0] >= v) & (sc[:, 1] >= a)


def build_rankings(rows, pairs, visual, dv, da, active, name, pilot, fold_stream):
    """Labels/outcomes do not enter this routine, except identity/slice metadata."""
    tokens = [r["token"] for r in rows]
    prefixes = np.array([r["session_id"] for r in rows])
    edges = c.adjacency(pairs, len(rows))
    lengths = np.zeros(len(rows), dtype=np.int64)
    for i in np.flatnonzero(active):
        slots = edges[i]
        donor = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
        lengths[i] = int(active[donor].sum())
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, n in enumerate(lengths):
        offsets[i+1] = offsets[i] + n
    total = int(offsets[-1])
    results = {w: dict(offsets=offsets.copy(), donors=np.empty(total, dtype=np.int64),
                       scores=np.empty((total, 3), dtype=np.float64), active=active.copy())
               for w in c.WINDOWS}
    for held in sorted(set(prefixes[active])):
        train = active & (prefixes != held)
        test = np.flatnonzero(active & (prefixes == held))
        record = dict(slice=name, held_prefix=str(held), train_n=int(train.sum()),
                      test_n=len(test), scales={})
        for window in c.WINDOWS:
            weights = c.time_weights(window)
            sv2, sa2, n_pairs = c.fit_scales(pairs, train, dv, da, weights)
            scales = dict(sigma_v2=sv2, sigma_a2=sa2, eligible_train_pairs=n_pairs,
                          weights=weights.tolist())
            pilot.fold(name, str(held), int(train.sum()), len(test), window, scales)
            record["scales"][window] = scales
            dataset = results[window]
            for i in test:
                slots = edges[i]
                donor = np.where(pairs[slots, 0] == i, pairs[slots, 1], pairs[slots, 0])
                keep = train[donor]
                slots, donor = slots[keep], donor[keep]
                sc = c.scores(visual[slots], dv[slots], da[slots], sv2, sa2, weights)
                pool, ranked = c.rank_pool(donor, sc, tokens, None)
                lo, hi = int(offsets[i]), int(offsets[i+1])
                require(len(pool) == hi-lo and len(set(pool.tolist())) == len(pool),
                        "Full donor count/uniqueness")
                require(all(rows[j]["session_id"] != held
                            and rows[j]["command"] == rows[i]["command"] for j in pool),
                        "LOPO/command leakage")
                dataset["donors"][lo:hi], dataset["scores"][lo:hi] = pool, ranked
        c.write_line(fold_stream, record)
        print("H1.1 FOLD %s %s train=%d test=%d parity=PASS" %
              (name, held, train.sum(), len(test)), flush=True)
    return results


def get_rank(dataset, i):
    lo, hi = int(dataset["offsets"][i]), int(dataset["offsets"][i+1])
    return dataset["donors"][lo:hi], dataset["scores"][lo:hi]


def outcome_case(rows, dataset, mode="joint", gate=None):
    """Stable threshold subsequence of the SAME full ranking, then outcome lookup."""
    ids = np.flatnonzero(dataset["active"])
    pools, labels = [], []
    for i in ids:
        pool, sc = get_rank(dataset, i)
        keep = filter_mask(sc, mode, gate)
        chosen = pool[keep]
        pools.append(chosen)
        labels.append(np.array([rows[j]["R256_pp"] > 20 for j in chosen], dtype=np.int64))
    ns = np.array([len(p) for p in pools], dtype=np.int64)
    ms = np.array([int(y.sum()) for y in labels], dtype=np.int64)
    first = np.array([int(np.flatnonzero(y)[0])+1 if y.any() else 0 for y in labels],
                     dtype=np.int64)
    return dict(ids=ids, pools=pools, labels=labels, ns=ns, ms=ms, first=first)


def curve_arrays(case):
    """Per-center sufficient quantities; short lists saturate at k=n, never pad donors."""
    ns, ms = case["ns"], case["ms"]
    width = max(ns.tolist() + [0]) + 1
    count = np.zeros((len(ns), width), dtype=np.float64)
    expected_hit = count.copy()
    for i, (n, m, ys) in enumerate(zip(ns, ms, case["labels"])):
        n, m = int(n), int(m)
        count[i, 1:n+1] = np.cumsum(ys)
        count[i, n+1:] = m
        expected_hit[i, :n+1] = uniform_hit(n, m)
        expected_hit[i, n+1:] = float(m > 0)
    k = np.arange(width, dtype=np.float64)
    selected = np.minimum(ns[:, None], k[None, :])
    fraction = count.copy()
    expected_fraction = count.copy()
    expected_count = count.copy()
    for i, (n, m) in enumerate(zip(ns, ms)):
        if n:
            fraction[i, 1:] = count[i, 1:] / selected[i, 1:]
            expected_fraction[i, 1:] = m/n
            expected_count[i] = selected[i] * (m/n)
        # n=0 is carried as 0 internally, excluded from fraction denominators.
    return dict(count=count, hit=(count > 0).astype(np.float64), selected=selected,
                fraction=fraction, expected_hit=expected_hit,
                expected_count=expected_count, expected_fraction=expected_fraction)


def metric_at(rows, case, curves, mask, k):
    n = int(mask.sum())
    ns, ms, first = (case[key][mask] for key in ("ns", "ms", "first"))
    population = [rows[i] for i in case["ids"][mask]]
    good = np.array([r["baseline_pp"] >= 95 for r in population], dtype=bool)
    rlarge = np.array([r["R256_pp"] if r["R256_pp"] > 20 else 0. for r in population])
    rden = float(rlarge.sum())
    valid = ns > 0
    ngood, nfraction = int(good.sum()), int(valid.sum())
    actual, expected, delta = {}, {}, {}
    for key, exp in (("hit", "expected_hit"), ("count", "expected_count"),
                     ("fraction", "expected_fraction")):
        a, b = curves[key][mask, k], curves[exp][mask, k]
        use = valid if key == "fraction" else np.ones(n, dtype=bool)
        den = int(use.sum())
        actual[key] = c.ratio(float(a[use].sum()), den)
        expected[key] = c.ratio(float(b[use].sum()), den)
        delta[key] = c.ratio(float((a-b)[use].sum()), den)
    hit, e_hit = curves["hit"][mask, k], curves["expected_hit"][mask, k]
    for dest, vals in ((actual, hit), (expected, e_hit), (delta, hit-e_hit)):
        dest["good_any_hit_fraction"] = c.ratio(float(vals[good].sum()), ngood)
        dest["covered_R_large_pp"] = float((rlarge*vals).sum())
        dest["covered_R_large_fraction"] = c.ratio(dest["covered_R_large_pp"], rden)
    return dict(queries=n, covered=int(valid.sum()), coverage=c.ratio(int(valid.sum()), n),
                support=int((ms > 0).sum()), no_support=int((ms == 0).sum()),
                empty_pool=int((ns == 0).sum()), nonempty_without_positive=int(((ns > 0) & (ms == 0)).sum()),
                mean_n=c.ratio(int(ns.sum()), n), mean_m=c.ratio(int(ms.sum()), n),
                mean_selected=c.ratio(float(curves["selected"][mask, k].sum()), n),
                fraction_denominator=nfraction, good_denominator=ngood, R_large_sum_pp=rden,
                actual=actual, uniform=expected, paired_delta=delta)


def rank_distribution(case, mask):
    ns, ms, first = (case[k][mask] for k in ("ns", "ms", "first"))
    supported = first > 0
    norm = [float(f/n) for f, n in zip(first[supported], ns[supported])]
    expected_first = [float((int(n)+1)/(int(m)+1)) for n, m in
                      zip(ns[supported], ms[supported])]
    return dict(n_histogram=dict(sorted(Counter(int(x) for x in ns).items())),
                m_histogram=dict(sorted(Counter(int(x) for x in ms).items())),
                first_positive_rank_histogram=dict(sorted(Counter(int(x) for x in first if x).items())),
                no_support=int((~supported).sum()), normalization="first_rank / n (1-based)",
                supported=int(supported.sum()), normalized_first_positions=norm,
                mean_first_rank=c.ratio(int(first.sum()), int(supported.sum())),
                mean_normalized_first_position=c.ratio(sum(norm), len(norm)),
                uniform_mean_first_rank_supported=c.ratio(sum(expected_first), len(expected_first)))


def summarize_case(rows, case, stream=None, name=None, window=None, all_k=False):
    curves = curve_arrays(case)
    population = [rows[i] for i in case["ids"]]
    max_k = curves["hit"].shape[1]-1
    result = {}
    for cohort in c.COHORTS:
        mask = c.cohort_mask(population, cohort)
        item = dict(distribution=rank_distribution(case, mask), at_k={})
        for k in KS:
            item["at_k"][str(k)] = metric_at(rows, case, curves, mask, min(k, max_k))
        item["at_k"]["all"] = metric_at(rows, case, curves, mask, max_k)
        if all_k and stream is not None:
            for k in range(1, max_k+1):
                stats = metric_at(rows, case, curves, mask, k)
                # Counts at THIS rank, without tail saturation.
                occupied = mask & (case["ns"] >= k)
                count_at_rank = sum(int(case["labels"][i][k-1])
                                    for i in np.flatnonzero(occupied))
                c.write_line(stream, dict(slice=name, window=window, cohort=cohort, k=k,
                    donors_at_rank=int(occupied.sum()), positive_donors_at_rank=count_at_rank,
                    first_positive_at_rank=int((mask & (case["first"] == k)).sum()), **stats))
        result[cohort] = item
    return result, curves


def pilot_metrics(rows, dataset, gate):
    """Reproduce pilot's voting ONLY as parity evidence, not H1.1's any-hit metric."""
    ids = np.flatnonzero(dataset["active"])
    ns, ks, fractions, reasons, predictions = [], [], [], [], []
    for i in ids:
        pool, sc = get_rank(dataset, i)
        keep = filter_mask(sc, "joint", gate)
        chosen, ranked = pool[keep], sc[keep]
        ys = [int(rows[j]["R256_pp"] > 20) for j in chosen[:5]]
        pred, reason, fraction = c.prediction(ys, ranked[:5, 2])
        ns.append(len(chosen))
        ks.append(min(5, len(chosen)))
        fractions.append(np.nan if fraction is None else fraction)
        reasons.append(reason)
        predictions.append([np.nan if v is None else v for v in pred])
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 2)
    ns, ks, fractions = np.asarray(ns), np.asarray(ks), np.asarray(fractions)
    population = [rows[i] for i in ids]
    return {predictor: c.metrics(population, predictions[:, col], ns, ks, fractions,
             np.where(ns > 0, "ok", "no_donors") if col == 0 else reasons)
            for col, predictor in enumerate(("top1", "top5"))}


def compare_report(rows, datasets, pilot):
    count = 0
    for name, modes in datasets.items():
        population = pilot.report["populations"][name]
        active = modes["linear11"]["active"]
        require(population["n"] == int(active.sum()) and population["prefixes"] ==
                len({rows[i]["session_id"] for i in np.flatnonzero(active)}), "Pilot population sizes")
        for window, dataset in modes.items():
            for gate_name, gate in c.GATES:
                actual = pilot_metrics(rows, dataset, gate)
                ref = population["modes"][window + "/" + gate_name]
                for predictor, tree in actual.items():
                    # Original histogram int keys become JSON string keys.
                    normalized = d.decode(d.canonical(tree))
                    close(normalized, ref[predictor]["retrieval"],
                          "pilot report/" + name + "/" + window + "/" + gate_name + "/" + predictor)
                    count += 1
    return count


def compare_per_query(rows, datasets, pilot):
    by_token = {r["token"]: i for i, r in enumerate(rows)}
    seen, max_delta = set(), 0.
    gate_by_name = dict(c.GATES)
    for ref in pilot.lines("per_query.jsonl"):
        name, window, gate, token = (ref[k] for k in ("slice", "window", "gate", "token"))
        key = name, window, gate, token
        require(key not in seen and name in datasets and window in c.WINDOWS
                and gate in c.FIXED and token in by_token, "Unexpected/duplicate pilot bank row")
        seen.add(key)
        i = by_token[token]
        dataset = datasets[name][window]
        require(bool(dataset["active"][i]), "Pilot row outside symmetric slice")
        pool, sc = get_rank(dataset, i)
        keep = filter_mask(sc, "joint", gate_by_name[gate])
        pool, sc = pool[keep], sc[keep]
        ys = [int(rows[j]["R256_pp"] > 20) for j in pool[:5]]
        pred, reason, fraction = c.prediction(ys, sc[:5, 2])
        actual = dict(slice=name, window=window, gate=gate, token=token,
            held_prefix=rows[i]["session_id"], map=rows[i]["map"], command=rows[i]["command"],
            query_y=int(rows[i]["R256_pp"] > 20), R256_pp=rows[i]["R256_pp"],
            baseline_pp=rows[i]["baseline_pp"], n=len(pool), k=min(5, len(pool)),
            neighbors=[dict(token=rows[j]["token"], prefix=rows[j]["session_id"], y=y,
                            visual=float(s[0]), dynamic=float(s[1]), total=float(s[2]))
                       for j, y, s in zip(pool[:5], ys, sc[:5])],
            top1=pred[0], top5=pred[1], top5_status=reason, mean_neighbor_y_fraction=fraction)
        close(actual, {k: ref[k] for k in actual}, "pilot bank top5/" + str(key))
        for a, b in zip(actual["neighbors"], ref["neighbors"]):
            max_delta = max(max_delta, *(abs(a[k]-b[k]) for k in ("visual", "dynamic", "total")))
    expected = {(name, window, gate, rows[i]["token"])
                for name, modes in datasets.items() for window, ds in modes.items()
                for gate in c.FIXED for i in np.flatnonzero(ds["active"])}
    require(seen == expected, "Incomplete pilot top5 coverage")
    return dict(records=len(seen), max_score_abs_delta=max_delta, tolerance=TOL)


def save_rankings(out, name, modes):
    for window, dataset in modes.items():
        for key in ("offsets", "donors", "scores"):
            path = out / (name + "-" + window + "-" + key + ".npy")
            with path.open("xb") as stream:
                np.save(stream, dataset[key], allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())


def emit_centers(rows, datasets, stream):
    """Small per-center evidence, fixed k plus exact uniform paired deltas."""
    for name, modes in datasets.items():
        for window, dataset in modes.items():
            case = outcome_case(rows, dataset)
            curves = curve_arrays(case)
            for local, i in enumerate(case["ids"]):
                n, m, first = (int(case[key][local]) for key in ("ns", "ms", "first"))
                fixed = {}
                for label in tuple(str(k) for k in KS) + ("all",):
                    k = n if label == "all" else min(int(label), n)
                    a = {key: float(curves[key][local, k]) for key in
                         ("hit", "count", "fraction", "expected_hit",
                          "expected_count", "expected_fraction")}
                    if not n:
                        a["fraction"] = a["expected_fraction"] = None
                    a["selected"] = k
                    a["paired_hit_delta"] = a["hit"]-a["expected_hit"]
                    a["paired_count_delta"] = a["count"]-a["expected_count"]
                    a["paired_fraction_delta"] = (a["fraction"]-a["expected_fraction"]) if n else None
                    fixed[label] = a
                c.write_line(stream, dict(slice=name, window=window, center_index=int(i),
                    n=n, m=m, support=bool(m), first_positive_rank=first or None,
                    first_positive_normalized=first/n if first else None,
                    uniform_first_rank_supported=(n+1)/(m+1) if m else None,
                    uniform_first_normalized_supported=(n+1)/((m+1)*n) if m else None,
                    paired_first_rank_delta=first-(n+1)/(m+1) if m else None,
                    paired_first_normalized_delta=(first-(n+1)/(m+1))/n if m else None,
                    at_k=fixed))


def analyze(rows, datasets, out):
    populations = {}
    with (out / "curves.jsonl").open("xb") as stream:
        for name, modes in datasets.items():
            populations[name] = {}
            for window, dataset in modes.items():
                ungated, _ = summarize_case(rows, outcome_case(rows, dataset), stream,
                                            name, window, all_k=True)
                filters, grid = {}, []
                # Single-modality filters are the same six unique filters, not a new ranking.
                for mode in ("visual_only", "dynamic_only"):
                    for threshold in c.THRESHOLDS:
                        key = mode + "/%.2f" % threshold
                        filters[key], _ = summarize_case(
                            rows, outcome_case(rows, dataset, mode, (threshold, threshold)))
                for gate_name, gate in c.GATES[1:]:
                    joint, _ = summarize_case(rows, outcome_case(rows, dataset, "joint", gate))
                    grid.append(dict(gate=gate_name, visual=gate[0], dynamic=gate[1], joint=joint,
                        visual_only_ref="visual_only/%.2f" % gate[0],
                        dynamic_only_ref="dynamic_only/%.2f" % gate[1]))
                populations[name][window] = dict(ungated=ungated, grid_36=grid,
                    single_modality_filters=filters,
                    directed_pairs=len(dataset["donors"]),
                    centers=int(dataset["active"].sum()))
                print("H1.1 RANKS %s/%s directed_pairs=%d" %
                      (name, window, len(dataset["donors"])), flush=True)
        stream.flush()
        os.fsync(stream.fileno())
    return populations


def window_contrasts(rows, datasets):
    """Matched-center linear11 minus current, no new sampling/inference."""
    out = {}
    for name, modes in datasets.items():
        case = outcome_case(rows, modes["linear11"])
        current = outcome_case(rows, modes["current"])
        require(np.array_equal(case["ids"], current["ids"])
                and np.array_equal(case["ns"], current["ns"])
                and np.array_equal(case["ms"], current["ms"]), "Window pairing changed")
        curves, controls = curve_arrays(case), curve_arrays(current)
        for key in ("hit", "count", "fraction"):
            curves["expected_" + key] = controls[key]
        population = [rows[i] for i in case["ids"]]
        out[name] = {}
        max_k = curves["hit"].shape[1]-1
        for cohort in c.COHORTS:
            mask = c.cohort_mask(population, cohort)
            out[name][cohort] = {str(k): metric_at(rows, case, curves, mask, min(k, max_k))[
                "paired_delta"] for k in KS}
            out[name][cohort]["all"] = metric_at(rows, case, curves, mask, max_k)["paired_delta"]
    return out


def protocol():
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False,
        hypothesis="descriptive localization of donor R256>20 support along frozen ranking",
        baseline="exact uniform permutation WITHOUT replacement of same n donors and m positives",
        controlled_change="audit full ranked lists; no changed ranking, scales, parameters or data",
        split=c.protocol()["split"], eligibility=c.protocol()["eligibility"],
        ranking=c.protocol()["ranking"], scale=c.protocol()["scale"],
        similarity=c.protocol()["similarity"], windows=c.protocol()["weights"],
        outcomes="joined AFTER ranking; donor y=1[R256_pp>20] is donor experience, NOT query gain",
        hit="any donor y=1 among first min(k,n); NO voting or weight-sign abstention; empty is false",
        uniform="P(hit)=1-C(n-m,k)/C(n,k), k=min(k,n); stable log1p/expm1 survival recurrence; "
                "E(count)=k*m/n, E(fraction)=m/n for n>0; n=0 => hit/count=0, fraction=null",
        metrics="all-center denominators for hit/coverage, including no support; neighbor fraction "
                "denominator n>0 only. Good=baseline>=95. R coverage=sum R(query)*hit for query "
                "R>20 divided by sum R(query) for query R>20. Never a correction gain.",
        curves="all integer k=1..maximum n, lists saturate at n; all is EACH center's whole list",
        first_rank="1-based; normalized=rank/n; null if m=0 (separate empty/nonempty no-support)",
        filters="36 joint inclusive (visual,dynamic) pairs 0.4..0.9; six unique visual-only and "
                "six dynamic-only referenced by EVERY grid row; stable subsequence, same ranking",
        pairing="per-center actual minus exact expectation; aggregate matched-center mean; "
                "R-weighted and good fractions use the SAME denominators. No significance claim.",
        independent_unit="whole prefix (LOPO); physical trip independence unproven",
        acceptance="pinned SHA/input links, all fold scales, fixed top5 IDs/scores/sizes/predictions, "
                   "all 37 pilot joint gate metrics match; exact directed counts; no leakage; "
                   "any mismatch => STOP, no verified marker",
        tolerance=TOL, ks=list(KS)+["all"], tuning=False,
        limitations=["Descriptive bank-only audit, not a prospective evaluation.",
                     "No model, scorer, future track, offline_only or query-split access.",
                     "No trajectory correction, intervention or history-only comparison.",
                     "Exact expectation is conditional on fixed n,m, not a significance test.",
                     "No causal provenance proof for precomputed ego; no parameter selection.",
                     "Spatial payload checked once by existing loader; stat checked at exit."])


def summary(report):
    lines = ["H1.1 descriptive donor support; NO query gain/correction; query=false"]
    for name, modes in report["populations"].items():
        for window, result in modes.items():
            m = result["ungated"]
            large = m["R256_gt20"]
            k5 = large["at_k"]["5"]
            full = large["at_k"]["all"]
            good = m["baseline_ge95"]["at_k"]["5"]
            lines.append("%s/%s pairs=%d; R>20 support=%d/%d; hit@5=%.4f random=%.4f "
                         "delta=%.4f R-covered@5=%s all=%s good-any@5=%s" %
                (name, window, result["directed_pairs"], full["support"], full["queries"],
                 k5["actual"]["hit"], k5["uniform"]["hit"], k5["paired_delta"]["hit"],
                 k5["actual"]["covered_R_large_fraction"],
                 full["actual"]["covered_R_large_fraction"], good["actual"]["good_any_hit_fraction"]))
    lines.append("Full linear11 ungated: counts at k=1,3,5,10,20,50,100,all; uniform expected counts")
    for label, item in report["populations"]["full"]["linear11"]["ungated"].items():
        cells = [item["at_k"][str(k)] for k in (*KS, "all")]
        n = cells[0]["queries"]
        counts = " ".join(str(round(x["actual"]["hit"] * n)) for x in cells) if n else "-"
        expected = " ".join("%.1f" % (x["uniform"]["hit"] * n) for x in cells) if n else "-"
        lines.append("%s n=%d: %s vs %s" % (label, n, counts, expected))
    for entry in report["populations"]["full"]["linear11"]["grid_36"]:
        if entry["gate"] in ("0.40_0.40", "0.50_0.50", "0.60_0.60"):
            x = entry["joint"]["R256_gt20"]["at_k"]["5"]
            lines.append("%s R>20 covered/support/hit5=%d/%d/%d" %
                         (entry["gate"], x["covered"], x["support"],
                          round((x["actual"]["hit"] or 0) * x["queries"])))
    lines.append("Critical ungated/.4/.5/.6 + single filters: fixed_modes.txt. All k / all 36: report.json, "
                 "curves.jsonl; full private rankings: *.npy + centers.jsonl. No gate selected.")
    return "\n".join(lines) + "\n"


def compact_log(report):
    lines = []
    for name, modes in report["populations"].items():
        for window, result in modes.items():
            cases = [("ungated", result["ungated"])]
            for gate in result["grid_36"]:
                if gate["gate"] in ("0.40_0.40", "0.50_0.50", "0.60_0.60"):
                    cases.append(("joint/" + gate["gate"], gate["joint"]))
                    for mode in ("visual_only", "dynamic_only"):
                        ref = gate[mode + "_ref"]
                        cases.append((ref, result["single_modality_filters"][ref]))
            for label, metrics in cases:
                parts = []
                for cohort in c.COHORTS:
                    s = metrics[cohort]["at_k"]["5"]
                    h1 = metrics[cohort]["at_k"]["1"]["actual"]["hit"]
                    parts.append("%s n=%d cov=%d support=%d mean_n=%s hit1/5=%s/%s delta5=%s" %
                        (cohort, s["queries"], s["covered"], s["support"], s["mean_n"],
                         h1, s["actual"]["hit"], s["paired_delta"]["hit"]))
                lines.append("%s/%s %s %s" % (name, window, label, "; ".join(parts)))
    return "\n".join(lines) + "\n"


def frozen_sizes(manifest):
    require(manifest["centers"] == 1180 and manifest["frames"] == 9652
            and manifest["pair_count"] == 319102 and manifest["exit_status"] == 0,
            "Frozen spatial sizes")


def directed_sizes(name, modes):
    expected = 638204 if name == "full" else 448414
    require(all(len(ds["donors"]) == expected for ds in modes.values()),
            "Directed pair counts changed")


def output_guard(out):
    require(out.parent == c.BASE and out.name.startswith("h1-rank-audit-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private RUN_DIR required")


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


def run(out):
    c.allocation(os.environ, socket.gethostname(), sys.version_info)
    output_guard(out)
    os.umask(0o077)
    identity = c.source_identity()
    start = time.monotonic()
    try:
        pilot = Pilot()
        import gpu_stage as g
        manifest, metadata, arrays = g.load_cache(c.CACHE, c.CACHE_PIN)
        frozen_sizes(manifest)
        cache_paths = [c.CACHE / n for n in manifest["artifacts"]]
        cache_paths += [c.CACHE / "verified.json", c.CACHE / "manifest.json"]
        cache_stats = {str(p): c.stable_stat(p) for p in cache_paths}
        del arrays["features"]  # Never read the feature maps again.
        labels, reader = c.authenticate_labels()
        rows = c.join(metadata, labels)
        pilot.bind(manifest, reader)
        pairs, visual = np.array(arrays["pairs"], copy=True), np.array(arrays["cosines"], copy=True)
        del arrays
        ego_frames = np.array([f["ego_dynamic_state"] for f in metadata["frames"]], dtype=np.float32)
        ego = ego_frames[np.array([cc["frame_rows"] for cc in metadata["centers"]], dtype=np.int64)]
        dv, da = c.pair_distances(ego, pairs)
        datasets = {}
        with (out / "folds.jsonl").open("xb") as stream:
            for name in ("full", "without_sg"):
                active = np.array([name == "full" or r["map"] != c.SG for r in rows], dtype=bool)
                datasets[name] = build_rankings(rows, pairs, visual, dv, da, active, name, pilot, stream)
                directed_sizes(name, datasets[name])
                save_rankings(out, name, datasets[name])
            stream.flush()
            os.fsync(stream.fileno())
        parity = compare_per_query(rows, datasets, pilot)
        parity["report_metric_trees"] = compare_report(rows, datasets, pilot)
        parity["folds"] = len(pilot.used_folds)
        print("H1.1 PILOT PARITY " + str(parity), flush=True)
        with (out / "centers.jsonl").open("xb") as stream:
            for i, row in enumerate(rows):
                c.write_line(stream, dict(center_index=i, token=row["token"], prefix=row["session_id"],
                    map=row["map"], command=row["command"], baseline_pp=row["baseline_pp"],
                    R256_pp=row["R256_pp"], y=int(row["R256_pp"] > 20)))
            stream.flush()
            os.fsync(stream.fileno())
        with (out / "per_center.jsonl").open("xb") as stream:
            emit_centers(rows, datasets, stream)
            stream.flush()
            os.fsync(stream.fileno())
        populations = analyze(rows, datasets, out)
        require(not any(n == "navsim" or n.startswith("navsim.") for n in sys.modules),
                "Model/scorer imports forbidden")
        torch = sys.modules.get("torch")
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
        provenance = dict(cache=pilot.marker["provenance"]["cache"], labels=reader.identity,
            used_label_files=reader.used,
            pilot=dict(root=str(pilot.root), verified_sha256=pilot.pin,
                       used_artifacts={n: pilot.marker["artifacts"][n] for n in
                           ("folds.jsonl", "per_query.jsonl", "report.json", "provenance.json", "execution.json")},
                       execution_revision=pilot.execution["revision"]))
        report = dict(protocol(), populations=populations, pilot_parity=parity, provenance=provenance,
                      linear11_minus_current=window_contrasts(rows, datasets))
        text = summary(report)
        log = compact_log(report)
        reader.recheck()
        pilot.recheck()
        for path, before in cache_stats.items():
            require(c.stable_stat(Path(path)) == before, "Spatial cache changed: " + path)
        for name in ("observations.json", "arrays/pairs.npy", "arrays/cosines.npy"):
            require(d.digest(c.CACHE / name) == manifest["artifacts"][name]["sha256"], "Payload changed")
        require(d.digest(c.CACHE / "verified.json") == c.CACHE_PIN, "Spatial marker changed")
        require(c.source_identity() == identity, "Checkout changed during audit")
        import resource
        execution = dict(identity, command=sys.argv, executable=sys.executable, python=sys.version,
            platform=platform.platform(), host=socket.gethostname(), processor=platform.processor(),
            host_logical_cpus=os.cpu_count(), job_id=os.environ["SLURM_JOB_ID"],
            packages={n: importlib.metadata.version(n) for n in ("numpy", "torch")},
            elapsed_before_publish_s=time.monotonic()-start, exit_status=0,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=False, inference=False, scoring=False, training=False, tuning=False,
            query_authorized=False, allocation={k: os.environ.get(k) for k in
                ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                 "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES") + d.THREADS})
        for name, value in (("report.json", report), ("execution.json", execution),
                            ("provenance.json", provenance)):
            d.save(out / name, d.canonical(value))
        d.save(out / "summary.txt", text.encode("utf-8"))
        d.save(out / "fixed_modes.txt", log.encode("utf-8"))
        artifacts = {p.name: d.digest(p) for p in out.iterdir() if p.is_file()}
        publish_marker(out, artifacts, provenance)
        print(log, end="", flush=True)
        print(text, end="", flush=True)
        print("VERIFIED_SHA256=" + d.digest(out / "verified.json"), flush=True)
        print("H1.1 FULL RANK AUDIT PASS; descriptive donor experience only", flush=True)
    except BaseException:
        if not (out / "verified.json").exists():
            d.save(out / "failure.json", d.canonical(
                dict(exit_status=1, elapsed_s=time.monotonic()-start, error=traceback.format_exc())))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
