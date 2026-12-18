"""A9.8 descriptive offline diagnostics; Python 3.9 stdlib, no model/scorer imports."""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = Path("/scratch/pr0201/drivememdyn/runtime")
SOURCE = BASE / "a9-consolidated-TyZ0T4q4"
PIN = "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662"
SCHEMA = "a9.8-offline-diagnostics-v1"
SCOPE = "descriptive_offline_bank_not_memory_effect"
METRICS = ("no_at_fault_collisions", "drivable_area_compliance",
           "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
           "time_to_collision_within_bound", "lane_keeping", "history_comfort", "pdm_score")
SAFETY = METRICS[:4] + (METRICS[5],)
A8 = {"23d78015952f5f06", "c58059782d1b5565", "1a5fbad9ec9a52b9", "76176a7828aa5c3c"}
RECOVERED = {"599c87d20266518a", "498f6a834cab5dc3"}
PROTOCOL = "c75a6b76100ba976e2cdc6ccf40e4e66e3af4be09951bbe6776fc8c14946c300"
EFFECTIVE = "e233ef12c3eed637b7d963d4f5650c11e4b3b475321a5bc1432a50db994801e7"
ORIGIN_PINS = {
    "a8": "e2b87280c559b81a8d6234f08c01a5d4fda6df6aec8840e7cce76015f5c20bf7",
    "pilot": "d8b366d0f4310e32de8e291f5e8526467430ee1ee7376983d0ba4e9916a32012",
    "remaining": "dcc4deab22f43b7d98b91178bd606fbbb86194426e1a126fbfc77b0ca4f39923"}
CONTROL_PIN = "4fd9786f872dcc8e718200c4362ded885e972d8d889d10893ec85959366dddf7"
TOPK = (1, 5, 10, 32, 64, 128, 256)
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
BASE_BINS = ("0", "(0,50)", "[50,80)", "[80,90)", "[90,95)", "[95,100)", "100")
R_BINS = ("0", "(0,5]", "(5,10]", "(10,20]", ">20")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda v: require(False, "Nonfinite JSON: " + v))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def digest(path):
    require(path.is_file() and path.resolve(strict=True) == path, "Unsafe file: " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(name):
    p = PurePosixPath(name)
    require(p.as_posix() == name and not p.is_absolute() and ".." not in p.parts
            and "\\" not in name and "\0" not in name, "Unsafe relative path")
    return p


class Reader:
    """Hash only the inputs actually used, never glob/read raw logs, caches or images."""
    def __init__(self, sources):
        self.sources = sources
        self.used = {}

    def raw(self, path, pin):
        path = Path(path)
        require(re.fullmatch("[0-9a-f]{64}", pin) is not None, "Invalid SHA256")
        require("query" not in str(path).lower(), "Query input forbidden")
        require(digest(path) == pin, "Changed input: " + str(path))
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin, "Input changed while reading")
        self.used[str(path)] = pin
        return raw

    def json(self, path, pin=None):
        key = str(path)
        require(key in self.sources, "Unindexed input: " + key)
        expected = self.sources[key]
        require(pin is None or pin == expected, "Conflicting index/reference SHA")
        return decode(self.raw(path, expected))

    def ref(self, ref):
        require(set(ref) == {"path", "sha256"}, "Invalid file reference")
        return self.json(Path(ref["path"]), ref["sha256"])

    def find(self, suffix):
        names = [n for n in self.sources if Path(n).as_posix().endswith("/" + suffix)]
        require(len(names) == 1, "Missing/ambiguous pinned input: " + suffix)
        return Path(names[0])

    def table(self, suffix, key):
        path = self.find(suffix)
        rows = [decode(line) for line in self.raw(path, self.sources[str(path)]).splitlines()]
        table = {r[key]: r for r in rows}
        require(len(table) == len(rows), "Duplicate table key")
        return table

    def recheck(self):
        for name, pin in self.used.items():
            require(digest(Path(name)) == pin, "Input changed before publication: " + name)


def metrics(row):
    require(set(row) == set(METRICS) and all(type(v) in (int, float)
            and math.isfinite(v) and 0 <= v <= 1 for v in row.values()), "Invalid PDM metrics")
    return row


def close(a, b):
    metrics(a)
    metrics(b)
    delta = max(abs(a[k] - b[k]) for k in METRICS)
    require(delta <= 1e-8, "Repeat mismatch")
    return delta


def rank_interval(selection, indices):
    """Best rank of a set over all permutations of equal selection scores."""
    if not indices:
        return None
    score = max(selection[i] for i in indices)
    better = sum(v > score for v in selection)
    tied = sum(v == score for v in selection)
    eligible = sum(selection[i] == score for i in indices)
    return [better + 1, better + tied - eligible + 1]


def ranking(selection, pdm, allowed, baseline):
    """No ID-order tie break. Bounds are sharp over arbitrary boundary-tie order."""
    indices = [i for i, ok in enumerate(allowed) if ok]
    best = max(pdm[i] for i in indices)
    maximizers = [i for i in indices if pdm[i] == best]
    improved = [i for i in indices if pdm[i] > baseline]
    gain = [max(0., pdm[i] - baseline) if allowed[i] else 0. for i in range(len(pdm))]
    result = dict(maximizers=rank_interval(selection, maximizers),
                  strictly_better_baseline=rank_interval(selection, improved), topk={})
    for k in TOPK:
        boundary = sorted(selection, reverse=True)[k-1]
        strict = [i for i, v in enumerate(selection) if v > boundary]
        tied = [i for i, v in enumerate(selection) if v == boundary]
        slots = k - len(strict)
        def coverage(target):
            target = set(target)
            return dict(possible=bool(target.intersection(strict + tied)),
                        guaranteed=bool(target.intersection(strict))
                        or len(set(tied)-target) < slots)
        fixed_gain = max([gain[i] for i in strict] + [0.])
        tied_gains = sorted(gain[i] for i in tied)
        result["topk"][str(k)] = dict(
            boundary_score=boundary, strictly_above=len(strict), boundary_ties=len(tied),
            boundary_slots=slots, split_boundary=slots < len(tied),
            oracle=coverage(maximizers), correction=coverage(improved),
            available_gain_pp=dict(guaranteed=100*max(fixed_gain, tied_gains[slots-1]),
                                   possible=100*max(fixed_gain, tied_gains[-1])))
    return result


def diagnose(row, pool, scores, episode):
    """Reconstruct forward-ID safety and oracle independently of saved masks."""
    token = row["token"]
    require(pool["token"] == episode["token"] == token, "Token mismatch")
    ids, selection = pool["candidate_ids"], pool["selection_scores"]
    require(len(ids) == len(set(ids)) == 256 and ids == row["absolute_ids"]
            and all(type(i) is int and 0 <= i < 8192 for i in ids), "Invalid ID coverage")
    require(len(selection) == 256 and all(type(v) in (int, float) and math.isfinite(v)
            for v in selection), "Invalid selection scores")
    base = pool["selected_local"]
    require(type(base) is int and 0 <= base < 256 and ids[base] == pool["baseline_id"]
            and max(range(256), key=lambda i: selection[i]) == base, "Invalid selected baseline")
    require(len(pool["trajectories"]) == 256 and all(len(p) == 40 and all(
        len(x) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in x)
        for x in p) for p in pool["trajectories"]), "Invalid [256,40,3] trajectories")
    require(pool["final_traj"] == pool["trajectories"][base], "Baseline trajectory mismatch")
    require(all(episode[k] == v for k, v in pool.items()), "Episode/export mismatch")
    require(set(scores) == {"forward", "reverse", "baseline", "baseline_repeat"},
            "Unknown scores schema")
    require(set(scores["forward"]) == set(scores["reverse"]) == {str(i) for i in ids},
            "Forward/reverse ID coverage")
    forward = [metrics(scores["forward"][str(i)]) for i in ids]
    pdm = [v["pdm_score"] for v in forward]
    baseline = pdm[base]  # IMPORTANT: standalone baseline is a repeat probe only.
    delta = max(close(scores["forward"][str(i)], scores["reverse"][str(i)]) for i in ids)
    delta = max(delta, close(scores["baseline"], scores["baseline_repeat"]),
                close(scores["baseline"], forward[base]),
                close(scores["baseline_repeat"], scores["reverse"][str(ids[base])]))
    failures = [[v[k] < forward[base][k] for k in SAFETY] for v in forward]
    allowed = [not any(v) for v in failures]
    require(allowed[base], "Baseline must be admissible")
    require(episode["offline"] == forward and episode["admissible"] == allowed
            and all(type(v) is bool for v in episode["admissible"])
            and episode["safety"] == list(SAFETY) and episode["safety_atol"] == 0
            and episode["repeat_atol"] == 1e-8, "Saved safety/offline mismatch")
    require(episode["baseline_metrics"] == scores["baseline"], "Saved baseline mismatch")
    best = max(pdm)
    safe_best = max(v for v, ok in zip(pdm, allowed) if ok)
    oracle_indices = [i for i, v in enumerate(pdm) if v == best]
    safe_indices = [i for i, v in enumerate(pdm) if v == safe_best and allowed[i]]
    for key, eligible, value in (("oracle", range(256), best),
                                  ("constrained_oracle", [i for i in range(256) if allowed[i]], safe_best)):
        chosen = max(eligible, key=lambda i: (pdm[i], i == base))
        require(episode[key] == dict(candidate_id=ids[chosen], regret=value-baseline),
                "Saved oracle mismatch")
    require(episode["max_repeat_delta"] == max(
        close(scores["forward"][str(i)], scores["reverse"][str(i)]) for i in ids),
        "Saved repeat delta mismatch")
    for key, value in dict(baseline=episode["baseline_metrics"]["pdm_score"], oracle=best,
                           safe_oracle=safe_best, R=best-baseline, R_safe=safe_best-baseline,
                           R_minus_R_safe=(best-baseline)-(safe_best-baseline),
                           max_repeat_delta=delta).items():
        require(row[key] == value, "A9.7 row differs: " + key)
    require(episode["query_authorized"] is False
            and episode["scope"] == "engineering_smoke_not_scientific_protocol"
            and episode["protocol_id"] == PROTOCOL, "Episode provenance mismatch")
    signature = ["".join("1" if v else "0" for v in f) for f in failures]
    return dict(token=token, origin=row["origin"], protocol=row["protocol"], map=row["map"],
                command=row["command"], log_name=episode["log_name"], session_id=episode["session_id"],
                baseline_pp=100*row["baseline"], forward_baseline_pp=100*baseline,
                R_pp=100*(best-baseline), R_safe_pp=100*(safe_best-baseline),
                baseline_forward_metrics=forward[base], baseline_probe_metrics=scores["baseline"],
                baseline_id=ids[base], oracle_id=episode["oracle"]["candidate_id"],
                safe_oracle_id=episode["constrained_oracle"]["candidate_id"],
                oracle_ids_equal=episode["oracle"]["candidate_id"] == episode["constrained_oracle"]["candidate_id"],
                oracle_maximizer_ids=[ids[i] for i in oracle_indices],
                safe_maximizer_ids=[ids[i] for i in safe_indices],
                inadmissible_oracle_maximizers=sum(not allowed[i] for i in oracle_indices),
                admissible_count=sum(allowed), admissible_fraction=sum(allowed)/256,
                safety_active=not all(allowed), better_count=sum(v > baseline for v in pdm),
                safe_better_count=sum(ok and v > baseline for v, ok in zip(pdm, allowed)),
                component_failure_counts={k: sum(f[j] for f in failures) for j, k in enumerate(SAFETY)},
                joint_failure_counts=dict(Counter(signature)), absolute_ids=ids,
                selection_scores=selection, forward_pdm=pdm, admissible=allowed,
                failure_signatures=signature, max_repeat_delta=delta,
                ordinary_rank=ranking(selection, pdm, [True]*256, baseline),
                safe_rank=ranking(selection, pdm, allowed, baseline),
                chosen_oracle_rank=rank_interval(selection, [ids.index(episode["oracle"]["candidate_id"])]),
                chosen_safe_oracle_rank=rank_interval(selection, [ids.index(episode["constrained_oracle"]["candidate_id"])]))


def baseline_bin(v):
    require(0 <= v <= 100, "Invalid baseline pp")
    if v == 0:
        return "0"
    if v == 100:
        return "100"
    return BASE_BINS[next(i for i, high in enumerate((50, 80, 90, 95, 100), 1) if v < high)]


def regret_bin(v):
    require(0 <= v <= 100, "Invalid regret pp")
    if v == 0:
        return "0"
    return next((label for high, label in zip((5, 10, 20), R_BINS[1:]) if v <= high), ">20")


def describe(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values), max=max(values))


def a97_statistics(rows):
    """Literal A9.7 statistic definitions, checked against its authenticated report."""
    def one(subset):
        scores = {k: describe([100*r[k] for r in subset])
                  for k in ("baseline", "oracle", "safe_oracle")}
        regrets = {}
        for k in ("R", "R_safe", "R_minus_R_safe"):
            v = [100*r[k] for r in subset]
            regrets[k] = dict(describe(v), zero=dict(count=v.count(0), fraction=v.count(0)/len(v)),
                             strictly_greater_pp={str(t): dict(count=sum(x > t for x in v),
                                 fraction=sum(x > t for x in v)/len(v)) for t in (0, 5, 10, 20)})
        return dict(n=len(subset), scores_pp=scores, regrets_pp=regrets,
                    max_repeat_delta=max(r["max_repeat_delta"] for r in subset))
    result = dict(all=one(rows))
    for key, field in (("by_map", "map"), ("by_command", "command"), ("by_protocol", "protocol")):
        result[key] = {v: one([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}
    result["by_map_command"] = {m+"/"+c: one([r for r in rows if r["map"] == m and r["command"] == c])
        for m, c in sorted({(r["map"], r["command"]) for r in rows})}
    return result


def frequencies(rows):
    n = len(rows)
    def freq(count):
        return dict(count=count, denominator=n, fraction=count/n)
    return dict(n=n, baseline_bins={b: freq(sum(baseline_bin(r["baseline_pp"]) == b for r in rows))
                                   for b in BASE_BINS},
                baseline_strictly_below_pp={str(t): freq(sum(r["baseline_pp"] < t for r in rows))
                                           for t in (50, 80, 90, 95)},
                R_strictly_greater_pp={str(t): freq(sum(r["R_pp"] > t for r in rows))
                                      for t in (0, 5, 10, 20)})


def summarize(rows):
    total = sum(r["R_pp"] for r in rows)
    table = []
    for b in BASE_BINS:
        for regret in R_BINS:
            cell = [r for r in rows if baseline_bin(r["baseline_pp"]) == b
                    and regret_bin(r["R_pp"]) == regret]
            amount = sum(r["R_pp"] for r in cell)
            table.append(dict(baseline_pp=b, regret_pp=regret, count=len(cell),
                              fraction_episodes=len(cell)/len(rows),
                              R_sum_pp=amount, share_total_R=amount/total if total else None))
    by = {}
    for field in ("command", "map", "log_name", "session_id", "origin", "protocol"):
        by[field] = {v: frequencies([r for r in rows if r[field] == v])
                     for v in sorted({r[field] for r in rows})}
    topk = {}
    for kind in ("ordinary", "safe"):
        topk[kind] = {}
        correctable = sum(r["R_pp" if kind == "ordinary" else "R_safe_pp"] > 0 for r in rows)
        for k in TOPK:
            items = [r[kind+"_rank"]["topk"][str(k)] for r in rows]
            topk[kind][str(k)] = dict(n=len(rows), correctable_denominator=correctable,
                split_boundary_episodes=sum(x["split_boundary"] for x in items),
                oracle_coverage={bound: dict(count=sum(x["oracle"][bound] for x in items),
                    fraction_all=sum(x["oracle"][bound] for x in items)/len(rows))
                                 for bound in ("guaranteed", "possible")},
                correction_coverage={bound: dict(
                    count=sum(x["correction"][bound] for x in items),
                    fraction_correctable=sum(x["correction"][bound] for x in items)/correctable
                    if correctable else None) for bound in ("guaranteed", "possible")},
                available_gain_pp={bound: describe([x["available_gain_pp"][bound] for x in items])
                                   for bound in ("guaranteed", "possible")})
    failure = Counter()
    for r in rows:
        failure.update(r["joint_failure_counts"])
    safety = dict(candidate_denominator=len(rows)*256, episode_denominator=len(rows),
                  components=list(SAFETY), atol=0,
                  component_failure_counts={k: sum(r["component_failure_counts"][k] for r in rows)
                                            for k in SAFETY},
                  joint_failure_counts={format(i, "05b"): failure[format(i, "05b")] for i in range(32)},
                  admissible_count=sum(r["admissible_count"] for r in rows),
                  admissible_fraction=sum(r["admissible_count"] for r in rows)/(len(rows)*256),
                  per_episode_admissible_fraction=describe([r["admissible_fraction"] for r in rows]),
                  active_episodes=sum(r["safety_active"] for r in rows),
                  with_better=sum(r["better_count"] > 0 for r in rows),
                  with_safe_better=sum(r["safe_better_count"] > 0 for r in rows),
                  better_candidates=sum(r["better_count"] for r in rows),
                  safe_better_candidates=sum(r["safe_better_count"] for r in rows),
                  oracle_id_agreement=sum(r["oracle_ids_equal"] for r in rows),
                  tied_ordinary_maxima_episodes=sum(len(r["oracle_maximizer_ids"]) > 1 for r in rows),
                  tied_safe_maxima_episodes=sum(len(r["safe_maximizer_ids"]) > 1 for r in rows),
                  ordinary_maximizers=sum(len(r["oracle_maximizer_ids"]) for r in rows),
                  inadmissible_ordinary_maximizers=sum(r["inadmissible_oracle_maximizers"] for r in rows))
    def special(predicate):
        return [dict(token=r["token"], baseline_pp=r["baseline_pp"], R_pp=r["R_pp"],
                     R_safe_pp=r["R_safe_pp"], baseline_forward_metrics=r["baseline_forward_metrics"],
                     component_failure_counts=r["component_failure_counts"],
                     admissible_count=r["admissible_count"]) for r in rows if predicate(r)]
    return dict(schema=SCHEMA, scope=SCOPE, query_authorized=False, n=len(rows),
                joint_baseline_regret=table, total_R_pp=total, all=frequencies(rows), by=by,
                safety=safety, rank_topk=topk,
                baseline_zero=special(lambda r: r["baseline_pp"] == 0),
                regret_100=special(lambda r: r["R_pp"] == 100),
                independent_groups=dict(available=False, reason="No audited physical-independent "
                    "group correspondence in the A9.7 index schema. Logs and session_id are descriptive "
                    "clusters only, NOT independent units. No confidence intervals or hypothesis tests."),
                caveats=["Fixed full bank, no quotas, deletion, tuning or intervention rule.",
                         "Legacy 14 / fixed 1166 TTC provenance is not harmonized.",
                         "Exact float ties; safety comparisons atol=0. Repeat probes atol=1e-8.",
                         "Top-k bounds range over arbitrary ordering within score ties; no ID tie break.",
                         "Oracle coverage includes R=0; correction coverage NEVER includes R=0.",
                         "All thresholds are requested descriptive bins, not scientific decisions."])


def authenticate(source, pin):
    reader = Reader({})
    marker = decode(reader.raw(source / "verified.json", pin))
    require(marker["status"] == "PASS" and marker["schema"] == "a9.7-offline-bank-v1"
            and marker["query_authorized"] is False and marker["scope"] == SCOPE,
            "Unaccepted A9.7 marker")
    require(set(marker["artifacts"]) == {"index.json", "report.json", "execution.json", "summary.txt"},
            "Unexpected A9.7 artifact schema")
    raw = {name: reader.raw(source / name, sha) for name, sha in marker["artifacts"].items()}
    index, report = decode(raw["index.json"]), decode(raw["report.json"])
    require(index["query_authorized"] is report["query_authorized"] is False
            and index["schema"] == report["schema"] == marker["schema"]
            and index["scope"] == report["scope"] == SCOPE
            and index["counts"] == report["counts"] == marker["counts"], "A9.7 binding mismatch")
    execution = decode(raw["execution.json"])
    require(execution["dirty"] is False and execution["exit_status"] == 0
            and execution["inference"] is execution["scoring"] is execution["query_authorized"] is False,
            "Unaccepted A9.7 execution")
    reader.sources = index["sources"]
    require(a97_statistics(index["rows"]) == report["statistics"], "A9.7 report reconstruction differs")
    reader.identity = dict(root=str(source), verified_sha256=pin)
    return reader, index


def check_assignment(index, reader, origin_pins=ORIGIN_PINS, control_pin=CONTROL_PIN):
    provenance = index["provenance"]
    require(provenance["raw_protocol_id"] == PROTOCOL
            and provenance["fixed_effective_protocol_id"] == EFFECTIVE, "Protocol provenance changed")
    roots, markers = {}, {}
    for origin in ("a8", "pilot", "remaining"):
        p = provenance[origin]
        require(p["verified_sha256"] == origin_pins[origin], "Unaccepted origin marker")
        roots[origin] = Path(p["root"])
        markers[origin] = reader.json(roots[origin] / "verified.json", p["verified_sha256"])
        require(markers[origin]["query_authorized"] is False, "Origin query authorization")
    require(provenance["remaining"]["control_sha256"] == control_pin, "Control pin changed")
    control = reader.json(roots["remaining"] / "control.json", control_pin)
    require(control["query_authorized"] is False and control["effective_protocol_id"] == EFFECTIVE
            and control["pilot_verified_sha256"] == origin_pins["pilot"], "Control provenance")
    groups = control["groups"]
    require(set(groups) == {"pool", "a8", "pilot", "remaining"}, "Assignment schema")
    for k, values in groups.items():
        require(values == sorted(set(values)), "Duplicate/unsorted assignment " + k)
    require(set(groups["a8"]) == A8 and RECOVERED <= set(groups["pilot"])
            and set(groups["pool"]) == set(groups["a8"] + groups["pilot"] + groups["remaining"])
            and len(groups["pool"]) == 1180
            and len(groups["a8"] + groups["pilot"] + groups["remaining"]) == 1180
            and [len(groups[k]) for k in ("a8", "pilot", "remaining")] == [4, 12, 1164],
            "Assignment partition mismatch")
    manifests = {}
    for origin in ("pilot", "remaining"):
        marker = markers[origin]
        manifests[origin] = reader.json(roots[origin] / "manifest.json", marker["manifest_sha256"])
        require(manifests[origin]["query_authorized"] is False, "Manifest query authorization")
        require({e["point"]["token"] for e in manifests[origin]["episodes"]} == set(groups[origin]),
                "Manifest token coverage")
    require(control["pilot_manifest_sha256"] == markers["pilot"]["manifest_sha256"],
            "Control/pilot manifest mismatch")
    assignment = reader.json(reader.find("control/assignment.json"))
    require(assignment["query_authorized"] is False and assignment["pool"] == groups["pool"]
            and assignment["pilot"] == groups["a8"]
            and assignment["pending"] == sorted(set(groups["pool"])-A8), "Package assignment mismatch")
    return groups, roots, markers, manifests


def row_inputs(row, reader, roots, markers):
    origin, token, files = row["origin"], row["token"], row["files"]
    if origin == "a8":
        require(set(files) == {"export", "scores", "episode"}, "A8 file reference schema")
        result = []
        for kind, folder in (("export", "exports"), ("scores", "scores"), ("episode", "episodes")):
            ref = files[kind]
            short = folder + "/" + token + ".json"
            require(Path(ref["path"]) == roots[origin] / short
                    and ref["sha256"] == markers[origin]["artifacts"][short], "A8 file binding")
            result.append(reader.ref(ref))
        require(result[2]["model_id"] == markers[origin]["artifacts"]["inference.json"],
                "A8 model provenance")
        return result
    accepted_stages = {}
    for stage in ("infer", "score"):
        ref = files[stage+"_marker"]
        require(Path(ref["path"]) == roots[origin] / "accepted" / stage / (token+".json")
                and ref["sha256"] == markers[origin]["accepted_markers"][stage+"/"+token],
                "Accepted marker binding")
        accepted = reader.ref(ref)
        accepted_stages[stage] = accepted
        require(accepted["stage"] == stage and accepted["token"] == token
                and accepted["manifest_sha256"] == markers[origin]["manifest_sha256"], "Transaction identity")
        attempt = relative(accepted["attempt"])
        require(attempt.parts[:3] == ("attempts", stage, token) and len(attempt.parts) == 4,
                "Transaction path binding")
        names = ("export.json",) if stage == "infer" else ("export.json", "scores.json", "episode.json")
        for name in names:
            ref = files[stage+"/"+name]
            require(Path(ref["path"]) == roots[origin] / str(attempt) / name
                    and ref["sha256"] == accepted["artifacts"][name], "Transaction artifact binding")
    require(files["infer/export.json"]["sha256"] == files["score/export.json"]["sha256"],
            "Inference/scoring export mismatch")
    reader.ref(files["infer/export.json"])
    result = [reader.ref(files["score/"+n+".json"]) for n in ("export", "scores", "episode")]
    inference_ref = files["infer/inference.json"]
    require(Path(inference_ref["path"]) == roots[origin] / accepted_stages["infer"]["attempt"] / "inference.json"
            and inference_ref["sha256"] == accepted_stages["infer"]["artifacts"]["inference.json"]
            == result[2]["model_id"], "Inference/model provenance")
    reader.ref(inference_ref)
    return result


def collect(source=SOURCE, pin=PIN, expected_counts=(623, 223, 151, 75)):
    reader, index = authenticate(source, pin)
    groups, roots, markers, manifests = check_assignment(index, reader)
    histories = reader.table("inputs/a7/bank_history.jsonl", "token")
    frames = reader.table("inputs/a7/bank_frames.jsonl", "token")
    provenance = reader.json(reader.find("control/provenance.json"))
    rows = index["rows"]
    require(len(rows) == 1180 and len({r["token"] for r in rows}) == 1180
            and {r["token"] for r in rows} == set(groups["pool"]) == set(histories),
            "Bank token coverage")
    output = []
    protocols = Counter()
    for row in rows:
        token, origin = row["token"], row["origin"]
        require(re.fullmatch("[0-9a-f]{16}", token) and origin in roots
                and token in groups[origin], "Token/origin assignment")
        expected = "legacy" if origin == "a8" or origin == "pilot" and token not in RECOVERED else "fixed"
        require(row["protocol"] == expected, "Token protocol attribution")
        protocols[expected] += 1
        pool, scores, episode = row_inputs(row, reader, roots, markers)
        h = histories[token]
        f = frames[token]
        command = f["driving_command"]
        require(command in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]), "Invalid command")
        label = ("left", "forward", "right")[command.index(1)]
        require(h["frame_ids"][-1] == token and episode["log_name"] == h["log_name"] == f["log_name"]
                and episode["session_id"] == h["session_id"] == f["session_id"]
                and h["log_name"].rsplit("_", 2)[0] == h["session_id"]
                and episode["timestamp_us"] == h["timestamp_us"] == f["timestamp_us"]
                and episode["map_name"] == row["map"] == f["map_name"]
                and row["command"] == label
                and episode["log_sha256"] == provenance["log_sha256"][h["log_name"]+".pkl"],
                "Audited center/log/session/map/command mismatch")
        output.append(diagnose(row, pool, scores, episode))
    counts = dict(episodes=1180, unique_pairs=1180*256, logical_calls=1180*514,
                  origins={k: len(groups[k]) for k in ("a8", "pilot", "remaining")},
                  protocols=dict(protocols))
    require(counts == index["counts"] and dict(protocols) == {"legacy": 14, "fixed": 1166},
            "1180/302080 or protocol counts mismatch")
    observed = tuple(sum(r["R_pp"] > t for r in output) for t in (0, 5, 10, 20))
    require(observed == expected_counts, "A9.7 >0/5/10/20 mismatch: " + repr(observed))
    reader.recheck()
    return output, reader, counts


def save(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def save_marker(path, value):
    """Atomic no-replace final publication; interrupted writes cannot expose a marker."""
    temporary = path.with_name(".verified.pending.json")
    save(temporary, canonical(value))
    require(decode(temporary.read_bytes()) == value, "Pending marker mismatch")
    try:
        os.link(str(temporary), str(path))
    finally:
        temporary.unlink()
    if os.name == "posix":
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(out, rows, reader, counts, execution):
    report = summarize(rows)
    report["counts"] = counts
    report["source"] = reader.identity
    lines = ["A9.8 descriptive offline bank; NOT a memory effect; query_authorized=false",
             "episodes=%d pairs=%d legacy=14 fixed=1166" % (len(rows), len(rows)*256),
             "R >0/5/10/20 pp: " + "/".join(str(report["all"]["R_strictly_greater_pp"][str(t)]["count"])
                                           for t in (0, 5, 10, 20)),
             "safety active episodes=%d; oracle ID agreement=%d" %
             (report["safety"]["active_episodes"], report["safety"]["oracle_id_agreement"]),
             "Full joint table, stratified frequencies, safety and tie-aware top-k: report.json",
             "Per-episode masks/ranks/components: per_episode.jsonl",
             "No independent-unit inference, scientific thresholds or intervention rule."]
    lines.append("baseline x R (pp), counts: " + " ".join(R_BINS))
    cells = report["joint_baseline_regret"]
    for b in BASE_BINS:
        lines.append("%10s  " % b + " ".join("%5d" % c["count"] for c in cells if c["baseline_pp"] == b))
    if report["total_R_pp"]:
        for threshold in (5, 10, 20):
            share = sum(r["R_pp"] for r in rows if r["R_pp"] > threshold) / report["total_R_pp"]
            lines.append("R > %d pp: %.3f%% of total R" % (threshold, 100*share))
    s = report["safety"]
    lines.extend(["baseline=0: %d; R=100: %d" % (len(report["baseline_zero"]), len(report["regret_100"])),
                  "admissible=%d/%d; better=%d; safe_better=%d" % (
                      s["admissible_count"], s["candidate_denominator"], s["better_candidates"],
                      s["safe_better_candidates"]),
                  "failed per component (overlap): " + str(s["component_failure_counts"]),
                  "episodes with tied maxima=%d; inadmissible maxima=%d/%d" % (
                      s["tied_ordinary_maxima_episodes"], s["inadmissible_ordinary_maximizers"],
                      s["ordinary_maximizers"])])
    for label, item in report["by"]["command"].items():
        lines.append("%s n=%d baseline <50/80/90/95: " % (label, item["n"]) +
                     "/".join(str(item["baseline_strictly_below_pp"][str(t)]["count"])
                              for t in (50, 80, 90, 95)))
    lines.append("top-k: corrections among correctable; mean available gain pp over ALL; tie bounds")
    for kind, entries in report["rank_topk"].items():
        for k, item in entries.items():
            hits, gain = item["correction_coverage"], item["available_gain_pp"]
            lines.append("%s k=%s hits=%d..%d/%d gain=%.5f..%.5f" % (
                kind, k, hits["guaranteed"]["count"], hits["possible"]["count"],
                item["correctable_denominator"], gain["guaranteed"]["mean"], gain["possible"]["mean"]))
    artifacts = {}
    values = {"report.json": canonical(report), "summary.txt": ("\n".join(lines)+"\n").encode(),
              "execution.json": canonical(execution),
              "inputs.json": canonical(dict(used=reader.used, source=reader.identity)),
              "per_episode.jsonl": b"".join(canonical(r) for r in rows)}
    for name, raw in values.items():
        save(out / name, raw)
        require((out / name).read_bytes() == raw, "Output roundtrip mismatch")
        artifacts[name] = digest(out / name)
    # Independent reconstruction from written episode diagnostics before final marker.
    disk = [decode(line) for line in (out / "per_episode.jsonl").read_bytes().splitlines()]
    saved_report = decode((out / "report.json").read_bytes())
    reconstructed = summarize(disk)
    require(all(saved_report[k] == v for k, v in reconstructed.items()), "Disk summary mismatch")
    reader.recheck()
    require(all(digest(out / n) == h for n, h in artifacts.items()), "Output corruption")
    marker = dict(status="PASS", schema=SCHEMA, scope=SCOPE, query_authorized=False,
                  counts=counts, artifacts=artifacts, source=reader.identity)
    save_marker(out / "verified.json", marker)
    require(decode((out / "verified.json").read_bytes()) == marker, "Marker mismatch")
    print("\n".join(lines), flush=True)
    print("VERIFIED_SHA256=" + digest(out / "verified.json"), flush=True)
    print("A9.8 PASS", flush=True)
    return marker


def git(*args):
    return subprocess.check_output(["git", *args], cwd=str(HERE.parents[3])).decode().strip()


def allocation(env, hostname, version):
    require(version[:2] == (3, 9), "Python 3.9 required")
    require(env.get("SLURM_JOB_ID") and hostname.split(".")[0] != "slurm-master01", "Slurm compute only")
    require(all(env.get(k) == "1" for k in ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")),
            "Exactly one node/task/CPU required")
    require(env.get("CUDA_VISIBLE_DEVICES") == "" and not env.get("SLURM_JOB_GPUS")
            and not env.get("SLURM_STEP_GPUS")
            and all(env.get(k, "0") in ("", "0") for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE")),
            "GPU allocation forbidden")
    require(all(env.get(k) == "1" for k in THREADS), "Threads must be one")


def guard(out):
    allocation(os.environ, socket.gethostname(), sys.version_info)
    require(out.parent == BASE and out.name.startswith("a9-diagnostics-")
            and out.resolve(strict=True) == out and out.is_dir()
            and out.stat().st_uid == os.getuid() and not out.stat().st_mode & 0o077
            and not list(out.iterdir()), "Fresh empty private output required")
    require(Path(git("rev-parse", "--show-toplevel")) == Path.cwd(), "Run from checkout root")
    require(git("branch", "--show-current") in ("", "DriveMemDyn-DataAstra"), "Unexpected branch")
    require(not git("status", "--porcelain", "--untracked-files=all"), "Clean checkout required")
    require(not {"torch", "numpy", "navsim"}.intersection(sys.modules), "No ML runtime allowed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    guard(args.out)
    os.umask(0o077)
    start = time.monotonic()
    revision = git("rev-parse", "HEAD")
    execution = dict(command=sys.argv, revision=revision, dirty=False, host=socket.gethostname(),
                     job_id=os.environ["SLURM_JOB_ID"], python=sys.version, platform=platform.platform(),
                     inference=False, scoring=False, query_authorized=False, seeds=None,
                     sampling="full fixed bank; no sampling or tuning",
                     source_verified_sha256=PIN,
                     source_files={p.name: digest(p) for p in HERE.iterdir()
                                   if p.suffix in (".py", ".md", ".sbatch")},
                     allocation={k: os.environ.get(k) for k in
                         ("SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                          "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES") + THREADS})
    try:
        rows, reader, counts = collect()
        require(git("rev-parse", "HEAD") == revision
                and not git("status", "--porcelain", "--untracked-files=all"), "Checkout changed")
        execution.update(elapsed_before_publish_s=time.monotonic()-start, exit_status=0)
        publish(args.out, rows, reader, counts, execution)
    except BaseException as exc:
        save(args.out / "failure.json", canonical(dict(exit_status=1, error=repr(exc),
                                                      elapsed_s=time.monotonic()-start)))
        raise


if __name__ == "__main__":
    main()
