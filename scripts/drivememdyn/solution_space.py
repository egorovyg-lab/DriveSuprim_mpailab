"""Core S1: descriptive census of the pinned offline bank, not an online selector."""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time


ROOT = Path("/scratch/pr0201/drivememdyn")
SOURCE = ROOT / "runtime/a9-consolidated-TyZ0T4q4"
MARKER = "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662"
INDEX = "70b141b4bbafea2e8d204316a4f140f1b4bd335b641692123945a7e5e67ec4cd"
SAFETY = ("no_at_fault_collisions", "drivable_area_compliance",
          "driving_direction_compliance", "traffic_light_compliance",
          "time_to_collision_within_bound")
COHORTS = {"all": 1180, "improved": 623, "large": 75, "low": 61, "zero": 48,
           "zero_to_100": 20, "good": 716, "below95": 464, "without_sg": 961,
           "legacy": 14, "fixed": 1166}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, pin):
    require(not path.is_symlink() and path.is_file(), str(path))
    raw = path.read_bytes()
    require(digest(raw) == pin, "SHA mismatch: " + str(path))
    return json.loads(raw)


def bank(marker, index):
    m = read(marker, MARKER)
    require(m["status"] == "PASS" and m["query_authorized"] is False
            and m["artifacts"]["index.json"] == INDEX, "A9.7 not accepted")
    obj = read(index, INDEX)
    rows = obj["rows"]
    require(obj["query_authorized"] is False and len(rows) == 1180
            and [r["token"] for r in rows] == sorted({r["token"] for r in rows}),
            "bank identity")
    return rows


def inputs(row, local=None, number=None):
    values = []
    for kind in ("export", "scores"):
        ref = row["files"][kind if row["origin"] == "a8" else "score/" + kind + ".json"]
        path = Path(ref["path"]) if local is None else local / f"offline-{number}-{kind}.json"
        if local is None:
            require(ROOT in path.parents and path.resolve() == ROOT.resolve()/path.relative_to(ROOT),
                    "unexpected source")
        values.append(read(path, ref["sha256"]))
    return values


def geometry(paths, indices):
    ends = [paths[j][-1][:2] for j in indices]
    distances = [math.dist(u, v) for u, v in itertools.combinations(ends, 2)]
    return dict(count=len(ends), diameter_m=max(distances, default=0.0),
                pair_median_m=statistics.median(distances) if distances else None)


def describe(paths, ids, scores, base, allowed):
    """Distances in initial ego XY. Time in seconds from the first predicted pose at 0.1 s."""
    baseline = paths[base]
    peak = max(scores)
    better = [j for j, v in enumerate(scores) if v > scores[base]]
    best = [j for j, v in enumerate(scores) if v == peak]
    near = [j for j, v in enumerate(scores) if peak - v <= .01 + 1e-12]
    distances = [[math.hypot(x-u, y-v) for (x, y, _), (u, v, _) in zip(path, baseline)]
                 for path in paths]
    radii = [max(d) for d in distances]

    def closest(group):
        if not group:
            return None
        j = min(group, key=lambda k: (radii[k], -scores[k], k != base, ids[k]))
        return dict(id=ids[j], radius_m=radii[j], gain_pp=100*(scores[j]-scores[base]))

    def spread(vals):
        return [min(vals), statistics.median(vals), max(vals)]

    exact = geometry(paths, best)
    for axis, key in enumerate(("dx_m", "dy_m")):
        exact[key] = spread([paths[j][-1][axis]-baseline[-1][axis] for j in best])
    exact["radius_m"] = spread([radii[j] for j in best])
    for threshold in (.5, 1, 2):
        times = [next((k/10 for k, d in enumerate(distances[j], 1) if d >= threshold), None)
                 for j in best]
        reached = [t for t in times if t is not None]
        exact[f"first_{threshold}m"] = dict(n=len(reached), missing=len(times)-len(reached),
                                            seconds=spread(reached) if reached else None)
    return dict(better=len(better), worse=sum(v < scores[base] for v in scores),
                equal_other=sum(v == scores[base] for v in scores)-1,
                guarded_better_count=sum(allowed[j] for j in better),
                exact=exact, near=geometry(paths, near), closest_best=closest(best),
                closest_improvement=closest(better),
                closest_guarded_improvement=closest([j for j in better if allowed[j]]),
                closest_guarded_best=closest([j for j in best if allowed[j]]),
                closest_near_improvement=closest([j for j in near if scores[j] > scores[base]]))


def episode(i, row, export, sc):
    ids, b, paths = export["candidate_ids"], export["selected_local"], export["trajectories"]
    require(export["token"] == row["token"] and ids == row["absolute_ids"]
            and len(ids) == len(set(ids)) == len(paths) == 256
            and type(b) is int and 0 <= b < 256 and ids[b] == export["baseline_id"]
            and paths[b] == export["final_traj"], f"candidate identity {i}")
    require(all(len(tr) == 40 and all(len(p) == 3 and all(type(v) in (float, int)
                and math.isfinite(v) for v in p) for p in tr) for tr in paths), f"poses {i}")
    require(set(sc["forward"]) == set(sc["reverse"]) == set(map(str, ids)), "score IDs")
    metrics = [sc["forward"][str(j)] for j in ids]
    require(all(m == sc["reverse"][str(j)] and all(type(m[k]) in (float, int)
                and 0 <= m[k] <= 1 for k in SAFETY + ("pdm_score",))
                for j, m in zip(ids, metrics)), f"score or repeat {i}")
    scores = [m["pdm_score"] for m in metrics]
    require(sc["baseline"] == sc["baseline_repeat"] == metrics[b]
            and scores[b] == row["baseline"] and max(scores) == row["oracle"]
            and max(scores)-scores[b] == row["R"], f"A9.7 parity {i}")
    allowed = [all(m[k] >= metrics[b][k] for k in SAFETY) for m in metrics]
    guarded = max(v for v, ok in zip(scores, allowed) if ok)
    require(guarded == row["safe_oracle"] and guarded-scores[b] == row["R_safe"],
            f"A9.7 guarded parity {i}")
    return dict(center=i, baseline_id=ids[b], baseline_pp=100*scores[b], regret_pp=100*row["R"],
                map=row["map"], command=row["command"], protocol=row["protocol"],
                **describe(paths, ids, scores, b, allowed))


def distribution(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return dict(n=0, missing=len(values))
    q = statistics.quantiles(vals, n=4, method="inclusive") if len(vals)>1 else vals*3
    return dict(n=len(vals), missing=len(values)-len(vals), q25=q[0], median=q[1], q75=q[2],
                mean=statistics.mean(vals), maximum=max(vals))


def summary(rows):
    def dist(fn):
        return distribution([fn(r) for r in rows])

    result = dict(n=len(rows), multiple=sum(r["exact"]["count"]>1 for r in rows),
                  multiple_near=sum(r["near"]["count"]>1 for r in rows),
                  improved=sum(r["better"]>0 for r in rows),
                  no_guarded_best=sum(r["closest_guarded_best"] is None for r in rows))
    for key in ("better", "worse", "equal_other", "guarded_better_count", "regret_pp"):
        result[key] = dist(lambda r: r[key])
    for group in ("exact", "near"):
        for key in ("count", "diameter_m", "pair_median_m"):
            result[group+"_"+key] = dist(lambda r: r[group][key])
    for group in ("closest_best", "closest_improvement", "closest_near_improvement",
                  "closest_guarded_best", "closest_guarded_improvement"):
        result[group+"_m"] = dist(lambda r: r[group]["radius_m"] if r[group] else None)
        result[group+"_gain_pp"] = dist(lambda r: r[group]["gain_pp"] if r[group] else None)
    for key in ("dx_m", "dy_m", "radius_m"):
        result["exact_median_"+key] = dist(lambda r: r["exact"][key][1])
    for key in ("first_0.5m", "first_1m", "first_2m"):
        result[key+"_fraction"] = dist(lambda r: r["exact"][key]["n"]/r["exact"]["count"])
        result[key+"_median_s"] = dist(lambda r: (r["exact"][key]["seconds"] or [None]*3)[1])
    return result


def groups(row):
    yield "all"
    yield row["protocol"]
    if row["map"] != "sg-one-north":
        yield "without_sg"
    yield "good" if row["baseline"] >= .95 else "below95"
    if row["R"] > 0:
        yield "improved"
    if row["R"] > .2:
        yield "large"
    if row["baseline"] < .5:
        yield "low"
    if row["baseline"] == 0:
        yield "zero"
        if row["oracle"] == 1:
            yield "zero_to_100"


def save(path, obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def overview(report):
    def bar(count, total):
        return (f'<td>{count}/{total}<div><i style="width:{100*count/total:.3f}%"></i>'
                '</div></td>')

    def median(d):
        if not d["n"]:
            return "<td>—</td>"
        return f'<td>{d["median"]:.2f} <small>n={d["n"]}</small></td>'

    lines = ['''<!doctype html><meta charset="utf-8"><title>Core S1</title>
    <style>body{font:16px system-ui;margin:3%;color:#16334b}table{border-collapse:collapse}
    td,th{padding:9px;text-align:left;border-bottom:1px solid #cddbe6}
    div{background:#e8eff4}i{display:block;background:#00867e;height:6px}small{color:#576c82}</style>
    <h1>Core S1 · 1180 эпизодов × 256 кандидатов</h1>
    <p>Локальный PDM, не EPDMS. Группы пересекаются. Полосы — доля эпизодов в группе.
    Последние четыре столбца — медианы по эпизодам. Без улучшения расстояние не определено.</p>
    <table><tr><th>Группа</th><th>Есть улучшение</th><th>≥2 максимума</th>
    <th>≥2 в 1 п.п. от лучшего</th><th>Хуже baseline<br>из 255</th>
    <th>Диаметр концов<br>максимумов, м</th><th>Ближайшее<br>улучшение, м</th>
    <th>Ближайшее улучшение<br>в 1 п.п. от лучшего, м</th></tr>''']
    for name, row in report.items():
        lines.append("<tr><td>"+name+"</td>" + "".join(bar(row[k],row["n"]) for k in
                     ("improved","multiple","multiple_near")) + "".join(median(row[k]) for k in
                     ("worse","exact_diameter_m","closest_improvement_m","closest_near_improvement_m"))
                     + "</tr>")
    lines.append("""</table><p>large: R &gt; 20 п.п. · low: baseline &lt; 50 · good: baseline ≥ 95.
    Диаметр единственного максимума равен нулю. Близость — минимум наибольшего за 4 с
    расстояния XY до baseline в синхронные моменты. Равный балл не гарантирует безопасность.
    Это описание банка, а не результат переноса или применения коррекции.</p>""")
    return "\n".join(lines).encode()


def main():
    start = time.monotonic()
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit() and os.environ["SLURM_NNODES"] == "1"
            and os.environ["SLURM_NTASKS"] == "1" and os.environ["SLURM_CPUS_PER_TASK"] == "1",
            "single CPU allocation required")

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    rev = git("rev-parse", "HEAD")
    require(rev == os.environ["S1_REV"] and not git("status", "--porcelain")
            and Path(__file__).resolve().parents[2] == Path.cwd(), "revision/dirty state")
    out = Path(tempfile.mkdtemp(dir=ROOT/"runtime", prefix=f"core-s1-{job}."))
    print("RUN_DIR="+str(out), flush=True)
    bank_rows = bank(SOURCE/"verified.json", SOURCE/"index.json")
    slices = {key: [] for key in COHORTS}
    for i, row in enumerate(bank_rows):
        item = episode(i, row, *inputs(row))
        for key in groups(row):
            slices[key].append(item)
    require({k:len(v) for k,v in slices.items()} == COHORTS, "cohort counts")
    report = {key:summary(rows) for key,rows in slices.items()}
    require(report["all"]["no_guarded_best"] == 0, "missing guarded maximum")
    require(not git("status", "--porcelain") and git("rev-parse", "HEAD") == rev, "source changed")
    info = dict(revision=rev, dirty=False, job=job, hostname=platform.node(), python=sys.version,
                command=[sys.executable]+sys.argv, index_sha256=INDEX, marker_sha256=MARKER,
                source=str(SOURCE), script_sha256=digest(Path(__file__).read_bytes()),
                elapsed_before_publish_s=time.monotonic()-start, training=False, scoring=False,
                query_authorized=False, candidates=1180*256, seed=None, safety=list(SAFETY),
                safety_atol=0, near_pp=1, step_s=.1, horizon_s=4, schema="core-s1-v1")
    pins = {}
    for name,obj in (("execution.json",info), ("episodes.json",slices["all"]), ("report.json",report)):
        pins[name] = save(out/name,obj)
        require(read(out/name,pins[name]) == obj, "output parity")
    html = overview(report)
    with (out/"report.html").open("xb") as stream:
        stream.write(html)
    pins["report.html"] = digest(html)
    require(digest((out/"report.html").read_bytes()) == pins["report.html"], "HTML parity")
    for key, v in report.items():
        print(key, "n", v["n"], "multiple", v["multiple"], "near_multiple", v["multiple_near"],
              "median closest improvement m", v["closest_improvement_m"].get("median"))
    marker = dict(status="PASS", schema="core-s1-v1", query_authorized=False, artifacts=pins)
    pin = save(out/"pending.json",marker)
    os.link(out/"pending.json",out/"verified.json")
    print("VERIFIED_SHA256="+pin)
    print("CORE S1 PASS: 1180 centers, 302080 candidates; descriptive only")


if __name__ == "__main__":
    main()
