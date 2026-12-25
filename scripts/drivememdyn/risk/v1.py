"""Read-only Risk v1 replay: python -B scripts/drivememdyn/risk/v1.py <H1 parent>."""
import hashlib
import json
import math
import sys
from pathlib import Path

import paired_oof as p


RUNS = (
    ("h1.2", "367603", "WJsJLPEY", "4b0e9453e0964dc0f0c1653aa4f4ecfb3f6549ee",
     "50d922d406d823222db6f88e3c181c2583edc7aac410bf217b8360c8de0a0e0c"),
    ("h1.3a", "368495", "YuqhMsxI", "1e80635eaab538c2ff3fc2c320131374232027e3",
     "8167db7240fd72a6c354ee02f17622f4e702c5c646258821acfd22b35936c2ff"),
)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(parent, run):
    version, job, suffix, rev, pin = run
    name = version + "-cpu-" + job
    root = parent / name

    def verified(file, sha):
        data = (root / file).read_bytes()
        check(hashlib.sha256(data).hexdigest() == sha, file)
        return data

    marker = json.loads(verified("verified.json", pin))
    check(marker["status"] == "PASS" and marker["query_authorized"] is False
          and marker["schema"] == version + "-cpu-risk-logistic-v1", "marker")
    files = marker["artifacts"]
    check(set(files) == set("execution.json folds.jsonl oof.jsonl provenance.json report.html "
                            "report.json summary.txt".split()), "file set")
    data = {k: verified(k, sha) for k, sha in files.items()}
    e = json.loads(data["execution.json"])
    script = "cpu_h12.py" if version == "h1.2" else "cpu_h13.py"
    check(e["job_id"] == job and e["revision"] == rev and not e["dirty"] and e["exit_status"] == 0
          and not any(e[k] for k in ("gpu", "query_authorized", "inference", "scoring"))
          and e["command"] == ["scripts/drivememdyn/data_astra/h1/" + script,
                               "/scratch/pr0201/drivememdyn/runtime/" + name + "." + suffix], "execution")
    report = json.loads(data["report.json"])
    check(report["provenance"] == marker["provenance"] == json.loads(data["provenance.json"]), "provenance")
    rows, folds = ([json.loads(line) for line in data[k + ".jsonl"].splitlines()] for k in ("oof", "folds"))
    check(len(rows) == 2141 and len(folds) == 55, "size")
    return marker, report, rows, folds


def replay(parent):
    return validated(parent)[0]


def validated(parent):
    old, _, prior, original = load(parent, RUNS[0])
    new, report, rows, folds = load(parent, RUNS[1])
    link = new["provenance"]["H1_2"]
    check(link["artifacts"] == old["artifacts"] and link["verified_sha256"] == RUNS[0][-1]
          and link["revision"] == RUNS[0][3]
          and {k: v for k, v in new["provenance"].items() if k != "H1_2"} == old["provenance"], "link")
    groups = p.populations(rows)
    for r, s in zip(rows, prior):
        check(all(r[k] == s[k] for k in ("population", "token", "prefix", "map", "command", "y",
                                         "R256_pp", "baseline_pp")), "OOF alignment")
        for mix in p.MIXES:
            support = r["retrieval_selected_n"][mix]
            check(support["Acompact"] is None and all(support[m] == s["retrieval_selected_n"][mix]["C"]
                                                      for m in ("Crel",) + p.REPEATS), "support")
    expected = {(pop, r["prefix"]) for pop, records in groups.items() for r in records}
    for f, g in zip(folds, original):
        pop, held = f["population"], f["held_prefix"]
        expected.remove((pop, held))
        check(f["H1.2_context_parity"] == "PASS" and all(f[k] == g[k] for k in (
            "population", "held_prefix", "train_prefixes", "test_tokens", "inner_validation_prefixes",
            "final_contexts")) and [x["contexts"] for x in f["inner"]] == [x["contexts"] for x in g["inner"]]
            and f["test_tokens"] == [r["token"] for r in groups[pop] if r["prefix"] == held], "fold")
    check(not expected, "missing folds")
    output = {}
    for pop, records in groups.items():
        counts = len(records), len({r["prefix"] for r in records}), sum(r["y"] for r in records)
        check(counts == ((1180, 29, 75) if pop == "full" else (961, 26, 34)), "population")
        for mix in p.MIXES:
            key = pop + "/visual" + mix
            ref = report["results"][key]
            result = p.analyze(records, mix, ref)
            for control in ("Acompact", "Drel_mean"):
                ci = ref["paired"]["Crel-minus-" + control]["AP"]
                check(math.isclose(ci["estimate"], result["AP"]["Crel"] - result["AP"][control],
                                   abs_tol=1e-12) and ci["valid"] + ci["empty"] == 2000, "contrast")
                result[control + "_CI"] = ci
            output[key] = result
    return output, prior, groups, report


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), allow_nan=False))
