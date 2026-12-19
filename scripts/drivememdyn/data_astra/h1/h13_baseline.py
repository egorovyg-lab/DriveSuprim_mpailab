"""Read-only pinned H1.2 comparisons and context authentication; NEVER model input."""
from pathlib import Path

import numpy as np

import cpu_h12 as h
import h12_features as f
import h12_metrics as m

c, d, r, require = h.c, h.d, h.r, h.require
ROOT = c.BASE / "h1.2-cpu-367603.WJsJLPEY"
PIN = "50d922d406d823222db6f88e3c181c2583edc7aac410bf217b8360c8de0a0e0c"
REVISION = "4b0e9453e0964dc0f0c1653aa4f4ecfb3f6549ee"
ARTIFACTS = {"report.json", "execution.json", "provenance.json", "folds.jsonl",
             "oof.jsonl", "report.html", "summary.txt"}


def plain(value):
    return d.decode(d.canonical(value))


class Baseline:
    def __init__(self, rows, provenance, root=ROOT, pin=PIN):
        self.root, self.pin = root, pin
        self.reader = d.Reader({})
        mark = d.decode(self.reader.raw(root / "verified.json", pin))
        require(mark["status"] == "PASS" and mark["schema"] == h.SCHEMA
                and mark["scope"] == h.SCOPE and mark["query_authorized"] is False
                and set(mark["artifacts"]) == ARTIFACTS, "Unaccepted H1.2 marker")
        self.marker = mark
        # Authenticate every accepted output, including human-readable reports.
        self.stats = {}
        for name, sha in mark["artifacts"].items():
            require(d.digest(root / name) == sha, "H1.2 artifact SHA: " + name)
            self.stats[name] = c.stable_stat(root / name)
        report = self.json("report.json")
        execution = self.json("execution.json")
        actual_provenance = self.json("provenance.json")
        require(report["provenance"] == mark["provenance"] == actual_provenance == provenance,
                "H1.2 input binding")
        for key, expected in h.protocol().items():
            r.close(report[key], plain(expected), "H1.2 protocol/" + key)
        require(execution["revision"] == REVISION and execution["dirty"] is False
                and execution["exit_status"] == 0 and execution["job_id"] == "367603"
                and execution["training"] is True and execution["tuning"] is True
                and all(execution[k] is False for k in
                        ("gpu", "inference", "scoring", "query_authorized")),
                "Unaccepted H1.2 execution/revision")
        require(execution["command"] == ["scripts/drivememdyn/data_astra/h1/cpu_h12.py", ROOT.as_posix()],
                "H1.2 command")
        source_root = h.HERE.parents[3]
        require(bool(execution["sources"]), "Missing H1.2 sources")
        for name, sha in execution["sources"].items():
            path = Path(name)
            require(not path.is_absolute() and ".." not in path.parts
                    and d.digest(source_root / path) == sha, "Changed H1.2 source: " + name)
        require(report["H1.1_parity"]["full"]["status"] ==
                report["H1.1_parity"]["without_sg"]["status"] == "PASS", "H1.2 H1.1 parity")
        h.frozen_parity(report["H1.1_parity"])
        self.records = {name: [] for name in ("full", "without_sg")}
        for record in self.lines("oof.jsonl"):
            require(record["population"] in self.records, "Unknown H1.2 population")
            self.records[record["population"]].append(record)
        self.folds = {}
        for fold in self.lines("folds.jsonl"):
            key = fold["population"], fold["held_prefix"]
            require(key not in self.folds, "Duplicate H1.2 fold")
            self.folds[key] = fold
        self.contexts = {}
        expected_folds = set()
        for population, records in self.records.items():
            active_rows = [row for row in rows if population == "full" or row["map"] != c.SG]
            require(len(records) == len(active_rows), "H1.2 OOF population size")
            groups = sorted({row["session_id"] for row in active_rows})
            for record, row in zip(records, active_rows):
                expected = dict(token=row["token"], prefix=row["session_id"], map=row["map"],
                    command=row["command"], y=int(row["R256_pp"] > 20),
                    R256_pp=row["R256_pp"], baseline_pp=row["baseline_pp"])
                require(all(record[k] == v for k, v in expected.items()), "H1.2 OOF alignment")
                require(set(record["scores"]) == set(record["retrieval_selected_n"]) ==
                        {"0.5", "0.75"}, "H1.2 mixture coverage")
                for alpha in f.WEIGHTS:
                    mode = record["scores"][str(alpha)]
                    support = record["retrieval_selected_n"][str(alpha)]
                    require(set(mode) == set(support) == set(f.methods()), "H1.2 method coverage")
                    require(all(type(v) in (float, int) and np.isfinite(v) and 0 <= v <= 1
                                for v in mode.values()), "Invalid H1.2 probability")
                    require(support["A"] is None and all(type(v) is int and 0 <= v <= 5
                        for k, v in support.items() if k != "A"), "Invalid H1.2 support")
                require(record["scores"]["0.5"]["A"] == record["scores"]["0.75"]["A"],
                        "H1.2 A mixture mismatch")
            for alpha in f.WEIGHTS:
                for model in f.methods():
                    score = np.array([rr["scores"][str(alpha)][model] for rr in records])
                    ap = m.diagnostics(active_rows, score)["AP"]
                    r.close(ap, report["results"][population+"/visual"+str(alpha)]["models"][model]["AP"],
                            "H1.2 OOF AP")
            for held in groups:
                key = population, held
                expected_folds.add(key)
                require(key in self.folds, "Missing H1.2 fold")
                fold = self.folds[key]
                train_groups = [g for g in groups if g != held]
                require(fold["train_prefixes"] == train_groups
                        and fold["test_tokens"] == [rr["token"] for rr in records if rr["prefix"] == held],
                        "H1.2 outer fold alignment")
                train = np.array([row["session_id"] != held for row in active_rows])
                inner = plain(f.group_folds(active_rows, train))
                require(fold["inner_validation_prefixes"] == inner
                        and [ii["validation_prefixes"] for ii in fold["inner"]] == inner,
                        "H1.2 inner fold alignment")
                self.add_context(population, train_groups, [held], fold["final_contexts"])
                for item in fold["inner"]:
                    val = item["validation_prefixes"]
                    self.add_context(population, [g for g in train_groups if g not in val],
                                     val, item["contexts"])
        require(set(self.folds) == expected_folds, "Extra H1.2 folds")
        self.identity = dict(root=str(root), verified_sha256=pin, revision=execution["revision"],
            artifacts=mark["artifacts"], comparison_only=True, folds=len(self.folds),
            contexts=len(self.contexts), OOF_rows=sum(map(len, self.records.values())))

    def json(self, name):
        require(name in ("report.json", "execution.json", "provenance.json"), "H1.2 JSON whitelist")
        return d.decode(self.reader.raw(self.root / name, self.marker["artifacts"][name]))

    def lines(self, name):
        require(name in ("oof.jsonl", "folds.jsonl"), "H1.2 stream whitelist")
        yield from r.stream_jsonl(self.root / name, self.marker["artifacts"][name])

    def add_context(self, population, train, evaluate, trace):
        key = population, tuple(sorted(train)), tuple(sorted(evaluate))
        if key in self.contexts:
            require(self.contexts[key] == trace, "Conflicting H1.2 context")
        self.contexts[key] = trace
        expected_own = [None] + sorted(train)
        require([cc["own_training_prefix"] for cc in trace] == expected_own, "H1.2 context coverage")
        for cc in trace:
            own = cc["own_training_prefix"]
            require(cc["donor_prefixes"] == sorted(set(train)-{own})
                    and cc["query_prefixes"] == (sorted(evaluate) if own is None else [own]),
                    "H1.2 context isolation")

    def check_context(self, bank, train, evaluate, population, trace):
        key = (population, tuple(sorted(set(bank.prefixes[train]))),
               tuple(sorted(set(bank.prefixes[evaluate]))))
        require(key in self.contexts, "Unknown H1.2 fit context")
        r.close(trace, self.contexts[key], "H1.2 scales/permutation/context parity")

    def comparisons(self, population, alpha):
        # Called ONLY after fitting; no baseline probabilities enter a FeatureBank.
        records = self.records[population]
        names = ("A", "B", "C") + tuple("D%d" % i for i in range(5))
        return ({name: np.array([rr["scores"][str(alpha)][name] for rr in records]) for name in names},
                {name: None if name == "A" else np.array([
                    rr["retrieval_selected_n"][str(alpha)][name] for rr in records]) for name in names})

    def recheck(self):
        self.reader.recheck()
        for name, before in self.stats.items():
            require(c.stable_stat(self.root / name) == before
                    and d.digest(self.root / name) == self.marker["artifacts"][name],
                    "H1.2 output changed: " + name)
