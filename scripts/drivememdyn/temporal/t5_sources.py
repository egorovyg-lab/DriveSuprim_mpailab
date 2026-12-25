"""Pinned Git-only dependencies and no-clobber, canonical artifact primitives."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
CORE = "d2cb78362c1dc5fefd3cf1d66414576cfe79fb31"
REF = "7f1d938bac8140ab028ac540ecf9c8d1157efa20"
RISK = "5e1d7ce8b6a98262ac024ce518b345834952a90f"
FREEZE_REV = "cdb0e90e4a33b9a184ddb0f818ce46ca3df21825"
FREEZE_PATH = "docs/drivememdyn/temporal/T5_FREEZE_V1.md"
FREEZE_SHA = "a265fd7fceb143301ae7484602c6f7b24820a2b78f5bd683dbd1515931dfd48a"
RUNTIME = Path("/scratch/pr0201/drivememdyn/runtime")
RECENT = RUNTIME / "e94-379444.X35o5eDh"
RECENT_PINS = {
    "verified.json": "2ad7402769667a5fea8733fa858315ab48930d2bbd6a259f02f0baf169f1cb28",
    "inputs.json": "2bf2d48d7dd6bc48e9c599a5d8a3fc348ad0af59331b6ceec26794620ca4dbd5",
    "score_seal.json": "396f89b4e2772d5c7658e6ec83dfc0ed973cc1f679e12507eef8068f390cb925",
    "scores.json": "6b93a7f24705a9ff0b776bbcfd9c19f280652c7a83a707c99848d773e895a635",
    "ranks.npy": "1c61a0ea8a86bd3e6d388d742cc29f1779c4c72c91569135e85ce5b0c6db4759",
}
REPORT_PIN = "17c15483d4c4fc8c7672a2a516cabc19076b7e4d485416b11964460b8aaebe02"
PROJECTION_PIN = "f75db053c96ca8d03913ec2e6074f0883b2d44accc446d5849b288214093dce6"
SOURCE_PINS = {
    "e94.py": "fb9c43eabbceddc2e6500c9aad7f57f3452a55d5d657cb218adfb524780c1a08",
    "e94_labels.py": "fca03db1939aa6dc2af95a368b491b594967d5a7e5dafcdb8efe8ec3086e95c3",
    "s5.py": "7baa3493d6dc0ffdd54765aa33f953ae96e87f3006f4ffe1041e53ac623ff80f",
}


def check(ok, message):
    if not ok:
        raise ValueError("STOP: " + message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def blob(rev, path):
    return git(ROOT, "show", rev + ":" + path)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def unique(pairs):
    value = {}
    for k, v in pairs:
        check(k not in value, "duplicate JSON key")
        value[k] = v
    return value


def decode(raw):
    def bad(value):
        raise ValueError("STOP: nonfinite JSON: " + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad)


def digest(path):
    path = Path(path)
    check(path.resolve(strict=True) == path and path.is_file(), "unsafe file " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read(path, pin):
    check(digest(path) == pin, "SHA " + str(path))
    raw = path.read_bytes()
    check(sha(raw) == pin, "changed while reading " + str(path))
    return decode(raw)


def save(path, value):
    raw = canonical(value)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    check(path.read_bytes() == raw, "write roundtrip")
    return sha(raw)  # Expected bytes at write time, never a later filesystem scan.


def pinned_sources():
    """No sibling reads, checkout changes, downloads, or outcome I/O."""
    check(sha(blob(FREEZE_REV, FREEZE_PATH)) == FREEZE_SHA, "T5 freeze")
    sources = {}
    required = {
        CORE: ["scripts/drivememdyn/e9/" + x for x in
               ("CROSS.md", "cross.py", "preflight.py", "test_cross.py")] +
              ["scripts/drivememdyn/e7/pilot.py", "scripts/drivememdyn/e73/run.py"],
        REF: ["scripts/drivememdyn/data_astra/h1/" + x for x in
              ("gpu_stage.py", "cpu_pilot.py", "similarity.py")],
        RISK: ["scripts/drivememdyn/risk/" + x for x in
               ("paired_oof.py", "v1.py", "s5.py", "e94.py", "e94_labels.py", "run_e94.sbatch")],
        "2a27bc2cf365c6d33771800e1db2c5efff4f4bab":
            ["docs/drivememdyn/risk/E9_4_S5_FREEZE_V1.md"],
        "d76dfa5f9c84092589f345f4047424ca941a9cb8":
            ["docs/drivememdyn/risk/E9_4_RESULT.md"],
    }
    extra = {
        "cpu_pilot.py": "b65cdb249a52dd40fa9db5084ca2cb10f999a31ee5df3b813a5910db7fd887f2",
        "E9_4_S5_FREEZE_V1.md": "eab3938593f67b0d7a0d6c2d7ee04608eccf462517a91eb3b89b1b4e33e744be",
        "E9_4_RESULT.md": "c5f08b8c766ca80346c7c6b5a8b4b467fced64c219af2d195409d4d69cb24e69",
    }
    for rev, paths in required.items():
        check(git(ROOT, "rev-parse", rev).decode().strip() == rev, "full Git revision")
        for path in paths:
            raw = blob(rev, path)
            name, observed = Path(path).name, sha(raw)
            pin = dict(SOURCE_PINS, **extra).get(name)
            check(pin is None or pin == observed, "Git source pin " + name)
            sources[rev + ":" + path] = observed
    return sources


def risk_modules():
    """Run exact pinned Git source in memory; temporary import names restored."""
    names = ("paired_oof", "v1", "s5", "e94", "e94_labels")
    prior = {n: sys.modules.get(n) for n in names}
    loaded = {}
    try:
        for name in names:
            path = "scripts/drivememdyn/risk/" + name + ".py"
            raw = blob(RISK, path)
            check(name + ".py" not in SOURCE_PINS or
                  sha(raw) == SOURCE_PINS[name + ".py"], "Risk source")
            module = types.ModuleType(name)
            module.__file__ = str(ROOT / path)
            sys.modules[name] = module
            exec(compile(raw, RISK + ":" + path, "exec"), module.__dict__)
            loaded[name] = module
    finally:
        for name, old in prior.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return loaded["e94"], loaded["e94_labels"]


def clean_checkout(path, revision, detached=True):
    check(path.is_absolute() and path.resolve(strict=True) == path
          and Path(git(path, "rev-parse", "--show-toplevel").decode().strip()) == path
          and git(path, "rev-parse", "HEAD").decode().strip() == revision
          and (not detached or not git(path, "branch", "--show-current").strip())
          and not git(path, "status", "--porcelain", "--untracked-files=all").strip(),
          "clean pinned checkout " + str(path))


def identity(core, ref):
    revision = os.environ["TEMPORAL_REV"]
    check(len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), "TEMPORAL_REV")
    for path, rev, detached in ((ROOT, revision, False), (core, CORE, True), (ref, REF, True)):
        clean_checkout(path, rev, detached)
    # Exact tracked dependency tree verified against pins, including transitives.
    for root, rev, directory in ((core, CORE, "scripts/drivememdyn"),
                                 (ref, REF, "scripts/drivememdyn")):
        for name in git(ROOT, "ls-tree", "-r", "--name-only", rev, directory).decode().splitlines():
            check(digest(root / name) == sha(blob(rev, name)), "helper source " + name)
    owned = sorted(Path(__file__).parent.glob("t5*.py"))
    owned += sorted(Path(__file__).parent.glob("test_t5*.py"))
    owned += [Path(__file__).parent / "run_t5.sbatch"]
    return dict(temporal=revision, core=CORE, reference=REF, risk=RISK, dirty=False,
                freeze_revision=FREEZE_REV, freeze_sha256=FREEZE_SHA,
                sources={str(p.relative_to(ROOT)): digest(p) for p in owned},
                git_dependencies=pinned_sources())


class Snapshot:
    """Read-only inputs: stat identity before load and before publication."""
    def __init__(self):
        self.files = {}

    @staticmethod
    def stat(path):
        check(path.resolve(strict=True) == path and path.is_file(), "snapshot unsafe")
        s = path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    def add(self, path):
        value = self.stat(path)
        check(str(path) not in self.files or self.files[str(path)] == value, "input changed")
        self.files[str(path)] = value

    def recheck(self):
        for path, before in self.files.items():
            check(self.stat(Path(path)) == before, "input changed " + path)


_DEPENDENCY_CONTRACT = None


def dependency_contract():
    """Cache source-only immutable declarations, never outcome files."""
    global _DEPENDENCY_CONTRACT
    if _DEPENDENCY_CONTRACT is None:
        sources = pinned_sources()
        legacy, labels = risk_modules()
        _DEPENDENCY_CONTRACT = dict(sources=sources, pins=legacy.PINS, offline_pins=labels.PINS,
                                    roots=[str(legacy.OLD), str(legacy.NEW), str(legacy.PREFLIGHT)])
    return _DEPENDENCY_CONTRACT


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class Seal:
    """Capability passed to outcome loaders only after durable common seal verification."""
    def __init__(self, out, pin):
        self.out, self.pin = out, pin
        self.verify()

    def verify(self):
        import numpy as np
        value = read(self.out / "score_seal.json", self.pin)
        check(isinstance(value, dict) and value.get("schema") == "temporal-t5-scores-v1"
              and value.get("labels_read") is False,
              "common seal schema")
        artifacts = value.get("artifacts")
        check(isinstance(artifacts, dict) and
              set(artifacts) == {"inputs.json", "ranks.npy", "scores.json"}
              and all(is_sha(v) for v in artifacts.values()), "common seal artifacts contract")
        check(value.get("freeze_revision") == FREEZE_REV and value.get("freeze_sha256") == FREEZE_SHA,
              "common seal freeze")
        check(value.get("columns") == ["Current", "Distant"] and
              value.get("rank_meaning") == "global cross pairs row indices; offsets by pool_n",
              "common seal rank convention")
        contract = dependency_contract()
        source = value.get("identity")
        check(isinstance(source, dict) and source.get("core") == CORE
              and source.get("reference") == REF and source.get("risk") == RISK
              and source.get("dirty") is False and source.get("freeze_revision") == FREEZE_REV
              and source.get("freeze_sha256") == FREEZE_SHA
              and isinstance(source.get("temporal"), str) and len(source["temporal"]) == 40
              and all(c in "0123456789abcdef" for c in source["temporal"]),
              "common seal identity")
        owned = {"scripts/drivememdyn/temporal/" + name for name in
                 ("t5.py", "t5_sources.py", "t5_eval.py", "test_t5.py", "run_t5.sbatch")}
        check(isinstance(source.get("sources"), dict) and set(source["sources"]) == owned
              and all(is_sha(v) for v in source["sources"].values())
              and source.get("git_dependencies") == contract["sources"], "common seal source provenance")
        recent = value.get("recent")
        check(isinstance(recent, dict) and recent.get("root") == str(RECENT)
              and recent.get("pins") == RECENT_PINS and recent.get("column") == 0
              and type(recent.get("column")) is int
              and recent.get("weights") == "linear11=(1,...,11)/66"
              and recent.get("meaning") == "global cross pairs row indices; never donor IDs"
              and recent.get("report_reference") == REPORT_PIN, "common seal Recent reference")
        for name, pin in artifacts.items():
            check(digest(self.out / name) == pin, "sealed artifact changed")
        inputs = read(self.out / "inputs.json", artifacts["inputs.json"])
        check(isinstance(inputs, dict) and inputs.get("identity") == source
              and inputs.get("pins") == contract["pins"] and inputs.get("offline_pins") == contract["offline_pins"]
              and inputs.get("roots") == contract["roots"] and inputs.get("recent") == recent
              and inputs.get("bank_changed") is False and inputs.get("query_authorized") is False,
              "common seal inputs links")
        order = inputs.get("row_order")
        check(isinstance(order, dict) and set(order) ==
              {"old_observations", "new_observations", "cross_pairs"}, "common seal row order")
        for entry in order.values():
            check(isinstance(entry, dict) and set(entry) == {"sha256", "size"}
                  and is_sha(entry["sha256"]) and type(entry["size"]) is int and entry["size"] > 0,
                  "common seal row-order provenance")
        table = read(self.out / "scores.json", artifacts["scores.json"])
        check(isinstance(table, list) and bool(table) and all(isinstance(r, dict) for r in table),
              "common seal scores")
        tokens, lo = [], 0
        ranks = np.load(self.out / "ranks.npy", allow_pickle=False)
        check(ranks.dtype == np.int64 and ranks.ndim == 2 and ranks.shape[1] == 2,
              "common seal ranks schema")
        for row in table:
            check(all(isinstance(row.get(k), str) and row[k] for k in ("token", "prefix", "command"))
                  and row["command"] in ("left", "forward", "right")
                  and type(row.get("pool_n")) is int and row["pool_n"] >= 5
                  and all(type(row.get("S5_" + m)) in (int, float)
                          and math.isfinite(row["S5_" + m]) for m in ("Current", "Distant")),
                  "common seal score metadata")
            hi = lo + row["pool_n"]
            check(hi <= len(ranks) and all(np.array_equal(np.sort(ranks[lo:hi, col]),
                                                        np.arange(lo, hi)) for col in range(2)),
                  "common seal rank permutation")
            tokens.append(row["token"])
            lo = hi
        check(tokens == sorted(set(tokens)) and lo == len(ranks), "common seal population/order")
        scales = value.get("scales")
        check(isinstance(scales, dict) and set(scales) == {"Current", "Distant"}, "common seal scales")
        old_counts = []
        for mode, weights in (("Current", [0.]*10 + [1.]),
                              ("Distant", [v/66 for v in list(range(10, 0, -1)) + [11]])):
            sc = scales[mode]
            check(isinstance(sc, dict) and set(sc) == {"sv2", "sa2", "old_pairs", "weights"}
                  and sc["weights"] == weights and type(sc["old_pairs"]) is int and sc["old_pairs"] > 0
                  and all(type(sc[k]) in (int, float) and math.isfinite(sc[k]) and sc[k] > 0
                          for k in ("sv2", "sa2")), "common seal scales provenance")
            old_counts.append(sc["old_pairs"])
        sc = recent.get("scales")
        check(isinstance(sc, dict) and set(sc) == {"sv2", "sa2", "old_pairs", "cross_pairs"}
              and old_counts[0] == old_counts[1] == sc["old_pairs"]
              and type(sc["cross_pairs"]) is int and sc["cross_pairs"] == len(ranks)
              and all(type(sc[k]) in (int, float) and math.isfinite(sc[k]) and sc[k] > 0
                      for k in ("sv2", "sa2")), "common seal Recent scales links")
        check(digest(self.out / "ranks.npy") == artifacts["ranks.npy"], "sealed ranks changed while reading")
        return value
