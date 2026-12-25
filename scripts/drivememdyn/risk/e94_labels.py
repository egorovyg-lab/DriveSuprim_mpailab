"""Read-only E7 -> E8 projection, callable ONLY after the caller seals scores.

No E7 access occurs at import. This is not a scorer or a replacement for E7.4.
All JSON is parsed from the same bytes whose externally anchored SHA was checked.
The caller owns score-seal enforcement and the immutable-input execution context.
"""
import hashlib
import json
import math
import re
import stat
from pathlib import Path


RUNS = (
    ("e7-pilot.dm9cGUYa", "core-e7.2-e5-pilot-v2", 12,
     "cfc1704e34c97f21d6c76a6abaec7a639b8ce0df62a36d54533b14bba6d167ad",
     "17ba404c3dab5a2892f09120e2705bac48213fa47add7a038620cab1292c767d"),
    ("e7-bulk-n10sIhw8", "core-e7.3-e5-remaining-v1", 1835,
     "7db8f4dea96975b07190a9a72afb703609d6ae19bbbfd6a417fa538fff380534",
     "9cb4bd7fdb8c469ce3325ff2e19baba68dc308525b99814c722bdc15f46f612c"),
)
# Pure JSON metadata: available to the score-seal writer without label I/O.
# The loader uses the hardcoded RUNS, not a caller-modifiable copy of PINS.
PINS = {
    run: {"schema": schema, "episodes": count,
          "verified_sha256": marker_pin, "report_sha256": report_pin}
    for run, schema, count, marker_pin, report_pin in RUNS
}
_SHA = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(r"[0-9a-f]{16}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _relative(name):
    _require(isinstance(name, str) and bool(name), "Empty/non-string relative path")
    parts = name.split("/")
    _require(all(p not in ("", ".", "..") and p == p.rstrip(" .")
                 and not any(c in p for c in '\\:\x00') for p in parts),
             "Unsafe relative path: " + repr(name))
    _require(not Path(name).is_absolute(), "Absolute artifact path")
    return parts


def _safe(root, name):
    path = root
    for part in _relative(name):
        path = path / part
        info = path.lstat()
        _require(not stat.S_ISLNK(info.st_mode)
                 and not (getattr(info, "st_file_attributes", 0)
                          & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)),
                 "Symlink/reparse artifact: " + str(path))
    _require(path.resolve(strict=True) == path, "Artifact escapes exact root")
    _require(path.is_file(), "Not a regular artifact: " + str(path))
    return path


def _unique(pairs):
    value = {}
    for key, item in pairs:
        _require(key not in value, "Duplicate JSON key: " + key)
        value[key] = item
    return value


def _bad_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def _read_pinned(root, name, pin):
    _require(isinstance(pin, str) and _SHA.fullmatch(pin), "Invalid SHA pin")
    data = _safe(root, name).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == pin, "SHA mismatch: " + name)
    value = json.loads(data, object_pairs_hook=_unique, parse_constant=_bad_constant)
    _require(isinstance(value, dict), "JSON object required: " + name)
    return value


def _artifact(root, marker, name):
    _relative(name)
    _require(name in marker["artifacts"], "Unsealed artifact: " + name)
    return _read_pinned(root, name, marker["artifacts"][name])


def _accepted_attempt(accepted, token, manifest):
    _require(accepted.get("token") == token, "Accepted token mismatch")
    _require(accepted.get("manifest_sha256") == manifest, "Accepted manifest mismatch")
    # 7f1d938:a9_pilot.commit/accepted, shared by pilot and remaining runs.
    _require(accepted.get("stage") == "score" and accepted.get("schema") == "a9.5-12cell-v1"
             and "path" not in accepted, "Accepted stage/schema mismatch")
    attempt = accepted.get("attempt")
    parts = _relative(attempt)
    _require(len(parts) == 4 and parts[:3] == ["attempts", "score", token]
             and re.fullmatch("[0-9a-f]{32}", parts[3]),
             "Attempt outside attempts/score")
    return attempt


def load_labels(runtime: Path, expected: dict) -> tuple:
    """Return ({token: {map: str, R256_pp: float}}, JSON provenance).

    ``expected`` is the already sealed score population {token: prefix}, NOT
    inferred from labels. Raises on any mismatch; no rows are dropped. SHA256
    projection bytes are UTF-8 JSON of sorted-token rows with fields token,
    prefix,map,R256_pp, sort_keys=True, separators=(',', ':'), plus one LF.
    Requires stable read-only inputs; no locks, writes, imports of E7 or runs.
    """
    _require(isinstance(runtime, Path), "runtime must be pathlib.Path")
    runtime = runtime.absolute()
    _require(runtime.resolve(strict=True) == runtime and runtime.is_dir(),
             "Need exact runtime directory without symlink ancestors")
    _require(isinstance(expected, dict) and len(expected) == 1847,
             "Expected population must contain 1847 tokens")
    _require(all(isinstance(t, str) and _TOKEN.fullmatch(t)
                 and isinstance(p, str) and bool(p) for t, p in expected.items()),
             "Invalid expected token/prefix")
    _require(len(set(expected.values())) == 69, "Expected 69 prefixes")
    labels, sources = {}, []
    for run, schema, count, marker_pin, report_pin in RUNS:
        root = runtime / run
        # _safe traverses run as well: no symlink directory can hide here.
        marker = _read_pinned(runtime, run + "/verified.json", marker_pin)
        _require(marker.get("schema") == schema and marker.get("status") == "PASS"
                 and all(marker.get(k) is False for k in
                         ("bank_changed", "bank_authorized", "query_authorized")),
                 "Unaccepted E7 seal")
        artifacts = marker.get("artifacts")
        _require(isinstance(artifacts, dict), "Missing artifact pins")
        for name, pin in artifacts.items():
            _relative(name)
            _require(isinstance(pin, str) and _SHA.fullmatch(pin),
                     "Invalid artifact SHA")
        manifest = marker.get("manifest_sha256")
        _require(isinstance(manifest, str) and _SHA.fullmatch(manifest),
                 "Invalid manifest identity")
        _require(marker.get("report_sha256") == report_pin
                 and artifacts.get("report.json") == report_pin,
                 "Report does not match external pin")
        report = _read_pinned(root, "report.json", report_pin)
        _require(report.get("schema") == schema and report.get("status") == "PASS"
                 and report.get("manifest_sha256") == manifest,
                 "Report identity mismatch")
        _require(all(type(report.get(k)) is int and report[k] == v for k, v in
                     (("episodes", count), ("unique_pairs", count * 256),
                      ("calls", count * 514))), "Report counts mismatch")
        rows = report.get("summary")
        _require(isinstance(rows, list) and len(rows) == count,
                 "Report summary coverage")
        tokens = [r.get("token") if isinstance(r, dict) else None for r in rows]
        _require(all(isinstance(t, str) and _TOKEN.fullmatch(t) for t in tokens)
                 and len(set(tokens)) == count, "Duplicate/invalid summary tokens")
        _require(not set(tokens) & set(labels) and set(tokens) <= set(expected),
                 "E7 partition overlap/foreign token")
        accepted_names = {"accepted/score/" + t + ".json" for t in tokens}
        _require({n for n in artifacts if n.startswith("accepted/score/")}
                 == accepted_names, "Accepted score partition mismatch")
        for token in tokens:
            accepted = _artifact(root, marker, "accepted/score/" + token + ".json")
            attempt = _accepted_attempt(accepted, token, manifest)
            episode = _artifact(root, marker, attempt + "/episode.json")
            _require(episode.get("query_authorized") is False and episode.get("token") == token
                     and episode.get("session_id") == expected[token],
                     "Episode token/session mismatch")
            if "session_id" in accepted:
                _require(accepted["session_id"] == expected[token],
                         "Accepted session mismatch")
            map_name = episode.get("map_name")
            oracle = episode.get("oracle")
            regret = oracle.get("regret") if isinstance(oracle, dict) else None
            _require(isinstance(map_name, str) and bool(map_name),
                     "Invalid map_name")
            _require(type(regret) in (int, float) and math.isfinite(regret)
                     and 0 <= regret <= 1, "Invalid oracle.regret")
            _require(accepted["artifacts"]["episode.json"] == artifacts[attempt + "/episode.json"],
                     "Transaction episode pin mismatch")
            labels[token] = {"map": map_name, "R256_pp": 100.0 * regret}
        sources.append({"run": run, "episodes": count, "schema": schema,
                        "verified_sha256": marker_pin, "report_sha256": report_pin,
                        "manifest_sha256": manifest})
    _require(set(labels) == set(expected), "Incomplete 1:1 label join")
    positive = {t for t, row in labels.items() if row["R256_pp"] > 20}
    positive_prefixes = len({expected[t] for t in positive})
    _require(len(positive) == 99 and len(labels) - len(positive) == 1748
             and positive_prefixes == 40, "E8 class/prefix counts mismatch")
    labels = {t: labels[t] for t in sorted(labels)}
    projection = [dict(token=t, prefix=expected[t], **row) for t, row in labels.items()]
    data = (json.dumps(projection, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    provenance = {
        "schema": "risk-e94-e7-e8-projection-v1", "sources": sources,
        "projection_sha256": hashlib.sha256(data).hexdigest(),
        "projection_encoding": "UTF-8; JSON sorted-token rows; sort_keys=true; "
                               "separators=(',',':'); ensure_ascii=true; trailing LF",
        "episodes": 1847, "positives": 99, "negatives": 1748,
        "prefixes": 69, "positive_prefixes": positive_prefixes,
        "R256_pp": "100 * episode.oracle.regret; unrounded; not constrained",
        "scorer": "local PDM; not official EPDMS",
        "score_seal_enforced_by": "caller",
        "aggregate_counts_previously_known": True,
    }
    return labels, provenance
