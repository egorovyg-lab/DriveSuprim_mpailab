"""Metadata-only readiness preflight for the frozen archived TRAIN pool64."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys
from time import monotonic, process_time
from typing import Callable


AUDIT_ID = "drexdrive-cross-traffic/archive-readiness-v0"
SOURCE = Path("/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1")
PACKAGE = Path("/workspace/exp_v2/drex_transfer/navsim_train_v1")
REPO = Path("/workspace/DriveSuprim")
PYTHON = Path("/opt/conda/envs/drivesuprim/bin/python")
ANCHOR = "0ac501820d8e044938db70489314b56e34985d26f090c7382c514b973f8b92c1"
INVENTORY_SHA = "1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0"
SPLIT = "archived TRAIN; diagnostic"
METRICS = ("pdm_score", "no_at_fault_collisions", "time_to_collision_within_bound",
           "drivable_area_compliance")
MAX_JSON_BYTES = 128 << 20
OPEN_GATES = (
    "original_stock_baseline_id",
    "exact_scored_pose_bytes_vocab_frame_and_timestamps",
    "causal_observation_producer_origin_and_time",
    "causal_scene_family_frozen_before_score_deltas",
)


class GateError(ValueError):
    """Messages are fixed reasons, never input values."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise GateError(reason)


def unique_object(pairs: list[tuple]) -> dict:
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate JSON key")
        obj[key] = value
    return obj


def document(data: bytes, reason: str) -> dict:
    try:
        obj = json.loads(data, object_pairs_hook=unique_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise GateError(reason) from None
    require(isinstance(obj, dict), reason)
    return obj


def read_metadata(path: Path, reason: str) -> bytes:
    """Called only for the fixed files below and one private staged inventory."""
    try:
        require(path.resolve(strict=True) == path and path.is_file(), reason)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_JSON_BYTES, reason)
            data = stream.read(MAX_JSON_BYTES + 1)
            require(len(data) <= MAX_JSON_BYTES, reason)
            return data
    except (OSError, RuntimeError):
        raise GateError(reason) from None


def checked_request(load: Callable[[Path, str], bytes], *, identity_pin: str,
                    expected_rows: int) -> tuple[dict, dict]:
    identity_bytes = load(SOURCE / "artifacts/identity.json", "cannot read archive identity")
    identity_sha = sha256(identity_bytes).hexdigest()
    require(identity_sha == identity_pin, "archive identity SHA mismatch")
    identity = document(identity_bytes, "invalid archive identity JSON")
    request_bytes = load(SOURCE / "audit_request.json", "cannot read archive request")
    request_sha = sha256(request_bytes).hexdigest()
    require(identity.get("request_sha256") == request_sha, "archive request SHA mismatch")
    request = document(request_bytes, "invalid archive request JSON")
    manifest_bytes = load(PACKAGE / "package_manifest.json", "cannot read package manifest")
    package_sha = sha256(manifest_bytes).hexdigest()
    require(request.get("package_manifest_sha256") == package_sha, "package manifest SHA mismatch")
    # Only the manifest bytes are part of this join; no referenced paths are followed.
    report_bytes = load(SOURCE / "artifacts/report.json", "cannot read historical report")
    report = document(report_bytes, "invalid historical report JSON")
    parity = report.get("metric_parity_passed")
    require(report.get("status") == "complete" and type(parity) is int and parity == expected_rows,
            "historical report completion/parity mismatch")
    return request, {
        "archive_identity_sha256": identity_sha,
        "audit_request_sha256": request_sha,
        "package_manifest_sha256": package_sha,
        "historical_report_sha256_observed": sha256(report_bytes).hexdigest(),
        "historical_metric_parity_reported": parity,
    }


def scene_index(rows: object, reason: str, tick: Callable[[], None]) -> dict[str, str]:
    require(isinstance(rows, list), reason)
    index = {}
    for row in rows:
        tick()
        require(isinstance(row, dict), reason)
        token, session = row.get("token"), row.get("session_id")
        require(isinstance(token, str) and re.fullmatch(r"[0-9a-f]{16}", token) is not None
                and token not in index and isinstance(session, str) and bool(session.strip()), reason)
        index[token] = session
    return index


def finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def score_availability(row: dict) -> str:
    keys, values = row.get("metric_keys"), row.get("expected_raw")
    if keys is None or values is None:
        return "missing"
    if (not isinstance(keys, list) or not isinstance(values, list) or len(keys) != len(values)
            or not all(isinstance(key, str) and key for key in keys) or len(set(keys)) != len(keys)):
        return "invalid"
    aligned = dict(zip(keys, values))
    selected = [aligned.get(key) for key in METRICS]
    if any(value is not None and not finite_number(value) for value in selected):
        return "invalid"
    return "missing" if None in selected else "complete"


def scan(request: dict, inventory: dict, *, source_pin: str, expected_scenes: int,
         expected_drives: int, expected_rows: int, tick: Callable[[], None]) -> dict:
    require(inventory.get("source_sha256") == source_pin
            and inventory.get("experiment") == "drex-train651-route-ac-v1"
            and inventory.get("split") == SPLIT, "inventory TRAIN identity mismatch")
    members = scene_index(inventory.get("records"), "invalid or duplicate inventory scene identity", tick)
    drives = len(set(members.values()))
    require(len(members) == expected_scenes and drives == expected_drives, "inventory scene/drive count mismatch")
    scenes = scene_index(request.get("records"), "invalid or duplicate request scene identity", tick)
    require(scenes == members, "request/inventory scene-session binding mismatch")

    candidates = request.get("candidates")
    require(isinstance(candidates, list) and len(candidates) == expected_rows, "candidate row count mismatch")
    selectors, by_scene = set(), Counter()
    scores = dict.fromkeys(("complete", "missing", "invalid"), 0)
    for row in candidates:
        tick()
        require(isinstance(row, dict), "invalid candidate metadata row")
        token, local, vocab = row.get("token"), row.get("candidate_local"), row.get("candidate_vocab")
        require(isinstance(token, str) and token in scenes, "missing or foreign candidate scene identity")
        require((type(local) is int and local >= 0) or (type(local) is str and bool(local.strip())),
                "invalid candidate local ID")
        selector = (token, local)
        require(selector not in selectors, "duplicate scene-local candidate ID")
        require(type(vocab) is int and vocab >= 0, "invalid candidate vocab pointer")
        selectors.add(selector)
        by_scene[token] += 1
        scores[score_availability(row)] += 1
    require(by_scene.keys() == scenes.keys(), "missing candidates for archive scene")
    tick()
    return {
        "scenes": len(scenes),
        "drives": drives,
        "unique_scene_local_selectors": len(selectors),
        "candidate_rows_per_scene": {"min": min(by_scene.values()), "max": max(by_scene.values())},
        "stored_vectors": scores,
        "stored_vector_columns": METRICS,
    }


def receipt() -> dict:
    return {
        "audit_id": AUDIT_ID, "split": SPLIT, "status": "incomplete", "pilot_ready": False,
        "open_gates": OPEN_GATES, "model": None, "scorer": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--runtime-seconds", type=int, required=True)
    parser.add_argument("--staging", required=True)
    args = parser.parse_args()
    start, cpu = monotonic(), process_time()
    report = receipt()

    def tick() -> None:
        require(monotonic() - start < args.runtime_seconds, "wall budget reached")

    def load(path: Path, reason: str) -> bytes:
        tick()
        data = read_metadata(path, reason)
        tick()
        return data

    try:
        require(re.fullmatch(r"[0-9a-f]{40}", args.revision) is not None
                and 0 < args.runtime_seconds <= args.budget_seconds <= 120
                and re.fullmatch(r"/tmp/drex-cross-traffic-archive\.[A-Za-z0-9]+", args.staging) is not None,
                "invalid Astra preflight arguments")
        require(sys.platform == "linux" and sys.version_info[:3] == (3, 9, 23)
                and Path(sys.executable) == PYTHON and Path.cwd() == REPO
                and Path(__file__).resolve() == REPO / "scripts/drex_drive/cross_traffic_archive.py"
                and sys.flags.isolated and sys.flags.no_site and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                "use the pinned Astra CPU launcher")
        report.update(revision=args.revision, python="3.9.23", requested_wall_s=args.budget_seconds)
        request_doc, pins = checked_request(load, identity_pin=ANCHOR, expected_rows=41664)
        inventory = load(Path(args.staging) / "inventory.json", "cannot read staged inventory")
        require(sha256(inventory).hexdigest() == INVENTORY_SHA, "inventory SHA mismatch")
        counts = scan(request_doc, document(inventory, "invalid inventory JSON"), source_pin=ANCHOR,
                      expected_scenes=651, expected_drives=32, expected_rows=41664, tick=tick)
        report.update(pins, **counts, inventory_sha256=INVENTORY_SHA, status="complete")
    except GateError as exc:
        report["first_failure"] = str(exc)
    except Exception:
        report["first_failure"] = "unexpected metadata preflight error"
    report.update(runtime_wall_s=round(monotonic() - start, 3), runtime_cpu_s=round(process_time() - cpu, 3))
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
