"""Astra CPU-only freeze and technical eligibility; never a route A/C admit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import json
from math import hypot, isfinite
from numbers import Real
import os
from pathlib import Path
import re
import sys
from time import monotonic, process_time
from typing import Callable

from . import map_axis_coverage as coverage, route_ac
from .map_axis_coverage import GateError, GeometryCandidate, gate
from .route_geometry import GeometryError

AUDIT_ID = coverage.SNAPSHOT_AUDIT_ID + "/admission"
SPLIT = "archived TRAIN; diagnostic"
MAP_ROOT = Path("/workspace/dataset/maps")
MAP_VERSION = "nuplan-maps-v1.0"
CACHE_ROOT = Path("/workspace/exp_v2/drivemem_memory")
PRIOR_REVISION = "cb6b9e81dcf30f7f0d76f174bccfa8f4e827fe89"
PRIOR_CODE = {
    "map_axis.py": "832d9156b450d863dbef27ff85082ea18094af5a943c7f75108098c047c89f9a",
    "route_geometry.py": "c620a7d176647d588913b50dfef542d7ee6e8c91f722bc86e2080ef7877e196b",
    "map_axis_coverage.py": "5cbf3f3adec76656a083be54aa65ec120f0d080eea097d7f6fd5178f599b2ad4",
    "run_map_axis_coverage.sh": "788126b29a68ea5cb663b4bc271ce59578049e817ef0238fd36a771bed0a6e4f",
}
OTHER_SNAPSHOT_CODE = ("curve_coverage.py", "navsim_straight.py", "navsim_night.py")
ELIGIBILITY_CODE = ("map_axis_admission.py", "run_map_axis_admission.sh", "route_ac.py",
                    "fresh_conditional.py", "lead_brake_gap_bc.py", "driver.py", "simulation.py")
OUTCOMES = {reason: {"scenes": scenes, "drives": drives} for reason, scenes, drives in (
    ("ambiguous_continuation", 101, 28), ("axis_curvature", 1, 1),
    ("connector_continuation", 90, 28), ("ego_speed", 145, 30),
    ("geometry_candidate", 36, 22), ("no_aligned_lane", 80, 26),
    ("no_containing_lane", 192, 31), ("outside_static_envelope", 6, 6),
)}
PRIOR_IDENTITY = {
    "audit_id": coverage.SNAPSHOT_AUDIT_ID, "status": "complete", "revision": PRIOR_REVISION,
    "split": SPLIT, "inventory_sha256": coverage.INVENTORY_SHA, "archive_anchor_sha256": coverage.ANCHOR,
    "map_manifest_sha256": coverage.SNAPSHOT_MANIFEST_SHA, "map_version": MAP_VERSION,
    "map_evidence": "current Astra static map snapshot", "map_bytes_verified": True,
    "map_file_count": 7, "historical_map_bytes_verified": False, "route_admission_artifact": False,
    "seed": None, "model": None, "scorer": None,
}
PARITY = {**{k: v for k, v in PRIOR_IDENTITY.items() if k != "revision"},
          "scenes": 651, "drives": 32, "outcomes": OUTCOMES}
DISCLAIMERS = dict(historical_map_bytes_verified=False, prior_token_membership_verified=False,
                   route_admission_artifact=False, gpu_admitted=False, inference_authorized=False)
STATIC_TYPES = frozenset(("BARRIER", "CZONE_SIGN", "TRAFFIC_CONE", "GENERIC_OBJECT"))
PROJECTION_REJECTIONS = frozenset((
    "insufficient_route", "unobservable_projection", "outside_projection_tube",
    "ambiguous_projection", "endpoint_projection", "projection_jacobian",
    "initial_overlap", "non_longitudinal_leader",
))


def json_bytes(doc: object) -> bytes:
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(doc: object) -> str:
    return sha256(json_bytes(doc)).hexdigest()


def require_fields(doc: dict, expected: dict, reason: str) -> None:
    gate(isinstance(doc, dict) and set(expected) <= set(doc)
         and json_bytes({k: doc[k] for k in expected}) == json_bytes(expected), reason)


def code_pins(names, tick: Callable[[], None]) -> dict[str, str]:
    return {name: coverage.file_sha(Path(__file__).with_name(name), tick) for name in names}


def prior_receipt(path: Path, pin: str, tick: Callable[[], None]) -> dict:
    prior = coverage.pinned_json(path, pin, "prior coverage report SHA/path mismatch")
    require_fields(prior, {**PARITY, "revision": PRIOR_REVISION}, "prior snapshot identity/aggregates mismatch")
    prior_code = prior["code_sha256"]
    gate(set(prior_code) == {*PRIOR_CODE, *OTHER_SNAPSHOT_CODE}, "prior snapshot code set mismatch")
    require_fields(prior_code, PRIOR_CODE, "prior snapshot code pins mismatch")
    unchanged = {*PRIOR_CODE, *OTHER_SNAPSHOT_CODE} - {"map_axis_coverage.py"}
    require_fields(prior_code, code_pins(sorted(unchanged), tick), "unchanged snapshot code bytes differ")
    runtime = prior["runtime"]
    require_fields(runtime, {"python": "3.9.23", "os": "Linux"}, "prior Astra runtime mismatch")
    gate(prior["map_names_seen_count"] == 4, "prior map count mismatch")
    return prior


def totals(rows: dict[str, str]) -> dict[str, int]:
    return {"scenes": len(rows), "drives": len(set(rows.values()))}


def historical_groups(inventory: dict) -> dict[str, dict[str, str]]:
    groups = {"straight_eligible": {}, "curve_geometry_candidate": {}}
    for row in inventory["records"]:
        if row["straight"] == "eligible":
            groups["straight_eligible"][row["token"]] = row["session_id"]
        if row["curve"] == "geometry_candidate":
            groups["curve_geometry_candidate"][row["token"]] = row["session_id"]
    gate(totals(groups["straight_eligible"]) == {"scenes": 23, "drives": 14}
         and totals(groups["curve_geometry_candidate"]) == {"scenes": 22, "drives": 14},
         "historical diagnostic cohort binding mismatch")
    return groups


def overlaps(selected: dict[str, str], groups: dict[str, dict[str, str]]) -> dict:
    drives = set(selected.values())
    return {name: {"historical": totals(rows), "shared_scenes": len(selected.keys() & rows.keys()),
                   "shared_drives": len(drives & set(rows.values()))} for name, rows in groups.items()}


class ActorRejection(ValueError):
    """Fixed technical failure, not a cache/schema or execution error."""


def actor_values(values: tuple) -> list[float]:
    if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) for v in values):
        raise ActorRejection("invalid_initial_actor_numeric")
    return [float(v) for v in values]


def initial_actors(cache) -> list[dict]:
    # This is the only access to traffic. Never walk a cache's attributes.
    frames = cache.current_tracked_objects
    gate(len(frames) == 1, "unexpected initial observation shape")
    rows = {}
    for actor in frames[0].tracked_objects:
        key, kind = actor.track_token, actor.tracked_object_type.name
        gate(all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", s)
                 for s in (key, kind)) and key not in rows, "invalid or duplicate initial actor identity")
        box, v = actor.box, getattr(actor, "velocity", None)
        if v is None and kind not in STATIC_TYPES:
            raise ActorRejection("unknown_initial_actor_velocity")
        velocity = actor_values((v.x, v.y)) if v is not None else [0., 0.]
        length, width = size = actor_values((box.length, box.width))
        if not (0 < length <= 30 and 0 < width <= 10):
            raise ActorRejection("unsupported_initial_actor_size")
        if hypot(*velocity) > 80:
            raise ActorRejection("unsupported_initial_actor_velocity")
        pose = actor_values((box.center.x, box.center.y, box.center.heading))
        rows[key] = {"id": key, "type": kind, "pose": pose, "size": size, "velocity": velocity}
    return [rows[k] for k in sorted(rows)]


def geometry_payload(candidate: GeometryCandidate) -> dict:
    ego = candidate.ego
    return {"origin": [ego.origin.x, ego.origin.y, ego.origin.yaw], "axis": [list(p) for p in candidate.knots],
            "speed_mps": ego.speed, "ego": [ego.rear, ego.front, ego.width]}


def evaluate(candidate: GeometryCandidate, manifest: dict, cache_root: Path) -> dict:
    entry = {"path": candidate.cache_path, "sha256": candidate.binding.cache_sha256}
    cache = coverage.verified_cache(entry, candidate.binding.cache_sha256, cache_root)
    ego, map_name = coverage.cache_initial(cache, candidate.log_name, candidate.token, manifest)
    gate(ego == candidate.ego and map_name == candidate.map_name, "candidate initial cache binding changed")
    row = {"token": candidate.token}
    try:
        payload = {**geometry_payload(candidate), "actors": initial_actors(cache)}
        # Scene checks unextended route/ego support and relevant actor projections to LAST_TICK.
        route_ac.Scene(payload)
    except ActorRejection as exc:
        return {**row, "outcome": str(exc)}
    except GeometryError as exc:
        reason = str(exc)
        gate(reason in PROJECTION_REJECTIONS, "unexpected failure of frozen route geometry")
        return {**row, "outcome": "insufficient_forecast_route" if reason == "insufficient_route" else reason,
                "payload_sha256": digest(payload)}
    return {**row, "outcome": "eligible", "payload_sha256": digest(payload)}


def audit(args, started, cpu_started, record, set_phase, progress) -> dict:
    def tick():
        gate(monotonic()-started < args.budget_seconds, "wall budget exceeded")

    set_phase("prior snapshot receipt")
    tick()
    gate(args.budget_seconds <= 1800, "wall budget exceeds stage limit")
    prior = prior_receipt(args.coverage_report, args.coverage_report_sha256, tick)
    gate(route_ac.LAST_TICK == 55 and route_ac.straight.STEP == .1, "route forecast horizon changed")
    code = code_pins(ELIGIBILITY_CODE, tick)

    collected: list[GeometryCandidate] = []
    replay = coverage.run(args, started, cpu_started, progress, set_phase,
                          on_candidate=collected.append, expected_runtime=prior["runtime"])
    set_phase("snapshot parity")
    require_fields(replay, {**PARITY, "revision": args.revision, "runtime": prior["runtime"],
                            "map_names_seen_count": prior["map_names_seen_count"]},
                   "replayed snapshot aggregates or binding differ")
    candidates = sorted(collected, key=lambda c: c.token)
    selected = {c.token: c.binding.session for c in candidates}
    gate(len(candidates) == len(selected) and totals(selected) == OUTCOMES["geometry_candidate"],
         "geometry callback membership/count mismatch")
    tick()

    set_phase("geometry freeze")
    binding = {"audit_id": AUDIT_ID, "split": SPLIT, "revision": args.revision,
               "prior_coverage_report_sha256": args.coverage_report_sha256,
               "map_manifest_sha256": coverage.SNAPSHOT_MANIFEST_SHA,
               "inventory_sha256": coverage.INVENTORY_SHA, "archive_anchor_sha256": coverage.ANCHOR}
    frozen_sha = record("cohort.json", {**binding, **DISCLAIMERS, "stage": "geometry_frozen",
                        "records": [{"token": c.token, "session_id": c.binding.session,
                                     "cache_sha256": c.binding.cache_sha256,
                                     "geometry_sha256": digest({"map_name": c.map_name, **geometry_payload(c)})}
                                    for c in candidates]})

    set_phase("frozen input bindings / historical overlaps")
    inventory = coverage.pinned_json(args.inventory, coverage.INVENTORY_SHA, "inventory SHA/path mismatch")
    universe = coverage.membership(inventory)
    gate(all(universe.get(c.token) == c.binding for c in candidates), "frozen inventory binding mismatch")
    historical = historical_groups(inventory)
    manifest = coverage.pinned_json(args.map_manifest, coverage.SNAPSHOT_MANIFEST_SHA, "map manifest SHA/path mismatch")
    cache_root = coverage.abs_dir(args.cache_root, "invalid approved TRAIN cache root")
    set_phase("candidate current-state / forecast technical gate")
    results = []
    by_reason = defaultdict(dict)
    for c in candidates:
        tick()
        row = evaluate(c, manifest, cache_root)
        results.append(row)
        by_reason[row["outcome"]][c.token] = c.binding.session
        progress(651 + len(results))
    tick()

    set_phase("eligibility receipt")
    eligible = by_reason.get("eligible", {})
    rejected = {t: d for t, d in selected.items() if t not in eligible}
    technical_sha = record("eligibility.json", {**binding, **DISCLAIMERS, "cohort_sha256": frozen_sha,
                                               "records": results})
    return {**binding, **DISCLAIMERS, "status": "complete", "snapshot_replay": replay,
            "code_sha256": {**replay["code_sha256"], **code}, "historical_snapshot_revision": PRIOR_REVISION,
            "cohort_sha256": frozen_sha, "eligibility_sha256": technical_sha, "geometry": totals(selected),
            "eligible": totals(eligible), "rejected": totals(rejected),
            "rejection_reasons": {k: totals(rows) for k, rows in by_reason.items() if k != "eligible"},
            "drive_counts_non_additive": True, "geometry_overlaps": overlaps(selected, historical),
            "eligible_overlaps": overlaps(eligible, historical),
            "forecast_last_tick": route_ac.LAST_TICK, "forecast_horizon_s": 5.5,
            "wall_budget_s": args.budget_seconds, "elapsed_s": round(monotonic()-started, 3),
            "process_cpu_s": round(process_time()-cpu_started, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--map-manifest", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--coverage-report", type=Path, required=True)
    parser.add_argument("--coverage-report-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(mode=coverage.SNAPSHOT_MODE, map_root=MAP_ROOT, map_version=MAP_VERSION,
                        map_manifest_sha256=coverage.SNAPSHOT_MANIFEST_SHA, cache_root=CACHE_ROOT)
    args = parser.parse_args()
    start, cpu = monotonic(), process_time()
    phase, checked, frozen, created = "output setup", 0, False, False

    def set_phase(value):
        nonlocal phase
        phase = value

    def progress(n):
        nonlocal checked
        checked = n

    def record(name, doc):
        nonlocal frozen
        data = json_bytes(doc)
        with (args.out / name).open("xb") as stream:
            stream.write(data)
        frozen = frozen or name == "cohort.json"
        return sha256(data).hexdigest()

    # Suppress native and Python library output; only fixed safe stage messages leave.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as stdout, \
         os.fdopen(os.dup(2), "w", encoding="utf-8") as stderr, \
         open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            os.umask(0o077)
            parent = args.out.parent
            gate(args.out.name == "result" and parent.parent == Path("/tmp") and parent == parent.resolve()
                 and parent.name.startswith("drex-map-admission.") and parent.stat().st_mode & 0o777 == 0o700
                 and parent.stat().st_uid == os.geteuid(), "use the exclusive private Astra staging directory")
            args.out.mkdir(mode=0o700)
            created = True
            report = audit(args, start, cpu, record, set_phase, progress)
            record("report.json", report)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, GateError) else type(exc).__name__
            print(f"incomplete: {phase}: {reason}", file=stderr, flush=True)
            if created:
                try:
                    record("report.json", {"audit_id": AUDIT_ID, **DISCLAIMERS, "status": "incomplete",
                                           "phase": phase, "reason": reason, "geometry_frozen": frozen,
                                           "train_checked": min(checked, 651),
                                           "candidates_checked": max(0, checked-651),
                                           "elapsed_s": round(monotonic()-start, 3)})
                except OSError:
                    pass  # Preserve partial bytes and the first failure.
            return 2
        finally:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
