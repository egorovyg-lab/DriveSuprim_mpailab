"""Astra CPU-only forecast55 geometry and initial-only A/C technical audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from time import monotonic, process_time
from typing import Callable

from . import map_axis_admission as admission, map_axis_coverage as coverage
from .map_axis_coverage import GateError, GeometryCandidate, gate
from .map_axis_forecast import FORECAST_AXIS_ID

PRIOR_REPORT_SHA = "5d33796fd14d6a44cc280ae4f84e5b11c1c89231956985d351b80b4b066f0157"
PROFILE = coverage._SnapshotProfile.FORECAST55
STAGING_PREFIX = "drex-map-forecast55."
STAGE_CODE = (*admission.ELIGIBILITY_CODE, "map_axis_forecast.py", "map_axis_forecast_audit.py",
              "run_map_axis_forecast_audit.sh")
DENOMINATORS = {"scenes": 651, "drives": 32}


def audit(args: argparse.Namespace, started: float, cpu_started: float,
          record: Callable[[str, dict], str], set_phase: Callable[[str], None],
          progress: Callable[[int], None]) -> dict:
    def tick():
        gate(monotonic()-started < args.budget_seconds, "wall budget exceeded")

    set_phase("prior snapshot receipt")
    gate(0 < args.budget_seconds <= 1800, "wall budget must be 1..1800 seconds")
    tick()
    # Validate the archived v1 receipt as input lineage, not v2 outcome parity.
    prior = admission.prior_receipt(args.coverage_report, PRIOR_REPORT_SHA, tick)
    route = admission.route_ac
    gate(route.LAST_TICK == 55 and route.straight.STEP == .1 and route.straight.SPEED_CAP == 10.,
         "A/C forecast profile changed")
    code = admission.code_pins(STAGE_CODE, tick)

    collected: list[GeometryCandidate] = []
    screened = coverage.run(args, started, cpu_started, progress, set_phase,
                            on_candidate=collected.append, expected_runtime=prior["runtime"], profile=PROFILE)
    set_phase("forecast55 coverage identity / membership")
    identity = {k: v for k, v in admission.PRIOR_IDENTITY.items() if k not in ("audit_id", "revision")}
    admission.require_fields(screened, {**identity, **DENOMINATORS, "audit_id": FORECAST_AXIS_ID,
                                       "geometry_profile": PROFILE.value,
                                       "map_query_radius_m": coverage.FORECAST55_RADIUS,
                                       "revision": args.revision, "runtime": prior["runtime"],
                                       "map_names_seen_count": prior["map_names_seen_count"]},
                             "forecast55 snapshot identity or denominator mismatch")
    outcomes = screened["outcomes"]
    gate(sum(row["scenes"] for row in outcomes.values()) == DENOMINATORS["scenes"],
         "forecast55 outcomes do not cover the full denominator")
    candidates = tuple(sorted(collected, key=lambda c: c.token))
    selected = {c.token: c.binding.session for c in candidates}
    empty = {"scenes": 0, "drives": 0}
    gate(len(candidates) == len(selected)
         and admission.totals(selected) == outcomes.get("geometry_candidate", empty),
         "forecast55 callback membership/count mismatch")
    inventory = coverage.pinned_json(args.inventory, coverage.INVENTORY_SHA, "inventory SHA/path mismatch")
    universe = coverage.membership(inventory)
    gate(all(universe.get(c.token) == c.binding for c in candidates), "forecast55 inventory binding mismatch")
    tick()

    set_phase("geometry freeze")
    binding = {"audit_id": FORECAST_AXIS_ID, "split": admission.SPLIT, "revision": args.revision,
               "geometry_profile": PROFILE.value, "map_query_radius_m": coverage.FORECAST55_RADIUS,
               "prior_coverage_report_sha256": PRIOR_REPORT_SHA, "prior_coverage_revision": prior["revision"],
               "map_manifest_sha256": coverage.SNAPSHOT_MANIFEST_SHA,
               "inventory_sha256": coverage.INVENTORY_SHA, "archive_anchor_sha256": coverage.ANCHOR}
    frozen_sha = record("cohort.json", {**binding, **admission.DISCLAIMERS, "stage": "geometry_frozen",
                        "records": [{"token": c.token, "session_id": c.binding.session,
                                     "cache_sha256": c.binding.cache_sha256,
                                     "geometry_sha256": admission.digest(
                                         {"map_name": c.map_name, **admission.geometry_payload(c)})}
                                    for c in candidates]})

    set_phase("candidate input identity / initial-only technical eligibility")
    manifest = coverage.pinned_json(args.map_manifest, coverage.SNAPSHOT_MANIFEST_SHA, "map manifest SHA/path mismatch")
    cache_root = coverage.abs_dir(args.cache_root, "invalid approved TRAIN cache root")
    results = []
    by_reason = defaultdict(dict)
    for c in candidates:
        tick()
        row = admission.evaluate(c, manifest, cache_root)
        gate(row["token"] == c.token, "eligibility token differs from frozen candidate")
        results.append(row)
        by_reason[row["outcome"]][c.token] = c.binding.session
        progress(DENOMINATORS["scenes"] + len(results))
    tick()

    set_phase("eligibility receipt")
    eligible = by_reason.get("eligible", {})
    rejected = {t: d for t, d in selected.items() if t not in eligible}
    technical_sha = record("eligibility.json", {**binding, **admission.DISCLAIMERS, "cohort_sha256": frozen_sha,
                                               "records": results})
    tick()
    return {**screened, **binding, **admission.DISCLAIMERS,
            "code_sha256": {**screened["code_sha256"], **code},
            "cohort_sha256": frozen_sha, "eligibility_sha256": technical_sha, "geometry": admission.totals(selected),
            "eligible": admission.totals(eligible), "rejected": admission.totals(rejected),
            "rejection_reasons": {k: admission.totals(rows) for k, rows in by_reason.items() if k != "eligible"},
            "drive_counts_non_additive": True, "forecast_last_tick": route.LAST_TICK, "forecast_horizon_s": 5.5,
            "python_hash_seed": 0, "elapsed_s": round(monotonic()-started, 3),
            "process_cpu_s": round(process_time()-cpu_started, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.set_defaults(mode=coverage.SNAPSHOT_MODE, map_root=admission.MAP_ROOT, map_version=admission.MAP_VERSION,
                        map_manifest_sha256=coverage.SNAPSHOT_MANIFEST_SHA, cache_root=admission.CACHE_ROOT)
    args = parser.parse_args()
    start, cpu = monotonic(), process_time()
    phase, checked, frozen, created = "output setup", 0, False, False
    stage = args.staging
    out = stage / "result"
    train_size = DENOMINATORS["scenes"]

    def record(name: str, doc: dict) -> str:
        nonlocal frozen
        data = admission.json_bytes(doc)
        with (out / name).open("xb") as stream:
            stream.write(data)
        frozen = frozen or name == "cohort.json"
        return sha256(data).hexdigest()

    # Only controlled progress/errors go to launcher stderr. Library output,
    # including native output, is recorded in the private Astra attempt.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as stdout, \
         os.fdopen(os.dup(2), "w", encoding="utf-8") as stderr:
        def set_phase(value):
            nonlocal phase
            if value != phase:
                # Cache and map phases alternate per scene. Progress covers those below.
                if value not in ("cache bytes / initial state / map metadata", "static map API / lane geometry"):
                    print(f"phase: {value}", file=stderr, flush=True)
                phase = value

        def progress(n):
            nonlocal checked
            checked = n
            if n == train_size or n % 48 == 0:
                print(f"progress: train_checked={min(n, train_size)}/{train_size}; "
                      f"candidates_checked={max(0, n-train_size)}", file=stderr, flush=True)

        try:
            os.umask(0o077)
            gate(stage.parent == Path("/tmp") and stage == stage.resolve()
                 and re.fullmatch(re.escape(STAGING_PREFIX) + r"[A-Za-z0-9]+", stage.name)
                 and stage.stat().st_mode & 0o777 == 0o700 and stage.stat().st_uid == os.geteuid(),
                 "use the exclusive private Astra staging directory")
            args.map_manifest = stage / "map-manifest.json"
            args.inventory = stage / "inventory.json"
            args.coverage_report = stage / "prior.json"
            out.mkdir(mode=0o700)
            created = True
            gate(os.environ.get("PYTHONHASHSEED") == "0", "use the deterministic Astra CPU wrapper")
            with (out / "runtime.log").open("x", encoding="utf-8", buffering=1) as log, \
                 redirect_stdout(log), redirect_stderr(log):
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                report = audit(args, start, cpu, record, set_phase, progress)
            set_phase("aggregate receipt")
            record("report.json", report)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, GateError) else type(exc).__name__
            print(f"incomplete: {phase}: {reason}", file=stderr, flush=True)
            if created:
                try:
                    record("report.json", {"audit_id": FORECAST_AXIS_ID, **admission.DISCLAIMERS,
                                           "status": "incomplete", "phase": phase, "reason": reason,
                                           "geometry_frozen": frozen, "train_checked": min(checked, train_size),
                                           "candidates_checked": max(0, checked-train_size),
                                           "elapsed_s": round(monotonic()-start, 3),
                                           "process_cpu_s": round(process_time()-cpu, 3)})
                except OSError:
                    pass  # Preserve partial bytes and the first failure.
            return 2
        finally:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
