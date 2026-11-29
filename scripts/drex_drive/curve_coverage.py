"""Geometry-only coverage audit for the already inspected 651-scene TRAIN archive."""

import argparse
from collections import Counter
import json
from math import pi
from pathlib import Path
import sys
from time import monotonic

from . import navsim_night as night
from . import navsim_straight as straight


AUDIT_ID = "drex-train651-curve-coverage-v1"
ANCHOR = "0ac501820d8e044938db70489314b56e34985d26f090c7382c514b973f8b92c1"
CURVED = "curved_or_misaligned"
EXPECTED = {CURVED: 339, "ego_speed": 145, "intersection": 135, "non_longitudinal_lead": 1,
            "outside_straight_envelope": 5, "short_centerline": 3}


def screen_curve(cache, point, layers):
    """Check sampled map geometry, not traffic, a trajectory, or a driveability guarantee."""
    import numpy as np

    ego = cache.ego_state
    origin, route, road = ego.rear_axle, cache.centerline, cache.drivable_area_map
    station = float(route.project(point(origin.x, origin.y)))
    span = straight.straight_reach(float(ego.dynamic_car_state.speed))
    center = np.asarray(route.interpolate(station + np.linspace(0, span, 41), as_array=True))
    if center.shape != (41, 3) or not np.isfinite(center).all():
        return "invalid_centerline"
    dx, dy, yaw = center[0] - (origin.x, origin.y, origin.heading)
    if np.hypot(dx, dy) > 0.8 or abs((yaw + pi) % (2 * pi) - pi) > pi / 36:
        return "initial_pose_misaligned"

    params = ego.car_footprint.vehicle_parameters
    longitudinal = params.rear_axle_to_center + params.length / 2 * np.array([-1, -1, 1, 1])
    lateral = params.width / 2 * np.array([-1, 1, -1, 1])
    c, s = np.cos(center[:, 2, None]), np.sin(center[:, 2, None])
    corners = np.stack((center[:, 0, None] + c * longitudinal - s * lateral,
                        center[:, 1, None] + s * longitudinal + c * lateral), axis=-1)
    inside = road.points_in_polygons(corners)
    intersections = road.get_indices_of_map_type([layers.INTERSECTION])
    if inside[intersections].any():
        return "route_envelope_intersection"
    drivable = road.get_indices_of_map_type([layers.ROADBLOCK, layers.DRIVABLE_AREA, layers.CARPARK_AREA])
    if not inside[drivable].any(axis=0).all():
        return "outside_route_envelope"
    return "geometry_candidate"


def inventory(rows, lookup, screen, expired, progress=lambda n: None):
    tokens = {row["token"] for row in rows}
    drives = {row["session_id"] for row in rows}
    if (len(rows), len(tokens), len(drives)) != (651, 651, 32):
        raise RuntimeError("Expected 651 unique TRAIN scenes from 32 drives")
    original, curves, by_drive = Counter(), Counter(), {}
    straight_drives, candidate_drives = set(), set()
    for i in range(0, len(rows), 48):
        expired()
        block = rows[i:i + 48]
        scenes, caches = lookup(block)
        for row in block:
            expired()
            token, drive = row["token"], row["session_id"]
            cache = straight.load_cache(caches[token])
            if cache.log_name != scenes[token]["log_name"]:
                raise RuntimeError("TRAIN cache/log identity mismatch")
            _, reason = straight.straight_observation(cache)
            original[reason or "eligible"] += 1
            if reason is None:
                straight_drives.add(drive)
            if reason == CURVED:
                result = screen(cache)
                curves[result] += 1
                by_drive.setdefault(result, set()).add(drive)
                if result == "geometry_candidate":
                    candidate_drives.add(drive)
        progress(min(i + 48, len(rows)))
    expired()
    if original != Counter({**EXPECTED, "eligible": 23}) or len(straight_drives) != 14:
        raise RuntimeError(f"Historical straight filter counts differ: {dict(original)}; eligible drives={len(straight_drives)}")
    return {
        "status": "complete", "audit_id": AUDIT_ID, "split": "archived TRAIN; geometry-only",
        "source_sha256": ANCHOR, "scenes": len(rows), "drives": len(drives),
        "original_filter": original, "original_eligible_drives": len(straight_drives),
        "curve_screen": curves, "curve_screen_drives_by_outcome": {k: len(v) for k, v in by_drive.items()},
        "geometry_candidate_new_drives": len(candidate_drives - straight_drives),
        "geometry_scope": "41 stations; four footprint corners; no traffic, score, or continuous-envelope proof",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "source", "repo"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    args = parser.parse_args()
    start = monotonic()
    try:
        if args.budget_seconds < 1 or any(not p.is_absolute() or not p.is_dir()
                                         for p in (args.package, args.source, args.repo)):
            raise ValueError("Use confirmed absolute TRAIN paths and a positive CPU budget")
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer
        from rollout_replay import bound_context
        from shapely.geometry import Point

        rows, candidates, anchor = straight.source_context(args.package, args.source)
        if anchor != ANCHOR:
            raise RuntimeError("TRAIN source does not match the verified anchor")

        def expired():
            if monotonic() - start >= args.budget_seconds:
                raise RuntimeError("CPU budget reached; no complete coverage estimate")

        def lookup(block):
            _, scenes, _, _, caches = bound_context(args.package, args.repo,
                                                      [candidates[r["token"]][0] for r in block])
            for row in block:
                expired()
                entry = caches[row["token"]]
                if night.file_sha256(Path(entry["path"])) != entry["sha256"]:
                    raise RuntimeError("TRAIN cache byte hash mismatch")
            return scenes, caches

        report = inventory(rows, lookup, lambda cache: screen_curve(cache, Point, SemanticMapLayer),
                           expired, lambda n: print(f"TRAIN scenes checked: {n}/651", file=sys.stderr, flush=True))
        print(json.dumps({**report, "cpu_budget_seconds": args.budget_seconds,
                          "code_sha256": {Path(p).name: night.file_sha256(Path(p)) for p in
                                          (__file__, straight.__file__, night.__file__)},
                          "elapsed_seconds": round(monotonic() - start, 3)}, indent=2, sort_keys=True))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, AttributeError) as exc:
        print(f"incomplete: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
