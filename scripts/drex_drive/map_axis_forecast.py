"""Opt-in static-map lane axis for the 5.5 s route A/C forecast preflight."""

from __future__ import annotations

from math import ceil, pi

from . import route_ac
from .map_axis import EPS, Baseline, InitialEgo, LaneAxis, StaticPatch, check_ego, extend, grid
from .route_geometry import Route, angle, corners, require
from .simulation import STEP_S, Vehicle

FORECAST_AXIS_ID = "drex-train651-map-axis-astra-snapshot-v2-forecast55"


def _forecast_reach(speed: float) -> float:
    if route_ac.LAST_TICK != 55 or STEP_S != .1 or route_ac.straight.STEP != STEP_S:
        raise RuntimeError("forecast axis requires the 55-tick A/C profile at 0.1 s")
    # Same integrator, acceleration and cap as Scene.speed_profile. Match the
    # discrete updates rather than approximating the extra time at constant speed.
    ego = Vehicle(0., speed)
    for _ in range(route_ac.LAST_TICK):
        ego = ego.advance(route_ac.ACCELS["proceed"], route_ac.straight.SPEED_CAP)
    return ego.front_m


def derive_forecast_axis(ego: InitialEgo, patch: StaticPatch) -> LaneAxis:
    """Build from t=0 ego and an unambiguous static lane chain; never extrapolate."""
    check_ego(ego)
    reach = _forecast_reach(ego.speed)
    nearby = patch.containing_lanes(ego.origin)
    require(bool(nearby), "no_containing_lane")
    require(len(nearby) == 1, "ambiguous_start_lane")
    lane = nearby[0]
    base = Baseline(patch.baseline(lane))
    projection = base.project(ego.origin)
    require(projection is not None, "no_aligned_lane")
    s, yaws = projection
    require(all(abs(angle(yaw-ego.origin.yaw)) <= pi/36 for yaw in yaws), "no_aligned_lane")

    back, forward = 3.-ego.rear, reach+ego.front
    visited = {lane}
    tail, before = extend(patch, lane, base, s, back+1., False, visited)
    head, after = extend(patch, lane, base, s, forward+1., True, visited)
    clipped = Baseline(tuple(tail[::-1]+head[1:]))
    length = clipped.stations[-1]
    # Bound by the requested physical window (at current caps, <= 73 m),
    # not the 60 m sampling cap of the frozen four-second builder.
    require(3. <= length <= back+forward+2.+EPS, "axis_clip_length")
    n = ceil(length)
    knots = tuple(clipped.at(length*i/n) for i in range(n)) + (clipped.points[-1],)
    route = Route(knots, ego.origin)
    require(route.zero-back >= 0 and route.zero+forward <= route.arc.ss[-1], "short_offset_support")

    offset = tuple(route.pose(s) for s in grid(-back, forward))
    footprints = []
    for station in grid(0., reach):
        p = route.pose(station)
        a, b, c, d = corners(p.x, p.y, p.yaw, ego.rear, ego.front, ego.width/2)
        footprints.append((a, b, d, c))
    patch.check_envelope(tuple(before[::-1]+[lane]+after),
                         tuple(clipped.points), tuple((p.x, p.y) for p in offset), tuple(footprints))
    return LaneAxis(knots, route, reach)
