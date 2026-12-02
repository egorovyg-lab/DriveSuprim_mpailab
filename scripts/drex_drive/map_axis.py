"""Pure, deterministic lane-axis diagnostic from initial ego and static map only."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, ceil, hypot, isfinite, pi
from typing import Protocol

from .route_geometry import Pose, Route, angle, corners, require

XY = tuple[float, float]
MAX_STEPS = 64
EPS = 1e-6


@dataclass(frozen=True)
class InitialEgo:
    origin: Pose
    speed: float
    rear: float
    front: float
    width: float


@dataclass(frozen=True)
class Edge:
    lane_id: str
    connector: bool = False


class StaticPatch(Protocol):
    def containing_lanes(self, origin: Pose) -> tuple[str, ...]: ...
    def baseline(self, lane_id: str) -> tuple[XY, ...] | None: ...
    def links(self, lane_id: str, forward: bool) -> tuple[Edge | None, ...]: ...
    def check_envelope(self, lane_ids: tuple[str, ...], axis: tuple[XY, ...],
                       offset: tuple[XY, ...], footprints: tuple[tuple[XY, ...], ...]) -> None: ...


@dataclass(frozen=True)
class LaneAxis:
    knots: tuple[XY, ...]
    path: Route
    reach: float


class Baseline:
    """Segment stations in directed map order; reject ambiguous local minima."""

    def __init__(self, points: tuple[XY, ...] | None):
        require(points is not None, "missing_baseline")
        assert points is not None
        self.points: list[XY] = []
        self.stations: list[float] = []
        self.yaws: list[float] = []
        for x, y in points:
            require(isfinite(x) and isfinite(y) and max(abs(x), abs(y)) <= 1e8, "invalid_baseline")
            if self.points:
                dx, dy = x-self.points[-1][0], y-self.points[-1][1]
                step = hypot(dx, dy)
                if step <= EPS:
                    continue
                self.stations.append(self.stations[-1] + step)
                self.yaws.append(atan2(dy, dx))
            else:
                self.stations.append(0.)
            self.points.append((x, y))
        require(len(self.points) >= 2, "invalid_baseline")

    def project(self, p: Pose) -> tuple[float, tuple[float, ...]] | None:
        hits = []
        fractions = []
        for i, ((x, y), (a, b)) in enumerate(zip(self.points, self.points[1:])):
            ds = self.stations[i+1] - self.stations[i]
            dx, dy = a-x, b-y
            t = ((p.x-x)*dx + (p.y-y)*dy) / ds**2
            fractions.append(t)
            if 0 < t < 1:
                hits.append((hypot(p.x-x-t*dx, p.y-y-t*dy),
                             self.stations[i] + t*ds, (self.yaws[i],)))
        for i, (x, y) in enumerate(self.points):
            if (not i or fractions[i-1] >= 1) and (i == len(fractions) or fractions[i] <= 0):
                hits.append((hypot(p.x-x, p.y-y), self.stations[i],
                             tuple(self.yaws[max(0, i-1):i+1])))
        hits.sort()
        if not hits or hits[0][0] > .8:
            return None
        dist, s, yaws = hits[0]
        require(not any(d <= dist+.05 and abs(a-s) > EPS for d, a, _ in hits[1:]),
                "ambiguous_lane_projection")
        if not .05 < s < self.stations[-1]-.05:
            return None  # A clipped endpoint never seeds an axis.
        return s, yaws

    def at(self, station: float) -> XY:
        require(0 <= station <= self.stations[-1], "baseline_clip")
        i = min(len(self.yaws)-1, bisect_right(self.stations, station)-1)
        x, y = self.points[i]
        a, b = self.points[i+1]
        t = (station-self.stations[i])/(self.stations[i+1]-self.stations[i])
        return x + t*(a-x), y + t*(b-y)

    def clip(self, start: float, stop: float) -> list[XY]:
        lo, hi = sorted((start, stop))
        points = [self.at(lo), *(p for s, p in zip(self.stations, self.points) if lo < s < hi), self.at(hi)]
        return points if start <= stop else points[::-1]


def only_link(links: tuple[Edge | None, ...]) -> Edge:
    require(bool(links), "missing_continuation")
    require(len(links) == 1, "ambiguous_continuation")
    edge = links[0]
    require(edge is not None, "missing_continuation")
    assert edge is not None
    require(not edge.connector, "connector_continuation")
    return edge


def join(left: Baseline, right: Baseline) -> float:
    x, y = left.points[-1]
    a, b = right.points[0]
    gap = hypot(a-x, b-y)
    require(gap <= .15, "lane_join_gap")
    h1, h2 = left.yaws[-1], right.yaws[0]
    require(abs(angle(h1-h2)) <= pi/12, "lane_join_heading")
    if gap > EPS:
        h = atan2(b-y, a-x)
        require(max(abs(angle(h-h1)), abs(angle(h-h2))) <= pi/12, "lane_join_heading")
    return gap


def extend(patch: StaticPatch, lane: str, base: Baseline, station: float, distance: float,
           forward: bool, visited: set[str]) -> tuple[list[XY], list[str]]:
    points = [base.at(station)]
    ids = []
    for _ in range(MAX_STEPS):
        end = base.stations[-1] if forward else 0.
        available = abs(end-station)
        if distance <= available:
            stop = min(end, station+distance) if forward else max(end, station-distance)
            points.extend(base.clip(station, stop)[1:])
            return points, ids
        points.extend(base.clip(station, end)[1:])
        distance -= available
        edge = only_link(patch.links(lane, forward))
        next_id = edge.lane_id
        require(next_id not in visited, "lane_loop")
        require(only_link(patch.links(next_id, not forward)).lane_id == lane, "nonreciprocal_continuation")
        next_base = Baseline(patch.baseline(next_id))
        gap = join(base, next_base) if forward else join(next_base, base)
        # A support interval cannot end in an unmodelled gap.
        require(distance > gap, "lane_join_at_clip")
        distance -= gap
        station = 0. if forward else next_base.stations[-1]
        points.append(next_base.at(station))
        lane, base = next_id, next_base
        visited.add(lane)
        ids.append(lane)
    require(False, "lane_chain_limit")
    raise AssertionError("unreachable")


def check_ego(ego: InitialEgo) -> None:
    require(all(isfinite(v) for v in (ego.origin.x, ego.origin.y, ego.origin.yaw,
                                     ego.speed, ego.rear, ego.front, ego.width))
            and max(abs(ego.origin.x), abs(ego.origin.y)) <= 1e8
            and abs(ego.origin.yaw) <= 2*pi, "invalid_initial_ego")
    require(.5 <= ego.speed <= 10, "ego_speed")
    require(-5 <= ego.rear < 0 < ego.front <= 8 and 0 < ego.width <= 4, "unsupported_ego_shape")


def reach_m(speed: float) -> float:
    ramp = min(4., (10.-speed)/2.)
    return speed*ramp + ramp*ramp + 10.*(4.-ramp)


def grid(lo: float, hi: float) -> tuple[float, ...]:
    n = ceil((hi-lo)/.1)
    return (lo, *(lo+(hi-lo)*i/n for i in range(1, n)), hi)


def derive_axis(ego: InitialEgo, patch: StaticPatch) -> LaneAxis:
    check_ego(ego)
    nearby = patch.containing_lanes(ego.origin)
    require(bool(nearby), "no_containing_lane")
    require(len(nearby) == 1, "ambiguous_start_lane")
    lane = nearby[0]
    base = Baseline(patch.baseline(lane))
    projection = base.project(ego.origin)
    require(projection is not None, "no_aligned_lane")
    s, yaws = projection
    require(all(abs(angle(yaw-ego.origin.yaw)) <= pi/36 for yaw in yaws), "no_aligned_lane")
    reach = reach_m(ego.speed)
    back, forward = 3.-ego.rear, reach+ego.front
    visited = {lane}
    prior, before = extend(patch, lane, base, s, back+1., False, visited)
    next_points, after = extend(patch, lane, base, s, forward+1., True, visited)
    clipped = Baseline(tuple(prior[::-1]+next_points[1:]))
    length = clipped.stations[-1]
    n = ceil(length)
    require(3 <= n <= 60, "axis_clip_length")
    knots = tuple(clipped.at(length*i/n) for i in range(n)) + (clipped.points[-1],)
    route = Route(knots, ego.origin)
    require(route.zero-back >= 0 and route.zero+forward <= route.arc.ss[-1], "short_offset_support")

    patches = tuple(route.pose(s) for s in grid(-back, forward))
    boxes = []
    for s in grid(0., reach):
        p = route.pose(s)
        a, b, c, d = corners(p.x, p.y, p.yaw, ego.rear, ego.front, ego.width/2)
        boxes.append((a, b, d, c))  # perimeter order for polygon construction
    patch.check_envelope(tuple(before[::-1]+[lane]+after),
                         tuple(clipped.points),
                         tuple((p.x, p.y) for p in patches), tuple(boxes))
    return LaneAxis(knots, route, reach)
