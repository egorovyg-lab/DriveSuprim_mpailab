"""Bounded, sampled route geometry for the offline TRAIN diagnostic."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, ceil, cos, hypot, pi, sin, tan


class GeometryError(ValueError):
    """A predeclared geometric gate failed (not a usable observation)."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise GeometryError(reason)


def angle(yaw: float) -> float:
    return atan2(sin(yaw), cos(yaw))


def corners(x, y, yaw, rear, front, half_width):
    c, s = cos(yaw), sin(yaw)
    return [(x + c * a - s * b, y + s * a + c * b)
            for a in (rear, front) for b in (-half_width, half_width)]


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def local(self, other: Pose) -> list[float]:
        dx, dy = other.x - self.x, other.y - self.y
        c, s = cos(self.yaw), sin(self.yaw)
        return [c * dx + s * dy, -s * dx + c * dy, angle(other.yaw - self.yaw)]


class Axis:
    """Natural cubic spline in cumulative waypoint chord distance u (not arc length)."""

    def __init__(self, points):
        require(4 <= len(points) <= 512, "axis_knot_count")
        self.u = [0.]
        for (x, y), (a, b) in zip(points, points[1:]):
            h = hypot(a - x, b - y)
            require(.15 <= h <= 4., "axis_knot_spacing")
            self.u.append(self.u[-1] + h)
        require(self.u[-1] <= 200, "axis_too_long")
        self.xy = tuple(self.coefficients(col) for col in zip(*points))

    def coefficients(self, values):
        n = len(values)
        h = [b - a for a, b in zip(self.u, self.u[1:])]
        slopes = [(values[i + 1] - values[i]) / h[i] for i in range(n - 1)]
        upper, rhs = [0.] * n, [0.] * n
        for i in range(1, n - 1):
            diag = 2 * (h[i - 1] + h[i]) - h[i - 1] * upper[i - 1]
            upper[i] = h[i] / diag
            rhs[i] = (6 * (slopes[i] - slopes[i - 1]) - h[i - 1] * rhs[i - 1]) / diag
        for i in range(n - 2, 0, -1):
            rhs[i] -= upper[i] * rhs[i + 1]
        return [(values[i], slopes[i] - h[i] * (2 * rhs[i] + rhs[i + 1]) / 6,
                 rhs[i] / 2, (rhs[i + 1] - rhs[i]) / (6 * h[i])) for i in range(n - 1)]

    def jet(self, u):
        i = min(len(self.u) - 2, bisect_right(self.u, u) - 1)
        t = u - self.u[i]
        return tuple((a + t * (b + t * (c + t * d)), b + t * (2 * c + 3 * t * d), 2 * c + 6 * t * d)
                     for a, b, c, d in (col[i] for col in self.xy))

    def state(self, u):
        (x, dx, ddx), (y, dy, ddy) = self.jet(u)
        v = hypot(dx, dy)
        require(.5 <= v <= 1.5, "axis_singular_or_folded")
        k = (dx * ddy - dy * ddx) / v**3
        require(abs(k) <= .2, "axis_curvature")
        return x, y, dx / v, dy / v, v, k

    def sample(self, u):
        x, y, tx, ty, v, _ = self.state(u)
        return Pose(x, y, atan2(ty, tx)), v


@dataclass(frozen=True)
class Projection:
    u: float
    s: float
    lateral: float
    yaw: float


class Arc:
    """Numerical arc table with bounded steps, no extrapolation and interior projection."""

    def __init__(self, sample, knots, step):
        self.sample = sample
        self.us, self.ss, self.poses = [], [], []
        total = 0.
        for a, b in zip(knots, knots[1:]):
            n = ceil(1.8 * (b - a) / step)
            for i in range(n):
                self.us.append(a + (b - a) * i / n)
        self.us.append(knots[-1])
        previous_speed = None
        for u in self.us:
            pose, speed = sample(u)
            if previous_speed is not None:
                a = self.us[len(self.ss) - 1]
                ds = (u - a) * (previous_speed + 4 * sample((u + a) / 2)[1] + speed) / 6
                require(0 < ds <= step * (1 + 1e-8), "arc_resolution")
                total += ds
            self.ss.append(total)
            self.poses.append(pose)
            previous_speed = speed
        self.grid = {}
        for i, p in enumerate(self.poses):
            self.grid.setdefault((int(p.x // 4), int(p.y // 4)), []).append(i)

    @staticmethod
    def interp(x, xs, ys):
        require(xs[0] <= x <= xs[-1], "insufficient_route")
        i = min(len(xs) - 2, bisect_right(xs, x) - 1)
        return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])

    def pose(self, s):
        return self.sample(self.interp(s, self.ss, self.us))[0]

    def nearby(self, x, y, limit):
        for a in range(int((x-limit)//4), int((x+limit)//4)+1):
            for b in range(int((y-limit)//4), int((y+limit)//4)+1):
                yield from self.grid.get((a, b), ())

    def project(self, x, y, limit=8.):
        # Enumerate sampled local minima (including ends), then refine roots of
        # (P-point)·t in each bracket. Do not substitute an endpoint or branch.
        u, p = self.us, self.poses
        def dist(i):
            return (p[i].x - x)**2 + (p[i].y - y)**2

        near = []
        for i in self.nearby(x, y, limit+.15):
            d = dist(i)
            if d > (limit + .15)**2 or (i and dist(i-1) < d) or (i+1 < len(p) and dist(i+1) < d):
                continue
            if i in (0, len(p)-1):
                near.append((d, u[i], True))
                continue
            # A split knot can sit within machine-roundoff of the preceding
            # sample. Use a minimum bracket width for a flat sampled tie.
            lo, hi = max(u[0], min(u[i-1], u[i]-.04)), min(u[-1], max(u[i+1], u[i]+.04))

            def derivative(z):
                v = self.sample(z)[0]
                return (v.x - x) * cos(v.yaw) + (v.y - y) * sin(v.yaw)

            require(derivative(lo) < 0 < derivative(hi), "unobservable_projection")
            for _ in range(29):
                mid = (lo + hi) / 2
                if derivative(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            z = (lo + hi) / 2
            v = self.sample(z)[0]
            near.append(((v.x-x)**2 + (v.y-y)**2, z, False))
        near.sort()
        require(near and near[0][0] <= limit**2, "outside_projection_tube")
        d, z, end = near[0]
        near = [item for item in near if abs(item[1] - z) > 1e-6]  # same root at a sample tie
        require(not near or near[0][0] > (d**.5 + .05)**2, "ambiguous_projection")
        require(not end and u[0] + .05 < z < u[-1] - .05, "endpoint_projection")
        v = self.sample(z)[0]
        lateral = -(x-v.x) * sin(v.yaw) + (y-v.y) * cos(v.yaw)
        # Local orientation/Jacobian guard on the projection tube (sampled).
        k = self.curvature(z)
        require(abs(k*lateral) <= .5, "projection_jacobian")
        return Projection(z, self.interp(z, self.us, self.ss), lateral, v.yaw)

    def curvature(self, u):
        a, b = max(self.us[0], u-.02), min(self.us[-1], u+.02)
        return angle(self.sample(b)[0].yaw - self.sample(a)[0].yaw) / ((b-a) * self.sample(u)[1])

    def check_crossings(self):
        # Reject crossing chords and near contacts between nonlocal chords.
        # This remains a sampled diagnostic, not a continuous-curve proof.
        margin = .10

        def distance2(p, a, b):
            dx, dy = b.x - a.x, b.y - a.y
            norm = dx*dx + dy*dy
            u = min(1., max(0., ((p.x-a.x)*dx + (p.y-a.y)*dy) / norm)) if norm else 0.
            return (p.x-a.x-u*dx)**2 + (p.y-a.y-u*dy)**2

        def cross(p, q, r):
            return (q.x-p.x)*(r.y-p.y) - (q.y-p.y)*(r.x-p.x)

        grid = {}
        for i, (a, b) in enumerate(zip(self.poses, self.poses[1:])):
            cells = [(x, y) for x in range(int((min(a.x,b.x)-margin)//2), int((max(a.x,b.x)+margin)//2)+1)
                     for y in range(int((min(a.y,b.y)-margin)//2), int((max(a.y,b.y)+margin)//2)+1)]
            for j in {j for cell in cells for j in grid.get(cell, ()) if j < i-1}:
                c, d = self.poses[j:j+2]
                xgap = max(min(a.x,b.x), min(c.x,d.x)) - min(max(a.x,b.x), max(c.x,d.x))
                ygap = max(min(a.y,b.y), min(c.y,d.y)) - min(max(a.y,b.y), max(c.y,d.y))
                require(not (xgap <= 0 and ygap <= 0 and cross(a,b,c)*cross(a,b,d) <= 0
                             and cross(c,d,a)*cross(c,d,b) <= 0),
                         "self_intersection")
                if self.ss[i] - self.ss[j+1] >= 1. and xgap <= margin and ygap <= margin:
                    require(min(distance2(a,c,d), distance2(b,c,d), distance2(c,a,b), distance2(d,a,b))
                            > margin**2, "near_self_contact")
            for cell in cells:
                grid.setdefault(cell, []).append(i)


class Route:
    """Smooth bounded offset from the axis, with exact initial position and course."""

    def __init__(self, points, origin: Pose):
        self.origin = origin
        axis = Axis(points)
        # Parameter step is divided by an upper bound on ds/du; then actual
        # Simpson increments are independently checked against 0.1/0.05 m.
        base = self.table(axis.sample, axis.u, .1)
        base.check_crossings()
        initial = base.project(origin.x, origin.y, .8)
        u0 = initial.u
        _, _, _, _, speed, k = axis.state(u0)
        d0 = initial.lateral
        delta = angle(origin.yaw - initial.yaw)
        require(abs(delta) <= pi / 36, "initial_pose_misaligned")
        b = speed * (1 - k*d0) * tan(delta)

        def sample(u):
            x, y, tx, ty, v, k = axis.state(u)
            q = u-u0
            # Smooth symmetric decay in chord parameter (approximately metres).
            e = 1 / (1 + (q/10)**2)
            d = d0 + b*q*e
            dp = b*e*(2*e-1)
            v_t = v*(1-k*d)
            require(v_t >= .4, "offset_singular")
            return Pose(x - d*ty, y + d*tx, angle(atan2(ty, tx) + atan2(dp, v_t))), hypot(v_t, dp)

        knots = sorted({*axis.u, u0})
        coarse = self.table(sample, knots, .1)
        self.arc = self.table(sample, knots, .05)
        self.arc.check_crossings()
        self.zero = self.arc.ss[self.arc.us.index(u0)]
        zero_coarse = coarse.ss[coarse.us.index(u0)]
        px, py, yaw = origin.local(sample(u0)[0])
        require(hypot(px, py) <= 1e-7 and abs(yaw) <= 1e-9, "initial_pose_precision")
        require(max(abs(self.arc.interp(u, self.arc.us, self.arc.ss) - self.zero - (s-zero_coarse))
                    for u, s in zip(coarse.us, coarse.ss)) <= .001, "arc_convergence")
        for i, s in enumerate(coarse.ss[1:-1], 1):
            if s >= self.arc.ss[-1]:
                break
            x, y, yaw = coarse.poses[i].local(self.arc.pose(s))
            require(hypot(x, y) <= .001 and abs(yaw) <= .001, "pose_convergence")

    @staticmethod
    def table(sample, knots, step):
        # Arc uses the desired physical step independently of parameter discretization.
        return Arc(sample, knots, step)

    def pose(self, station):
        return self.origin if station == 0 else self.arc.pose(self.zero + station)

    def local(self, station):
        return self.origin.local(self.pose(station))

    def project(self, x, y):
        p = self.arc.project(x, y)
        return Projection(p.u, p.s - self.zero, p.lateral, p.yaw)

    def curvature(self, station):
        return self.arc.curvature(self.arc.interp(self.zero+station, self.arc.ss, self.arc.us))

    def projection_rate(self, p, vx, vy):
        return (vx*cos(p.yaw) + vy*sin(p.yaw)) / (1 - self.arc.curvature(p.u)*p.lateral)
