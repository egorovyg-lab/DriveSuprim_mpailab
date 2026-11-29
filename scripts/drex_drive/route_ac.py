"""Causal route rollout and paired Drex A/C requests; no scorer/cache I/O here."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import cos, hypot, pi, sin

from . import navsim_night as night
from .driver import request_for
from .fresh_conditional import exact, finite, ident, need
from .route_geometry import Pose, Route, angle, corners, require
from .simulation import ACCELERATION, Action, Vehicle


straight = night.straight
FIELD = night.BRAKE_GAP_FIELD
SEED = night.BRAKE_GAP_PAIR_SEED
ARMS = ("a_curve", "c_curve")
PREVIEW = round(straight.PREVIEW_SECONDS / straight.STEP)
LAST_TICK = straight.POSES - straight.ACTION_STEPS + PREVIEW
ACCELS = {a.value: v for a, v in ACCELERATION.items()}


def vector(values, n, label):
    need(isinstance(values, list) and len(values) == n, f"{label}: expected array of length {n}")
    return [finite(v, label) for v in values]


def causal(data):
    exact(data, ("origin", "axis", "speed_mps", "ego", "actors"), "causal route payload")
    vector(data["origin"], 3, "initial rear axle (world SE(2))")
    speed = finite(data["speed_mps"], "ego speed")
    need(.5 <= speed <= straight.SPEED_CAP, "initial speed outside archived policy")
    rear, front, width = vector(data["ego"], 3, "ego rear/front/width")
    need(-5 <= rear < 0 < front <= 8 and 0 < width <= 4, "unsupported ego geometry")
    need(isinstance(data["axis"], list) and 4 <= len(data["axis"]) <= 512, "invalid route knots")
    for raw in data["axis"]:
        vector(raw, 2, "axis waypoint")
    need(isinstance(data["actors"], list), "missing initial actor list")
    ids = []
    for raw in data["actors"]:
        exact(raw, ("id", "type", "pose", "size", "velocity"), "initial actor")
        ids.append(ident(raw["id"], "actor ID"))
        ident(raw["type"], "actor type")
        vector(raw["pose"], 3, "initial actor pose")
        length, width = vector(raw["size"], 2, "box length/width")
        need(0 < length <= 30 and 0 < width <= 10, "unsupported actor geometry")
        vx, vy = vector(raw["velocity"], 2, "initial world velocity")
        need(hypot(vx, vy) <= 80, "unsupported initial actor velocity")
    need(ids == sorted(set(ids)), "initial actor IDs must be unique and sorted")
    return data


@dataclass(frozen=True)
class Box:
    center: float
    lateral: float
    min_s: float
    max_s: float
    min_d: float
    max_d: float
    rear_rate: float
    front_rate: float
    along_speed: float
    lateral_speed: float
    heading: float


class Scene:
    def __init__(self, data):
        data = causal(data)
        self.origin = Pose(*data["origin"])
        self.route = Route(data["axis"], self.origin)
        self.speed = data["speed_mps"]
        self.rear, self.front, self.width = data["ego"]
        self.reach = self.speed_profile(LAST_TICK)
        self.route.pose(self.reach)
        self.actors = {a["id"]: a for a in data["actors"] if self.relevant(a)}
        # Scene-local caches, never held past the end of a scene.
        self.actor_box = lru_cache(None)(self.actor_box)
        self.ego_box = lru_cache(None)(self.ego_box)
        self.preflight()

    def speed_profile(self, ticks):
        speed = Vehicle(0., self.speed)
        for _ in range(ticks):
            speed = speed.advance(ACCELS["proceed"], straight.SPEED_CAP)
        return speed.front_m

    def relevant(self, actor):
        # Conservative exclusion: sampled distance to the whole available path,
        # enlarged by box radius, 0.05 m station spacing and half a velocity tick.
        # Also require distance from initial ego to be beyond radar range before
        # excluding observations near a path end (which would be unobservable).
        vx, vy = actor["velocity"]
        radius = hypot(*actor["size"])/2
        for tick in range(LAST_TICK+1):
            x, y = self.actor_position(actor, tick, False)
            if hypot(x-self.origin.x, y-self.origin.y) > 65 + radius + hypot(vx,vy)*.05:
                continue
            # Any actor in the expanded route tube or near a truncated endpoint
            # must be projected, not turned into a null radar observation.
            pad = 5 + radius + .05 + hypot(vx,vy)*.05
            arc = self.route.arc
            if any(hypot(x-arc.poses[i].x, y-arc.poses[i].y) <= pad for i in arc.nearby(x, y, pad)):
                return True
            for p, direction in ((arc.poses[0], -1), (arc.poses[-1], 1)):
                dx, dy = x-p.x, y-p.y
                if direction*(dx*cos(p.yaw) + dy*sin(p.yaw)) >= 0 and abs(-dx*sin(p.yaw)+dy*cos(p.yaw)) <= pad:
                    return True
        return False

    @staticmethod
    def actor_position(actor, tick, brake):
        x, y, _ = actor["pose"]
        vx, vy = actor["velocity"]
        t = tick / 10
        speed = hypot(vx, vy)
        if brake and speed > 0:
            decel = straight.PREVIEW_LEAD_BRAKE_MPS2
            u = min(t, speed/decel)
            t = u - decel*u*u/(2*speed)
        return x + vx*t, y + vy*t

    def box(self, pose, rear, front, width, vx, vy, omega=0.):
        project = self.route.project
        c = project(pose.x, pose.y)
        points = corners(pose.x, pose.y, pose.yaw, rear, front, width/2)
        pp = [project(x,y) for x,y in points]
        lo, hi = min(p.s for p in pp), max(p.s for p in pp)
        rates = [self.route.projection_rate(p, vx-omega*(y-pose.y), vy+omega*(x-pose.x))
                 for p, (x,y) in zip(pp, points)]
        return Box(c.s, c.lateral, lo, hi, min(p.lateral for p in pp), max(p.lateral for p in pp),
                   min(v for p,v in zip(pp,rates) if p.s-lo < 1e-7),
                   max(v for p,v in zip(pp,rates) if hi-p.s < 1e-7),
                   self.route.projection_rate(c, vx, vy), -vx*sin(c.yaw) + vy*cos(c.yaw), angle(pose.yaw-c.yaw))

    def actor_box(self, actor_id, tick, brake=False):
        a = self.actors[actor_id]
        x, y = self.actor_position(a, tick, brake)
        length, width = a["size"]
        return self.box(Pose(x,y,a["pose"][2]), -length/2, length/2, width, *a["velocity"])

    def ego_box(self, s, speed=0.):
        p = self.route.pose(s)
        omega = self.route.curvature(s)*speed if speed else 0.
        return self.box(p, self.rear, self.front, self.width, speed*cos(p.yaw), speed*sin(p.yaw), omega)

    def preflight(self):
        initial = self.ego_box(0.)
        self.ego_box(self.reach)
        for key, actor in self.actors.items():
            box = self.actor_box(key, 0)
            longitudinal, lateral = intervals(initial, box)
            require(longitudinal > 0 or lateral > 0, "initial_overlap")
            for tick in range(LAST_TICK+1):
                self.actor_box(key, tick)
                if actor["type"] == "VEHICLE":
                    self.actor_box(key, tick, True)
        self.leader(initial, 0)

    def leader(self, ego, tick):
        ranked = []
        for key, a in self.actors.items():
            box = self.actor_box(key, tick)
            if (a["type"] != "VEHICLE" or box.max_s <= ego.min_s
                    or abs(box.lateral) > 1.8 or box.center - ego.center > 65):
                continue
            require(box.along_speed >= -.25 and abs(box.lateral_speed) <= 1 and abs(box.heading) <= pi/6,
                    "non_longitudinal_leader")
            ranked.append((box.min_s, key))
        # Stable token tie break on identical rear stations.
        return min(ranked)[1] if ranked else None

    def request(self, ego, tick, previous_action, previous_speed):
        ego_box = self.ego_box(ego.front_m, ego.speed_mps)
        key = self.leader(ego_box, tick)
        lead = self.actor_box(key, tick) if key is not None else None
        gap = None if lead is None else lead.min_s - ego_box.max_s
        closing = None if lead is None else ego_box.front_rate - lead.rear_rate
        gate = straight.lead_brake_gap_gate(lead is not None, closing)
        radar = None
        if lead is not None:
            e = ego
            predicted_gaps = []
            for k in range(1, PREVIEW+1):
                e = e.advance(0., straight.SPEED_CAP)
                if k in (10,20):
                    predicted_gaps.append(round(self.actor_box(key,tick+k).min_s - self.ego_box(e.front_m).max_s, 2))
            radar = {"range_m": round(gap,2), "closing_speed_mps": round(closing,2),
                     "gap_if_maintain_1s_m": predicted_gaps[0], "gap_if_maintain_2s_m": predicted_gaps[1]}
        objects = []
        for other, a in self.actors.items():
            b = self.actor_box(other,tick)
            if other == key or b.max_s < ego_box.min_s:
                continue
            objects.append((b.center, other, {
                "type": a["type"], "forward_m": round(b.center-ego.front_m,2),
                "lateral_m": round(b.lateral,2), "heading_rad": round(b.heading,4),
                "length_m": round(a["size"][0],4), "width_m": round(a["size"][1],4),
                "longitudinal_speed_mps": round(b.along_speed,4), "lateral_speed_mps": round(b.lateral_speed,4),
                "lateral_clearance_m": round(intervals(ego_box,b)[1],2)}))
        forecast = {name: self.preview(ego,tick,key,a,gate == "closing") for name,a in ACCELS.items()}
        row = request_for({"ego_speed_mps": round(ego.speed_mps,2), "previous_ego_speed_mps": previous_speed,
                           "speed_limit_mps": straight.SPEED_CAP, "lead_radar": radar,
                           "previous_action": previous_action, "near_path_objects": [o[2] for o in sorted(objects)],
                           "action_effects": {"horizon_s": straight.PREVIEW_SECONDS,
                                              "apply_action_s": straight.ACTION_STEPS * straight.STEP,
                                              "after_action": "maintain", "forecast": forecast,
                                              "near_path_position_margin_m": straight.CORRIDOR_POSITION_MARGIN_M}})
        row["question"]["instructions"] = straight.BASE_INSTRUCTIONS + straight.PROMPT_VARIANTS["baseline"]
        return row, gate

    def preview(self, ego, tick, leader, acceleration, braking):
        e = ego
        gap, bgap, clearance, first = [], [], [], None
        for k in range(PREVIEW+1):
            b = self.ego_box(e.front_m)
            if leader is not None:
                gap.append(self.actor_box(leader,tick+k).min_s - b.max_s)
            if braking:
                bgap.append(self.actor_box(leader,tick+k,True).min_s - b.max_s)
            for other in self.actors:
                if other == leader:
                    continue
                c = max(intervals(b, self.actor_box(other,tick+k))) - straight.CORRIDOR_POSITION_MARGIN_M
                clearance.append(c)
                if first is None and c <= 0:
                    first = k/10
            if k < PREVIEW:
                e = e.advance(acceleration if k < straight.ACTION_STEPS else 0., straight.SPEED_CAP)
        result = {"progress_m": round(e.front_m-ego.front_m,2),
                  "minimum_gap_m": round(min(gap),2) if gap else None,
                  "near_path_clearance_with_margin_m": round(min(clearance),3) if clearance else None,
                  "near_path_overlap_first_s": first}
        if braking:
            result[FIELD] = round(min(bgap),2)
        return result


def intervals(ego, actor):
    """Signed station / lateral interval separation (not physical collision)."""
    return (max(actor.min_s-ego.max_s, ego.min_s-actor.max_s),
            max(actor.min_d-ego.max_d, ego.min_d-actor.max_d))


def rollout(scene, select, arm):
    need(arm in ARMS, "unrecognized curve arm")
    ego = Vehicle(0., scene.speed)
    previous_action, previous_speed = "maintain", None
    steps, poses, stations = [], [], []
    for tick in range(0, straight.POSES, straight.ACTION_STEPS):
        augmented, gate = scene.request(ego,tick,previous_action,previous_speed)
        base = night.without_brake_gap(augmented) if gate == "closing" else augmented
        request = augmented if arm == "c_curve" else base
        action, info = select(request, augmented, gate)
        action = action.value if isinstance(action, Action) else action
        need(action in ACCELS, "invalid model action")
        steps.append({"tick": tick, "gate": gate, "action": action, **info})
        previous_action, previous_speed = action, round(ego.speed_mps,2)
        for _ in range(straight.ACTION_STEPS):
            ego = ego.advance(ACCELS[action], straight.SPEED_CAP)
            poses.append(scene.route.local(ego.front_m))
            stations.append(ego.front_m)
    return {"poses": poses, "stations_m": stations, "decisions": steps}


def model_pair(scene, model, reset_seed):
    def select(request, augmented, gate):
        if gate == "closing":
            night.check_brake_gap_token_pair(model.model, augmented)
        else:
            night.no_brake_gap_truncation(model.model, request)
        action, probabilities = model.choose(request)
        return action, {"request_sha256": straight.digest(request), "probabilities": probabilities}

    pair = {}
    for arm in ARMS:
        reset_seed(SEED)
        pair[arm] = rollout(scene, select, arm)
    return pair
