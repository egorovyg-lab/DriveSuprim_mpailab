"""Pure synthetic cross-traffic contract; no map extraction or collision claim.

Inputs are plain JSON-shaped Python values. All poses share one local Cartesian
frame: metres, seconds, and yaw in radians counterclockwise from +x. Positions
are box centres; length follows yaw. Proposal index i is t=i/10 s, including
t=0 and t=4. Actor state is t=0 only, or null if unavailable. The caller must
declare whether the fixture's actor coverage is complete; the schema cannot
verify that declaration or the lineage of values inside allowlisted fields.

The test uses enclosing axis-aligned boxes against a declared axis-aligned
zone, including touching boundaries. It checks samples, not swept motion.
Same-tick zone occupation is a conservative screening flag, not contact;
different ticks do not trigger it (no temporal margin). Constant velocity and
fixed yaw have unquantified uncertainty. No physical safety is inferred.
"""

from __future__ import annotations

import math
import re
from typing import Literal, TypedDict

_TICKS_PER_SECOND = 10
TICK_COUNT = 4 * _TICKS_PER_SECOND + 1
STEP_S = 1 / _TICKS_PER_SECOND
HORIZON_S = (TICK_COUNT - 1) / _TICKS_PER_SECOND
# Keep geometry arithmetic finite for this explicitly local toy contract.
LOCAL_LIMIT = 1_000_000.0  # metres or metres/second
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

Pose = tuple[float, float, float]
Bounds = tuple[float, float, float, float]


class Zone(TypedDict):
    min_x_m: float
    min_y_m: float
    max_x_m: float
    max_y_m: float


class ActorInteraction(TypedDict):
    actor_id: str
    actor_zone_ticks: list[int] | None
    shared_zone_ticks: list[int] | None
    relation: Literal["unknown", "shared_ticks", "different_ticks", "no_shared_zone"]
    forecast_uncertainty: Literal["unavailable", "unquantified_constant_velocity"]


class CandidateInteraction(TypedDict):
    option_id: str
    ego_zone_ticks: list[int]
    endpoint_displacement_m: float
    interactions: list[ActorInteraction]


class InteractionCard(TypedDict):
    schema: Literal["cross-traffic-v0"]
    baseline_id: str
    timestep_s: float
    horizon_s: float
    conflict_zone: Zone
    actor_coverage_complete: bool
    candidates: list[CandidateInteraction]


def _object(value: object, path: str, *keys: str) -> dict:
    if type(value) is not dict or any(type(key) is not str for key in value) or set(value) != set(keys):
        raise ValueError(f"{path}: expected exactly {', '.join(keys)}")
    return value


def _array(value: object, path: str) -> list:
    if type(value) is not list:
        raise ValueError(f"{path}: expected a list")
    return value


def _identifier(value: object, path: str) -> str:
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError(f"{path}: invalid identifier")
    return value


def _number(value: object, path: str, limit: float = LOCAL_LIMIT) -> float:
    if type(value) not in (int, float) or not -limit <= value <= limit:
        raise ValueError(f"{path}: expected a finite number within ±{limit}")
    return float(value)


def _pose(value: object, path: str) -> Pose:
    obj = _object(value, path, "x_m", "y_m", "yaw_rad")
    return (
        _number(obj["x_m"], f"{path}.x_m"),
        _number(obj["y_m"], f"{path}.y_m"),
        _number(obj["yaw_rad"], f"{path}.yaw_rad", math.pi),
    )


def _box(value: object, path: str) -> tuple[float, float]:
    obj = _object(value, path, "length_m", "width_m")
    length = _number(obj["length_m"], f"{path}.length_m")
    width = _number(obj["width_m"], f"{path}.width_m")
    if min(length, width) <= 0:
        raise ValueError(f"{path}: box dimensions must be positive")
    return length, width


def _zone_ticks(poses: list[Pose], box: tuple[float, float], bounds: Bounds) -> list[int]:
    length, width = box
    xmin, ymin, xmax, ymax = bounds
    ticks = []
    for i, (x, y, yaw) in enumerate(poses):
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        dx = (length * c + width * s) / 2
        dy = (length * s + width * c) / 2
        if x + dx >= xmin and x - dx <= xmax and y + dy >= ymin and y - dy <= ymax:
            ticks.append(i)
    return ticks


def _interaction(actor_id: str, ticks: list[int] | None, ego_ticks: list[int]) -> ActorInteraction:
    if ticks is None:
        return {
            "actor_id": actor_id, "actor_zone_ticks": None, "shared_zone_ticks": None,
            "relation": "unknown", "forecast_uncertainty": "unavailable",
        }
    shared = sorted(set(ego_ticks).intersection(ticks))
    relation: Literal["shared_ticks", "different_ticks", "no_shared_zone"]
    if shared:
        relation = "shared_ticks"
    elif ego_ticks and ticks:
        relation = "different_ticks"
    else:
        relation = "no_shared_zone"
    return {
        "actor_id": actor_id, "actor_zone_ticks": list(ticks), "shared_zone_ticks": shared,
        "relation": relation, "forecast_uncertainty": "unquantified_constant_velocity",
    }


def build_interaction_card(payload: object) -> InteractionCard:
    """Validate a fixture and build the canonical shared card, or raise ValueError.

    Candidate entries contain option_id and proposed_poses (41 samples with
    identical t=0 poses across options). Actor entries contain actor_id and
    state_t0, which is null or a pose, box, and Cartesian vx_mps/vy_mps.
    """
    root = _object(
        payload, "input", "baseline_id", "conflict_zone", "ego_box",
        "actor_coverage_complete", "actors", "candidates",
    )
    baseline_id = _identifier(root["baseline_id"], "baseline_id")
    complete = root["actor_coverage_complete"]
    if type(complete) is not bool:
        raise ValueError("actor_coverage_complete: expected a boolean")
    z = _object(root["conflict_zone"], "conflict_zone", "min_x_m", "min_y_m", "max_x_m", "max_y_m")
    xmin = _number(z["min_x_m"], "conflict_zone.min_x_m")
    ymin = _number(z["min_y_m"], "conflict_zone.min_y_m")
    xmax = _number(z["max_x_m"], "conflict_zone.max_x_m")
    ymax = _number(z["max_y_m"], "conflict_zone.max_y_m")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("conflict_zone: bounds must be strictly increasing")
    bounds = (xmin, ymin, xmax, ymax)
    ego_box = _box(root["ego_box"], "ego_box")

    actors: dict[str, list[int] | None] = {}
    for i, entry in enumerate(_array(root["actors"], "actors")):
        path = f"actors[{i}]"
        obj = _object(entry, path, "actor_id", "state_t0")
        actor_id = _identifier(obj["actor_id"], f"{path}.actor_id")
        if actor_id in actors:
            raise ValueError(f"{path}.actor_id: duplicate identifier")
        state = obj["state_t0"]
        if state is None:
            actors[actor_id] = None
            continue
        path += ".state_t0"
        state = _object(state, path, "pose", "box", "vx_mps", "vy_mps")
        x, y, yaw = _pose(state["pose"], f"{path}.pose")
        box = _box(state["box"], f"{path}.box")
        vx = _number(state["vx_mps"], f"{path}.vx_mps")
        vy = _number(state["vy_mps"], f"{path}.vy_mps")
        forecast = [
            (x + vx * (tick / _TICKS_PER_SECOND), y + vy * (tick / _TICKS_PER_SECOND), yaw)
            for tick in range(TICK_COUNT)
        ]
        actors[actor_id] = _zone_ticks(forecast, box, bounds)

    candidates: dict[str, CandidateInteraction] = {}
    start: Pose | None = None
    for i, entry in enumerate(_array(root["candidates"], "candidates")):
        path = f"candidates[{i}]"
        obj = _object(entry, path, "option_id", "proposed_poses")
        option_id = _identifier(obj["option_id"], f"{path}.option_id")
        if option_id in candidates:
            raise ValueError(f"{path}.option_id: duplicate identifier")
        raw = _array(obj["proposed_poses"], f"{path}.proposed_poses")
        if len(raw) != TICK_COUNT:
            raise ValueError(f"{path}.proposed_poses: expected {TICK_COUNT} samples")
        poses = [_pose(pose, f"{path}.proposed_poses[{tick}]") for tick, pose in enumerate(raw)]
        if start is not None and poses[0] != start:
            raise ValueError(f"{path}.proposed_poses[0]: candidates must share the same t=0 pose")
        start = poses[0]
        ticks = _zone_ticks(poses, ego_box, bounds)
        candidates[option_id] = {
            "option_id": option_id,
            "ego_zone_ticks": ticks,
            "endpoint_displacement_m": math.hypot(poses[-1][0] - start[0], poses[-1][1] - start[1]),
            "interactions": [_interaction(actor_id, actors[actor_id], ticks) for actor_id in sorted(actors)],
        }
    if baseline_id not in candidates:
        raise ValueError("baseline_id: must identify a supplied candidate")
    return {
        "schema": "cross-traffic-v0",
        "baseline_id": baseline_id,
        "timestep_s": STEP_S,
        "horizon_s": HORIZON_S,
        "conflict_zone": {"min_x_m": xmin, "min_y_m": ymin, "max_x_m": xmax, "max_y_m": ymax},
        "actor_coverage_complete": complete,
        "candidates": [candidates[option_id] for option_id in sorted(candidates)],
    }


def select_candidate(card: InteractionCard) -> str | None:
    """Use the unmodified shared card from build_interaction_card, or abstain.

    Incomplete coverage, unknown tracks, and shared ticks are ineligible.
    Rank the rest by decreasing endpoint displacement (not route progress),
    then increasing ASCII option ID. The baseline has no eligibility bypass.
    """
    if not card["actor_coverage_complete"]:
        return None
    eligible = (
        option for option in card["candidates"]
        if all(pair["relation"] in ("different_ticks", "no_shared_zone")
               for pair in option["interactions"])
    )
    winner = min(eligible, key=lambda o: (-o["endpoint_displacement_m"], o["option_id"]), default=None)
    return None if winner is None else winner["option_id"]
