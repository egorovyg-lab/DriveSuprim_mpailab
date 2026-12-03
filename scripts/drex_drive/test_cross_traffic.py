import math
import unittest
from copy import deepcopy

from .cross_traffic import build_interaction_card, select_candidate


def _pose(x=0.0, y=0.0, yaw=0.0):
    return {"x_m": x, "y_m": y, "yaw_rad": yaw}


def _option(option_id, dx):
    return {
        "option_id": option_id,
        "proposed_poses": [_pose(-4 + dx * i / 40) for i in range(41)],
    }


def _fixture():
    return {
        "baseline_id": "fast",
        "conflict_zone": {"min_x_m": -0.5, "min_y_m": -0.5, "max_x_m": 0.5, "max_y_m": 0.5},
        "ego_box": {"length_m": 0.4, "width_m": 0.4},
        "actor_coverage_complete": True,
        "actors": [{
            "actor_id": "cross",
            "state_t0": {
                "pose": _pose(0, -4, math.pi / 2),
                "box": {"length_m": 0.4, "width_m": 0.4},
                "vx_mps": 0,
                "vy_mps": 2,
            },
        }],
        "candidates": [_option("fast", 8), _option("delayed", 16 / 3)],
    }


class CrossTrafficTests(unittest.TestCase):
    def test_same_zone_at_different_ticks_is_not_simultaneous(self):
        card = build_interaction_card(_fixture())
        self.assertEqual((card["schema"], card["baseline_id"]), ("cross-traffic-v0", "fast"))
        self.assertEqual((card["timestep_s"], card["horizon_s"]), (0.1, 4.0))
        delayed, fast = card["candidates"]
        self.assertEqual(delayed["ego_zone_ticks"], list(range(25, 36)))
        self.assertEqual(fast["ego_zone_ticks"], list(range(17, 24)))
        self.assertEqual(delayed["interactions"], [{
            "actor_id": "cross",
            "actor_zone_ticks": list(range(17, 24)),
            "shared_zone_ticks": [],
            "relation": "different_ticks",
            "forecast_uncertainty": "unquantified_constant_velocity",
        }])
        self.assertEqual(fast["interactions"][0]["relation"], "shared_ticks")
        self.assertEqual(fast["interactions"][0]["shared_zone_ticks"], list(range(17, 24)))
        self.assertGreater(fast["endpoint_displacement_m"], delayed["endpoint_displacement_m"])
        self.assertEqual(select_candidate(card), "delayed")

    def test_second_spatial_axis_can_exclude_same_time_crossing(self):
        payload = _fixture()
        payload["actors"][0]["state_t0"]["pose"]["x_m"] = 3
        card = build_interaction_card(payload)
        pair = card["candidates"][1]["interactions"][0]
        self.assertEqual(pair["actor_zone_ticks"], [])
        self.assertEqual(pair["shared_zone_ticks"], [])
        self.assertEqual(pair["relation"], "no_shared_zone")
        self.assertEqual(select_candidate(card), "fast")

    def test_rotated_box_touches_zone_on_tick_zero_and_endpoint_is_sampled(self):
        payload = _fixture()
        # A long box along +y touches y=-0.5 at t=0 while its centre is outside.
        state = payload["actors"][0]["state_t0"]
        state.update(pose=_pose(0, -1.5, math.pi / 2), box={"length_m": 2, "width_m": 0.25}, vy_mps=-1)
        payload["candidates"] = [_option("fast", 3.5)]
        card = build_interaction_card(payload)
        option = card["candidates"][0]
        self.assertEqual(option["interactions"][0]["actor_zone_ticks"], [0])
        self.assertIn(40, option["ego_zone_ticks"])
        self.assertEqual(select_candidate(card), "fast")

    def test_order_does_not_change_card_and_tie_uses_id_not_baseline(self):
        payload = _fixture()
        payload["actors"][0]["state_t0"]["pose"]["x_m"] = 3
        actor = deepcopy(payload["actors"][0])
        actor["actor_id"] = "around"
        payload["actors"].append(actor)
        payload["candidates"].append(_option("alpha", 8))
        original = deepcopy(payload)
        first = build_interaction_card(payload)
        self.assertEqual(payload, original)
        payload["actors"].reverse()
        payload["candidates"].reverse()
        second = build_interaction_card(payload)
        self.assertEqual(first, second)
        self.assertEqual([p["actor_id"] for p in first["candidates"][0]["interactions"]], ["around", "cross"])
        before_selection = deepcopy(first)
        self.assertEqual(select_candidate(first), "alpha")
        self.assertEqual(first, before_selection)

    def test_baseline_fallback_only_if_eligible_and_abstention_otherwise(self):
        payload = _fixture()
        payload["baseline_id"] = "delayed"
        self.assertEqual(select_candidate(build_interaction_card(payload)), "delayed")
        payload["baseline_id"] = "fast"
        payload["candidates"].pop()
        self.assertIsNone(select_candidate(build_interaction_card(payload)))

    def test_unknown_track_or_incomplete_coverage_is_not_empty_clear(self):
        payload = _fixture()
        payload["actors"][0]["state_t0"] = None
        card = build_interaction_card(payload)
        self.assertEqual(card["candidates"][0]["interactions"], [{
            "actor_id": "cross",
            "actor_zone_ticks": None,
            "shared_zone_ticks": None,
            "relation": "unknown",
            "forecast_uncertainty": "unavailable",
        }])
        self.assertIsNone(select_candidate(card))
        payload["actors"] = []
        payload["actor_coverage_complete"] = False
        self.assertIsNone(select_candidate(build_interaction_card(payload)))
        payload["actor_coverage_complete"] = True
        self.assertEqual(select_candidate(build_interaction_card(payload)), "fast")

    def test_leakage_fields_rejected_at_each_nested_level(self):
        for path, key in (
            ((), "recorded_future"),
            (("conflict_zone",), "pdm"),
            (("ego_box",), "score"),
            (("actors", 0), "future_tracks"),
            (("actors", 0, "state_t0"), "timestamp"),
            (("actors", 0, "state_t0", "pose"), "next_pose"),
            (("actors", 0, "state_t0", "box"), "scorer"),
            (("candidates", 0), "score"),
            (("candidates", 0, "proposed_poses", 5), "recorded_future_pose"),
        ):
            with self.subTest(path=path, key=key):
                payload = _fixture()
                target = payload
                for part in path:
                    target = target[part]
                target[key] = None  # reject even if the extra field has no data
                with self.assertRaisesRegex(ValueError, "expected exactly"):
                    build_interaction_card(payload)

    def test_malformed_candidates_ids_and_geometry_fail_closed(self):
        for path, value, error in (
            (("baseline_id",), "not-an-option", "baseline_id: must identify"),
            (("baseline_id",), "bad id", "baseline_id: invalid identifier"),
            (("candidates",), [], "baseline_id: must identify"),
            (("candidates", 0, "option_id"), "delayed", "duplicate identifier"),
            (("actors", 0, "actor_id"), "", "invalid identifier"),
            (("actors",), _fixture()["actors"] * 2, "duplicate identifier"),
            (("candidates", 0, "proposed_poses"), [_pose()] * 40, "expected 41 samples"),
            (("candidates", 0, "proposed_poses", 1), [1, 2, 0], "expected exactly"),
            (("candidates", 0, "proposed_poses", 0, "x_m"), -3, "same t=0 pose"),
            (("candidates", 0, "proposed_poses", 4, "yaw_rad"), 4, "finite number"),
            (("candidates", 0, "proposed_poses", 4, "x_m"), math.nan, "finite number"),
            (("actors", 0, "state_t0", "vy_mps"), math.inf, "finite number"),
            (("ego_box", "width_m"), True, "finite number"),
            (("ego_box", "width_m"), 0, "dimensions must be positive"),
            (("conflict_zone", "max_x_m"), -0.5, "bounds must be strictly increasing"),
            (("actor_coverage_complete",), 1, "expected a boolean"),
        ):
            with self.subTest(path=path, error=error):
                payload = _fixture()
                target = payload
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    build_interaction_card(payload)
