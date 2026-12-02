"""Synthetic-only tests through the real A/C scene and bounded axis geometry."""

from math import cos, isfinite, sin
from unittest import TestCase
from unittest.mock import patch as mock

from . import route_ac
from .map_axis import Edge, InitialEgo, derive_axis
from .map_axis_forecast import derive_forecast_axis
from .route_geometry import GeometryError, Pose, corners
from .test_map_axis import Patch


def scene(ego, axis):
    p = ego.origin
    return route_ac.Scene({"origin": [p.x, p.y, p.yaw], "axis": [list(k) for k in axis.knots],
                           "speed_mps": ego.speed, "ego": [ego.rear, ego.front, ego.width],
                           "actors": []})


def straight_patch():
    return Patch(lanes={"a": ((-20., 0.), (90., 0.))})


class ForecastAxisTests(TestCase):
    def test_exact_ac_reach_and_terminal_footprint_with_speed_cap(self):
        for speed, rear, front, width in ((.5, -1., 3., 2.), (5., -1., 3., 2.), (10., -5., 8., 4.)):
            with self.subTest(speed=speed):
                ego = InitialEgo(Pose(0., 0., 0.), speed, rear, front, width)
                patch = straight_patch()
                axis = derive_forecast_axis(ego, patch)
                ac = scene(ego, axis)
                self.assertEqual(ac.reach, axis.reach)
                self.assertEqual(axis.path.local(0.), [0., 0., 0.])
                self.assertAlmostEqual(ac.route.pose(ac.reach).x, axis.reach, places=8)
                offset = patch.envelope[2]
                self.assertIsInstance(offset, tuple)
                for xy in offset:
                    self.assertIsInstance(xy, tuple)
                    self.assertEqual(len(xy), 2)
                    self.assertTrue(all(isfinite(value) for value in xy))
                self.assertAlmostEqual(offset[-1][0], axis.reach+front, places=8)
                self.assertAlmostEqual(max(x for x, _ in patch.envelope[3][-1]), axis.reach+front, places=8)
                if speed == 10.:
                    self.assertAlmostEqual(axis.reach, 55.)
                    self.assertGreater(len(axis.knots), 61)  # Covers a legitimate >60 m axis.

    def test_legacy_axis_is_not_silently_extended(self):
        ego = InitialEgo(Pose(0., 0., 0.), 5., -1., 3., 2.)
        old_axis = derive_axis(ego, straight_patch())
        with self.assertRaisesRegex(GeometryError, "^insufficient_route$"):
            scene(ego, old_axis)
        new_axis = derive_forecast_axis(ego, straight_patch())
        self.assertGreater(new_axis.reach, old_axis.reach)
        scene(ego, new_axis)

    def test_only_unique_reciprocal_continuation_can_supply_extra_distance(self):
        ego = InitialEgo(Pose(0., 0., 0.), 5., -1., 3., 2.)
        lanes = {"a": ((-20., 0.), (42., 0.)), "b": ((42., 0.), (90., 0.))}
        for edges, reason in (
            ({}, "missing_continuation"),
            ({("a", True): (Edge("b"), Edge("c"))}, "ambiguous_continuation"),
            ({("a", True): (Edge("b", True),)}, "connector_continuation"),
            ({("a", True): (Edge("b"),), ("b", False): (Edge("c"),)}, "nonreciprocal_continuation"),
        ):
            with self.subTest(reason=reason):
                patch = Patch(lanes=lanes, links=edges)
                derive_axis(ego, patch)
                self.assertEqual(patch.touched, [])
                with self.assertRaisesRegex(GeometryError, f"^{reason}$"):
                    derive_forecast_axis(ego, patch)
        patch = Patch(lanes=lanes, links={("a", True): (Edge("b"),), ("b", False): (Edge("a"),)})
        scene(ego, derive_forecast_axis(ego, patch))
        self.assertEqual(patch.touched, [("a", True), ("b", False)])
        self.assertEqual(patch.envelope[0], ("a", "b"))

    def test_curved_axis_keeps_pose_and_certifies_swept_footprint(self):
        radius = 55.
        # Put the offset ego at a segment interior, not at a sampled vertex
        # where the unchanged static projection can report two near ties.
        center = tuple((radius*sin(s/radius), radius*(1-cos(s/radius))) for s in range(-19, 82, 2))
        ego = InitialEgo(Pose(0., .25, .03), 5., -1., 3., 2.)
        patch = Patch(lanes={"a": center}, links={("a", True): (Edge("b"), Edge("c"))})
        axis = derive_forecast_axis(ego, patch)
        self.assertEqual(axis.path.local(0.), [0., 0., 0.])
        self.assertGreater(axis.path.pose(axis.reach).yaw, .5)
        p = axis.path.pose(axis.reach)
        a, b, c, d = corners(p.x, p.y, p.yaw, ego.rear, ego.front, ego.width/2)
        self.assertEqual(patch.envelope[3][-1], (a, b, d, c))
        self.assertEqual(patch.touched, [])  # The fork is outside the required support.
        scene(ego, axis)
        with self.assertRaisesRegex(GeometryError, "^outside_static_envelope$"):
            derive_forecast_axis(ego, Patch(lanes={"a": center}, reject="outside_static_envelope"))

    def test_changed_ac_horizon_is_not_a_candidate_rejection(self):
        ego = InitialEgo(Pose(0., 0., 0.), 5., -1., 3., 2.)
        with mock.object(route_ac, "LAST_TICK", 54), self.assertRaisesRegex(RuntimeError, "55-tick"):
            derive_forecast_axis(ego, straight_patch())
