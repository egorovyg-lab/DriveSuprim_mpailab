from collections import Counter
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import curve_coverage as audit


LAYERS = Obj(INTERSECTION="i", ROADBLOCK="r", DRIVABLE_AREA="d", CARPARK_AREA="p")


def fixture(*, ego_x=0.0, yaw=0.0, intersection=False, outside=False, invalid=False):
    def interpolate(station, *, as_array):
        angle = station / 20
        result = np.column_stack((20 * np.sin(angle), 20 * (1 - np.cos(angle)), angle))
        if invalid:
            result[-1, 1] = np.nan
        return result

    def membership(points):
        # One intersection layer and one drivable layer; test the sampled footprint.
        assert points.shape == (41, 4, 2)
        np.testing.assert_allclose(points[0], [[-1, -1], [-1, 1], [3, -1], [3, 1]])
        assert points[-1, 3, 1] > 5  # The footprint follows the curve.
        result = np.zeros((2, 41, 4), dtype=bool)
        result[0, 20, 2] = intersection
        result[1] = True
        result[1, 15, 0] = not outside
        return result

    return Obj(ego_state=Obj(rear_axle=Obj(x=ego_x, y=0.0, heading=yaw),
                             dynamic_car_state=Obj(speed=5.0),
                             car_footprint=Obj(vehicle_parameters=Obj(rear_axle_to_center=1.0, length=4.0, width=2.0))),
               centerline=Obj(project=lambda point: 0.0, interpolate=interpolate),
               drivable_area_map=Obj(points_in_polygons=membership,
                                     get_indices_of_map_type=lambda kinds: [0] if kinds == ["i"] else [1]))


class CurveCoverageTests(TestCase):
    def test_geometry(self):
        for settings, expected in (
            ({}, "geometry_candidate"), ({"ego_x": 1.0}, "initial_pose_misaligned"),
            ({"yaw": 0.2}, "initial_pose_misaligned"), ({"intersection": True}, "route_envelope_intersection"),
            ({"outside": True}, "outside_route_envelope"), ({"invalid": True}, "invalid_centerline"),
        ):
            with self.subTest(settings=settings):
                self.assertEqual(audit.screen_curve(fixture(**settings), lambda *xy: xy, LAYERS), expected)

    def test_full_inventory_and_historical_gate(self):
        rows = [{"token": t, "session_id": t % (14 if t < 23 else 32)} for t in range(651)]
        labels = list(Counter(audit.EXPECTED).elements())
        caches = {t: Obj(log_name="log", reason=None if t < 23 else labels[t - 23]) for t in range(651)}
        look = lambda block: ({r["token"]: {"log_name": "log"} for r in block}, caches)
        with patch.object(audit.straight, "load_cache", side_effect=lambda value: value), \
             patch.object(audit.straight, "straight_observation", side_effect=lambda cache: (None, cache.reason)):
            out = audit.inventory(rows, look, lambda cache: "geometry_candidate", lambda: None)
            self.assertEqual(out["curve_screen"], {"geometry_candidate": 339})
            self.assertEqual(out["geometry_candidate_new_drives"], 18)
            caches[0].reason = "different"
            with self.assertRaisesRegex(RuntimeError, "counts differ"):
                audit.inventory(rows, look, lambda cache: "geometry_candidate", lambda: None)

    def test_stop_before_cache_when_budget_gate_fails(self):
        rows = [{"token": t, "session_id": t % 32} for t in range(651)]
        with self.assertRaisesRegex(RuntimeError, "budget"):
            audit.inventory(rows, lambda block: self.fail("no cache should be opened"), None,
                            lambda: (_ for _ in ()).throw(RuntimeError("budget")))
