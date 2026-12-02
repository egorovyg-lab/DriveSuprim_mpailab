"""Synthetic checks; no NuPlan API, Shapely, archive, cache files or GPU."""

from functools import lru_cache
from math import cos, sin
from pathlib import Path
from time import monotonic, process_time
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

from . import map_axis_coverage as coverage
from .map_axis import Edge, InitialEgo, derive_axis
from .route_geometry import GeometryError, Pose


class Patch:
    def __init__(self, lanes=None, links=None, seeds=("a",), reject=None):
        self.lanes = lanes if lanes is not None else {"a": ((-20., 0.), (15., 0.)), "b": ((15., 0.), (80., 0.))}
        self.edges = links if links is not None else {("a", True): (Edge("b"),), ("b", False): (Edge("a"),)}
        self.seeds, self.reject = seeds, reject
        self.touched = []

    def containing_lanes(self, origin):
        return self.seeds

    def baseline(self, key):
        return self.lanes.get(key)

    def links(self, key, forward):
        self.touched.append((key, forward))
        return self.edges.get((key, forward), ())

    def check_envelope(self, lanes, axis, offset, footprints):
        if self.reject:
            raise GeometryError(self.reject)
        self.envelope = lanes, axis, offset, footprints


EGO = InitialEgo(Pose(0., .25, .03), 5., -1., 3., 2.)


class MapAxisTests(TestCase):
    def test_map_factory_source_accepts_lru_cache_wrapper(self):
        def factory():
            self.fail("Provenance check must not invoke the factory")

        source = Path(__file__).resolve()
        self.assertEqual(coverage.map_factory_source(factory), source)
        self.assertEqual(coverage.map_factory_source(lru_cache()(factory)), source)

    def test_snapshot_reuses_exact_byte_gates_but_has_separate_evidence(self):
        root = Path("/synthetic/maps")
        args = Obj(mode=coverage.SNAPSHOT_MODE, map_root=root, map_version="fixture",
                   map_manifest=root / "manifest.json", map_manifest_sha256=coverage.SNAPSHOT_MANIFEST_SHA,
                   inventory=Path("/synthetic/inventory.json"), cache_root=Path("/synthetic/caches"),
                   revision="a" * 40, budget_seconds=5)

        def run():
            return coverage.run(args, monotonic(), process_time(), lambda _: None, lambda _: None)

        map_file = root / "map.gpkg"
        manifest = {"files": {"map.gpkg": "b" * 64}}
        with patch.object(coverage, "abs_dir", return_value=root), \
             patch.object(coverage, "pinned_json", return_value=manifest) as read, \
             patch.object(coverage, "map_metadata", return_value={"map.gpkg": map_file}), \
             patch.object(coverage, "file_sha", return_value="b" * 64) as fingerprint, \
             patch.object(coverage, "coverage", return_value={"scenes": 651, "drives": 32}) as evaluate:
            snapshot = run()
            self.assertEqual(snapshot["audit_id"], coverage.SNAPSHOT_AUDIT_ID)
            self.assertTrue(snapshot["map_bytes_verified"])
            self.assertFalse(snapshot["historical_map_bytes_verified"])
            self.assertFalse(snapshot["route_admission_artifact"])
            self.assertEqual((snapshot["scenes"], snapshot["drives"]), (651, 32))
            self.assertEqual(fingerprint.call_args_list[0].args[0], map_file)
            evaluate.assert_called_once()

            fingerprint.return_value = "c" * 64
            with self.assertRaisesRegex(coverage.GateError, "map file bytes differ"):
                run()
            evaluate.assert_called_once()

            args.map_manifest_sha256 = "d" * 64
            read.reset_mock()
            with self.assertRaisesRegex(coverage.GateError, "preregistered Astra manifest SHA"):
                run()
            read.assert_not_called()
            evaluate.assert_called_once()

            args.mode = "map-preflight"
            self.assertEqual(run()["status"], "metadata_only")
            args.mode = "coverage"
            fingerprint.return_value = "b" * 64
            regular = run()
            self.assertEqual(regular["audit_id"], coverage.AUDIT_ID)
            self.assertNotIn("map_evidence", regular)

    def test_map_only_chain_preserves_initial_pose_and_sweeps_footprint(self):
        patch = Patch()
        axis = derive_axis(EGO, patch)
        self.assertEqual(axis.path.local(0.), [0., 0., 0.])
        self.assertAlmostEqual(axis.path.local(.001)[0], .001, delta=1e-6)
        self.assertAlmostEqual(axis.path.local(.001)[1], 0., delta=1e-6)
        self.assertEqual(patch.envelope[0], ("a", "b"))
        self.assertEqual(patch.touched, [("a", True), ("b", False)])
        self.assertGreater(len(patch.envelope[3]), 300)
        self.assertTrue(all(len(box) == 4 for box in patch.envelope[3]))

    def test_curved_lane_and_fork_beyond_the_horizon(self):
        radius = 55.
        path = tuple((radius*sin(s/radius), radius*(1-cos(s/radius))) for s in range(-16, 82, 2))
        patch = Patch(lanes={"a": path}, links={("a", True): (Edge("b"), Edge("c"))})
        axis = derive_axis(InitialEgo(Pose(0., 0., 0.), 5., -1., 3., 2.), patch)
        x, y, yaw = axis.path.local(20.)
        self.assertAlmostEqual(x, radius*sin(20/radius), delta=.03)
        self.assertAlmostEqual(y, radius*(1-cos(20/radius)), delta=.03)
        self.assertAlmostEqual(yaw, 20/radius, delta=.014)
        self.assertEqual(patch.touched, [])

    def test_ambiguous_incomplete_and_invalid_static_inputs_are_rejected(self):
        for patch, why in (
            (Patch(seeds=()), "no_containing_lane"),
            (Patch(seeds=("a", "x"), lanes={"a": ((-20., 0.), (80., 0.)), "x": ((-20., .3), (80., .3))}),
             "ambiguous_start_lane"),
            (Patch(seeds=("a", "x"), lanes={"a": ((-20., 0.), (80., 0.)), "x": ((80., .3), (-20., .3))}),
             "ambiguous_start_lane"),
            (Patch(links={("a", True): (Edge("b"), Edge("c"))}), "ambiguous_continuation"),
            (Patch(links={("a", True): (Edge("b", connector=True),)}), "connector_continuation"),
            (Patch(links={("a", True): (Edge("a"),)}), "lane_loop"),
            (Patch(links={}), "missing_continuation"),
            (Patch(lanes={"a": ((80., 0.), (-20., 0.))}), "no_aligned_lane"),
            (Patch(lanes={"a": ((-20., 0.), (15., 0.)), "b": ((16., 0.), (80., 0.))}), "lane_join_gap"),
            (Patch(reject="static_intersection_overlap"), "static_intersection_overlap"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(GeometryError, why):
                derive_axis(EGO, patch)

    def test_cache_adapter_does_not_read_oracle_fields(self):
        class InitialOnly:
            token, log_name = "test-token", "test-log"
            map_parameters = Obj(map_name="toy", map_version="v", map_root="/historical-maps")
            ego_state = Obj(rear_axle=Obj(x=0., y=.25, heading=.03), dynamic_car_state=Obj(speed=5.),
                            car_footprint=Obj(vehicle_parameters=Obj(length=4., width=2., rear_axle_to_center=1.)))

            def __getattr__(self, attr):
                raise AssertionError(f"Unexpected access to cache field {attr}")

        pins = {"map_names": ["toy"], "map_version": "v", "cache_producer_root": "/historical-maps"}
        starter, map_name = coverage.cache_initial(InitialOnly(), "test-log", "test-token", pins)
        self.assertEqual((starter, map_name), (EGO, "toy"))
        with self.assertRaisesRegex(coverage.GateError, "map metadata mismatch"):
            coverage.cache_initial(InitialOnly(), "test-log", "test-token", {**pins, "map_version": "wrong"})

    def test_inventory_ignores_old_geometry_labels_and_counts_all_drives(self):
        class MembershipRow(dict):
            def __getitem__(self, key):
                if key not in {"token", "session_id", "cache_sha256"}:
                    raise AssertionError("Old selection label was read")
                return super().__getitem__(key)

        rows = [MembershipRow(token=f"{i:016x}", session_id=f"drive-{i%32}", cache_sha256="f"*64)
                for i in range(651)]
        doc = dict(experiment="drex-train651-route-ac-v1", split="archived TRAIN; diagnostic",
                   source_sha256=coverage.ANCHOR, records=rows)
        universe = coverage.membership(doc)
        done = []
        result = coverage.aggregate(universe, lambda t, b: "geometry_candidate" if int(t, 16) < 33 else "rejected",
                                    lambda: None, done.append)
        self.assertEqual((result["scenes"], result["drives"], done[-1]), (651, 32, 651))
        self.assertEqual(result["outcomes"]["geometry_candidate"], {"scenes": 33, "drives": 32})
        with self.assertRaisesRegex(coverage.GateError, "invalid inventory"):
            coverage.membership({**doc, "records": rows[:-1] + [rows[0]]})
