"""Synthetic integration checks; no Astra datasets or runtime dependencies."""

from enum import Enum
from pathlib import Path
import sys
from time import monotonic, process_time
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, call, patch

from . import map_axis_forecast as forecast, map_axis_forecast_audit as audit
from .map_axis_forecast_audit import admission, coverage
from .test_map_axis_admission import InitialOnly, MANIFEST, actor, candidate


def fixture_args():
    return Obj(mode=coverage.SNAPSHOT_MODE, map_root=Path("/fixture/maps"), map_version=admission.MAP_VERSION,
               map_manifest=Path("/fixture/manifest.json"), map_manifest_sha256=coverage.SNAPSHOT_MANIFEST_SHA,
               coverage_report=Path("/fixture/prior.json"), inventory=Path("/fixture/inventory.json"),
               cache_root=Path("/cache"), revision="a"*40, budget_seconds=5)


def ignore(_):
    pass


class CoverageProfileTests(TestCase):
    def test_radius_reaches_map_api_and_legacy_does_not_override(self):
        layer = Enum("Layer", "LANE LANE_CONNECTOR INTERSECTION ROADBLOCK")
        modules = {
            "nuplan.common.actor_state.state_representation": Obj(Point2D=lambda x, y: (x, y)),
            "nuplan.common.maps.maps_datatypes": Obj(SemanticMapLayer=layer),
            "nuplan.common.maps.nuplan_map.lane": Obj(NuPlanLane=object),
            "nuplan.common.maps.nuplan_map.lane_connector": Obj(NuPlanLaneConnector=object),
            "shapely.geometry": Obj(Point=lambda x, y: (x, y)),
            "shapely.ops": Obj(unary_union=tuple),
        }
        api = Obj(get_proximal_map_objects=Mock(return_value={k: [] for k in layer}))
        ego = candidate().ego
        with patch.dict(sys.modules, modules), \
             patch.object(coverage, "NuPlanPatch", wraps=coverage.NuPlanPatch) as adapter, \
             patch.object(coverage, "derive_axis") as legacy, \
             patch.object(forecast, "derive_forecast_axis") as extended:
            self.assertIs(coverage._static_axis(ego, api, None), legacy.return_value)
            self.assertIs(coverage._static_axis(ego, api, audit.PROFILE), extended.return_value)
        self.assertEqual(adapter.call_args_list, [call(api, ego.origin), call(api, ego.origin, radius=70.)])
        self.assertEqual(api.get_proximal_map_objects.call_args_list,
                         [call((0., 0.), 60., list(layer)), call((0., 0.), 70., list(layer))])

    def test_shared_runner_keeps_profile_separate_and_checks_map_bytes(self):
        args = fixture_args()
        map_file = args.map_root / "map.gpkg"
        manifest = {"files": {"map.gpkg": "b"*64}}

        def run(**kwargs):
            return coverage.run(args, monotonic(), process_time(), ignore, ignore, **kwargs)

        with patch.object(coverage, "abs_dir", return_value=args.map_root), \
             patch.object(coverage, "pinned_json", return_value=manifest), \
             patch.object(coverage, "map_metadata", return_value={"map.gpkg": map_file}), \
             patch.object(coverage, "file_sha", return_value="b"*64) as fingerprint, \
             patch.object(coverage, "coverage", return_value={}) as screen:
            v1 = run()
            self.assertEqual(v1["audit_id"], coverage.SNAPSHOT_AUDIT_ID)
            self.assertNotIn("map_query_radius_m", v1)
            self.assertEqual(screen.call_args.kwargs, {})

            hooks = dict(profile=audit.PROFILE, on_candidate=ignore, expected_runtime={"python": "fixture"})
            v2 = run(**hooks)
            self.assertEqual(screen.call_args.kwargs, hooks)
            self.assertEqual(v2["audit_id"], forecast.FORECAST_AXIS_ID)
            self.assertEqual(v2["map_query_radius_m"], 70.)

            screen.reset_mock()
            fingerprint.return_value = "c"*64
            with self.assertRaisesRegex(coverage.GateError, "pinned map file bytes differ"):
                run(**hooks)
            with self.assertRaisesRegex(coverage.GateError, "requires pinned snapshot"):
                run(profile=audit.PROFILE)
            screen.assert_not_called()


class ForecastAuditTests(TestCase):
    def setUp(self):
        self.args = fixture_args()
        self.written = {}
        self.prior = {"runtime": {"python": "3.9.23"}, "map_names_seen_count": 4,
                      "revision": admission.PRIOR_REVISION}
        self.screened = {**admission.PRIOR_IDENTITY, **audit.DENOMINATORS,
                         **{k: self.prior[k] for k in ("runtime", "map_names_seen_count")},
                         "audit_id": forecast.FORECAST_AXIS_ID, "revision": self.args.revision,
                         "geometry_profile": "forecast55", "map_query_radius_m": 70., "code_sha256": {}}
        self.rows = []

    def record(self, name, doc):
        self.assertNotIn(name, self.written)
        self.written[name] = doc
        return admission.digest(doc)

    def screen(self, *_, on_candidate, expected_runtime, profile):
        self.assertEqual(expected_runtime, self.prior["runtime"])
        self.assertIs(profile, audit.PROFILE)
        self.assertFalse(self.written)
        for row in reversed(self.rows):
            on_candidate(row)
        selected = admission.totals({row.token: row.binding.session for row in self.rows})
        outcomes = {"connector_continuation": {"scenes": 651-len(self.rows), "drives": 32}}
        if self.rows:
            outcomes["geometry_candidate"] = selected
        return {**self.screened, "outcomes": outcomes}

    def run_audit(self):
        return audit.audit(self.args, monotonic(), process_time(), self.record, ignore, ignore)

    def stub_inputs(self):
        for change in (
            patch.object(admission, "prior_receipt", return_value=self.prior),
            patch.object(admission, "code_pins", return_value={}),
            patch.object(coverage, "run", side_effect=self.screen),
            patch.object(coverage, "pinned_json", return_value=MANIFEST),
            patch.object(coverage, "membership", return_value={r.token: r.binding for r in self.rows}),
            patch.object(coverage, "abs_dir", return_value=Path("/cache")),
        ):
            change.start()
            self.addCleanup(change.stop)

    def test_actual_evaluator_uses_frozen_knots_and_groups_rejections(self):
        self.rows = [candidate(0, end=42), candidate(1), candidate(22)]
        self.stub_inputs()
        observed = []

        def read_candidate(*_):
            expected = self.rows[len(observed)]
            self.assertEqual(list(self.written), ["cohort.json"])
            records = self.written["cohort.json"]["records"]
            self.assertEqual([r["token"] for r in records], [r.token for r in self.rows])
            self.assertEqual(records[len(observed)]["geometry_sha256"],
                             admission.digest({"map_name": expected.map_name, **admission.geometry_payload(expected)}))
            observed.append(expected.token)
            cache = InitialOnly([actor("VEHICLE")] if expected is self.rows[-1] else [actor()])
            cache.token = expected.token
            return cache

        with patch.object(coverage, "verified_cache", side_effect=read_candidate):
            report = self.run_audit()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["geometry"], {"scenes": 3, "drives": 2})
        self.assertEqual(report["eligible"], {"scenes": 1, "drives": 1})
        self.assertEqual(report["rejected"], {"scenes": 2, "drives": 1})
        self.assertEqual(report["rejection_reasons"], {
            "insufficient_forecast_route": {"scenes": 1, "drives": 1},
            "unknown_initial_actor_velocity": {"scenes": 1, "drives": 1},
        })
        self.assertEqual(report["outcomes"]["connector_continuation"]["scenes"], 648)
        self.assertEqual(report["eligibility_sha256"], admission.digest(self.written["eligibility.json"]))
        self.assertFalse(report["inference_authorized"])
        self.assertNotIn("records", report)

    def test_zero_candidates_completes_and_runtime_mismatch_stops(self):
        self.stub_inputs()
        with patch.object(admission, "evaluate") as evaluate:
            self.screened["runtime"] = {"python": "changed"}
            with self.assertRaisesRegex(coverage.GateError, "identity or denominator mismatch"):
                self.run_audit()
            self.assertFalse(self.written)
            self.screened["runtime"] = self.prior["runtime"]
            report = self.run_audit()
            evaluate.assert_not_called()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["geometry"], {"scenes": 0, "drives": 0})
        self.assertEqual(report["eligible"], {"scenes": 0, "drives": 0})
        self.assertEqual(report["rejection_reasons"], {})
        self.assertEqual(self.written["eligibility.json"]["records"], [])

    def test_altered_prior_bytes_stop_before_screen_or_freeze(self):
        with patch.object(Path, "is_absolute", return_value=True), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "read_bytes", return_value=b'{"changed":true}'), \
             patch.object(coverage, "run") as screen:
            with self.assertRaisesRegex(coverage.GateError, "prior coverage report SHA/path mismatch"):
                self.run_audit()
            screen.assert_not_called()
        self.assertFalse(self.written)

    def test_unexpected_io_is_not_an_eligibility_rejection(self):
        self.rows = [candidate()]
        self.stub_inputs()
        with patch.object(coverage, "verified_cache", side_effect=OSError("private cache path")):
            with self.assertRaises(OSError):
                self.run_audit()
        self.assertEqual(list(self.written), ["cohort.json"])
