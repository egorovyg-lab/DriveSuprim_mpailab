"""Local synthetic-only checks for the Astra CPU technical audit."""

from copy import deepcopy
from pathlib import Path
from time import monotonic, process_time
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

from . import map_axis_admission as audit
from .map_axis import InitialEgo
from .map_axis_coverage import Binding, GateError, GeometryCandidate
from .route_geometry import Pose

EGO = InitialEgo(Pose(0., 0., 0.), 5., -1., 3., 2.)
MANIFEST = {"map_names": ["toy"], "map_version": "v", "cache_producer_root": "/original"}


def candidate(n=0, end=80):
    return GeometryCandidate(f"{n:016x}", Binding(f"drive-{n%22}", "a"*64), "/private/cache", "toy-log",
                             EGO, "toy", tuple((float(x), 0.) for x in range(-10, end+1, 2)))


def actor(kind="BARRIER", velocity=None, x=10., y=4.):
    return Obj(track_token="private-id", tracked_object_type=Obj(name=kind), velocity=velocity,
               box=Obj(center=Obj(x=x, y=y, heading=0.), length=1., width=1.))


class InitialOnly:
    token = candidate().token
    log_name = "toy-log"
    map_parameters = Obj(map_name="toy", map_version="v", map_root="/original")
    ego_state = Obj(rear_axle=Obj(x=0., y=0., heading=0.), dynamic_car_state=Obj(speed=5.),
                    car_footprint=Obj(vehicle_parameters=Obj(length=4., width=2., rear_axle_to_center=1.)))

    def __init__(self, actors):
        self.current_tracked_objects = [Obj(tracked_objects=actors)]

    def __getattr__(self, attr):
        raise AssertionError(f"Forbidden cache access: {attr}")


class AdmissionTests(TestCase):
    def test_exact_parity_precedes_candidate_reads_and_freezes_first(self):
        prior = {"runtime": {"python": "3.9.23"}, "map_names_seen_count": 4}
        args = Obj(coverage_report=Path("receipt"), coverage_report_sha256="b"*64, revision="c"*40,
                   inventory=Path("inventory"), map_manifest=Path("manifest"), cache_root=Path("/cache"),
                   budget_seconds=5)
        replay = {**deepcopy(audit.PARITY), "revision": args.revision, **prior, "code_sha256": {}}
        rows = [candidate(i) for i in range(36)]
        written = {}

        def fake_replay(*_, on_candidate, expected_runtime):
            self.assertEqual(expected_runtime, prior["runtime"])
            for row in reversed(rows):
                on_candidate(row)
            return replay

        def record(name, doc):
            written[name] = doc
            return audit.digest(doc)

        def check_one(c, *_):
            self.assertEqual(list(written), ["cohort.json"])
            return {"token": c.token, "outcome": "insufficient_forecast_route"}

        def run():
            return audit.audit(args, monotonic(), process_time(), record, lambda _: None, lambda _: None)

        with patch.object(audit, "prior_receipt", return_value=prior), \
             patch.object(audit, "code_pins", return_value={}), \
             patch.object(audit.coverage, "run", side_effect=fake_replay), \
             patch.object(audit.coverage, "pinned_json") as read_pins, \
             patch.object(audit.coverage, "membership", return_value={r.token: r.binding for r in rows}), \
             patch.object(audit, "historical_groups", return_value={}), \
             patch.object(audit.coverage, "abs_dir"), \
             patch.object(audit, "evaluate", side_effect=check_one) as evaluate:
            replay["outcomes"]["ambiguous_continuation"]["drives"] = 27
            with self.assertRaisesRegex(GateError, "aggregates or binding differ"):
                run()
            evaluate.assert_not_called()
            read_pins.assert_not_called()
            self.assertFalse(written)
            replay["outcomes"]["ambiguous_continuation"]["drives"] = 28
            report = run()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["eligible"], {"scenes": 0, "drives": 0})
        self.assertEqual(report["rejection_reasons"]["insufficient_forecast_route"], {"scenes": 36, "drives": 22})
        self.assertFalse(report["gpu_admitted"])
        self.assertFalse(report["prior_token_membership_verified"])
        self.assertEqual([r["token"] for r in written["cohort.json"]["records"]], [c.token for c in rows])
        self.assertEqual(set(written["cohort.json"]["records"][0]),
                         {"token", "session_id", "cache_sha256", "geometry_sha256"})
        self.assertEqual(report["cohort_sha256"], audit.digest(written["cohort.json"]))

    def test_prior_receipt_rejects_bad_revision_and_code(self):
        unchanged = {**{k: v for k, v in audit.PRIOR_CODE.items() if k != "map_axis_coverage.py"},
                     **dict.fromkeys(audit.OTHER_SNAPSHOT_CODE, "c"*64)}
        doc = {**audit.PARITY, "revision": audit.PRIOR_REVISION,
               "code_sha256": {**audit.PRIOR_CODE, **unchanged},
               "runtime": {"python": "3.9.23", "os": "Linux"}, "map_names_seen_count": 4}
        with patch.object(audit.coverage, "pinned_json", return_value=doc), \
             patch.object(audit, "code_pins", return_value=unchanged):
            self.assertIs(audit.prior_receipt(Path("fixture"), "a"*64, lambda: None), doc)
            doc["code_sha256"]["map_axis.py"] = "d"*64
            with self.assertRaisesRegex(GateError, "code pins mismatch"):
                audit.prior_receipt(Path("fixture"), "a"*64, lambda: None)
            doc["revision"] = "e"*40
            with self.assertRaisesRegex(GateError, "identity/aggregates mismatch"):
                audit.prior_receipt(Path("fixture"), "a"*64, lambda: None)

    def test_exact_separate_scene_and_drive_overlap(self):
        rows = [{"token": f"s{i}", "session_id": f"d{i%14}", "straight": "eligible", "curve": "no"}
                for i in range(23)]
        rows += [{"token": f"c{i}", "session_id": f"d{i%14+8}", "straight": "no", "curve": "geometry_candidate"}
                 for i in range(22)]
        groups = audit.historical_groups({"records": rows})
        self.assertEqual(audit.overlaps({"s0": "d0", "outside": "d5", "c0": "d8"}, groups), {
            "straight_eligible": {"historical": {"scenes": 23, "drives": 14}, "shared_scenes": 1, "shared_drives": 3},
            "curve_geometry_candidate": {"historical": {"scenes": 22, "drives": 14}, "shared_scenes": 1, "shared_drives": 1},
        })

    def test_real_scene_allowlist_forecast_and_rejections(self):
        cache_root = Path("/fixture")
        with patch.object(audit.coverage, "verified_cache", return_value=InitialOnly([actor()])) as read:
            good = audit.evaluate(candidate(), MANIFEST, cache_root)
            self.assertEqual(good["outcome"], "eligible")
            self.assertEqual(set(good), {"token", "outcome", "payload_sha256"})
            read.assert_called_once_with({"path": "/private/cache", "sha256": "a"*64}, "a"*64, cache_root)
            self.assertEqual(audit.evaluate(candidate(end=42), MANIFEST, cache_root)["outcome"],
                             "insufficient_forecast_route")
            read.return_value = InitialOnly([actor("VEHICLE")])
            self.assertEqual(audit.evaluate(candidate(), MANIFEST, cache_root)["outcome"],
                             "unknown_initial_actor_velocity")
            read.return_value = InitialOnly([actor("VEHICLE", Obj(x=5., y=0.), x=56., y=0.)])
            self.assertEqual(audit.evaluate(candidate(end=62), MANIFEST, cache_root)["outcome"],
                             "endpoint_projection")
            read.return_value.log_name = "wrong"
            with self.assertRaisesRegex(GateError, "log/token mismatch"):
                audit.evaluate(candidate(), MANIFEST, cache_root)
            read.side_effect = OSError("private cache path")
            with self.assertRaises(OSError):
                audit.evaluate(candidate(), MANIFEST, cache_root)
