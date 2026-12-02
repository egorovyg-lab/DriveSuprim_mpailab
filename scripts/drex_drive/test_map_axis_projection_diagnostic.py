"""Synthetic-only checks of first-failure tracing and frozen input gates."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from . import map_axis_projection_diagnostic as diagnostic
from .map_axis_projection_diagnostic import admission, coverage, route_ac
from .route_geometry import GeometryError
from .test_map_axis_admission import InitialOnly, MANIFEST, actor, candidate


def fixture_actor(x, y, size=(4., 4.)):
    return {"id": "test_actor", "type": "BARRIER", "pose": [x, y, 0.],
            "size": list(size), "velocity": [0., 0.]}


def payload(*actors, end=80):
    return {**admission.geometry_payload(candidate(end=end)), "actors": list(actors)}


class FirstFailureTests(TestCase):
    def test_exact_projection_reason_and_box_point(self):
        examples = (
            (payload(fixture_actor(18., 8.3, (4., 8.))), "outside_projection_tube",
             ("object", "center", 0, "ordinary")),
            (payload(fixture_actor(18., 6.5)), "outside_projection_tube",
             ("object", "corner", 0, "ordinary")),
            (payload(end=50), "endpoint_projection", ("ego", "corner", 55, "max_reach")),
        )
        for data, reason, site in examples:
            with self.subTest(reason=reason, site=site):
                with self.assertRaises(GeometryError) as original:
                    route_ac.Scene(data)
                self.assertEqual(str(original.exception), reason)
                self.assertEqual(diagnostic.reproduce(data, reason), (reason, *site))

    def test_braking_trace_retains_real_tick_and_cleans_override(self):
        scene = diagnostic.TraceScene(payload())
        scene.actors["test_actor"] = fixture_actor(18., 6.5)
        with self.assertRaises(diagnostic.FirstProjection) as caught:
            scene.actor_box("test_actor", 17, True)
        self.assertEqual(caught.exception.site,
                         ("outside_projection_tube", "object", "corner", 17, "braking"))
        self.assertNotIn("project", vars(scene.route))
        self.assertNotIn("_site", vars(scene))

    def test_unmatched_probe_is_not_a_completed_diagnosis(self):
        for data, reason, error in (
            (payload(), "endpoint_projection", "did not reproduce"),
            (payload(end=42), "endpoint_projection", "not the expected box projection"),
            (payload(end=50), "outside_projection_tube", "differs from frozen eligibility"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(coverage.GateError, error):
                diagnostic.reproduce(data, reason)

    def test_aggregate_contains_only_categories_and_counts(self):
        site = ("endpoint_projection", "ego", "corner", 55, "max_reach")
        self.assertEqual(diagnostic.breakdown(Counter({site: 2})), [
            {"reason": site[0], "subject": site[1], "point": site[2], "tick": 55, "forecast": site[4], "scenes": 2},
        ])


def make_receipts():
    geometry, eligibility, universe = [], [], {}
    for i in range(20):
        t = f"{i:016x}"
        drive = i % 11 if i < 15 else i-15
        if i >= 15 and drive >= 3:
            drive += 8
        session = f"synthetic-{drive}"
        universe[t] = coverage.Binding(session, "a"*64)
        geometry.append(dict(token=t, session_id=session, cache_sha256="a"*64, geometry_sha256="b"*64))
        eligibility.append(dict(token=t, payload_sha256="c"*64,
                                outcome="outside_projection_tube" if i < 15 else "endpoint_projection"))
    return ({**diagnostic.PRIOR_BINDING, "stage": "geometry_frozen", "records": geometry},
            {**diagnostic.PRIOR_BINDING, "cohort_sha256": diagnostic.COHORT_SHA, "records": eligibility},
            universe)


class FrozenInputTests(TestCase):
    def test_exact_target_set_and_duplicate_receipt_rejected(self):
        cohort, eligibility, universe = make_receipts()
        targets = diagnostic.frozen_inputs(cohort, eligibility, universe)
        self.assertEqual(list(targets), sorted(universe))
        self.assertEqual(len(targets), 20)
        eligibility["records"][-1] = eligibility["records"][-2]
        with self.assertRaisesRegex(coverage.GateError, "eligibility row identity mismatch"):
            diagnostic.frozen_inputs(cohort, eligibility, universe)

    def test_index_passes_only_frozen_tokens_and_never_opens_caches(self):
        cohort, eligibility, universe = make_receipts()
        targets = diagnostic.frozen_inputs(cohort, eligibility, universe)
        extra = "f"*16
        universe[extra] = coverage.Binding("excluded", "d"*64)
        rows = [dict(token=t, session_id=b.session) for t, b in universe.items()]
        candidates = {t: [t] for t in universe}
        root = Path.cwd()
        cache_path = str(root / "synthetic-cache")
        caches = {t: dict(path=cache_path, sha256=f.binding.cache_sha256) for t, f in targets.items()}
        scenes = {t: dict(log_name="test") for t in universe}
        bind_context = Mock(return_value=(None, scenes, None, None, caches))
        with patch.object(coverage.curve_coverage.straight, "source_context",
                          return_value=(rows, candidates, coverage.ANCHOR)), \
             patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **_: path), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(coverage, "verified_cache") as open_cache:
            self.assertEqual(diagnostic.index_targets(targets, universe, root, bind_context, lambda: None).keys(),
                             targets.keys())
            bind_context.assert_called_once_with(coverage.PACKAGE, coverage.REPO, list(targets))
            caches[extra] = dict(path=cache_path, sha256="d"*64)
            with self.assertRaisesRegex(coverage.GateError, "cache index sets differ"):
                diagnostic.index_targets(targets, universe, root, bind_context, lambda: None)
            open_cache.assert_not_called()

    def test_reconstruct_pins_geometry_then_allowlisted_actors(self):
        c = candidate()
        geometry = admission.geometry_payload(c)
        cache = InitialOnly([actor()])
        full = {**geometry, "actors": admission.initial_actors(cache)}
        hashes = (admission.digest({"map_name": c.map_name, **geometry}), admission.digest(full))
        args = ({"path": c.cache_path, "sha256": c.binding.cache_sha256}, c.log_name), \
            Path("/fixture"), MANIFEST, Path("/maps"), Mock(return_value="api"), {}, lambda: None
        with patch.object(coverage, "verified_cache", return_value=cache), \
             patch.object(coverage, "_static_axis", return_value=SimpleNamespace(knots=c.knots)) as axis, \
             patch.object(admission, "initial_actors", wraps=admission.initial_actors) as read_actors:
            diagnose = lambda a, b: diagnostic.reconstruct(
                c.token, diagnostic.Frozen(c.binding, a, b, "endpoint_projection"), *args)
            with self.assertRaisesRegex(coverage.GateError, "geometry SHA differs"):
                diagnose("0"*64, hashes[1])
            read_actors.assert_not_called()
            self.assertEqual(diagnose(*hashes), full)
            axis.assert_called_with(c.ego, "api", diagnostic.forecast.PROFILE)
            with self.assertRaisesRegex(coverage.GateError, "causal payload SHA differs"):
                diagnose(hashes[0], "0"*64)

    def test_report_lineage_retains_fixed_inputs(self):
        self.assertTrue(all(coverage.hex_pin(pin) for pin in (
            diagnostic.COHORT_SHA, diagnostic.ELIGIBILITY_SHA, *diagnostic.OBSERVED_CODE.values(),
        )))
        self.assertTrue(coverage.hex_pin(diagnostic.PRIOR_REV, 40))
        self.assertEqual(len(diagnostic.PRIOR_CODE), 17)
