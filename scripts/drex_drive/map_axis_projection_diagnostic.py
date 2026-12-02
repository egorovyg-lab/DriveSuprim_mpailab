"""Reproduce the first forecast55 projection refusal on exactly 20 Astra scenes."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import version
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import re
import sys
from time import monotonic, process_time

from . import map_axis_admission as admission, map_axis_coverage as coverage
from . import map_axis_forecast_audit as forecast, route_ac
from .map_axis_coverage import Binding, GateError, GeometryCandidate, gate
from .route_geometry import GeometryError

AUDIT_ID = forecast.FORECAST_AXIS_ID + "/projection-first-failure"
PRIOR_REV = "c718efdcab65d4b61f83317c2cab5071320a6b0f"
COHORT_SHA = "99d980a0e5ca00eafb4992d20a25fc3ef8d9e9b9608bef746e237fa8b42b6e43"
ELIGIBILITY_SHA = "55bccebc11785474589fc84765b976df91ecd6e882aa802133a2b7b29c60e4bf"
STAGING_PREFIX = "drex-map-projection."
COUNTS = {"scenes": 20, "drives": 13}
REASONS = {"outside_projection_tube": {"scenes": 15, "drives": 11},
           "endpoint_projection": {"scenes": 5, "drives": 5}}
PRIOR_CODE = tuple(sorted(set(forecast.STAGE_CODE) | {
    "map_axis.py", "map_axis_coverage.py", "run_map_axis_coverage.sh", "route_geometry.py",
    "curve_coverage.py", "navsim_straight.py", "navsim_night.py",
}))
OBSERVED_CODE = {
    "map_axis_coverage.py": "0bdf3632433f2ccd249bba526232a4dd38f7069ed958a2136347d246c4912664",
    "map_axis_forecast.py": "eeb3019c84cad37a5b53a5b9a1ff89eaa6794b1c8c55cb6d2728c639d76f48e8",
    "map_axis_forecast_audit.py": "30513c9dee3dbba8831932ca4547f1393b49298a8866f53595b7283db36189bf",
    "route_ac.py": "49d38c79e28926b52c6a09fb81ae5f34c846ec8908b871973f0d504223717df3",
    "route_geometry.py": "c620a7d176647d588913b50dfef542d7ee6e8c91f722bc86e2080ef7877e196b",
}
THIS_CODE = ("map_axis_projection_diagnostic.py", "run_map_axis_projection_diagnostic.sh")
PRIOR_BINDING = {
    "audit_id": forecast.FORECAST_AXIS_ID, "revision": PRIOR_REV, "split": admission.SPLIT,
    "geometry_profile": forecast.PROFILE.value, "map_query_radius_m": 70.,
    "map_manifest_sha256": coverage.SNAPSHOT_MANIFEST_SHA, "inventory_sha256": coverage.INVENTORY_SHA,
    "archive_anchor_sha256": coverage.ANCHOR, "prior_coverage_revision": admission.PRIOR_REVISION,
    "prior_coverage_report_sha256": forecast.PRIOR_REPORT_SHA, **admission.DISCLAIMERS,
}


@dataclass(frozen=True)
class Frozen:
    binding: Binding
    geometry_sha: str
    payload_sha: str
    reason: str


def frozen_inputs(cohort: dict, eligibility: dict, universe: dict[str, Binding]) -> dict[str, Frozen]:
    admission.require_fields(cohort, {**PRIOR_BINDING, "stage": "geometry_frozen"},
                             "forecast55 cohort binding mismatch")
    admission.require_fields(eligibility, {**PRIOR_BINDING, "cohort_sha256": COHORT_SHA},
                             "forecast55 eligibility binding mismatch")
    geometry = {}
    rows = cohort["records"]
    gate(isinstance(rows, list) and len(rows) == COUNTS["scenes"], "forecast55 cohort scene count mismatch")
    for row in rows:
        gate(isinstance(row, dict) and set(row) == {"token", "session_id", "cache_sha256", "geometry_sha256"},
             "forecast55 cohort row schema mismatch")
        t = row["token"]
        binding = Binding(row["session_id"], row["cache_sha256"])
        gate(coverage.hex_pin(t, 16) and t not in geometry and universe.get(t) == binding
             and coverage.hex_pin(row["geometry_sha256"]), "forecast55 cohort row identity mismatch")
        geometry[t] = binding, row["geometry_sha256"]
    gate(admission.totals({t: b.session for t, (b, _) in geometry.items()}) == COUNTS,
         "forecast55 cohort drive count mismatch")
    targets = {}
    rows = eligibility["records"]
    gate(isinstance(rows, list) and len(rows) == COUNTS["scenes"], "forecast55 eligibility scene count mismatch")
    for row in rows:
        gate(isinstance(row, dict) and set(row) == {"token", "outcome", "payload_sha256"},
             "forecast55 eligibility row schema mismatch")
        t, reason, payload = row["token"], row["outcome"], row["payload_sha256"]
        gate(coverage.hex_pin(t, 16) and t in geometry and t not in targets
             and reason in REASONS and coverage.hex_pin(payload), "forecast55 eligibility row identity mismatch")
        targets[t] = Frozen(*geometry[t], payload, reason)
    gate(targets.keys() == geometry.keys(), "forecast55 receipt token sets differ")
    gate({reason: admission.totals({t: f.binding.session for t, f in targets.items() if f.reason == reason})
          for reason in REASONS} == REASONS, "forecast55 refusal counts differ")
    return dict(sorted(targets.items()))


def checked_reference(doc: dict, tick) -> dict:
    admission.require_fields(doc, {**PRIOR_BINDING, **forecast.DENOMINATORS, "status": "complete",
                                    "map_bytes_verified": True, "map_file_count": 7,
                                    "map_version": admission.MAP_VERSION, "forecast_last_tick": 55,
                                    "forecast_horizon_s": 5.5, "python_hash_seed": 0,
                                    "geometry": COUNTS, "eligible": {"scenes": 0, "drives": 0},
                                    "rejected": COUNTS, "rejection_reasons": REASONS,
                                    "cohort_sha256": COHORT_SHA, "eligibility_sha256": ELIGIBILITY_SHA,
                                    "model": None, "scorer": None}, "forecast55 reference receipt mismatch")
    pins = doc["code_sha256"]
    admission.require_fields(pins, OBSERVED_CODE, "forecast55 observed code pins differ")
    gate(set(pins) == set(PRIOR_CODE) and admission.code_pins(PRIOR_CODE, tick) == pins,
         "forecast55 reference implementation bytes differ")
    return pins


def runtime_context(manifest, expected, tick):
    gate(Path(sys.executable).resolve() == coverage.PYTHON.resolve()
         and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONHASHSEED") == "0"
         and Path.cwd() == coverage.REPO and Path(__file__).resolve().parent == coverage.REPO / "scripts/drex_drive",
         "use the pinned Astra CPU wrapper and mounted checkout")
    tools = coverage.SOURCE / "tools"
    for name in ("rollout_replay", "transfer"):
        spec = find_spec(name)
        gate(spec is not None and spec.origin is not None
             and Path(spec.origin).resolve() == tools / (name + ".py"), "archive tool import identity mismatch")
    navsim, nuplan = find_spec("navsim"), find_spec("nuplan")
    navsim_dir = coverage.REPO / "navsim"
    gate(navsim is not None and list(navsim.submodule_search_locations or ()) == [str(navsim_dir)],
         "NAVSIM import identity mismatch")
    locations = list(nuplan.submodule_search_locations or ()) if nuplan else []
    gate(len(locations) == 1, "NuPlan import identity mismatch")
    nuplan_dir = Path(locations[0]).resolve()
    trees = {k: coverage.tree_sha(p, tick) for k, p in (("archive_tools", tools), ("navsim", navsim_dir),
                                                        ("nuplan", nuplan_dir))}
    gate(trees == manifest["runtime_trees"], "forecast55 runtime source trees differ")
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from rollout_replay import bound_context

    factory_path = coverage.map_factory_source(get_maps_api)
    gate(factory_path == nuplan_dir / "common/maps/nuplan_map/map_factory.py",
         "NuPlan map factory identity mismatch")
    runtime = {"trees_sha256": trees, "map_factory_sha256": coverage.file_sha(factory_path, tick),
               "python": platform.python_version(), "machine": platform.machine(), "os": platform.system(),
               "packages": {p: version(p) for p in ("nuplan-devkit", "numpy", "shapely")}}
    gate(runtime == expected and runtime["python"] == "3.9.23" and runtime["os"] == "Linux"
         and runtime["machine"] == "x86_64",
         "forecast55 runtime differs")
    return get_maps_api, bound_context, runtime


def index_targets(targets: dict[str, Frozen], universe: dict[str, Binding], cache_root: Path, bound_context, tick):
    rows, candidates, anchor = coverage.curve_coverage.straight.source_context(coverage.PACKAGE, coverage.SOURCE)
    gate(anchor == coverage.ANCHOR and len(rows) == len(universe)
         and {r["token"]: r["session_id"] for r in rows} == {t: b.session for t, b in universe.items()}
         and all(candidates.get(t) for t in targets), "forecast55 archive or selected candidate index differs")
    tick()
    # No invocation of the full-archive coverage runner: bind exactly the frozen cohort.
    _, scenes, _, _, caches = bound_context(coverage.PACKAGE, coverage.REPO, [candidates[t][0] for t in targets])
    gate(caches.keys() == targets.keys() and targets.keys() <= scenes.keys(), "diagnostic cache index sets differ")
    bound = {}
    for t, target in targets.items():
        tick()
        entry = caches[t]
        path = Path(entry["path"]).resolve(strict=True)
        log_name = scenes[t]["log_name"]
        gate(entry["sha256"] == target.binding.cache_sha256 and path.is_relative_to(cache_root)
             and path.is_file() and isinstance(log_name, str) and bool(log_name),
             "diagnostic cache index binding differs")
        bound[t] = {"path": str(path), "sha256": entry["sha256"]}, log_name
    return bound


class FirstProjection(GeometryError):
    def __init__(self, reason: str, subject: str, point: str, tick: int, forecast_kind: str):
        super().__init__(reason)
        self.site = (reason, subject, point, tick, forecast_kind)


class TraceScene(route_ac.Scene):
    """Keep the original traversal and projection, tagging only its first exception."""

    def ego_box(self, s, speed=0.):
        gate(s == 0. or s == self.reach, "unexpected ego preflight station")
        self._site = ("ego", 0 if s == 0. else route_ac.LAST_TICK, "initial" if s == 0. else "max_reach")
        try:
            return super().ego_box(s, speed)
        finally:
            del self._site

    def actor_box(self, actor_id, tick, brake=False):
        self._site = ("object", tick, "braking" if brake else "ordinary")
        try:
            return super().actor_box(actor_id, tick, brake)
        finally:
            del self._site

    def box(self, *args, **kwargs):
        original = self.route.project
        subject, tick, forecast_kind = self._site
        count = 0

        def tagged(x, y):
            nonlocal count
            point = "center" if count == 0 else "corner"
            count += 1
            gate(count <= 5, "unexpected box projection order")
            try:
                return original(x, y)
            except GeometryError as exc:
                if str(exc) not in REASONS:
                    raise
                raise FirstProjection(str(exc), subject, point, tick, forecast_kind) from exc

        gate("project" not in vars(self.route), "unexpected existing projection override")
        self.route.project = tagged
        try:
            measured = super().box(*args, **kwargs)
            gate(count == 5, "unexpected box projection order")
            return measured
        finally:
            del self.route.project


def reproduce(payload, expected: str) -> tuple:
    try:
        TraceScene(payload)
    except FirstProjection as exc:
        gate(str(exc) == expected, "first projection refusal differs from frozen eligibility")
        return exc.site
    except GeometryError as exc:
        raise GateError("first refusal is not the expected box projection") from exc
    raise GateError("frozen refusal did not reproduce")


def reconstruct(token, target: Frozen, index, cache_root, manifest, map_root, get_map, apis, tick):
    entry, log_name = index
    cache = coverage.verified_cache(entry, target.binding.cache_sha256, cache_root)
    ego, map_name = coverage.cache_initial(cache, log_name, token, manifest)
    tick()
    if map_name not in apis:
        apis[map_name] = get_map(str(map_root), admission.MAP_VERSION, map_name)
    axis = coverage._static_axis(ego, apis[map_name], forecast.PROFILE)
    candidate = GeometryCandidate(token, target.binding, entry["path"], log_name, ego, map_name, axis.knots)
    geometry = admission.geometry_payload(candidate)
    gate(admission.digest({"map_name": map_name, **geometry}) == target.geometry_sha,
         "rebuilt geometry SHA differs from frozen forecast55")
    payload = {**geometry, "actors": admission.initial_actors(cache)}
    gate(admission.digest(payload) == target.payload_sha, "rebuilt causal payload SHA differs from forecast55")
    return payload


def breakdown(counts) -> list[dict]:
    return [dict(reason=reason, subject=subject, point=point, tick=tick, forecast=forecast_kind, scenes=n)
            for (reason, subject, point, tick, forecast_kind), n in sorted(counts.items())]


def audit(args, started, cpu_started, phase, progress):
    def tick():
        gate(monotonic()-started < args.budget_seconds, "wall budget exceeded")

    phase("frozen receipts / code identity")
    gate(0 < args.budget_seconds <= 600 and coverage.hex_pin(args.revision, 40), "invalid CPU budget or revision")
    tick()
    stage = args.staging
    ref = coverage.pinned_json(stage / "prior.json", args.prior_report_sha256, "staged forecast55 report SHA mismatch")
    pins = checked_reference(ref, tick)
    current = admission.code_pins(THIS_CODE, tick)
    universe = coverage.membership(coverage.pinned_json(stage / "inventory.json", coverage.INVENTORY_SHA,
                                                       "inventory SHA/path mismatch"))
    targets = frozen_inputs(coverage.pinned_json(stage / "cohort.json", COHORT_SHA, "cohort SHA/path mismatch"),
                            coverage.pinned_json(stage / "eligibility.json", ELIGIBILITY_SHA,
                                                 "eligibility SHA/path mismatch"), universe)
    phase("pinned map / runtime identity")
    root = coverage.abs_dir(admission.MAP_ROOT, "invalid static map root")
    manifest = coverage.pinned_json(stage / "map-manifest.json", coverage.SNAPSHOT_MANIFEST_SHA,
                                   "map manifest SHA/path mismatch")
    files = coverage.map_metadata(manifest, root, admission.MAP_VERSION, tick)
    gate(len(files) == 7 and all(coverage.file_sha(path, tick) == manifest["files"][rel]
                                for rel, path in sorted(files.items())), "pinned map file bytes differ")
    get_map, bound_context, runtime = runtime_context(manifest, ref["runtime"], tick)
    cache_root = coverage.abs_dir(admission.CACHE_ROOT, "invalid approved TRAIN cache root")
    phase("only frozen cache bindings")
    bound = index_targets(targets, universe, cache_root, bound_context, tick)
    phase("rebuild and reproduce frozen first failures")
    sites = Counter()
    apis = {}
    for n, (token, target) in enumerate(targets.items(), 1):
        tick()
        payload = reconstruct(token, target, bound[token], cache_root, manifest, root, get_map, apis, tick)
        sites[reproduce(payload, target.reason)] += 1
        progress(n)
    tick()
    gate(sum(sites.values()) == COUNTS["scenes"], "projection diagnostic denominator mismatch")
    return {"audit_id": AUDIT_ID, "status": "complete", "revision": args.revision, "split": admission.SPLIT,
            "source_revision": PRIOR_REV, "source_report_sha256": args.prior_report_sha256,
            "cohort_sha256": COHORT_SHA, "eligibility_sha256": ELIGIBILITY_SHA, "diagnosed": COUNTS,
            "rejection_reasons": REASONS, "first_failures": breakdown(sites),
            "traversal_order_not_first_in_time": True, "map_manifest_sha256": coverage.SNAPSHOT_MANIFEST_SHA,
            "inventory_sha256": coverage.INVENTORY_SHA, "archive_anchor_sha256": coverage.ANCHOR,
            "geometry_profile": forecast.PROFILE.value, "map_query_radius_m": 70., "forecast_last_tick": 55,
            "map_bytes_verified": True, "runtime": runtime, "code_sha256": {**pins, **current},
            **admission.DISCLAIMERS, "model": None, "scorer": None, "wall_budget_s": args.budget_seconds,
            "elapsed_s": round(monotonic()-started, 3), "process_cpu_s": round(process_time()-cpu_started, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--prior-report-sha256", required=True)
    args = parser.parse_args()
    started, cpu_started = monotonic(), process_time()
    stage = args.staging
    output = stage / "result"
    created, phase_name, checked = False, "output setup", 0

    def phase(value):
        nonlocal phase_name
        phase_name = value

    def progress(n):
        nonlocal checked
        checked = n

    def record(doc):
        with (output / "report.json").open("xb") as stream:
            stream.write(admission.json_bytes(doc))

    # Suppress library output including native FDs; only a fixed safe stage/exception name leaves.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as stdout, \
         os.fdopen(os.dup(2), "w", encoding="utf-8") as stderr, \
         open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            os.umask(0o077)
            gate(stage.parent == Path("/tmp") and stage == stage.resolve()
                 and re.fullmatch(re.escape(STAGING_PREFIX) + r"[A-Za-z0-9]+", stage.name)
                 and stage.stat().st_mode & 0o777 == 0o700 and stage.stat().st_uid == os.geteuid(),
                 "use the exclusive private Astra staging directory")
            output.mkdir(mode=0o700)
            created = True
            report = audit(args, started, cpu_started, phase, progress)
            phase("aggregate output")
            record(report)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, GateError) else type(exc).__name__
            print(f"incomplete: {phase_name}: {reason}", file=stderr, flush=True)
            if created:
                try:
                    record({"audit_id": AUDIT_ID, "status": "incomplete", "phase": phase_name,
                            "reason": reason, "scenes_reproduced": checked, **admission.DISCLAIMERS})
                except OSError:
                    pass
            return 2
        finally:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
