"""Aggregate-only map-axis coverage of the frozen archived TRAIN 651/32 on Astra."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
from inspect import getfile, unwrap
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
from time import monotonic, process_time
from typing import Callable

from . import curve_coverage
from .map_axis import Edge, InitialEgo, LaneAxis, XY, check_ego, derive_axis
from .route_geometry import GeometryError, Pose, require

AUDIT_ID = "drex-train651-map-axis-coverage-v1"
SNAPSHOT_AUDIT_ID = "drex-train651-map-axis-astra-snapshot-v1"
SNAPSHOT_MODE = "snapshot-coverage"
SNAPSHOT_MANIFEST_SHA = "7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16"
MODES = ("map-preflight", "coverage", SNAPSHOT_MODE)
INVENTORY_SHA = "1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0"
ANCHOR = curve_coverage.ANCHOR
REPO = Path("/workspace/DriveSuprim")
SOURCE = Path("/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1")
PACKAGE = Path("/workspace/exp_v2/drex_transfer/navsim_train_v1")
PYTHON = Path("/opt/conda/envs/drivesuprim/bin/python")
RADIUS = 60.
FORECAST55_RADIUS = 70.


class _SnapshotProfile(Enum):
    FORECAST55 = "forecast55"


class GateError(RuntimeError):
    """Only constant, public-safe messages may be used."""


def gate(ok: bool, reason: str) -> None:
    if not ok:
        raise GateError(reason)


def hex_pin(value: object, width: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % width, value) is not None


def file_sha(path: Path, tick: Callable[[], None]) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            tick()
            digest.update(block)
    return digest.hexdigest()


def tree_sha(path: Path, tick: Callable[[], None]) -> str:
    files = {p.relative_to(path).as_posix(): file_sha(p, tick) for p in sorted(path.rglob("*"))
             if p.is_file() and not {".git", "__pycache__"}.intersection(p.relative_to(path).parts)}
    gate(bool(files), "empty runtime source tree")
    return sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def unique_json(pairs):
    obj = {}
    for key, value in pairs:
        gate(key not in obj, "duplicate JSON key")
        obj[key] = value
    return obj


def pinned_json(path: Path, pin: str, reason: str):
    gate(path.is_absolute() and path.is_file() and hex_pin(pin), reason)
    data = path.read_bytes()
    gate(sha256(data).hexdigest() == pin, reason)
    return json.loads(data, object_pairs_hook=unique_json)


def abs_dir(path: Path, reason: str) -> Path:
    gate(path.is_absolute() and path.is_dir() and path == path.resolve(strict=True), reason)
    return path


@dataclass(frozen=True)
class Binding:
    session: str
    cache_sha256: str


@dataclass(frozen=True)
class GeometryCandidate:
    token: str
    binding: Binding
    cache_path: str
    log_name: str
    ego: InitialEgo
    map_name: str
    knots: tuple[XY, ...]


def membership(doc) -> dict[str, Binding]:
    gate(doc["experiment"] == "drex-train651-route-ac-v1" and doc["split"] == "archived TRAIN; diagnostic"
         and doc["source_sha256"] == ANCHOR, "inventory TRAIN identity mismatch")
    universe = {}
    for row in doc["records"]:
        token, session, cache_sha = row["token"], row["session_id"], row["cache_sha256"]
        gate(hex_pin(token, 16) and token not in universe and isinstance(session, str)
             and bool(session) and hex_pin(cache_sha), "invalid inventory membership/binding")
        universe[token] = Binding(session, cache_sha)
    gate(len(universe) == 651 and len({b.session for b in universe.values()}) == 32,
         "inventory is not 651 unique scenes / 32 drives")
    return universe


def map_metadata(manifest, root: Path, map_version: str, tick: Callable[[], None]) -> dict[str, Path]:
    gate(set(manifest) == {"schema", "map_root", "map_version", "map_names", "cache_producer_root",
                           "files", "runtime_trees"}
         and manifest["schema"] == AUDIT_ID and manifest["map_root"] == str(root)
         and manifest["map_version"] == map_version and bool(map_version), "map manifest root/version/schema mismatch")
    names = manifest["map_names"]
    gate(isinstance(names, list) and bool(names)
         and all(isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names)
         and names == sorted(set(names)), "invalid map names")
    producer_root = Path(manifest["cache_producer_root"])
    gate(producer_root.is_absolute(), "invalid historical producer map root")
    runtime = manifest["runtime_trees"]
    gate(set(runtime) == {"archive_tools", "navsim", "nuplan"} and all(hex_pin(p) for p in runtime.values()),
         "missing runtime tree pins")
    pins = manifest["files"]
    gate(isinstance(pins, dict) and bool(pins), "empty map file allowlist")
    for rel, digest in pins.items():
        p = PurePosixPath(rel)
        gate(not p.is_absolute() and p.as_posix() == rel and bool(p.parts) and ".." not in p.parts
             and hex_pin(digest), "invalid map file entry")

    files = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        tick()
        gate(bool(os.statvfs(directory).f_flag & os.ST_RDONLY), "map tree is not mounted read-only")
        for path in sorted(directory.iterdir()):
            tick()
            gate(not path.is_symlink(), "map tree contains a symlink")
            if path.is_dir():
                pending.append(path)
            else:
                rel = path.relative_to(root).as_posix()
                gate(rel in pins and path.is_file() and bool(os.statvfs(path).f_flag & os.ST_RDONLY),
                     "map tree contains an unlisted, nonregular or writable file")
                files[rel] = path
    gate(set(files) == set(pins), "map manifest files are missing")
    return files


def cache_initial(cache, log_name: str, token: str, manifest) -> tuple[InitialEgo, str]:
    # Explicit allowlist: never pass a cache or an EgoState to the geometry or map API.
    gate(cache.log_name == log_name and getattr(cache, "token", token) == token, "cache log/token mismatch")
    params = cache.map_parameters
    name = params.map_name
    gate(isinstance(name, str) and name in manifest["map_names"]
         and params.map_version == manifest["map_version"]
         and params.map_root == manifest["cache_producer_root"], "cache map metadata mismatch")
    ego = cache.ego_state
    origin, vehicle = ego.rear_axle, ego.car_footprint.vehicle_parameters
    half_length, offset = float(vehicle.length)/2, float(vehicle.rear_axle_to_center)
    return InitialEgo(Pose(float(origin.x), float(origin.y), float(origin.heading)),
                      float(ego.dynamic_car_state.speed), offset-half_length, offset+half_length,
                      float(vehicle.width)), name


def verified_cache(entry, pin: str, cache_root: Path):
    import lzma
    import pickle

    gate(entry["sha256"] == pin, "archive cache index does not match inventory pin")
    path = Path(entry["path"]).resolve(strict=True)
    gate(path.is_relative_to(cache_root) and path.is_file(), "cache outside approved TRAIN cache root")
    data = path.read_bytes()
    gate(sha256(data).hexdigest() == pin, "archive cache bytes do not match inventory pin")
    # Deserialize those exact verified bytes, not a second open of the path. Pickle is trusted Astra input only.
    with lzma.open(BytesIO(data), "rb") as stream:
        return pickle.load(stream)


class NuPlanPatch:
    """Fresh local static occupancy; no route-conditioned cache inputs."""

    def __init__(self, api, origin: Pose, *, radius: float = RADIUS):
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        from nuplan.common.maps.nuplan_map.lane import NuPlanLane
        from nuplan.common.maps.nuplan_map.lane_connector import NuPlanLaneConnector
        from shapely.geometry import Point
        from shapely.ops import unary_union

        self.types = NuPlanLane, NuPlanLaneConnector
        self.point = Point(origin.x, origin.y)
        layers = [Layer.LANE, Layer.LANE_CONNECTOR, Layer.INTERSECTION, Layer.ROADBLOCK]
        found = api.get_proximal_map_objects(Point2D(origin.x, origin.y), radius, layers)
        gate(all(layer in found for layer in layers), "static map did not supply required layers")

        def polys(layer):
            for obj in sorted(found[layer], key=lambda o: o.id):
                p = obj.polygon
                gate(not p.is_empty and p.is_valid and p.geom_type in ("Polygon", "MultiPolygon")
                     and all(isfinite(v) for v in p.bounds), "invalid static map polygon")
                yield obj, p

        self.lanes = {}
        for obj, poly in polys(Layer.LANE):
            gate(isinstance(obj, NuPlanLane) and obj.id not in self.lanes, "invalid/duplicate static lane object")
            self.lanes[obj.id] = (obj, poly)
        self.connectors, self.intersections, self.road = (
            unary_union([p for _, p in polys(layer)]) for layer in layers[1:])

    def containing_lanes(self, origin: Pose) -> tuple[str, ...]:
        return tuple(k for k, (_, poly) in self.lanes.items() if poly.contains(self.point))

    def baseline(self, lane_id: str) -> tuple[XY, ...] | None:
        if lane_id not in self.lanes:
            return None
        path = self.lanes[lane_id][0].baseline_path
        return None if path is None else tuple((float(p.x), float(p.y)) for p in path.discrete_path)

    def links(self, lane_id: str, forward: bool) -> tuple[Edge | None, ...]:
        if lane_id not in self.lanes:
            return ()
        obj = self.lanes[lane_id][0]
        edges = obj.outgoing_edges if forward else obj.incoming_edges
        return tuple(Edge(e.id, True) if isinstance(e, self.types[1]) else
                     Edge(e.id) if isinstance(e, self.types[0]) and e.id in self.lanes else None
                     for e in edges)

    def check_envelope(self, lane_ids: tuple[str, ...], axis: tuple[XY, ...],
                       offset: tuple[XY, ...], footprints: tuple[tuple[XY, ...], ...]) -> None:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union

        shapes = [LineString(axis), LineString(offset), *(Polygon(box) for box in footprints)]
        require(not any(self.connectors.intersects(s) for s in shapes), "static_connector_overlap")
        require(not any(self.intersections.intersects(s) for s in shapes), "static_intersection_overlap")
        lane_band = unary_union([self.lanes[k][1] for k in lane_ids])
        require(all(self.road.covers(s) and lane_band.covers(s) for s in shapes), "outside_static_envelope")


def aggregate(universe: dict[str, Binding], screen: Callable[[str, Binding], str],
              tick: Callable[[], None], progress: Callable[[int], None]) -> dict:
    scenes, drives = Counter(), defaultdict(set)
    for token in sorted(universe):
        tick()
        binding = universe[token]
        outcome = screen(token, binding)
        scenes[outcome] += 1
        drives[outcome].add(binding.session)
        progress(sum(scenes.values()))
    tick()
    return {"scenes": sum(scenes.values()), "drives": len({b.session for b in universe.values()}),
            "outcomes": {reason: {"scenes": n, "drives": len(drives[reason])} for reason, n in scenes.items()}}


def map_factory_source(factory) -> Path:
    # NuPlan may expose get_maps_api through an lru_cache wrapper.
    return Path(getfile(unwrap(factory))).resolve()


def _static_axis(ego: InitialEgo, api, profile: _SnapshotProfile | None) -> LaneAxis:
    check_ego(ego)
    if profile is None:
        return derive_axis(ego, NuPlanPatch(api, ego.origin))
    gate(profile is _SnapshotProfile.FORECAST55, "unknown static geometry profile")
    from .map_axis_forecast import derive_forecast_axis

    return derive_forecast_axis(ego, NuPlanPatch(api, ego.origin, radius=FORECAST55_RADIUS))


def coverage(args, manifest, root: Path, tick, progress, set_phase, *,
             on_candidate: Callable[[GeometryCandidate], None] | None = None,
             expected_runtime: dict | None = None,
             profile: _SnapshotProfile | None = None) -> dict:
    set_phase("runtime identity")
    gate(Path(sys.executable).resolve() == PYTHON.resolve() and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and Path.cwd() == REPO and Path(__file__).resolve().parent == REPO / "scripts/drex_drive",
         "use the fixed Astra CPU wrapper and mounted checkout")
    cache_root = abs_dir(args.cache_root, "invalid approved TRAIN cache root")
    tools = SOURCE / "tools"
    for module, expected in (("navsim", REPO / "navsim"), ("rollout_replay", tools / "rollout_replay.py"),
                             ("transfer", tools / "transfer.py")):
        spec = find_spec(module)
        gate(spec is not None and (Path(spec.origin).resolve() == expected if expected.suffix == ".py" and spec.origin
                                    else list(spec.submodule_search_locations or ()) == [str(expected)]),
             "unexpected Astra archive module origin")
    nuplan = find_spec("nuplan")
    locations = list(nuplan.submodule_search_locations or ()) if nuplan else []
    gate(len(locations) == 1, "unexpected NuPlan package origin")
    nuplan_root = Path(locations[0]).resolve()
    trees = {k: tree_sha(p, tick) for k, p in (("archive_tools", tools), ("navsim", REPO/"navsim"),
                                              ("nuplan", nuplan_root))}
    gate(trees == manifest["runtime_trees"], "Astra runtime source tree mismatch")
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from rollout_replay import bound_context

    factory = map_factory_source(get_maps_api)
    gate(factory == nuplan_root/"common/maps/nuplan_map/map_factory.py", "unexpected NuPlan map factory")
    runtime = {"trees_sha256": trees, "map_factory_sha256": file_sha(factory, tick),
               "python": platform.python_version(), "machine": platform.machine(), "os": platform.system(),
               "packages": {p: version(p) for p in ("nuplan-devkit", "numpy", "shapely")}}
    if expected_runtime is not None:
        gate(runtime == expected_runtime, "runtime differs from pinned snapshot receipt")
    set_phase("archive membership")
    universe = membership(pinned_json(args.inventory, INVENTORY_SHA, "inventory SHA/path mismatch"))
    rows, candidates, anchor = curve_coverage.straight.source_context(PACKAGE, SOURCE)
    gate(anchor == ANCHOR and len(rows) == len(universe)
         and {r["token"]: r["session_id"] for r in rows} == {t: b.session for t, b in universe.items()}
         and all(candidates.get(t) for t in universe), "archive anchor or token/drive binding mismatch")

    # Finish all index bindings before opening any cache. Discard all other replay outputs.
    tokens = sorted(universe)
    bindings = {}
    set_phase("archive cache index")
    for i in range(0, len(tokens), 48):
        tick()
        block = tokens[i:i+48]
        _, scenes, _, _, caches = bound_context(PACKAGE, REPO, [candidates[t][0] for t in block])
        gate(set(block) == set(caches) and set(block) <= set(scenes), "archive cache index membership mismatch")
        for t in block:
            gate(caches[t]["sha256"] == universe[t].cache_sha256, "cache index SHA differs from pinned inventory")
            bindings[t] = ({"sha256": caches[t]["sha256"], "path": caches[t]["path"]}, scenes[t]["log_name"])
        del scenes, caches, _

    apis = {}

    def screen(token: str, binding: Binding) -> str:
        set_phase("cache bytes / initial state / map metadata")
        entry, log_name = bindings[token]
        ego, name = cache_initial(verified_cache(entry, binding.cache_sha256, cache_root), log_name, token, manifest)
        tick()
        set_phase("static map API / lane geometry")
        if name not in apis:
            apis[name] = get_maps_api(str(root), args.map_version, name)
        try:
            axis = _static_axis(ego, apis[name], profile)
        except GeometryError as exc:
            return str(exc)
        if on_candidate is not None:
            on_candidate(GeometryCandidate(token, binding, entry["path"], log_name, ego, name, axis.knots))
        return "geometry_candidate"

    result = aggregate(universe, screen, tick, progress)
    return {**result, "map_names_seen_count": len(apis), "runtime": runtime}


def run(args, started, cpu_started, progress, set_phase, *,
        on_candidate: Callable[[GeometryCandidate], None] | None = None,
        expected_runtime: dict | None = None,
        profile: _SnapshotProfile | None = None) -> dict:
    def tick():
        gate(monotonic()-started < args.budget_seconds, "wall budget exceeded")

    gate(args.budget_seconds > 0, "positive approved wall budget required")
    set_phase("map manifest / metadata")
    gate(args.mode in MODES, "unknown audit mode")
    snapshot = args.mode == SNAPSHOT_MODE
    hooks = {}
    if on_candidate is not None or expected_runtime is not None:
        gate(snapshot, "candidate callback and parity gate require snapshot mode")
        hooks = {"on_candidate": on_candidate, "expected_runtime": expected_runtime}
    if profile is not None:
        gate(profile is _SnapshotProfile.FORECAST55 and snapshot and on_candidate is not None
             and expected_runtime is not None, "forecast55 profile requires pinned snapshot and candidate freeze hook")
        from .map_axis_forecast import FORECAST_AXIS_ID

        hooks["profile"] = profile
    if snapshot:
        gate(args.map_manifest_sha256 == SNAPSHOT_MANIFEST_SHA,
             "snapshot diagnostic requires the preregistered Astra manifest SHA")
    root = abs_dir(args.map_root, "use a confirmed canonical absolute map root")
    gate(root not in (Path("/"), Path("/workspace"))
         and not any(root.is_relative_to(p) or p.is_relative_to(root) for p in (REPO, PACKAGE, SOURCE)),
         "map root must be isolated from checkout and archive inputs")
    manifest = pinned_json(args.map_manifest, args.map_manifest_sha256, "map manifest SHA/path mismatch")
    files = map_metadata(manifest, root, args.map_version, tick)
    identity = {"audit_id": SNAPSHOT_AUDIT_ID if snapshot else AUDIT_ID,
                "map_manifest_sha256": args.map_manifest_sha256,
                "map_version": args.map_version, "map_file_count": len(files), "wall_budget_s": args.budget_seconds}
    if profile is not None:
        identity.update(audit_id=FORECAST_AXIS_ID, geometry_profile=profile.value,
                        map_query_radius_m=FORECAST55_RADIUS)
    if snapshot:
        identity.update(map_evidence="current Astra static map snapshot",
                        historical_map_bytes_verified=False, route_admission_artifact=False)
    if args.mode == "map-preflight":
        result = {"status": "metadata_only", "map_bytes_verified": False}
    else:
        gate(args.inventory is not None and args.cache_root is not None and hex_pin(args.revision, 40),
             "coverage requires the approved inventory, cache root and published revision")
        set_phase("map byte identity")
        for rel, path in sorted(files.items()):
            gate(file_sha(path, tick) == manifest["files"][rel], "pinned map file bytes differ")
        result = {"status": "complete", "map_bytes_verified": True, "split": "archived TRAIN; diagnostic",
                  "inventory_sha256": INVENTORY_SHA, "archive_anchor_sha256": ANCHOR, "revision": args.revision,
                  "seed": None, "model": None, "scorer": None,
                  **coverage(args, manifest, root, tick, progress, set_phase, **hooks)}
        set_phase("code bytes / receipt")
        result["code_sha256"] = {name: file_sha(Path(__file__).with_name(name), tick) for name in (
            "map_axis.py", "map_axis_coverage.py", "run_map_axis_coverage.sh", "route_geometry.py",
            "curve_coverage.py", "navsim_straight.py", "navsim_night.py")}
    tick()
    return {**identity, **result, "elapsed_s": round(monotonic()-started, 3),
            "process_cpu_s": round(process_time()-cpu_started, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--map-root", type=Path, required=True)
    parser.add_argument("--map-version", required=True)
    parser.add_argument("--map-manifest", type=Path, required=True)
    parser.add_argument("--map-manifest-sha256", required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--revision", help="full published SHA independently checked by operator")
    args = parser.parse_args()
    start, cpu = monotonic(), process_time()
    phase, checked = "startup", 0

    def set_phase(value):
        nonlocal phase
        phase = value

    def progress(n):
        nonlocal checked
        checked = n
        if n % 48 == 0 or n == 651:
            print(f"TRAIN scenes checked: {n}/651", file=receipt_err, flush=True)

    # The external tools are not a receipt producer. Suppress Python and native logs
    # (which can include private paths/tokens), retaining only our fixed stage messages.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as receipt_out, \
         os.fdopen(os.dup(2), "w", encoding="utf-8") as receipt_err, \
         open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            report = run(args, start, cpu, progress, set_phase)
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=receipt_out, flush=True)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, GateError) else type(exc).__name__
            print(f"incomplete: {phase}: {reason}; checked={checked}/651; elapsed_s={monotonic()-start:.3f}",
                  file=receipt_err, flush=True)
            return 2
        finally:
            os.dup2(receipt_out.fileno(), 1)
            os.dup2(receipt_err.fileno(), 2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
