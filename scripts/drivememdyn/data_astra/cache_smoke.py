"""Offline only: single pilot comparison or bounded memory timing. No inference."""
import hashlib
import math
from collections import Counter
import json
import lzma
import os
import pickle
import re
import statistics
import sys
import time
from pathlib import Path


ROOT = Path("/workspace/exp_v2")
PILOT = ROOT / "drivemem_memory/pilot_v1"
MAPS = Path("/workspace/dataset/maps")
VERSION = "nuplan-maps-v1.0"
LOG = "2021.07.09.16.12.19_veh-26_07208_07271"
TOKEN = "ca327758fa175fb3"
INDEX = 68
# Independent pins from the accepted A5.3 run dataastra-a53.qKzsFpHu.
SPLIT_SHA = "00b88133cd5f3b15e691835bd0699fc34d66a071798c8999458b8d0dfb520e34"
LOG_SHA = "78fef2689e5bc5368c05b067296a325d258d76cd16caa167f6f710233c48c821"
REF_SHA = "b43e37c1a8596bba58c04fb02cad3e230c19deaf2726fb872a35eac65f909444"
ATOL = 1e-6
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
           "lane_keeping", "history_comfort", "pdm_score")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pilot_manifest(pilot):
    splits = (pilot / "splits.json").read_bytes()
    digest = sha(splits)
    identity = json.loads((pilot / "split_identity.json").read_bytes())
    check(digest == identity["splits"] == SPLIT_SHA, "Unexpected pilot split")
    return json.loads(splits)


def verified_inputs(pilot, log_path):
    # Do not deserialize anything until its authorized identity and SHA have been checked.
    manifest = pilot_manifest(pilot)
    rows = [r for r in manifest["records"] if r["token"] == TOKEN]
    check(len(rows) == 1, "Missing or ambiguous pilot token")
    row = rows[0]
    check(row["role"] == "memory" and row["log_name"] == LOG, "Not the approved memory record")
    roles = {role for role, sessions in manifest["allocation"].items() if row["session_id"] in sessions}
    check(roles == {"memory"}, "Ambiguous session allocation")
    for r in manifest["records"]:
        if r["session_id"] == row["session_id"] or r["log_name"].rsplit("_", 2)[0] == LOG.rsplit("_", 2)[0]:
            check(r["role"] == "memory", "Mixed session roles")
    raw = log_path.read_bytes()
    check(sha(raw) == manifest["log_sha256"][LOG] == LOG_SHA, "Changed source pickle")
    info = json.loads((pilot / "cache_index.json").read_bytes())[TOKEN]
    path = Path(info["path"]).resolve(strict=True)
    base = (pilot / "metric_cache").resolve(strict=True)
    check(path.is_relative_to(base) and path.parts[-4:] == (LOG, "unknown", TOKEN, "metric_cache.pkl"),
          "Unexpected reference path")
    old = path.read_bytes()
    check(sha(old) == info["sha256"] == REF_SHA, "Changed reference cache")
    return row, raw, old, SPLIT_SHA, path


def scene_window(frames, row, expected_index=INDEX):
    indices = [i for i, f in enumerate(frames) if f["token"] == row["token"]]
    check(len(indices) == 1 and (expected_index is None or indices[0] == expected_index), "Token/index mismatch")
    index = indices[0]
    check(index >= 3, "Incomplete history")
    window = frames[index-3:index+11]
    check(len(window) == 14 and len(window[3]["roadblock_ids"]) > 0, "Invalid 4+10 scene")
    check(all(f["log_name"] == row["log_name"] and f["map_location"] == row["map_name"] for f in window),
          "Mixed log or map")
    times = [int(f["timestamp"]) for f in window]
    check(times[3] == int(row["timestamp_us"]), "Timestamp mismatch")
    check(all(450000 <= b-a <= 550000 for a, b in zip(times, times[1:])), "Noncontinuous scene")
    return window


def validate(cache, row):
    import numpy as np
    from navsim.common.enums import SceneFrameType
    from navsim.planning.metric_caching.metric_cache import MetricCache

    check(isinstance(cache, MetricCache) and cache.scene_type == SceneFrameType.ORIGINAL, "Wrong scene type")
    check(cache.log_name == row["log_name"] and Path(cache.file_path).parent.name == row["token"], "Wrong cache identity")
    check(cache.timepoint.time_us == int(row["timestamp_us"]) == cache.ego_state.time_point.time_us,
          "Wrong cache time")
    params = cache.map_parameters
    check(params.map_name == row["map_name"] and params.map_version == VERSION, "Wrong map")
    check(len(cache.future_tracked_objects) == 40 and len(cache.current_tracked_objects) == 1,
          "Wrong observation horizon")
    poses = cache.human_trajectory.poses
    check(poses.shape == (8, 3) and np.isfinite(poses).all(), "Invalid 4s recorded trajectory")
    check(cache.human_trajectory.trajectory_sampling.interval_length == 0.5, "Wrong ego time step")


def compare_array(a, b, label):
    import numpy as np

    a, b = np.array(a), np.array(b)
    check(a.size and a.shape == b.shape, f"{label}: empty or different shapes {a.shape}, {b.shape}")
    check(np.isfinite(a).all() and np.isfinite(b).all(), f"{label}: nonfinite")
    delta = float(np.max(np.abs(a - b)))
    check(delta <= ATOL, f"{label}: max delta {delta}")
    return delta


def tracks(frame):
    result = {}
    for obj in frame.tracked_objects:
        key = obj.track_token
        check(key and key not in result, "Missing or duplicate track token")
        center, box = obj.center, obj.box
        fields = [center.x, center.y, center.heading, box.length, box.width, box.height]
        velocity = getattr(obj, "velocity", None)
        if velocity is not None:
            fields.extend([velocity.x, velocity.y])
        result[key] = (obj.tracked_object_type, fields)
    return result


def compare_frames(a, b, name):
    check(len(a) == len(b), f"{name}: frame counts differ")
    count = 0
    for i, (left, right) in enumerate(zip(a, b)):
        x, y = tracks(left), tracks(right)
        label = f"{name}[{i}]"
        check(x.keys() == y.keys(), f"{label}: track tokens differ")
        for key, (kind, fields) in x.items():
            check(kind == y[key][0], f"{label}: track type differs")
            compare_array(fields, y[key][1], f"{label} track {key}")
        count += len(x)
    return count


def singleton_report(source, observed):
    # Match the processor's 2 Hz source grid, not the interpolated sample count.
    counts = Counter(token for frame in source for token in frame)
    single = {token for token, count in counts.items() if count == 1}
    future = single - source[0]
    return dict(singletons=len(single), future_singletons=len(future),
                future_singletons_at_zero=len(future & observed[0]),
                singletons_at_every_step=len(single.intersection(*observed)),
                extra_at_zero=len(observed[0] - source[0]))


def compare_content(new, ref, scenario, sampling):
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array

    compare_array(ego_state_to_state_array(new.ego_state), ego_state_to_state_array(ref.ego_state), "ego")
    compare_array(get_trajectory_as_array(new.trajectory, sampling, new.timepoint),
                  get_trajectory_as_array(ref.trajectory, sampling, ref.timepoint), "PDM trajectory")
    check(sorted(new.route_lane_ids) == sorted(ref.route_lane_ids), "Route lane IDs differ")

    def centerline(cache):
        return [(p.x, p.y, p.heading) for p in cache.centerline.discrete_path]

    def areas(cache):
        # Strict representation check; WKB differences need inspection, not automatic repair.
        area = cache.drivable_area_map
        check(len(area.tokens) == len(area.map_types) == len(area._geometries), "Invalid drivable map")
        return Counter((kind, token, sha(poly.wkb)) for kind, token, poly in
                       zip(area.map_types, area.tokens, area._geometries))

    compare_array(centerline(new), centerline(ref), "centerline")
    check(areas(new) == areas(ref), "Drivable map IDs/layers/geometry encoding differ")
    counts = {name: compare_frames(getattr(new, name), getattr(ref, name), name)
              for name in ("past_detections_tracks", "current_tracked_objects", "future_tracked_objects")}
    a, b = new.observation, ref.observation
    check(len(a.detections_tracks) == 41, "Wrong observation grid")
    counts["observation"] = compare_frames(a.detections_tracks, b.detections_tracks, "observation")

    def red_lights(obs):
        # These are the route red-light polygons reused by the scorer, not raw signal states.
        lights = obs._occupancy_maps_tl
        check(lights is not None and len(lights) == 41, "Missing red-light grid")
        result = []
        for ids, polygons in lights:
            check(len(ids) == len(polygons), "Invalid red-light geometry")
            result.append(sorted((token, sha(poly.wkb)) for token, poly in zip(ids, polygons)))
        return result

    lights = red_lights(a)
    check(lights == red_lights(b), "Red-light tokens or geometry encoding differ")
    check(scenario.database_interval == 0.5, "Unexpected source sampling")
    source = [set(tracks(scenario.get_tracked_objects_at_iteration(iteration=i))) for i in range(9)]
    observed = [set(tracks(frame)) for frame in a.detections_tracks]
    check(source[0] == set(tracks(new.current_tracked_objects[0])), "Current track IDs differ from source")
    return dict(track_samples=counts, red_light_samples=sum(map(len, lights)),
                interpolation=singleton_report(source, observed))


def plans():
    """Fixed ego-relative (x, y, yaw) probes; no recorded continuation or model."""
    times = [i / 10 for i in range(1, 41)]
    yield "stationary", [(0., 0., 0.) for t in times]
    yield "straight", [(5*t, 0., 0.) for t in times]
    yield "braking", [(5*t - 0.625*t*t, 0., 0.) for t in times]
    for name, sign in (("left", 1), ("right", -1)):
        yield name, [(5*t, sign*0.125*t*t, math.atan2(sign*0.25*t, 5)) for t in times]


def probe(data, sampling, config, poses):
    """Reload for every call: scoring can mutate the observation."""
    import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

    cache = pickle.loads(lzma.decompress(data))
    scorer = PDMScorer(sampling, PDMScorerConfig(**config))
    plan = Trajectory(np.array(poses, dtype=np.float32), sampling)
    table, states = pdm_score(cache, plan, sampling, PDMSimulator(sampling), scorer,
                              LogReplayTrafficAgents(sampling))
    check(len(table) == 1, "Expected one scorer result")
    values = [float(table.iloc[0][key]) for key in METRICS]
    return values, states


def compare_probe(new, ref, label):
    values, states = new
    old_values, old_states = ref
    check(len(values) == len(old_values) == len(METRICS), "Wrong metric count")
    metric_delta = compare_array(values, old_values, label + " metrics")
    state_delta = compare_array(states, old_states, label + " states")
    return dict(new=dict(zip(METRICS, values)), reference=dict(zip(METRICS, old_values)),
                max_metric_delta=metric_delta, max_state_delta=state_delta)


def run_probes(data, old, sampling, settings):
    check(settings["human_penalty_filter"] is True, "Unexpected benchmark filter")
    results = {}
    for enabled in (True, False):
        config = dict(settings, human_penalty_filter=enabled)
        for name, poses in plans():
            label = f"{name}/human_penalty_filter={enabled}"
            print("PROBE", label, flush=True)
            results[label] = compare_probe(probe(data, sampling, config, poses),
                                           probe(old, sampling, config, poses), label)
    check(len(results) == 10, "Incomplete probe set")
    return results


def timing_rows(manifest):
    """Round-robin maps, one deterministic point per historical memory session."""
    records = manifest["records"]
    tokens = Counter(r["token"] for r in records)
    sessions = {}
    for row in sorted(records, key=lambda r: r["token"]):
        if row["role"] != "memory":
            continue
        sid, log, token = row["session_id"], row["log_name"], row["token"]
        check(re.fullmatch(r"[0-9.]+_veh-[0-9]+_[0-9]+_[0-9]+", log) and log.rsplit("_", 2)[0] == sid,
              "Unexpected pilot session/log")
        check(re.fullmatch(r"[0-9a-f]{16}", token) and tokens[token] == 1, "Invalid or duplicate pilot token")
        roles = {role for role, ids in manifest["allocation"].items() if sid in ids}
        check(roles == {"memory"}, "Ambiguous timing session")
        sessions.setdefault(sid, row)
    for r in records:
        if r["session_id"] in sessions or r["log_name"].rsplit("_", 2)[0] in sessions:
            check(r["role"] == "memory", "Mixed timing session roles")
    groups = {}
    for row in sessions.values():
        groups.setdefault(row["map_name"], []).append(row)
    selected = []
    while len(selected) < min(8, len(sessions)):
        for name in sorted(groups):
            if groups[name] and len(selected) < 8:
                selected.append(groups[name].pop(0))
    check(len(selected) >= 2, "Need at least two memory sessions")
    return selected


def build_one(out, sampling, row, raw, expected_index):
    import numpy as np
    from navsim.common.dataclasses import Scene, SensorConfig
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    window = scene_window(pickle.loads(raw), row, expected_index)
    build_start = time.perf_counter()
    scene = Scene.from_scene_dict_list(window, None, 4, 10, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, map_root=str(MAPS), map_version=VERSION)
    check(scenario.token == row["token"] and scenario.log_name == row["log_name"], "Wrong scenario")
    dest = out / "offline_only"
    processor = MetricCacheProcessor(str(dest), False, sampling)
    proc_start = time.perf_counter()
    cache = processor.compute_metric_cache(scenario)
    computed = time.perf_counter()
    validate(cache, row)
    path = dest / row["log_name"] / "unknown" / row["token"] / "metric_cache.pkl"
    check(cache.file_path == path, "Unexpected output path")
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("xb") as stream:
        stream.write(lzma.compress(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL), preset=0))
    written = time.perf_counter()
    data = path.read_bytes()
    new = pickle.loads(lzma.decompress(data))
    validate(new, row)
    check(np.array_equal(cache.human_trajectory.poses, new.human_trajectory.poses), "Roundtrip changed poses")
    return scenario, new, data, computed-proc_start, written-build_start


def run_timing(out, sampling, manifest, start):
    import resource

    rows = timing_rows(manifest)
    with (out / "selection.json").open("x") as stream:
        json.dump(dict(split_sha256=SPLIT_SHA, rows=rows), stream, indent=2)
    results = []
    seen = set()
    with (out / "timings.jsonl").open("x") as stream:
        for row in rows:
            log, name = row["log_name"], row["map_name"]
            print("MEMORY TIMING", len(results)+1, "/", len(rows), name, row["token"], flush=True)
            before = time.perf_counter()
            raw = (ROOT / "drivemem_data/navsim_logs/trainval" / (log + ".pkl")).read_bytes()
            digest = sha(raw)
            check(digest == manifest["log_sha256"][log], "Changed timing source pickle")
            scenario, new, data, processor_s, scene_s = build_one(out, sampling, row, raw, None)
            elapsed = time.perf_counter() - before
            item = dict(token=row["token"], session_id=row["session_id"], log=log, log_sha256=digest,
                        map_name=name, first_map_in_process=name not in seen,
                        current_objects=len(new.current_tracked_objects[0].tracked_objects.tracked_objects),
                        cache_bytes=len(data), cache_sha256=sha(data), processor_seconds=processor_s,
                        scene_to_disk_seconds=scene_s, log_to_roundtrip_seconds=elapsed)
            print(json.dumps(item, allow_nan=False), file=stream, flush=True)
            print("objects=%d scene_to_disk=%.3fs roundtrip_with_log=%.3fs" %
                  (item["current_objects"], scene_s, elapsed), flush=True)
            seen.add(name)
            results.append(item)
            del scenario, new, data, raw

    def summary(items):
        result = {}
        for field in ("processor_seconds", "scene_to_disk_seconds", "log_to_roundtrip_seconds", "cache_bytes"):
            values = [item[field] for item in items]
            result[field] = dict(min=min(values), median=statistics.median(values), max=max(values))
        return result

    result = dict(scope="timing_only_not_bank_admission", split_sha256=SPLIT_SHA, sessions=len(results),
                  maps=Counter(r["map_name"] for r in results), measurements=summary(results),
                  total_seconds=time.perf_counter()-start,
                  peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for first, key in ((True, "first_map_use"), (False, "repeat_map_use")):
        values = [r["scene_to_disk_seconds"] for r in results if r["first_map_in_process"] == first]
        result[key] = dict(n=len(values), median_seconds=statistics.median(values) if values else None)
    report = json.dumps(result, indent=2, allow_nan=False)
    with (out / "timing_summary.json").open("x") as stream:
        stream.write(report)
    print(report)


def main(out, mode):
    import resource
    from importlib import metadata

    start = time.perf_counter()
    check(mode in ("smoke", "timing"), "Unknown run mode")
    prefix = "dataastra-a53c." if mode == "timing" else "dataastra-a53b."
    check(out.parent == ROOT and out.name.startswith(prefix) and out.resolve() == out,
          "Expected a new isolated output directory")
    check(out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0, "Unsafe output permissions")
    check(os.environ["NUPLAN_MAPS_ROOT"] == str(MAPS), "Unexpected map root")
    check(not (out / "offline_only").exists(), "Do not reuse output")

    import numpy as np
    import yaml
    import navsim
    # Load runtime dependencies before the first timed scene, as in A5.3b.
    import navsim.planning.metric_caching.metric_cache_processor
    import navsim.planning.scenario_builder.navsim_scenario
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    check(Path(navsim.__file__).resolve().parent == Path.cwd() / "navsim", "Unexpected NAVSIM import")
    config = Path("navsim/planning/script/config")
    params = yaml.safe_load((config / "common/default_common.yaml").read_bytes())["proposal_sampling"]
    check((params["num_poses"], params["interval_length"]) == (40, 0.1), "Sampling changed")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    options = yaml.safe_load((config / "pdm_scoring/scorer/pdm_scorer.yaml").read_bytes())["config"]
    settings = {k: v for k, v in options.items() if not k.startswith("_")}
    versions = {}
    for package in ("nuplan-devkit", "numpy", "shapely", "geopandas", "pandas", "scipy", "PyYAML"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unknown"
    environment = dict(python=sys.version, packages=versions,
                       map_manifest_sha256=sha((MAPS / (VERSION + ".json")).read_bytes()),
                       scorer_settings=settings, sampling=[40, 0.1])
    with (out / "environment.json").open("x") as stream:
        json.dump(environment, stream, indent=2, allow_nan=False)
    if mode == "timing":
        return run_timing(out, sampling, pilot_manifest(PILOT), start)
    row, raw, old, split_sha, reference_path = verified_inputs(
        PILOT, ROOT / "drivemem_data/navsim_logs/trainval" / (LOG + ".pkl"))
    print("PILOT MEMORY INPUTS VERIFIED", LOG, TOKEN, flush=True)
    scenario, new, data, processor_s, scene_s = build_one(out, sampling, row, raw, INDEX)
    reference = pickle.loads(lzma.decompress(old))
    validate(reference, row)
    print("CACHE ROUNDTRIP OK; comparing offline content", flush=True)
    check(np.allclose(new.human_trajectory.poses, reference.human_trajectory.poses, rtol=0, atol=1e-6),
          "Reference pose mismatch")
    content = compare_content(new, reference, scenario, sampling)
    print("CONTENT MATCH", json.dumps(content), flush=True)
    results = run_probes(data, old, sampling, settings)
    with (out / "probes.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    check(sha(reference_path.read_bytes()) == REF_SHA, "Historical reference changed during run")
    result = dict(scope="offline_smoke_only_not_bank_admission", log=LOG, token=TOKEN,
                  timestamp_us=row["timestamp_us"], split_sha256=split_sha, log_sha256=sha(raw),
                  reference_sha256=sha(old), cache_sha256=sha(data), cache_bytes=len(data),
                  map_name=row["map_name"], map_version=VERSION, sampling=[40, 0.1],
                  processor_seconds=processor_s, scene_to_disk_seconds=scene_s,
                  total_seconds=time.perf_counter()-start, peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  content=content, probe_pairs=len(results), metric_count_per_pair=len(METRICS),
                  max_metric_delta=max(r["max_metric_delta"] for r in results.values()),
                  max_state_delta=max(r["max_state_delta"] for r in results.values()))
    report = json.dumps(result, indent=2, allow_nan=False)
    with (out / "verified.json").open("x") as stream:
        stream.write(report)
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
