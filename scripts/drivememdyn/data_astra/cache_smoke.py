"""Offline only: rebuild ONE trusted pilot memory cache. No model, retrieval or test inputs."""
import hashlib
import json
import lzma
import os
import pickle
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
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
           "lane_keeping", "history_comfort", "pdm_score")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified_inputs(pilot, log_path):
    # Do not deserialize anything until its authorized identity and SHA have been checked.
    splits = (pilot / "splits.json").read_bytes()
    digest = sha(splits)
    identity = json.loads((pilot / "split_identity.json").read_bytes())
    check(digest == identity["splits"] and digest.startswith("00b88133"), "Unexpected pilot split")
    manifest = json.loads(splits)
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
    check(sha(raw) == manifest["log_sha256"][LOG], "Changed source pickle")
    info = json.loads((pilot / "cache_index.json").read_bytes())[TOKEN]
    path = Path(info["path"]).resolve(strict=True)
    base = (pilot / "metric_cache").resolve(strict=True)
    check(path.is_relative_to(base) and path.parts[-4:] == (LOG, "unknown", TOKEN, "metric_cache.pkl"),
          "Unexpected reference path")
    old = path.read_bytes()
    check(sha(old) == info["sha256"], "Changed reference cache")
    return row, raw, old, digest


def scene_window(frames, row):
    check([i for i, f in enumerate(frames) if f["token"] == TOKEN] == [INDEX], "Token/index mismatch")
    window = frames[INDEX-3:INDEX+11]
    check(len(window) == 14 and len(window[3]["roadblock_ids"]) > 0, "Invalid 4+10 scene")
    check(all(f["log_name"] == LOG and f["map_location"] == row["map_name"] for f in window),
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
    check(cache.log_name == LOG and Path(cache.file_path).parent.name == TOKEN, "Wrong cache identity")
    check(cache.timepoint.time_us == int(row["timestamp_us"]) == cache.ego_state.time_point.time_us,
          "Wrong cache time")
    params = cache.map_parameters
    check(params.map_name == row["map_name"] and params.map_version == VERSION, "Wrong map")
    check(len(cache.future_tracked_objects) == 40 and len(cache.current_tracked_objects) == 1,
          "Wrong observation horizon")
    poses = cache.human_trajectory.poses
    check(poses.shape == (8, 3) and np.isfinite(poses).all(), "Invalid 4s recorded trajectory")
    check(cache.human_trajectory.trajectory_sampling.interval_length == 0.5, "Wrong ego time step")


def probe(cache, sampling, config):
    """Fixed zero-displacement probe. Never choose a trajectory from recorded future."""
    import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

    scorer = PDMScorer(sampling, PDMScorerConfig(**config))
    plan = Trajectory(np.zeros((40, 3), dtype=np.float32), sampling)
    table, states = pdm_score(cache, plan, sampling, PDMSimulator(sampling), scorer,
                              LogReplayTrafficAgents(sampling))
    values = np.array([float(table.iloc[0][key]) for key in METRICS])
    check(np.isfinite(values).all() and np.isfinite(states).all(), "Nonfinite scorer probe")
    return values, states


def main(out):
    import resource

    start = time.perf_counter()
    check(out.parent == ROOT and out.name.startswith("dataastra-a53.") and out.resolve() == out,
          "Expected a new isolated output directory")
    check(out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0, "Unsafe output permissions")
    check(os.environ["NUPLAN_MAPS_ROOT"] == str(MAPS), "Unexpected map root")
    check(not (out / "offline_only").exists(), "Do not reuse output")
    row, raw, old, split_sha = verified_inputs(PILOT, ROOT / "drivemem_data/navsim_logs/trainval" / (LOG + ".pkl"))
    print("PILOT MEMORY INPUTS VERIFIED", LOG, TOKEN, flush=True)

    import numpy as np
    import yaml
    import navsim
    from navsim.common.dataclasses import Scene, SensorConfig
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    check(Path(navsim.__file__).resolve().parent == Path.cwd() / "navsim", "Unexpected NAVSIM import")
    config = Path("navsim/planning/script/config")
    params = yaml.safe_load((config / "common/default_common.yaml").read_bytes())["proposal_sampling"]
    check((params["num_poses"], params["interval_length"]) == (40, 0.1), "Sampling changed")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    options = yaml.safe_load((config / "pdm_scoring/scorer/pdm_scorer.yaml").read_bytes())["config"]
    settings = {k: v for k, v in options.items() if not k.startswith("_")}
    window = scene_window(pickle.loads(raw), row)
    build_start = time.perf_counter()
    scene = Scene.from_scene_dict_list(window, None, 4, 10, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, map_root=str(MAPS), map_version=VERSION)
    check(scenario.token == TOKEN and scenario.log_name == LOG, "Wrong scenario")
    dest = out / "offline_only"
    processor = MetricCacheProcessor(str(dest), False, sampling)
    proc_start = time.perf_counter()
    cache = processor.compute_metric_cache(scenario)
    computed = time.perf_counter()
    validate(cache, row)
    path = dest / LOG / "unknown" / TOKEN / "metric_cache.pkl"
    check(cache.file_path == path, "Unexpected output path")
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("xb") as stream:
        stream.write(lzma.compress(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL), preset=0))
    written = time.perf_counter()
    data = path.read_bytes()
    new = pickle.loads(lzma.decompress(data))
    validate(new, row)
    reference = pickle.loads(lzma.decompress(old))
    validate(reference, row)
    print("CACHE ROUNDTRIP OK; checking one fixed offline scorer probe", flush=True)
    check(np.array_equal(cache.human_trajectory.poses, new.human_trajectory.poses), "Roundtrip changed poses")
    check(np.allclose(new.human_trajectory.poses, reference.human_trajectory.poses, rtol=0, atol=1e-6),
          "Reference pose mismatch")
    values, states = probe(new, sampling, settings)
    old_values, old_states = probe(reference, sampling, settings)
    delta = float(np.max(np.abs(values - old_values)))
    check(delta <= 1e-6 and states.shape == old_states.shape
          and np.allclose(states, old_states, rtol=0, atol=1e-6),
          f"Offline probe mismatch; max metric delta={delta}")
    result = dict(scope="offline_smoke_only_not_bank_admission", log=LOG, token=TOKEN,
                  timestamp_us=row["timestamp_us"], split_sha256=split_sha, log_sha256=sha(raw),
                  reference_sha256=sha(old), cache_sha256=sha(data), cache_bytes=len(data),
                  map_name=row["map_name"], map_version=VERSION, sampling=[40, 0.1],
                  processor_seconds=computed-proc_start, scene_to_disk_seconds=written-build_start,
                  total_seconds=time.perf_counter()-start, peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  probe="zero_displacement_log_replay", metric_count=len(values), max_metric_delta=delta)
    with (out / "verified.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
