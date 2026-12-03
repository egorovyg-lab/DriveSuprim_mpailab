"""Operator-only linkage smoke for one predetermined archived TRAIN scene."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
from inspect import getsourcefile, signature
import json
import lzma
from io import BytesIO
import os
from pathlib import Path
import pickle
import re
import sys
from time import monotonic, process_time
from typing import Callable, Collection

from . import cross_traffic_archive as archive


AUDIT_ID = "drexdrive-cross-traffic/binding-smoke-v0"
PRIOR = "drex-cross-traffic-archive-report.QsKJGS"
PRIOR_REV = "3ef701a55a2a0b91b58e076bcf9331118580debd"
ROWS, SCENES, DRIVES, POOL = 41664, 651, 32, 64
PINS = {
    "archive_identity_sha256": archive.ANCHOR,
    "audit_request_sha256": "b987ad5b8219605d64f25e674a1b3b0fb13a55a53ada1d3c3f1ef339650c72e1",
    "package_manifest_sha256": "e49db0dbe49f4076794ad3c3c02e77558a4c57008e8023c1082d4ada7e88325c",
    "historical_report_sha256_observed": "b1a3d3301f1cbf7367288492a366c53e4cd6ffa48c8ae46795b465cd4ac9ea91",
}
COUNTS = {
    "scenes": SCENES, "drives": DRIVES, "unique_scene_local_selectors": ROWS,
    "candidate_rows_per_scene": {"min": POOL, "max": POOL},
    "stored_vectors": {"complete": ROWS, "missing": 0, "invalid": 0},
}
TOOLS = archive.SOURCE / "tools"
CACHE_ROOT = Path("/workspace/exp_v2/drivemem_memory")
TREE_PINS = {
    "archive_tools": "8d11ef93019fae4e9ab199dd5fb28ba7952ad49539f5aee28783437367e72b45",
    "navsim": "2364496b091658ad8d4bcf39b99f3885144f7fbb7392f2bf8878e10416ee0e98",
}
REVIEW = "archive-reader-contract-reviewed"
SAMPLING_TARGET = "nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling"
require = archive.require


def select_token(tokens: Collection[str]) -> str:
    archive.require(bool(tokens), "empty pinned TRAIN membership")
    return min((sha256(f"{AUDIT_ID}:{token}".encode("ascii")).digest(), token)
               for token in tokens)[1]


def canonical_sha(obj: object) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
                  .encode("utf-8")).hexdigest()


def metadata(load: Callable[[Path, str], bytes], staging: Path, tick: Callable[[], None]) -> tuple:
    prior = archive.document(load(staging / "prior.json", "cannot read staged QsKJGS receipt"),
                             "invalid QsKJGS receipt")
    expected = dict(PINS, **COUNTS, audit_id=archive.AUDIT_ID, revision=PRIOR_REV,
                    split=archive.SPLIT, status="complete", historical_metric_parity_reported=ROWS,
                    inventory_sha256=archive.INVENTORY_SHA, stored_vector_columns=list(archive.METRICS))
    require(all(prior.get(k) == v for k, v in expected.items()) and prior.get("pilot_ready") is False,
            "QsKJGS aggregate identity or coverage mismatch")

    def pinned_load(path: Path, reason: str) -> bytes:
        pins = {
            archive.SOURCE / "artifacts/identity.json": PINS["archive_identity_sha256"],
            archive.SOURCE / "audit_request.json": PINS["audit_request_sha256"],
            archive.PACKAGE / "package_manifest.json": PINS["package_manifest_sha256"],
            archive.SOURCE / "artifacts/report.json": PINS["historical_report_sha256_observed"],
        }
        data = load(path, reason)
        require(sha256(data).hexdigest() == pins[path], "frozen archive metadata SHA mismatch")
        return data

    request, pins = archive.checked_request(pinned_load, identity_pin=archive.ANCHOR, expected_rows=ROWS)
    require(all(pins[k] == v for k, v in PINS.items()), "frozen archive metadata SHA mismatch")
    data = load(staging / "inventory.json", "cannot read staged TRAIN inventory")
    require(sha256(data).hexdigest() == archive.INVENTORY_SHA, "inventory SHA mismatch")
    inventory = archive.document(data, "invalid TRAIN inventory")
    counts = archive.scan(request, inventory, source_pin=archive.ANCHOR, expected_scenes=SCENES,
                          expected_drives=DRIVES, expected_rows=ROWS, tick=tick)
    require(all(counts[k] == v for k, v in COUNTS.items()), "archive pool/vector coverage mismatch")
    universe = {row["token"]: row for row in inventory["records"]}
    token = select_token(universe)
    return (token, universe[token], next(r for r in request["records"] if r["token"] == token),
            [r for r in request["candidates"] if r["token"] == token])


def tree_sha(root: Path, tick: Callable[[], None]) -> str:
    require(root.resolve(strict=True) == root and root.is_dir(), "invalid pinned runtime source root")
    files = {}
    for folder, dirs, names in os.walk(root, onerror=lambda err: require(False, "cannot walk runtime source")):
        tick()
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__"))
        for dirname in dirs:
            require(not (Path(folder) / dirname).is_symlink(), "linked runtime source directory")
        for name in sorted(set(names) - {".git", "__pycache__"}):
            path = Path(folder) / name
            require(not path.is_symlink() and path.is_file(), "invalid runtime source file")
            digest = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    tick()
                    digest.update(block)
            files[path.relative_to(root).as_posix()] = digest.hexdigest()
    require(bool(files), "empty runtime source tree")
    return canonical_sha(files)


def check_environment() -> None:
    require(os.environ.get("PYTHONPATH") == f"{TOOLS}:{archive.REPO}"
            and Path.cwd() == archive.REPO and Path(sys.executable) == archive.PYTHON
            and sys.platform == "linux" and sys.version_info[:3] == (3, 9, 23)
            and sys.flags.dont_write_bytecode and sys.flags.no_user_site
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and Path(__file__).resolve() == archive.REPO / "scripts/drex_drive/cross_traffic_binding_smoke.py",
            "use the pinned Astra CPU environment")


def reader(tick: Callable[[], None]) -> tuple:
    navsim = archive.REPO / "navsim"
    require(tree_sha(TOOLS, tick) == TREE_PINS["archive_tools"]
            and tree_sha(navsim, tick) == TREE_PINS["navsim"], "Astra runtime source tree mismatch")
    spec = find_spec("navsim")
    require(spec is not None and list(spec.submodule_search_locations or ()) == [str(navsim)],
            "unexpected NAVSIM module origin")
    for name in ("rollout_replay", "real_data", "transfer"):
        spec = find_spec(name)
        require(spec is not None and spec.origin == str(TOOLS / f"{name}.py"),
                "unexpected archive reader module origin")
    replay, real_data = import_module("rollout_replay"), import_module("real_data")
    for fn, source, argc in ((replay.bound_context, "rollout_replay", 3),
                             (replay.config_core, "rollout_replay", 1),
                             (real_data.load_inputs, "real_data", 4)):
        require(getsourcefile(fn) == str(TOOLS / f"{source}.py")
                and fn.__module__ == source, "unexpected archive reader function origin")
        signature(fn).bind(*([None] * argc))
    return replay.bound_context, replay.config_core, real_data.load_inputs, ("pdm_score", *real_data.METRICS)


def frame_contract(core: object) -> dict:
    # Source semantics: navsim/evaluate/pdm_score.py::transform_trajectory prepends t0
    # to the absolute transformation of 40 relative future poses, from the rear axle.
    require(isinstance(core, Mapping) and core.get("traffic_agents") == "non_reactive",
            "archive request is not nonreactive")
    sample = core.get("agent_sampling")
    if sample == "${proposal_sampling}":
        sample = core.get("proposal_sampling")
    require(isinstance(sample, Mapping)
            and sample.get("_target_", SAMPLING_TARGET) == SAMPLING_TARGET
            and not (set(sample) - {"_target_", "_convert_", "num_poses", "interval_length", "time_horizon"})
            and type(sample.get("num_poses")) is int and sample["num_poses"] == 40
            and archive.finite_number(sample.get("interval_length"))
            and abs(sample["interval_length"] - 0.1) <= 1e-9
            and archive.finite_number(sample.get("time_horizon", 4.0))
            and abs(sample.get("time_horizon", 4.0) - 4.0) <= 1e-9,
            "archive future sampling does not match the 40-pose frame/time contract")
    return {"traffic_agents": "non_reactive", "frame": "ego_rear_axle_relative",
            "future_poses": 40, "first_s": 0.1, "last_s": 4.0, "step_s": 0.1,
            "includes_t0_pose": False, "prototype_equivalence": False,
            "config_core_sha256": canonical_sha(core)}


def local_key(value: object) -> tuple:
    require((type(value) is int and value >= 0) or (type(value) is str and bool(value.strip())),
            "invalid candidate local ID")
    return (type(value).__name__, value)


def pose_link(rows: list[dict], baseline: object, vocab, metric_keys: tuple, np) -> dict:
    require(len(rows) == POOL, "selected scene does not have exactly 64 archive rows")
    base = local_key(baseline)
    indices = {}
    for row in rows:
        key, index = local_key(row["candidate_local"]), row["candidate_vocab"]
        require(key not in indices and type(index) is int and index >= 0
                and tuple(row["metric_keys"]) == metric_keys, "candidate ID/index/metric binding mismatch")
        indices[key] = index
    require(base in indices, "stock baseline ID missing from selected archive rows")
    linked = []
    for key, index in sorted(indices.items()):
        try:
            # Same numeric conversion as raw_score_details; explicit LE f64 for a canonical digest.
            poses = np.asarray(vocab[index], dtype=float)
        except (IndexError, KeyError, TypeError, ValueError, OverflowError):
            raise archive.GateError("archive vocab index or pose conversion failed") from None
        require(poses.shape == (40, 3) and np.isfinite(poses).all(), "invalid archive pose shape or finiteness")
        digest = sha256(poses.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
        linked.append([key, index, key == base, digest])
    return {"linked_candidate_rows": len(linked), "stock_baseline_linked": True,
            "canonical_candidate_pose_link_sha256": canonical_sha(linked),
            "historical_per_row_pose_hashes_witnessed": False}


def current_time(cache, *, log_name: str, token: str, records: tuple[dict, ...]) -> dict:
    require(cache.log_name == log_name and getattr(cache, "token", token) == token,
            "selected cache log/token mismatch")
    t0 = cache.timepoint.time_us
    ego_time = cache.ego_state.time_point.time_us
    require(type(t0) is int and t0 >= 0 and type(ego_time) is int and ego_time == t0,
            "cache and ego initial timestamps disagree or are invalid")
    recorded = [row["timestamp_us"] for row in records if "timestamp_us" in row]
    require(all(type(t) is int and t == t0 for t in recorded), "archive record and cache timestamps disagree")
    frames = cache.current_tracked_objects
    require(isinstance(frames, list) and len(frames) == 1, "cache must have exactly one current actor frame")
    checked = missing = 0
    for actor in frames[0].tracked_objects:
        t = getattr(getattr(actor, "metadata", None), "timestamp_us", None)
        if t is None:
            missing += 1
        else:
            require(type(t) is int and t == t0, "current actor timestamp disagrees with cache t0")
            checked += 1
    return {"cache_ego_time_matched": True, "archive_timestamp": "matched" if recorded else "not_present",
            "current_actor_frames": 1, "actor_timestamps_checked": checked,
            "actor_timestamps_missing": missing,
            "actor_timestamp_evidence": ("not_observed" if checked == 0 else "partial" if missing else "matched"),
            "upstream_annotation_and_velocity_causality_verified": False}


def cache_entry(entry: object, inv: dict, record: dict, scene: dict) -> tuple[Path, str, str]:
    pin, log = inv.get("cache_sha256"), scene.get("log_name")
    require(isinstance(entry, Mapping) and isinstance(pin, str) and re.fullmatch(r"[a-f0-9]{64}", pin)
            and entry.get("sha256") == pin and isinstance(log, str) and bool(log.strip())
            and all("log_name" not in row or row["log_name"] == log for row in (inv, record))
            and ("cache_sha256" not in record or record["cache_sha256"] == pin),
            "selected archive cache index / inventory / log mismatch")
    raw_path = entry.get("path")
    require(isinstance(raw_path, (str, Path)), "missing selected archive cache path")
    path = Path(raw_path)
    require(path.is_absolute() and path.is_relative_to(CACHE_ROOT)
            and path.resolve(strict=True) == path and path.is_file()
            and all("cache_path" not in row or row["cache_path"] == str(path) for row in (inv, record)),
            "selected cache path outside canonical TRAIN binding")
    return path, pin, log


def read_cache(path: Path, pin: str, tick: Callable[[], None]):
    # Exactly one trusted immutable cache, deserialized only after checking those same compressed bytes.
    with path.open("rb") as stream:
        data = stream.read((128 << 20) + 1)
    tick()
    require(len(data) <= (128 << 20) and sha256(data).hexdigest() == pin, "selected cache byte SHA mismatch")
    with lzma.open(BytesIO(data), "rb") as stream:
        return pickle.load(stream)


def bind_one(selection: tuple, bound_context: Callable, config_core: Callable, load_inputs: Callable,
             metric_keys: tuple, np, tick: Callable[[], None], report: dict) -> None:
    token, inv, record, rows = selection
    require(len(rows) == POOL and all(r["token"] == token for r in rows),
            "attempt must bind exactly one selected 64-row scene")
    tick()
    try:
        manifest, scenes, vocab, template, caches = bound_context(archive.PACKAGE, archive.REPO, [rows[0]])
    except Exception:
        raise archive.GateError("one-scene archive reader contract failed") from None
    require(isinstance(scenes, Mapping) and token in scenes and isinstance(scenes[token], dict)
            and isinstance(caches, Mapping) and set(caches) == {token}, "one-scene archive binding mismatch")
    scene = scenes[token]
    require(all(k not in scene or scene[k] == v for k, v in
                (("token", token), ("session_id", inv["session_id"]))), "bound archive scene identity mismatch")
    cache_path, cache_pin, log = cache_entry(caches[token], inv, record, scene)
    try:
        core = config_core(template)
    except Exception:
        raise archive.GateError("immutable archive template config_core contract failed") from None
    report["frame_time_contract"] = frame_contract(core)
    tick()
    try:
        sample = load_inputs(archive.PACKAGE, token, manifest, vocab)
    except Exception:
        raise archive.GateError("selected-scene stock baseline reader contract failed") from None
    require(isinstance(sample, Mapping) and "baseline_local" in sample, "archive reader did not return stock baseline ID")
    report.update(pose_link(rows, sample["baseline_local"], vocab, metric_keys, np))
    tick()
    cache = read_cache(cache_path, cache_pin, tick)
    report["initial_timestamp_checks"] = current_time(cache, log_name=log, token=token, records=(record, scene))
    tick()
    report.update(verified_cache_bytes=1, linked_scenes=1, status="complete")


def receipt() -> dict:
    return {"audit_id": AUDIT_ID, "status": "incomplete", "split": archive.SPLIT,
            "pilot_ready": False, "model": None, "scorer_executed": False, "seed": None,
            "open_gates": ["causal_observation_producer_origin_and_time",
                           "causal_scene_family_frozen_before_score_deltas",
                           "historical_per_row_pose_hashes_not_independently_witnessed"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--remaining", type=int, required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--review", default="")
    args = parser.parse_args()
    if not re.fullmatch(r"/tmp/drex-cross-traffic-binding\.[A-Za-z0-9]+", args.staging):
        return 2
    staging = Path(args.staging)
    report, start, cpu = receipt(), monotonic(), process_time()

    def tick() -> None:
        require(monotonic() - start < args.remaining, "wall budget reached")

    def load(path: Path, reason: str) -> bytes:
        tick()
        data = archive.read_metadata(path, reason)
        tick()
        return data

    phase = "metadata preflight"
    try:
        require(re.fullmatch(r"[0-9a-f]{40}", args.revision) is not None
                and 0 < args.remaining <= args.budget <= 120, "invalid smoke revision or wall budget")
        check_environment()
        report.update(revision=args.revision, requested_wall_s=args.budget)
        selection = metadata(load, staging, tick)
        report.update(PINS, **COUNTS, inventory_sha256=archive.INVENTORY_SHA,
                      readiness_checkpoint=PRIOR, readiness_revision=PRIOR_REV, selected_scenes=1)
        require(args.review == REVIEW, "blocked: independent Astra archive reader contract review missing")
        phase = "pinned Astra archive reader"
        context, config, baseline, keys = reader(tick)
        np = import_module("numpy")
        report.update(runtime_trees_sha256=TREE_PINS, python="3.9.23", numpy=np.__version__,
                      reader_contract="operator_attested_not_independently_audited_by_smoke")
        phase = "selected scene linkage"
        bind_one(selection, context, config, baseline, keys, np, tick, report)
    except archive.GateError as exc:
        # Only accept our fixed reasons (including the readiness helper's exact exception type).
        report["first_failure"] = str(exc)
    except Exception:
        report["first_failure"] = f"unverified {phase} contract or runtime error"
    report.update(runtime_wall_s=round(monotonic() - start, 3), runtime_cpu_s=round(process_time() - cpu, 3))
    with (staging / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
