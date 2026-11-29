"""Manual, offline staging for archived TRAIN route A/C (no submission/transfer)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
from importlib.util import find_spec
from math import ceil, isclose
import os
from pathlib import Path
import platform
from random import Random
import re
from statistics import mean
import sys
from time import monotonic

from . import curve_coverage as coverage
from . import fresh_conditional as common
from . import route_ac as ac
from .route_geometry import GeometryError, corners, require


night, straight = ac.night, ac.straight
EXPERIMENT = "drex-train651-route-ac-v1"
SPLIT = "archived TRAIN; diagnostic"
METRICS, PDM, PROTECTED = common.METRICS, common.PDM, common.PROTECTED
FILES = ("route_ac_worker.py", "route_ac.py", "route_geometry.py", "run_route_ac.sh",
         "curve_coverage.py", "fresh_conditional.py", "lead_brake_gap_bc.py",
         "navsim_night.py", "navsim_straight.py", "driver.py", "simulation.py", "camera.py")
INPUT_IDS = {"experiment": EXPERIMENT, "split": SPLIT, "source_sha256": coverage.ANCHOR}
need, exact, read, pin, finite, ident, token_id = (
    common.need, common.exact, common.read, common.pin, common.finite, common.ident, common.token_id)
write = night.write_brake_gap_artifact


def code(revision, diff):
    return {"revision": ident(revision, "code revision", r"[0-9a-f]{40}"),
            "scoped_diff_sha256": pin(diff, "scoped diff"),
            "files": {f: night.file_sha256(Path(__file__).with_name(f)) for f in FILES}}


def keyed(rows, keys, label):
    need(isinstance(rows, list), f"{label}: records required")
    result = {}
    for row in rows:
        exact(row, keys, label)
        token = token_id(row["token"])
        need(token not in result, f"{label}: duplicate token")
        result[token] = row
    need(list(result) == sorted(result), f"{label}: sort by token")
    return result


def same_ids(obj, fields, label):
    exact(obj, (*INPUT_IDS, *fields), label)
    need(all(obj[k] == v for k, v in INPUT_IDS.items()), f"{label}: not the frozen archived TRAIN")


def trusted_inputs(args):
    approval, sha = read(args.approval, args.approval_sha256)
    same_ids(approval, ("reviewer", "steward", "review_ref", "provenance_sha256", "pack_sha256",
                        "inventory_sha256", "template_sha256", "runtime", "scorer", "code", "budgets_s"), "approval")
    need(ident(approval["reviewer"], "reviewer") != ident(approval["steward"], "steward")
         and approval["reviewer"] == args.reviewer, "operator did not name the independent reviewer")
    ident(approval["review_ref"], "external review record ID")
    need(approval["code"] == code(args.revision, args.diff_sha256), "executing code changed")
    exact(approval["budgets_s"], ("admit", "smoke_predict", "smoke_score", "full_predict", "full_score"), "budgets")
    need(all(type(v) is int and v > 0 for v in approval["budgets_s"].values()), "explicit positive budgets required")
    pin(approval["template_sha256"], "scorer template")
    exact(approval["runtime"], ("identity", "gpu", "gpu_capability", "seed_per_arm"), "runtime bindings")
    need(approval["runtime"]["seed_per_arm"] == ac.SEED, "model seed changed")
    pin(approval["runtime"]["identity"]["weights_sha256"], "DrexMax weights")
    pin(approval["runtime"]["identity"]["upstream_sha256"], "DrexMax upstream")
    for k in ("config_sha256", "navsim_sha256", "tools_sha256"):
        pin(approval["scorer"][k], k)
    return approval, sha


def verified_inventory(inventory):
    same_ids(inventory, ("records",), "inventory")
    universe = keyed(inventory["records"], ("token", "session_id", "cache_sha256", "straight", "curve"), "inventory")
    expected = {**coverage.EXPECTED, "eligible": 23}
    need(len(universe) == 651 and len({r["session_id"] for r in universe.values()}) == 32
         and Counter(r["straight"] for r in universe.values()) == expected, "TRAIN 651/32 or straight counts differ")
    for row in universe.values():
        ident(row["session_id"], "drive")
        pin(row["cache_sha256"], "inventory cache")
        need((row["curve"] is not None) == (row["straight"] == coverage.CURVED), "invalid curve inventory row")
    need(Counter(r["curve"] for r in universe.values() if r["curve"] is not None) ==
         {"geometry_candidate": 22, "initial_pose_misaligned": 130, "route_envelope_intersection": 186,
          "outside_route_envelope": 1}, "observed curve screen changed")
    candidates = {t for t, r in universe.items() if r["curve"] == "geometry_candidate"}
    straight_drives = {r["session_id"] for r in universe.values() if r["straight"] == "eligible"}
    curve_drives = {universe[t]["session_id"] for t in candidates}
    need((len(straight_drives), len(curve_drives), len(curve_drives - straight_drives)) == (14, 14, 11),
         "observed geometry drive coverage changed")
    return universe, candidates


def external_records(args, approval):
    inventory, inv_sha = read(args.inventory, approval["inventory_sha256"])
    pack, pack_sha = read(args.pack, approval["pack_sha256"])
    provenance, prov_sha = read(args.provenance, approval["provenance_sha256"])
    universe, candidates = verified_inventory(inventory)
    same_ids(pack, ("records",), "causal pack")
    same_ids(provenance, ("records", "source_kind", "extractor_sha256", "review_ref"), "provenance")
    need(provenance["source_kind"] == "initial_map_route"
         and provenance["review_ref"] == approval["review_ref"], "unreviewed route source")
    pin(provenance["extractor_sha256"], "extractor")
    payloads = keyed(pack["records"], ("token", "payload"), "causal pack")
    evidence = keyed(provenance["records"], ("token", "cache_sha256", "map_id", "map_sha256",
                     "initial_route_sha256", "payload_sha256"), "provenance")
    need(set(payloads) == set(evidence) == candidates, "exact 22 candidates and provenance rows required")
    for t in sorted(candidates):
        p, ev = ac.causal(payloads[t]["payload"]), evidence[t]
        ident(ev["map_id"], "map ID")
        pin(ev["map_sha256"], "map bytes")
        pin(ev["initial_route_sha256"], "causal initial route source bytes")
        need(ev["payload_sha256"] == straight.digest(p) and ev["cache_sha256"] == universe[t]["cache_sha256"],
             f"reviewed payload/cache linkage mismatch: {t}")
    return universe, payloads, {"inventory_sha256": inv_sha, "pack_sha256": pack_sha, "provenance_sha256": prov_sha}


def budget(clock, message):
    need(monotonic() < clock, f"wall budget exhausted: {message}")


def scorer_environment(args):
    spec, replay = find_spec("navsim"), find_spec("rollout_replay")
    need(spec is not None and spec.submodule_search_locations is not None
         and [Path(p).resolve() for p in spec.submodule_search_locations] == [args.repo / "navsim"]
         and replay is not None and replay.origin is not None
         and Path(replay.origin).resolve() == args.source / "tools" / "rollout_replay.py",
         "Astra imported a different NAVSIM or replay tool")
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Astra worker must explicitly disable CUDA")


def source(args):
    rows, candidates, anchor = straight.source_context(args.package, args.source)
    ids = {r["token"]: r["session_id"] for r in rows}
    need(anchor == coverage.ANCHOR and len(rows) == len(ids) == 651
         and set(ids) <= set(candidates) and len(set(ids.values())) == 32, "archive source identity or membership changed")
    return ids, candidates


def context(args, tokens, candidates, expected):
    from rollout_replay import bound_context, config_core

    _, scenes, _, template, caches = bound_context(args.package, args.repo, [candidates[t][0] for t in tokens])
    needed = set(tokens)
    need(needed <= set(scenes) and set(caches) == needed, "archive context membership mismatch")
    need(night.file_sha256(args.template) == expected["template_sha256"] and
         template == read(args.template, expected["template_sha256"])[0], "archive replay template does not match pin")
    need(straight.digest(config_core(template)) == expected["scorer"]["config_sha256"], "archive scorer config changed")
    return scenes, template, caches


def scorer_identity(args, expected):
    scorer_environment(args)
    actual = {"config_sha256": expected["scorer"]["config_sha256"],
              "navsim_sha256": night.tree_sha256(args.repo / "navsim"),
              "tools_sha256": night.tree_sha256(args.source / "tools"),
              "python": platform.python_version(),
              "versions": {k: version(k) for k in ("numpy", "hydra-core", "shapely", "nuplan-devkit")}}
    need(actual == expected["scorer"], "Astra runtime/scorer does not match pin")


def verified_cache(entry, scene, row):
    token = row["token"]
    path = Path(entry["path"]).resolve(strict=True)
    need(entry["sha256"] == row["cache_sha256"] == night.file_sha256(path), f"cache bytes changed: {token}")
    cache = straight.load_cache({"path": path})
    need(cache.log_name == scene["log_name"] and getattr(cache, "token", token) == token,
         f"cache log/token differs: {token}")
    return cache


def matches_initial(cache, payload, token):
    """Independent cross-check on Astra only. Does not access/export cache.centerline."""
    origin = cache.ego_state.rear_axle
    vehicle = cache.ego_state.car_footprint.vehicle_parameters
    eq = lambda a, b: len(a) == len(b) and all(isclose(x,y,abs_tol=1e-8,rel_tol=0.) for x,y in zip(a,b))
    bounds = night.ego_bounds(cache)
    need(eq([origin.x, origin.y, origin.heading], payload["origin"])
         and eq([bounds["rear_m"], bounds["front_m"], vehicle.width], payload["ego"])
         and eq([cache.ego_state.dynamic_car_state.speed], [payload["speed_mps"]]),
         f"initial ego/cache differs: {token}")
    need(len(cache.current_tracked_objects) == 1, f"unexpected initial observation shape: {token}")
    actors = {}
    for a in cache.current_tracked_objects[0].tracked_objects:
        k, v = a.tracked_object_type.name, getattr(a, "velocity", None)
        need(a.track_token not in actors, f"duplicate initial actor: {token}")
        need(v is not None or k in ("BARRIER", "CZONE_SIGN", "TRAFFIC_CONE", "GENERIC_OBJECT"),
             f"initial actor velocity unknown: {token}")
        actors[a.track_token] = (k, [a.box.center.x,a.box.center.y,a.box.center.heading],
                                 [a.box.length,a.box.width], [v.x,v.y] if v is not None else [0.,0.])
    need(set(actors) == {row["id"] for row in payload["actors"]}, f"initial actor inventory differs: {token}")
    for row in payload["actors"]:
        kind, pose, size, velocity = actors[row["id"]]
        need(kind == row["type"] and eq(pose,row["pose"]) and eq(size,row["size"])
             and eq(velocity,row["velocity"]), f"initial actor/cache differs: {token}")


def envelope(scene, cache, layers):
    import numpy as np

    # Scorer-side static diagnostic only; never contributes route points or prompts.
    n = ceil(scene.reach/.1)
    poses = [scene.route.pose(scene.reach*i/n) for i in range(n+1)]
    footprint = np.asarray([corners(p.x,p.y,p.yaw,scene.rear,scene.front,scene.width/2) for p in poses])
    road = cache.drivable_area_map
    inside = road.points_in_polygons(footprint)
    road_layers = [layers.ROADBLOCK, layers.DRIVABLE_AREA, layers.CARPARK_AREA]
    require(not inside[road.get_indices_of_map_type([layers.INTERSECTION])].any(), "offset_envelope_intersection")
    require(inside[road.get_indices_of_map_type(road_layers)].any(axis=0).all(), "outside_offset_envelope")


def inventory(args, out, started):
    """Record archived cohort membership, without exporting geometry, traces or outcomes."""
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layers
    from rollout_replay import bound_context
    from shapely.geometry import Point

    scorer_environment(args)
    ids, candidates = source(args)
    records = []
    tokens = sorted(ids)
    clock = started + args.budget_seconds
    for i in range(0, len(tokens), 48):
        budget(clock, "archive inventory")
        block = tokens[i:i + 48]
        _, scenes, _, _, caches = bound_context(args.package, args.repo, [candidates[t][0] for t in block])
        need(set(block) <= set(scenes) and set(block) == set(caches), "inventory cache membership mismatch")
        for t in block:
            budget(clock, "archive inventory")
            row = {"token": t, "session_id": ids[t], "cache_sha256": caches[t]["sha256"]}
            cache = verified_cache(caches[t], scenes[t], row)
            _, reason = straight.straight_observation(cache)
            records.append({**row, "straight": reason or "eligible",
                            "curve": coverage.screen_curve(cache, Point, Layers) if reason == coverage.CURVED else None})
        print(f"TRAIN inventory: {min(i + 48, len(tokens))}/{len(tokens)}", flush=True)
    budget(clock, "inventory receipt")
    verified_inventory({**INPUT_IDS, "records": records})
    write(out / "inventory.json", {**INPUT_IDS, "records": records})
    print(f"Archive inventory complete: {out / 'inventory.json'}", flush=True)


def archive_anchors(args, universe, clock):
    binding, plan, book = night.brake_gap_archive(args.straight_archive, verify_traces=True)
    controls = {t for t, row in universe.items() if row["straight"] == "eligible"}
    need({r["token"] for r in plan["scenes"]} == controls, "historical straight control membership changed")
    evaluate, _ = night.archive_evaluator(args, plan)
    for scene in plan["scenes"]:
        t = scene["token"]
        print(f"Archived straight raw parity: {t}", flush=True)
        budget(clock, "straight raw anchors")
        need(scene["session_id"] == universe[t]["session_id"] and
             scene["cache_sha256"] == universe[t]["cache_sha256"], "straight archive lineage differs from inventory")
        ds, evaluate_a = evaluate(scene)
        ref = book["reference"][t]
        a = evaluate_a(book["archived"][t])
        for actual, expected, arm in ((a, ref["scores"][night.BRAKE_GAP_CONTROL], "A"),
                                      (ds, ref["ds"], "DrSu")):
            night.check_brake_gap_metrics(actual, expected, t, arm)
            need(all(actual[k] == expected[k] for k in night.RISK_METRICS), f"NC/TTC baseline mismatch: {t}/{arm}")
    budget(clock, "straight raw anchors")
    return {"archive_binding_sha256": straight.digest(binding), "straight_scenes": len(controls)}


def admit(args, out, started):
    approval, approval_sha = trusted_inputs(args)
    universe, payloads, input_shas = external_records(args, approval)
    clock = started + approval["budgets_s"]["admit"]
    checkpoint = out / "admission_rows"
    scorer_identity(args, approval)
    ids, candidates = source(args)
    need(ids == {t: r["session_id"] for t,r in universe.items()}, "trusted inventory does not cover archived TRAIN")
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layers
    from shapely.geometry import Point

    selected, rejected = [], []
    tokens = sorted(universe)
    for offset in range(0,len(tokens),48):
        budget(clock, "cache inventory")
        block = tokens[offset:offset+48]
        scenes, _, caches = context(args, block, candidates, approval)
        for t in block:
            budget(clock, "cache inventory")
            row = universe[t]
            cache = verified_cache(caches[t], scenes[t], row)
            _, why = straight.straight_observation(cache)
            need((why or "eligible") == row["straight"], f"historical straight filter changed: {t}")
            if why == coverage.CURVED:
                need(coverage.screen_curve(cache, Point, Layers) == row["curve"], f"historical curve membership changed: {t}")
            if t not in payloads:
                continue
            p = payloads[t]["payload"]
            matches_initial(cache,p,t)
            reason = None
            try:
                scene = ac.Scene(p)
                envelope(scene, cache, Layers)
            except GeometryError as exc:
                reason = str(exc)
            entry = {**row, "reason": reason}
            # Exclusive per-candidate artifacts preserve admitted/gated-out partials.
            checkpoint.mkdir(exist_ok=True)
            write(checkpoint / f"{t}.json", entry)
            if reason is None:
                selected.append({**entry, "payload": p})
            else:
                rejected.append(entry)
        print(f"TRAIN inventory verified: {min(offset+48,651)}/651", flush=True)
    need(len(selected)+len(rejected) == 22 and selected, "no qualified route cohort")
    anchors = archive_anchors(args, universe, clock)
    write(out / "manifest.json", {**INPUT_IDS, **input_shas, "approval_sha256": approval_sha,
          "status": "admitted", "attempt": out.name, "runtime": approval["runtime"],
          "code": approval["code"], "scorer": approval["scorer"], "template_sha256": approval["template_sha256"],
          "budgets_s": approval["budgets_s"], "anchors": anchors, "selected": selected, "gated_out": rejected,
          "wall_seconds": monotonic()-started})


def manifest(args, out):
    plan, sha = read(args.manifest, args.manifest_sha256)
    need(all(plan[k] == v for k,v in INPUT_IDS.items()) and plan["status"] == "admitted"
         and plan["attempt"] == out.name and plan["anchors"]["straight_scenes"] == 23
         and plan["code"] == code(args.revision,args.diff_sha256), "wrong plan, attempt, or code")
    selected = keyed(plan["selected"], ("token", "session_id", "cache_sha256", "straight", "curve", "reason", "payload"),
                     "selected")
    rejected = keyed(plan["gated_out"], ("token", "session_id", "cache_sha256", "straight", "curve", "reason"), "gated out")
    need(selected and not set(selected) & set(rejected) and len(selected)+len(rejected) == 22
         and len({r["session_id"] for r in (*selected.values(), *rejected.values())}) == 14,
         "manifest candidate coverage mismatch")
    for t, row in {**selected, **rejected}.items():
        need(row["curve"] == "geometry_candidate" and row["straight"] == coverage.CURVED
             and ((row["reason"] is None) == (t in selected)), "manifest candidate binding invalid")
        ident(row["session_id"], "drive")
        pin(row["cache_sha256"], "cache")
        if t in selected:
            ac.causal(row["payload"])
    return plan, sha, list(selected.values())[:1] if args.mode == "smoke" else list(selected.values())


def runtime_matches(runtime, expected):
    need({k: runtime[k] for k in expected} == expected, "MSU270 runtime differs from reviewed pin")


def pair_binding(row):
    return {k: row[k] for k in ("token", "session_id", "cache_sha256")} | {
        "payload_sha256": straight.digest(row["payload"])}


def check_pair(scene, case, binding):
    """Independent deterministic replay of actions, poses, forecasts and gate labels."""
    exact(case, ("scene", *ac.ARMS), "prediction pair")
    need(case["scene"] == binding, "prediction binds different inputs")
    for arm in ac.ARMS:
        result = exact(case[arm], ("decisions", "poses", "stations_m"), arm)
        decisions = result["decisions"]
        need(isinstance(decisions,list) and len(decisions) == 8, "wrong decision shape")
        need(isinstance(result["poses"],list) and len(result["poses"]) == straight.POSES, "wrong pose shape")
        for p in result["poses"]:
            ac.vector(p,3,"SE(2) pose")
        need(isinstance(result["stations_m"],list) and len(result["stations_m"]) == straight.POSES, "wrong arc shape")
        stations = [finite(v, "arc station") for v in result["stations_m"]]
        need(stations == sorted(stations) and 0 <= stations[0] <= stations[-1] <= straight.SPEED_CAP * straight.HORIZON,
             "invalid arc stations")

        it = iter(decisions)

        def choose(request, _augmented, gate):
            d = exact(next(it), ("tick", "gate", "action", "request_sha256", "probabilities"), "decision")
            probs = exact(d["probabilities"], tuple(ac.ACCELS), "probabilities")
            need(all(0 <= finite(v, "probability") <= 1 for v in probs.values())
                 and isclose(sum(probs.values()),1.,abs_tol=1e-5,rel_tol=0.), "invalid probability distribution")
            need(d["action"] == max(ac.ACCELS,key=probs.__getitem__)
                 and d["gate"] == gate and d["request_sha256"] == straight.digest(request), "decision binding mismatch")
            return d["action"], {k:d[k] for k in ("request_sha256", "probabilities")}

        need(ac.rollout(scene, choose, arm) == result, f"exact reconstruction failed: {arm}")


def read_smoke(args, plan, plan_sha):
    receipt, sha = read(args.smoke_score, args.smoke_score_sha256)
    t = plan["selected"][0]["token"]
    need(receipt["status"] == "smoke_verified" and receipt["experiment"] == EXPERIMENT
         and receipt["manifest_sha256"] == plan_sha and receipt["scorer"] == plan["scorer"]
         and receipt["attempt"] == plan["attempt"] and receipt["mode"] == "smoke"
         and set(receipt["pairs"]) == {t} and receipt["smoke_token"] == t, "no verified smoke for admitted plan")
    runtime_matches(receipt["runtime"], plan["runtime"])
    pin(receipt["smoke_prediction_pair_sha256"], "Scored smoke prediction pair")
    return receipt, sha


def predict(args, out, started, plan, plan_sha, rows):
    clock = started + plan["budgets_s"][args.mode+"_predict"]
    smoke, smoke_sha = read_smoke(args, plan, plan_sha) if args.mode == "full" else (None,None)
    runtime, reset = night.current_brake_gap_runtime(args)
    runtime_matches(runtime, plan["runtime"])
    need(smoke is None or runtime["slurm_job_id"] != smoke["runtime"]["slurm_job_id"],
         "full inference requires separate approved Slurm allocation")
    budget(clock, "model initialization")
    from .driver import DrexMax

    model = DrexMax(args.weights)
    (out/"pairs").mkdir()
    pairs = {}
    for row in rows:
        t = row["token"]
        print(f"Predicting: {t}", flush=True)
        budget(clock, "pair inference")
        scene = ac.Scene(row["payload"])
        binding = pair_binding(row)
        case = {"scene": binding, **ac.model_pair(scene,model,reset)}
        check_pair(scene, case, binding)
        path = out/"pairs"/f"{t}.json"
        write(path,case)
        pairs[t] = night.file_sha256(path)
        if smoke is not None and t == smoke["smoke_token"]:
            need(pairs[t] == smoke["smoke_prediction_pair_sha256"], "Full job did not reproduce scored smoke prediction")
        budget(clock, "pair inference")
    write(out/"predictions.json", {"experiment": EXPERIMENT, "status": "predicted", "mode": args.mode,
          "attempt": out.name, "manifest_sha256": plan_sha, "runtime": runtime, "smoke_sha256": smoke_sha,
          "pairs": pairs, "wall_seconds": monotonic()-started})


def analyse(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scene"]["session_id"]].append(row["delta"])
    drives = {k: {"scenes": len(v), "mean_delta": {m: mean(r[m] for r in v) for m in METRICS}}
              for k,v in sorted(grouped.items())}
    scene_mean = {m: mean(r["delta"][m] for r in rows) for m in METRICS}
    losses = [{"token": row["scene"]["token"], "metric": m, "delta": row["delta"][m]} for row in rows
              for m in PROTECTED if row["delta"][m] < -night.EPSILON]
    wlt, boot = {}, {}
    rng = Random(ac.SEED)
    values = list(drives.values())
    draws = [rng.choices(values,k=len(values)) for _ in range(20000)] if len(values) >= 2 else []
    for m in METRICS:
        wins = sum(r["delta"][m] > night.EPSILON for r in rows)
        losses_m = sum(r["delta"][m] < -night.EPSILON for r in rows)
        wlt[m] = {"wins": wins, "losses": losses_m, "ties": len(rows)-wins-losses_m}
        boot[m] = None
        if draws and len({round(v["mean_delta"][m], 15) for v in values}) > 1:
            rep = sorted(sum(v["scenes"]*v["mean_delta"][m] for v in d)/sum(v["scenes"] for v in d) for d in draws)
            boot[m] = [rep[499],rep[19499]]
    failures = (["protected_regression"] if losses else []) + (["mean_raw_pdm_not_positive"] if scene_mean[PDM] <= 0 else [])
    loo = {drive: {m: mean(row["delta"][m] for row in rows if row["scene"]["session_id"] != drive)
                   for m in METRICS} for drive in drives} if len(drives) > 1 else {}
    return {"status": "rejected" if failures else "diagnostic_pass", "failed_gates": failures, "scenes": len(rows),
             "drives": len(drives), "per_drive": drives, "units": "fraction (0.01 = 1 percentage point)",
            "scene_mean_delta": scene_mean, "equal_drive_mean_delta": {m: mean(d["mean_delta"][m] for d in values)
                                                                       for m in METRICS},
             "win_loss_tie": wlt, "protected_losses": losses, "leave_one_drive_out": loo,
             "mean_distance_delta_m": mean(row["distance_delta_m"] for row in rows),
            "bootstrap": {"seed": ac.SEED, "replicates": 20000 if draws else 0, "percentile_95": boot}}


def evaluate_pair(case, binding, case_sha, evaluate):
    raw = {a: common.raw(evaluate(case[a]["poses"]), f"{binding['token']}/{a}") for a in ac.ARMS}
    a, c = (raw[k] for k in ac.ARMS)
    need(case[ac.ARMS[0]]["poses"] != case[ac.ARMS[1]]["poses"] or a == c, "identical poses scored differently")
    return {"scene": binding, "prediction_pair_sha256": case_sha, "raw": raw,
            "delta": {m:c[m]-a[m] for m in METRICS},
            "gate_counts": {k:Counter(d["gate"] for d in case[k]["decisions"]) for k in ac.ARMS},
            "distance_delta_m": case[ac.ARMS[1]]["stations_m"][-1]-case[ac.ARMS[0]]["stations_m"][-1]}


def score(args, out, started, plan, plan_sha, rows):
    clock = started + plan["budgets_s"][args.mode+"_score"]
    smoke, smoke_sha = read_smoke(args, plan, plan_sha) if args.mode == "full" else (None,None)
    prediction, pred_sha = read(args.prediction,args.prediction_sha256)
    tokens = {row["token"] for row in rows}
    expected_files = {f"{t}.json" for t in tokens}
    pair_dir = args.prediction.parent/"pairs"
    need(prediction["status"] == "predicted" and prediction["experiment"] == EXPERIMENT
         and prediction["manifest_sha256"] == plan_sha and prediction["mode"] == args.mode
         and prediction["attempt"] == out.name and prediction["smoke_sha256"] == smoke_sha
         and set(prediction["pairs"]) == tokens and {p.name for p in pair_dir.iterdir()} == expected_files,
         "prediction incomplete or inconsistent with cohort, smoke, or manifest")
    runtime_matches(prediction["runtime"],plan["runtime"])
    need(smoke is None or prediction["runtime"]["slurm_job_id"] != smoke["runtime"]["slurm_job_id"],
         "full and smoke Slurm jobs must differ")
    scorer_identity(args, plan)
    ids, candidates = source(args)
    need(all(ids[r["token"]] == r["session_id"] for r in rows), "Astra TRAIN drive binding mismatch")
    scenes, template, caches = context(args,sorted(tokens),candidates,plan)
    results, pairs = [], {}
    (out/"pairs").mkdir()
    for row in rows:
        t = row["token"]
        print(f"Raw scoring: {t}", flush=True)
        budget(clock, "raw pair scoring")
        pair_path = common.canonical(pair_dir/f"{t}.json")
        case, case_sha = read(pair_path,prediction["pairs"][t])
        if smoke is not None and t == smoke["smoke_token"]:
            need(case_sha == smoke["smoke_prediction_pair_sha256"], "Full score received a different smoke prediction")
        binding = pair_binding(row)
        cache = verified_cache(caches[t],scenes[t],row)
        matches_initial(cache,row["payload"],t)
        check_pair(ac.Scene(row["payload"]),case,binding)
        if args.mode == "smoke":
            need(any(abs(y) > 1e-7 and abs(yaw) > 1e-7 for arm in ac.ARMS for _, y, yaw in case[arm]["poses"]),
                 "Smoke did not exercise non-straight SE(2) scoring")
        # Same non-reactive/raw scorer as straight controls; pass curved SE(2) unchanged.
        result = evaluate_pair(case,binding,case_sha,
                               lambda poses: straight.raw_score_details(caches[t],poses,template,METRICS)[0])
        path = out/"pairs"/f"{t}.json"
        write(path,result)
        pairs[t] = night.file_sha256(path)
        results.append(result)
        budget(clock, "raw pair scoring")
    summary = analyse(results) if args.mode == "full" else {
        "status": "smoke_verified", "smoke_token": rows[0]["token"],
        "smoke_prediction_pair_sha256": results[0]["prediction_pair_sha256"]}
    budget(clock, "score receipt")
    write(out/"score.json", {**summary, "experiment": EXPERIMENT, "attempt": out.name, "mode": args.mode,
          "manifest_sha256": plan_sha, "prediction_sha256": pred_sha, "runtime": prediction["runtime"],
          "scorer": plan["scorer"], "pairs": pairs, "wall_seconds": monotonic()-started})
    return 3 if summary["status"] == "rejected" else 0


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage",required=True)
    for stage in ("inventory", "admit", "predict", "score"):
        p = sub.add_parser(stage)
        paths = ("out",)
        flags = ("revision", "diff-sha256")
        if stage == "inventory":
            paths += ("package", "source", "repo")
            flags = ()
            p.add_argument("--budget-seconds", type=int, required=True)
        elif stage in ("admit", "score"):
            paths += ("package", "source", "repo", "template")
        if stage == "admit":
            paths += ("approval", "inventory", "pack", "provenance", "straight-archive")
            flags += ("approval-sha256", "reviewer")
        elif stage != "inventory":
            paths += ("manifest",)
            flags += ("manifest-sha256",)
            p.add_argument("--mode",choices=("smoke","full"),required=True)
            p.add_argument("--smoke-score",type=Path)
            p.add_argument("--smoke-score-sha256")
        if stage == "predict":
            paths += ("weights", "upstream")
        if stage == "score":
            paths += ("prediction",)
            flags += ("prediction-sha256",)
        for name in paths:
            p.add_argument("--"+name,type=Path,required=True)
        for name in flags:
            p.add_argument("--"+name,required=True)
    return cli


def output(args):
    out = args.out
    need(out.is_absolute() and out.parent.resolve(strict=True) == out.parent and out.parent.is_dir()
         and re.fullmatch(r"attempt-[0-9]{3,}",out.name) is not None, "allocate a new absolute attempt-NNN path")
    immutable = [Path(__file__).resolve().parents[2]]
    dirs = {"package", "source", "repo", "straight_archive", "weights", "upstream"}
    for name,p in vars(args).items():
        if isinstance(p,Path) and name != "out":
            common.canonical(p, name in dirs)
            immutable.append(p if name in dirs else p.parent)
    need(all(out != p and out not in p.parents and p not in out.parents for p in immutable),
         "output overlaps checkout or immutable input")
    out.mkdir(mode=0o700)
    return out


def main():
    args = parser().parse_args()
    out = None
    started = monotonic()
    try:
        if args.stage in ("predict", "score"):
            full = args.mode == "full"
            need(full == bool(args.smoke_score) == bool(args.smoke_score_sha256), "full requires pinned scored smoke")
        out = output(args)
        if args.stage == "inventory":
            need(args.budget_seconds > 0, "positive CPU inventory budget required")
            inventory(args, out, started)
        elif args.stage == "admit":
            admit(args,out,started)
        else:
            plan, sha, rows = manifest(args,out)
            if args.stage == "predict":
                predict(args,out,started,plan,sha,rows)
            else:
                return score(args,out,started,plan,sha,rows)
        return 0
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"incomplete [{args.stage}]: {msg}",file=sys.stderr,flush=True)
        if out is not None:
            write(out/"incomplete.json", {"experiment": EXPERIMENT, "stage": args.stage, "status": "incomplete",
                                         "first_failure": msg, "wall_seconds": monotonic()-started})
        return 2


if __name__ == "__main__":
    sys.exit(main())
