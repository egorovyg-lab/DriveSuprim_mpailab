"""Offline NAVSIM v2 bank values. Never pass these records to query retrieval."""

import json
from numbers import Real
from pathlib import Path

import torch


COMPONENTS = (
    "no_at_fault_collisions", "drivable_area_compliance",
    "driving_direction_compliance", "traffic_light_compliance",
    "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort",
)


def _selection_scores(h, use_imi):
    # Mirror RefineTrajHead.forward on the original device, including operation order.
    scores = (
        0.1 * h["traffic_light_compliance"].sigmoid().log()
        + 0.5 * h["no_at_fault_collisions"].sigmoid().log()
        + 0.5 * h["drivable_area_compliance"].sigmoid().log()
        + 0.3 * h["driving_direction_compliance"].sigmoid().log()
        + 6.0 * (5.0 * h["time_to_collision_within_bound"].sigmoid()
                 + 5.0 * h["ego_progress"].sigmoid()
                 + 2.0 * h["lane_keeping"].sigmoid()
                 + 1.0 * h["history_comfort"].sigmoid()).log()
    )
    if use_imi:
        scores += 0.02 * h["imi"].softmax(-1).log()
    return scores


def _check_tensor(x, shape):
    if x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError(f"Expected finite FP32 {shape}, got {x.dtype} {x.shape}")


@torch.no_grad()
def export_candidates(pred, *, token, use_imi):
    """Snapshot one teacher forward, in refinement order, before scoring."""
    if not isinstance(token, str) or not token.strip() or type(use_imi) is not bool:
        raise ValueError("Invalid token or IMI flag")
    stage = pred["refinement"][-1]
    ids, traj = stage["indices_absolute"], stage["trajs"]
    vocab = pred["trajectory_vocab"]
    if ids.shape != (1, 256) or ids.dtype != torch.long:
        raise ValueError("Expected 256 absolute candidate IDs")
    keys = ids[0].tolist()
    if len(set(keys)) != 256 or min(keys) < 0 or max(keys) >= len(vocab):
        raise ValueError("Duplicate or out-of-vocabulary ID")
    _check_tensor(traj, (1, 256, 40, 3))
    if vocab.dtype != traj.dtype or not torch.equal(vocab[ids], traj):
        raise ValueError("Trajectory/ID mismatch")
    heads = stage["layer_results"][-1]
    if not set(COMPONENTS).issubset(heads) or ("imi" in heads) != use_imi:
        raise ValueError("Missing heads or inconsistent IMI configuration")
    for x in heads.values():
        _check_tensor(x, (1, 256))
    scores = _selection_scores(heads, use_imi)
    _check_tensor(scores, (1, 256))
    chosen = scores.argmax(1).item()
    _check_tensor(pred["final_traj"], (1, 40, 3))
    if not torch.equal(traj[:, chosen], pred["final_traj"]):
        raise ValueError("Reconstructed selection differs from final_traj")
    return dict(token=token, candidate_ids=keys, selected_local=chosen,
                baseline_id=keys[chosen], trajectories=traj[0].tolist(),
                selection_scores=scores[0].tolist(),
                logits={k: v[0].tolist() for k, v in heads.items()})


def _unit(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"Expected a finite score in [0,1], got {value!r}")
    return float(value)


def build_episode(pred, evaluate, *, token, log_name, session_id, timestamp_us,
                  model_id, protocol_id, use_imi, safety, atol):
    """Build a single JSON-ready offline value linked to the context by token.

    evaluate(token, candidate_id, poses) -> mapping from one local PDM row.
    The caller must reload mutable cache per call and use one fixed protocol.
    model_id/protocol_id reference the run manifests, including filter mode.
    """
    if not all(isinstance(s, str) and s.strip() for s in
               (log_name, session_id, model_id, protocol_id)):
        raise ValueError("Missing provenance")
    if type(timestamp_us) is not int or timestamp_us < 0:
        raise ValueError("Invalid timestamp")
    safety = tuple(safety)
    if not safety or len(set(safety)) != len(safety) or not set(safety) <= set(COMPONENTS):
        raise ValueError("Specify distinct safety components")
    atol = _unit(atol)
    pool = export_candidates(pred, token=token, use_imi=use_imi)
    rows = []
    for key, poses in zip(pool["candidate_ids"], pool["trajectories"]):
        # Bind the result immediately, not by rank or external completion order.
        row = evaluate(token, key, [point[:] for point in poses])
        rows.append({k: _unit(row[k]) for k in ("pdm_score", *COMPONENTS)})

    base = pool["selected_local"]
    allowed = [all(r[k] + atol >= rows[base][k] for k in safety) for r in rows]
    q = [r["pdm_score"] for r in rows]

    def oracle(indices):
        best = max(indices, key=lambda i: (q[i], i == base))
        return dict(candidate_id=pool["candidate_ids"][best], regret=q[best] - q[base])

    return dict(schema="drivememdyn.local_pdm.v1", log_name=log_name,
                session_id=session_id, timestamp_us=timestamp_us, model_id=model_id,
                protocol_id=protocol_id, safety=safety, atol=atol, **pool,
                offline=rows, admissible=allowed, oracle=oracle(range(len(rows))),
                constrained_oracle=oracle(i for i, ok in enumerate(allowed) if ok))


def write_episode(path, episode):
    """One complete pilot record per file; refuse to overwrite earlier runs."""
    payload = json.dumps(episode, allow_nan=False, separators=(",", ":"))
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(payload)
