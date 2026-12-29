"""B1: frozen refinement keys and within-donor matching, before reading outcomes."""
from typing import Dict, NamedTuple, Tuple

import torch

from navsim.agents.drivememdyn.error_bank import COMPONENTS, export_candidates


class PlanKeys(NamedTuple):
    token: str
    ids: Tuple[int, ...]       # Absolute IDs in frozen export order, not score order.
    vectors: torch.Tensor     # Raw FP32; cosine normalization is local to match().


class Match(NamedTuple):
    donor_id: int
    cosine: float
    tied: bool


def _fp32(x, shape):
    if (not isinstance(x, torch.Tensor) or x.shape != shape
            or x.dtype != torch.float32 or not torch.isfinite(x).all()):
        raise ValueError(f"Expected finite FP32 {shape}")


def _check(keys):
    if (not isinstance(keys.token, str) or not keys.token.strip()
            or len(keys.ids) != 256 or any(type(i) is not int or not 0 <= i < 8192 for i in keys.ids)
            or len(set(keys.ids)) != 256):
        raise ValueError("Invalid token or candidate IDs")
    _fp32(keys.vectors, (256, 256))
    if (keys.vectors == 0).all(dim=1).any():
        raise ValueError("Undefined cosine for a zero vector")


def _same_json(a, b):
    """Compare frozen JSON values without treating True, 1 and 1.0 as interchangeable."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k]) for k in a)
    return a == b


@torch.no_grad()
def capture(teacher, image, status, *, token, expected) -> PlanKeys:
    """One natural R34 forward. Caller pins inputs, teacher and pre-scorer reference.

    Requires exact replay, not the weaker historical cross-platform A8 contract.
    """
    _fp32(image, (1, 3, 512, 2048))
    _fp32(status, (1, 8))
    refine = teacher._trajectory_offset_head
    if (any(m.training for m in teacher.modules()) or len(refine.transformer_blocks) != 1
            or len(refine.multi_stage_heads) != 1):
        raise ValueError("Expected single-stage refinement in eval mode")
    captured = []

    def observe(module, args, output):
        if captured or not isinstance(output, list) or len(output) != 3:
            raise ValueError("Unexpected refinement decoder calls or layers")
        captured.append(output[-1].detach().clone())

    handle = refine.transformer_blocks[0].register_forward_hook(observe)
    try:
        pred = teacher(dict(camera_feature=[image], status_feature=[status]))
    finally:
        handle.remove()
    if len(captured) != 1 or len(pred["refinement"]) != 1:
        raise ValueError("Missing or ambiguous refinement output")
    z = captured[0]
    _fp32(z, (1, 256, 256))
    pool = export_candidates(pred, token=token, use_imi=True)
    pool.update(final_traj=pred["final_traj"][0].tolist(), use_imi=True)
    # A8 exports have two extra provenance flags; A9 exports do not.
    flags = {"teacher_input_parity", "teacher_final_traj_parity"}
    extra = set(expected) - set(pool)
    if (extra not in (set(), flags) or any(expected[k] is not True for k in extra)
            or any(not _same_json(expected.get(k), v) for k, v in pool.items())):
        raise ValueError("Frozen candidate export mismatch")

    heads = refine.multi_stage_heads[0]
    logits = pred["refinement"][0]["layer_results"][-1]
    if set(heads) != set(COMPONENTS) | {"imi"} or set(logits) != set(heads):
        raise ValueError("Unexpected refinement heads")
    for name, head in heads.items():
        if not torch.equal(head(z).squeeze(-1), logits[name]):
            raise ValueError(f"Latent/head alignment failed: {name}")
    keys = PlanKeys(token, tuple(pool["candidate_ids"]), z[0].cpu())
    _check(keys)
    return keys


def _unit(keys):
    _check(keys)
    z = keys.vectors.to(device="cpu", dtype=torch.float64)
    return z / z.square().sum(dim=1, keepdim=True).sqrt()


@torch.no_grad()
def match(query: PlanKeys, donor: PlanKeys) -> Dict[int, Match]:
    """Caller selects an eligible donor (command, prefix, split). No scores or labels.

    Each query ID, including baseline, gets its own nearest donor ID. Many-to-one
    is allowed. Exact ties use the first row in frozen donor export order.
    """
    if query.token == donor.token:
        raise ValueError("Self donor")
    similarity = _unit(query) @ _unit(donor).T
    best, rows = similarity.max(dim=1)
    tied = (similarity == best[:, None]).sum(dim=1) > 1
    return {i: Match(donor.ids[j], c, t) for i, j, c, t in zip(
        query.ids, rows.tolist(), best.clamp(-1, 1).tolist(), tied.tolist())}
