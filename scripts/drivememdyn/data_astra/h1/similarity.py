"""H1 pilot: causal, aligned similarity. No outcomes, city or scorer inputs."""
import math

import torch
from torch.nn.functional import normalize


def spatial_rows(maps):
    """[B,C,H,W] -> [B,C*H*W]; row dot product = mean local cosine.

    Compute once per unique frame. A zero patch contributes zero even
    against another zero patch. Never normalize the flattened row again.
    """
    if maps.ndim != 4 or min(maps.shape) < 1 or maps.dtype != torch.float32:
        raise ValueError("Expected nonempty FP32 spatial maps")
    if not torch.isfinite(maps).all():
        raise ValueError("Nonfinite spatial maps")
    return normalize(maps, dim=1, eps=1e-8).flatten(1) / math.sqrt(
        maps.shape[2] * maps.shape[3])


def aligned_scores(visual, query, donors, sigma_v, sigma_a, weighting="linear"):
    """Per-frame local cosine means [D,T], ego [T,4] and [D,T,4] (vx,vy,ax,ay).

    Caller fits positive scales on training prefixes only. Oldest first,
    no shifting. Returns [D,2] in visual, dynamic order, without gating.
    """
    if (visual.ndim != 2 or visual.shape[1] not in (1, 11, 21, 31, 41)
            or query.shape != (visual.shape[1], 4)
            or donors.shape != (*visual.shape, 4)):
        raise ValueError("Unaligned observation shapes")
    if not all(math.isfinite(s) and s > 0 for s in (sigma_v, sigma_a)):
        raise ValueError("Invalid training scales")
    for x in (visual, query, donors):
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("Expected finite FP32 inputs")
    if (visual.abs() > 1.0001).any():
        raise ValueError("Invalid cosine")
    n = visual.shape[1]
    weights = torch.arange(1, n + 1, dtype=visual.dtype, device=visual.device)
    if weighting == "uniform":
        weights.fill_(1)
    elif weighting != "linear":
        raise ValueError("Unknown weighting")
    weights /= weights.sum()
    delta = donors - query
    dv = (delta[..., :2] / sigma_v).square().sum(-1)
    da = (delta[..., 2:] / sigma_a).square().sum(-1)
    dynamic = torch.exp(-0.5 * (dv + da))
    return torch.stack((visual.clamp(-1, 1) @ weights, dynamic @ weights), dim=1)


def eligible_indices(prefix, command, prefixes, commands):
    """Filter before any ranking. IDs and current commands must be validated."""
    if len(prefixes) != len(commands):
        raise ValueError("Unaligned metadata")
    return [i for i, (p, c) in enumerate(zip(prefixes, commands))
            if p != prefix and c == command]


def rank(scores, tau_visual, tau_dynamic):
    """Rows already filtered by prefix and command, in stable token order.

    Return all surviving row indices; empty means abstain. No outcome tie-break.
    """
    if not (-1 <= tau_visual <= 1 and 0 <= tau_dynamic <= 1):
        raise ValueError("Invalid thresholds")
    if scores.ndim != 2 or scores.shape[1] != 2 or not torch.isfinite(scores).all():
        raise ValueError("Invalid scores")
    keep = (scores[:, 0] >= tau_visual) & (scores[:, 1] >= tau_dynamic)
    accepted = keep.nonzero().flatten().tolist()
    rows = scores.tolist()
    return sorted(accepted, key=lambda i: -sum(rows[i]))
