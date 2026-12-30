"""Repeatability of the frozen B1 assignment, not a replacement pilot gate."""
from collections import Counter
from statistics import median

import torch

from scripts.drivememdyn.b1 import diagnose, latent, parity
from scripts.drivememdyn.h2.e10 import require


COMBINATIONS = ("Q1D1", "Q2D1", "Q1D2", "Q2D2")


@torch.no_grad()
def extract(teacher, image, status, expected, *, prior_inputs=None):
    """One natural forward. Keep archive parity separate from same-pass head replay."""
    latent._fp32(image, (1, 3, 512, 2048))
    latent._fp32(status, (1, 8))
    inputs = dict(image=image, status=status)
    before = diagnose.signature(inputs)
    require(prior_inputs is None or before == prior_inputs, "Different repeat inputs: " + expected["token"])
    refine = teacher._trajectory_offset_head
    require(not any(m.training for m in teacher.modules()) and
            len(refine.transformer_blocks) == len(refine.multi_stage_heads) == 1, "Expected eval refinement")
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
    require(len(captured) == len(pred["refinement"]) == 1, "Missing or ambiguous refinement output")
    require(diagnose.signature(inputs) == before, "Teacher changed the input")
    z = captured[0]
    latent._fp32(z, (1, 256, 256))
    pool = latent.export_candidates(pred, token=expected["token"], use_imi=True)
    pool.update(final_traj=pred["final_traj"][0].tolist(), use_imi=True)
    heads = refine.multi_stage_heads[0]
    logits = pred["refinement"][0]["layer_results"][-1]
    require(set(heads) == set(logits) == set(parity.HEADS), "Unexpected refinement heads")
    replay = {}
    for name, head in heads.items():
        again = head(z).squeeze(-1)
        latent._fp32(again, (1, 256))
        replay[name] = parity.delta(logits[name][0].cpu().numpy(), again[0].cpu().numpy(),
                                    pool["candidate_ids"])
    return dict(inputs=before, export=pool, archive=parity.compare(expected, pool),
                head_replay=replay), z[0].cpu().numpy()


def check_scene(scene):
    """Only numeric logit/score differences against A9 are measurements."""
    r = scene["archive"]
    changed = [k for k, same in r["ordered"].items()
               if not same and k not in ("logits", "selection_scores")]
    require(not changed, f"Action/identity mismatch: {changed}, IDs: {r['ids']['first']}")
    values = [r["selection_scores"], *r["logits"].values()]
    require(all(v["total"] == 256 and not v["type_differences"] for v in values),
            "Archive score/logit type mismatch")
    heads = scene["head_replay"]
    bad = [name for name, v in heads.items() if v["total"] != 256 or v["different"] != 0]
    require(set(heads) == set(parity.HEADS) and not bad, f"Same-pass head mismatch: {bad}")


def assignment(query, donor):
    """Keep latent.match authoritative. Independently rank the raw FP64 dots for gaps."""
    matches = latent.match(query, donor)
    require(tuple(matches) == query.ids, "Query coverage/order")
    matrix = (latent._unit(query) @ latent._unit(donor).T).tolist()
    rows = []
    for current, scores in zip(query.ids, matrix):
        # Stable order, including ties. Do not rank clamped or printed cosines.
        first, second = sorted(range(256), key=scores.__getitem__, reverse=True)[:2]
        best, runner_up = scores[first], scores[second]
        m = matches[current]
        require(m.donor_id == donor.ids[first] and m.tied == (best == runner_up)
                and m.cosine == max(-1., min(1., best)), "Matcher and gap ranking disagree")
        rows.append(dict(donor_id=m.donor_id, tied=m.tied, cosine=m.cosine,
                         runner_up_id=donor.ids[second], raw_top1=best, raw_top2=runner_up,
                         gap=best - runner_up))
    return rows


def compare_pair(q1, q2, d1, d2, baseline):
    for a, b in ((q1, q2), (d1, d2)):
        require(a.token == b.token and a.ids == b.ids, "Repeat identity/order")
    require(baseline in q1.ids, "Missing baseline")
    cases = dict(Q1D1=assignment(q1, d1), Q2D1=assignment(q2, d1),
                 Q1D2=assignment(q1, d2), Q2D2=assignment(q2, d2))
    summary = {}
    for label, rows in cases.items():
        counts = Counter(r["donor_id"] for r in rows)
        gaps = [r["gap"] for r in rows]
        same = sum(r["donor_id"] == ref["donor_id"] for r, ref in zip(rows, cases["Q1D1"]))
        summary[label] = dict(same_as_Q1D1=same, distinct=len(counts), max_count=max(counts.values()),
                              ties=sum(r["tied"] for r in rows), gap_min=min(gaps),
                              gap_median=median(gaps), gap_max=max(gaps))
    details = []
    for i, current in enumerate(q1.ids):
        choices = {k: cases[k][i] for k in COMBINATIONS}
        stable = len({v["donor_id"] for v in choices.values()}) == 1
        tied = any(v["tied"] for v in choices.values())
        details.append(dict(current_id=current, stable=stable, any_tie=tied, choices=choices))
    return dict(current=q1.token, donor=d1.token, baseline_id=baseline, total=len(details),
                stable_ids=sum(r["stable"] for r in details),
                stable_untied=sum(r["stable"] and not r["any_tie"] for r in details),
                any_tie=sum(r["any_tie"] for r in details), combinations=summary, rows=details)


def compare_plan(plan, first, second):
    episodes = plan["episodes"]
    require(len(first) == len(second) == len(episodes) == 4 and plan["pairs"] == [[0, 1], [2, 3]]
            and len({e["token"] for e in episodes}) == 4, "Expected two disjoint pairs")
    for episode, a, b in zip(episodes, first, second):
        require(a.token == b.token == episode["token"] and a.ids == b.ids == tuple(episode["candidate_ids"]),
                "Plan/key mismatch")
    pairs = [compare_pair(first[i], second[i], first[j], second[j], episodes[i]["baseline_id"])
             for i, j in plan["pairs"]]
    totals = {k: sum(p[k] for p in pairs) for k in ("total", "stable_ids", "stable_untied", "any_tie")}
    require(totals["total"] == 512, "Incomplete coverage")
    return dict(**totals, pairs=pairs)
