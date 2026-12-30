"""Pinned A9.7 adapter for the retrospective Veto pair check. No CLI or writes."""
import json
from pathlib import Path
import re

from scripts.drivememdyn.veto import id_coverage as ids
from scripts.drivememdyn.veto import pair_transfer as pair


s1, require = ids.s1, ids.require
SUPPORTED = 551  # first_and_second in the accepted ID-only census, job 382737
FIELDS = ("pdm_score",) + s1.SAFETY
GOOD_MIN = .95  # S1 boundary, evaluation only


def _good(q):
    return q >= GOOD_MIN


def _reference(c, row):
    """Resolve only the score file belonging to the already verified export."""
    origin, token = row["origin"], c.token
    require(origin in ids.EXPORT_ROOTS and re.fullmatch("[0-9a-f]{16}", token)
            and row["token"] == token and row["command"] == c.command
            and len(row["absolute_ids"]) == 256 and set(row["absolute_ids"]) == c.pool
            and all(type(k) is int for k in row["absolute_ids"]), "score identity")
    root = s1.ROOT / ids.EXPORT_ROOTS[origin]
    files = row["files"]
    if origin == "a8":
        export = root / (token + ".json")
        path = root.parent / "scores" / (token + ".json")
        source, ref = files["export"], files["scores"]
    else:
        source, ref = files["score/export.json"], files["score/scores.json"]
        attempt = Path(source["path"]).parent.name
        require(re.fullmatch("[0-9a-f]{32}", attempt), "score attempt")
        export = root / token / attempt / "export.json"
        path = export.parent / "scores.json"
    require(str(export) == source["path"] and str(path) == ref["path"]
            and path.resolve() == s1.ROOT.resolve() / path.relative_to(s1.ROOT)
            and path.is_file() and not path.is_symlink()
            and re.fullmatch("[0-9a-f]{64}", ref["sha256"]), "unexpected score path or pin")
    return path, ref["sha256"]


def _unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate score key")
    return obj


def _read_scores(path, pin):
    raw = path.read_bytes()
    require(s1.digest(raw) == pin, "score SHA mismatch")
    return json.loads(raw, object_pairs_hook=_unique), len(raw)


def _checked(c, row, sc):
    """Score invariants of solution_space.episode, without redoing the S1 geometry study."""
    forward, reverse = sc["forward"], sc["reverse"]
    require(set(forward) == set(reverse) == set(map(str, c.pool)), "score IDs")
    for m in (*forward.values(), *reverse.values(), sc["baseline"], sc["baseline_repeat"]):
        require(all(type(m[k]) in (float, int) and 0 <= m[k] <= 1 for k in FIELDS),
                "offline metrics")
    base = forward[str(c.top[0])]
    require(forward == reverse and sc["baseline"] == sc["baseline_repeat"] == base,
            "score repeat or baseline")
    q = base["pdm_score"]
    peak = max(m["pdm_score"] for m in forward.values())
    safe = max(m["pdm_score"] for m in forward.values()
               if all(m[k] >= base[k] for k in s1.SAFETY))
    require(all(type(row[k]) in (int, float) for k in ("baseline", "oracle", "R", "safe_oracle", "R_safe"))
            and q == row["baseline"] and peak == row["oracle"] and peak - q == row["R"]
            and safe == row["safe_oracle"] and safe - q == row["R_safe"], "A9.7 score parity")
    return forward


def _outcomes(centers, plan, *, with_risk=False):
    # Re-open only the pinned index, not the exports. A score record has no token:
    # identity comes from its exact path, SHA, complete ID set and baseline parity.
    rows = s1.bank(s1.SOURCE / "verified.json", s1.SOURCE / "index.json")
    require(len(rows) == len(centers) == len(plan), "score population")
    refs = [_reference(c, row) for c, row in zip(centers, rows)]
    needed = {p.token: set() for p in plan}
    first = {p.token: set() for p in plan}
    for p in plan:
        for token in p.donors:
            needed[token].update((p.first, p.second))
            if with_risk:
                first[token].add(p.first)

    # Keep the original PDM-only projection by default. Risk also needs SAFETY
    # for IDs used as a target's first candidate, not the donor's own winner.
    donors, targets, nbytes = {}, {}, 0
    for c, row, ref, p in zip(centers, rows, refs, plan):
        sc, size = _read_scores(*ref)
        nbytes += size
        metrics = _checked(c, row, sc)
        if with_risk:
            donors[c.token] = {
                k: {f: metrics[str(k)][f] for f in (FIELDS if k in first[c.token] else ("pdm_score",))}
                for k in needed[c.token]}
        else:
            donors[c.token] = {k: metrics[str(k)]["pdm_score"] for k in needed[c.token]}
        if p.donors:
            targets[c.token] = {k: {field: metrics[str(k)][field] for field in FIELDS}
                                for k in (p.first, p.second)}
    counts = dict(good=sum(_good(r["baseline"]) for r in rows),
                  legacy=sum(r["protocol"] == "legacy" for r in rows),
                  fixed=sum(r["protocol"] == "fixed" for r in rows))
    require(all(n == s1.COHORTS[k] for k, n in counts.items()), "A9.7 cohort parity")
    return donors, targets, nbytes, counts


def _decision(result):
    """Two separate questions: utility of ranking, and violations of the zero budgets."""
    t = result["all_centers"]
    c = t["current"]
    omitted = result["without_target_prefix"]
    require(len(omitted) == ids.SIZE[1] and set(omitted) == set(result["by_prefix"])
            and all(omitted.values()), "prefix sensitivity")
    low = min(r["current_pp_all"] for r in omitted.values())
    gap = min(r["excess_pp_all"] for r in omitted.values())
    if not t["donors_disagree_on_warning"]:
        signal = "no_donor_contrast"
    elif c["net_pp_all"] <= 0 or t["excess_pp_all"] <= 0:
        signal = "not_better_than_both"
    elif low <= 0 or gap <= 0:
        signal = "fragile"
    else:
        signal = "stable_positive"
    return dict(signal=signal, min_omitted_current_pp_all=low, min_omitted_excess_pp_all=gap,
                zero_budgets_met=c["good_changed"] == 0 and c["any_safety_drop"] == 0)


def diagnose():
    """Fixed retrospective protocol. No user-supplied weights, signals or thresholds."""
    centers, arrays = ids._inputs()
    require((len(centers), len({c.prefix for c in centers}), len(arrays[1])) == ids.SIZE,
            "wrong population")
    plan = pair.prepare(centers, *arrays)
    require(sum(bool(p.donors) for p in plan) == SUPPORTED, "pair support changed")
    donors, targets, nbytes, counts = _outcomes(centers, plan)
    signals = pair.predict(plan, donor_pdm=lambda token, k: donors[token][k])
    result = pair.evaluate(plan, signals, target_metrics=lambda token, k: targets[token][k],
                           is_good=_good)
    rules = dict(good_baseline_pdm_gte=GOOD_MIN, safety=list(s1.SAFETY),
                 max_good_changes=0, max_any_safety_drop=0,
                 signal="strict positive vs baseline and matched on all and every target-prefix omission")
    return dict(schema="veto-pair-transfer-v1", a97_marker=s1.MARKER, a97_index=s1.INDEX,
                h11_marker=ids.RANK_PIN, directed_pairs=ids.SIZE[2],
                score_files=len(centers), score_bytes=nbytes, cohorts=counts,
                rules=rules, decision=_decision(result), **result)
