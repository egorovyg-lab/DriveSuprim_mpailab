"""Fold-local H1.2 retrieval features. No outcome enters ranking or scaling."""
import hashlib
from collections import defaultdict

import numpy as np

import cpu_pilot as c

require = c.require
WEIGHTS = (.5, .75)  # visual fraction; dynamic fraction is 1-alpha
D_REPEATS = 5
B_NAMES = (["V%d" % i for i in range(1, 6)] +
           ["D%d" % i for i in range(1, 6)] +
           [s + "_" + stat for s in ("V", "D", "total")
            for stat in ("mean", "std", "min", "max")] +
           ["total_gap_1_2", "total_gap_1_5", "unique_prefixes",
            "prefix_hhi", "pool_n", "selected_n", "available"])
R_NAMES = (["R%d_pp" % i for i in range(1, 6)] +
           ["R_mean_pp", "R_std_pp", "R_min_pp", "R_max_pp",
            "good_count_baseline_ge95", "large_count_R_gt20"])


def methods(repeats=D_REPEATS):
    return ("A", "B", "C", "E") + tuple("D%d" % i for i in range(repeats))


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def group_folds(rows, train, splits=3):
    """Outcome-blind deterministic balanced whole-prefix folds (largest first)."""
    groups = defaultdict(list)
    for i in np.flatnonzero(train):
        groups[rows[i]["session_id"]].append(int(i))
    require(len(groups) >= splits >= 2, "Insufficient groups for inner folds")
    bins = [[] for _ in range(splits)]
    sizes = [0] * splits
    for group in sorted(groups, key=lambda g: (-len(groups[g]), g)):
        k = min(range(splits), key=lambda k: (sizes[k], k))
        bins[k].append(group)
        sizes[k] += len(groups[group])
    return tuple(tuple(sorted(b)) for b in bins)


class FeatureBank:
    """Small shared arrays; caches only adjacency/weighted distances, not outer ranks.

    Every donor context has its own scale and outcome permutation. For a training
    row its ENTIRE own prefix is removed even from scale fitting and shuffling.
    Inner validation groups and outer test never enter any fitting context.
    """
    def __init__(self, rows, pairs, visual, dv, da, history, repeats=D_REPEATS):
        self.rows, self.pairs = rows, np.asarray(pairs)
        self.visual, self.dv, self.da = visual, dv, da
        self.history = np.asarray(history, dtype=np.float64)
        self.repeats = repeats
        self.n = len(rows)
        self.prefixes = np.array([r["session_id"] for r in rows])
        self.tokens = np.array([r["token"] for r in rows])
        self.outcomes = np.array([[r["R256_pp"], r["baseline_pp"]] for r in rows], dtype=float)
        require(self.history.ndim == 2 and len(self.history) == self.n
                and np.isfinite(self.history).all(), "Invalid A history")
        require(self.pairs.ndim == 2 and self.pairs.shape[1:] == (2,)
                and self.pairs.dtype.kind in "iu", "Invalid pairs")
        require(self.pairs.min() >= 0 and self.pairs.max() < self.n, "Pair bounds")
        require(all(i < j and self.prefixes[i] != self.prefixes[j]
                    and rows[i]["command"] == rows[j]["command"] for i, j in self.pairs),
                "Ineligible/self-prefix pair")
        require(len(set(map(tuple, self.pairs.tolist()))) == len(self.pairs), "Duplicate pairs")
        require(visual.shape == dv.shape == da.shape == (len(pairs), 11)
                and np.isfinite(visual).all() and np.isfinite(dv).all()
                and np.isfinite(da).all() and (dv >= 0).all() and (da >= 0).all()
                and (np.abs(visual) <= 1.0001).all(), "Invalid aligned pair arrays")
        self.w = c.time_weights("linear11")
        self.v = np.clip(visual, -1, 1).astype(float) @ self.w
        self.vdist, self.adist = dv @ self.w, da @ self.w
        self.edges = c.adjacency(self.pairs, self.n)
        self.other = [np.where(self.pairs[e, 0] == i, self.pairs[e, 1], self.pairs[e, 0])
                      for i, e in enumerate(self.edges)]
        self.names = {a: methods(repeats) for a in WEIGHTS}

    def scales(self, allowed):
        keep = allowed[self.pairs[:, 0]] & allowed[self.pairs[:, 1]]
        require(keep.any(), "No allowed train-train pairs")
        sv, sa = float(np.median(self.vdist[keep])), float(np.median(self.adist[keep]))
        require(np.isfinite([sv, sa]).all() and sv > 0 and sa > 0, "Invalid train-only scales")
        return sv, sa, int(keep.sum())

    def permute(self, allowed, population):
        """Joint (R,baseline) permutation; never shuffle labels independently."""
        cells = defaultdict(list)
        for i in np.flatnonzero(allowed):
            cells[(self.rows[i]["map"], self.rows[i]["command"])].append(int(i))
        key = tuple(sorted(set(self.prefixes[allowed])))
        shuffled = np.full((self.repeats, self.n, 2), np.nan)
        sources = np.full((self.repeats, self.n), -1, dtype=np.int64)
        for rep in range(self.repeats):
            rng = c.seeded("h12_joint_outcomes", population, key, rep)
            for cell, indices in sorted(cells.items()):
                src = list(indices)
                rng.shuffle(src)
                sources[rep, indices] = src
                shuffled[rep, indices] = self.outcomes[src]
        require(np.isnan(shuffled[:, ~allowed]).all(), "Forbidden permutation outcome")
        return shuffled, sources, [
            dict(map=k[0], command=k[1], n=len(v),
                 constant_joint=len(set(map(tuple, self.outcomes[v].tolist()))) == 1)
            for k, v in sorted(cells.items())]

    def ranked(self, i, allowed, scales, alpha):
        require(not allowed[self.prefixes == self.prefixes[i]].any(), "Own prefix in donor context")
        edge, donor = self.edges[i], self.other[i]
        keep = allowed[donor]
        edge, donor = edge[keep], donor[keep]
        sv, sa = scales[:2]
        dynamic = np.exp(-.5 * (self.dv[edge] / sv + self.da[edge] / sa)) @ self.w
        visual = self.v[edge]
        total = alpha * visual + (1-alpha) * dynamic
        order = np.lexsort((self.tokens[donor], -total))
        return donor[order], np.column_stack((visual, dynamic, total))[order]

    def encode(self, pool, sc, outcomes, diverse=False):
        if diverse:
            chosen, seen = [], set()
            for k, i in enumerate(pool):
                group = self.prefixes[i]
                if group not in seen:
                    chosen.append(k)
                    seen.add(group)
                if len(chosen) == 5:
                    break
            slots = np.asarray(chosen, dtype=np.int64)
        else:
            slots = np.arange(min(5, len(pool)))
        near, ss = pool[slots], sc[slots]
        k = len(near)
        b = np.zeros(len(B_NAMES), dtype=float)
        r = np.zeros(len(R_NAMES), dtype=float)
        if k:
            b[:k], b[5:5+k] = ss[:, 0], ss[:, 1]
            cursor = 10
            for col in range(3):
                values = ss[:, col]
                b[cursor:cursor+4] = [values.mean(), values.std(), values.min(), values.max()]
                cursor += 4
            counts = np.unique(self.prefixes[near], return_counts=True)[1]
            b[cursor:] = [ss[0, 2]-ss[1, 2] if k > 1 else 0,
                          ss[0, 2]-ss[-1, 2], len(counts),
                          float(((counts/k)**2).sum()), len(pool), k, 1]
            vals = outcomes[near, 0]
            require(np.isfinite(outcomes[near]).all(), "Forbidden donor outcome read")
            r[:k] = vals
            r[5:] = [vals.mean(), vals.std(), vals.min(), vals.max(),
                     (outcomes[near, 1] >= 95).sum(), (vals > 20).sum()]
        else:
            b[-3:] = [len(pool), 0, 0]
        return b, r, near

    def context(self, train, evaluate, population, trace=None):
        """One fit context; build ONCE and reuse across C-grid and methods/repeats."""
        train, evaluate = np.asarray(train, bool), np.asarray(evaluate, bool)
        require(train.shape == evaluate.shape == (self.n,) and not (train & evaluate).any(),
                "Overlapping fit/evaluation rows")
        require(not set(self.prefixes[train]) & set(self.prefixes[evaluate]),
                "Fit/evaluation prefix overlap")
        selected = train | evaluate
        result = {a: {"A": self.history, **{
            m: np.zeros((self.n, len(B_NAMES) if m == "B" else len(B_NAMES)+len(R_NAMES)))
            for m in methods(self.repeats) if m != "A"}} for a in WEIGHTS}
        contexts = [(None, evaluate)]
        contexts += [(str(g), train & (self.prefixes == g))
                     for g in sorted(set(self.prefixes[train]))]
        for own, queries in contexts:
            if not queries.any():
                continue
            allowed = train.copy()
            if own is not None:
                allowed &= self.prefixes != own
            scales = self.scales(allowed)
            perm, sources, cells = self.permute(allowed, population)
            if trace is not None:
                trace.append(dict(own_training_prefix=own,
                    query_prefixes=sorted(set(self.prefixes[queries].tolist())),
                    donor_prefixes=sorted(set(self.prefixes[allowed].tolist())),
                    train_pairs=scales[2], sigma_v2=scales[0], sigma_a2=scales[1],
                    permutations_sha256=array_sha(sources), cells=cells))
            for i in np.flatnonzero(queries):
                for a in WEIGHTS:
                    pool, sc = self.ranked(i, allowed, scales, a)
                    b, r, _ = self.encode(pool, sc, self.outcomes)
                    result[a]["B"][i], result[a]["C"][i] = b, np.r_[b, r]
                    eb, er, _ = self.encode(pool, sc, self.outcomes, diverse=True)
                    result[a]["E"][i] = np.r_[eb, er]
                    for rep in range(self.repeats):
                        _, dr, _ = self.encode(pool, sc, perm[rep])
                        result[a]["D%d" % rep][i] = np.r_[b, dr]
        for mode in result.values():
            require(all(np.isfinite(x[selected]).all() for x in mode.values()), "Nonfinite features")
        return result
