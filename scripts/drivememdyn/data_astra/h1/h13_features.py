"""H1.3a: compact own history and centered total-similarity x donor regret.

The H1.2 context builder owns ALL ranks, exclusions, scales and permutations.
Only deterministic row-local feature transformations are added here.
"""
import numpy as np

import cpu_h12 as h
import h12_features as f


def compact_history(history):
    """[N,5680] -> [N,560], preserving the last 48 ego/command columns."""
    x = np.asarray(history)
    h.require(x.ndim == 2 and x.shape[1] == 5680 and np.isfinite(x).all(),
              "Invalid original history")
    visual = x[:, :5632].reshape(len(x), 11, 512).astype(np.float64)
    pooled = (visual * h.c.time_weights("linear11")[None, :, None]).sum(axis=1)
    result = np.concatenate((pooled, x[:, 5632:]), axis=1)
    h.require(result.shape == (len(x), 560) and np.isfinite(result).all(),
              "Invalid compact history")
    return result


def relative_features(b, experience, alpha):
    """Five RAW (total_j - mean(real selected totals)) * R_j_pp columns."""
    h.require(b.ndim == experience.ndim == 2 and b.shape[0] == experience.shape[0]
              and b.shape[1] == 29 and experience.shape[1] == 40
              and alpha in f.WEIGHTS, "Relative feature shape/mixture")
    total = alpha*b[:, :5] + (1-alpha)*b[:, 5:10]
    result = np.zeros((len(b), 5), dtype=np.float64)
    for i, count in enumerate(b[:, -2]):
        k = int(count)
        h.require(count == k and 0 <= k <= 5, "Invalid selected_n")
        if k:
            result[i, :k] = (total[i, :k]-total[i, :k].mean()) * experience[i, 29:29+k]
    h.require(np.isfinite(result).all(), "Nonfinite relative features")
    return result


def methods(repeats=5):
    return ("Acompact", "Crel") + tuple("Drel%d" % i for i in range(repeats))


class FeatureBank(f.FeatureBank):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        h.require(self.history.shape == (self.n, 560), "Frozen Acompact shape")
        self.baseline = None

    def context(self, train, evaluate, population, trace=None):
        local_trace = []
        original = super().context(train, evaluate, population, local_trace)
        # Verify the original contexts BEFORE returning any features for fitting.
        if self.baseline is not None:
            self.baseline.check_context(self, train, evaluate, population, local_trace)
        if trace is not None:
            trace.extend(local_trace)
        result = {}
        for alpha, mode in original.items():
            result[alpha] = {"Acompact": mode["A"]}
            for new, old in [("Crel", "C")] + [
                    ("Drel%d" % i, "D%d" % i) for i in range(self.repeats)]:
                result[alpha][new] = np.concatenate(
                    (mode[old], relative_features(mode["B"], mode[old], alpha)), axis=1)
        return result
