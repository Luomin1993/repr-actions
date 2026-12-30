import numpy as np
from scipy.stats import t


def confidence_interval(values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    n = len(values)
    if not n:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean = float(values.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "std": None, "ci_low": None, "ci_high": None}
    std = float(values.std(ddof=1))
    width = float(t.ppf(.975, n - 1) * std / np.sqrt(n))
    return {"n": n, "mean": mean, "std": std, "ci_low": mean - width, "ci_high": mean + width}


def paired_difference(left, right):
    """Inputs are training_seed -> metric, never episode-level pseudo-replicates."""
    seeds = sorted(left.keys() & right.keys())
    differences = [left[s] - right[s] for s in seeds
                   if left[s] is not None and right[s] is not None
                   and np.isfinite(left[s]) and np.isfinite(right[s])]
    return confidence_interval(differences)
