import numpy as np
from scipy.optimize import linprog
from scipy.signal import fftconvolve


def _score(x):
    total = float(np.sum(x))
    return 1e6 if total <= 1e-12 else 2 * len(x) * float(np.max(fftconvolve(x, x))) / total**2


def search_for_best_sequence():
    rng = np.random.default_rng(415)
    n = 100
    x = np.exp(-np.arange(n) / 18) * (1 + 0.2 * np.cos(np.arange(n) * 0.31))
    x = np.maximum(x, 0.02)
    x *= 1000 / x.sum()
    for _ in range(8):
        conv = fftconvolve(x / x.sum(), x / x.sum())
        rows = []
        for k in range(2 * n - 1):
            row = np.zeros(n)
            lo, hi = max(0, k - n + 1), min(n, k + 1)
            for i in range(lo, hi):
                row[k - i] = x[i] / x.sum()
            rows.append(row)
        result = linprog(-np.ones(n), A_ub=np.asarray(rows),
                         b_ub=np.full(2 * n - 1, float(conv.max())),
                         bounds=(0, None), method="highs")
        if not result.success or result.x.sum() <= 0:
            break
        direction = result.x * (1000 / result.x.sum())
        candidate = 0.9 * x + 0.1 * direction
        candidate *= np.exp(rng.normal(0, 0.015, n))
        candidate *= 1000 / candidate.sum()
        if _score(candidate) < _score(x):
            x = candidate
    return x.tolist()
