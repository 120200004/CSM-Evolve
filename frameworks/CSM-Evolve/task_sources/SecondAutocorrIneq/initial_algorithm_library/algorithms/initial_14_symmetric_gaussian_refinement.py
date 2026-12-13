from typing import List
import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import minimize

def compute_c2(sequence):
    """C2 from the original evaluator's zero-boundary linear integral."""
    x = np.asarray(sequence, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or np.any(x < -1e-6):
        return 0.0
    g = fftconvolve(np.maximum(x, 0.0), np.maximum(x, 0.0), mode="full")
    norm_1 = float(np.abs(g).sum() / (g.size + 1))
    norm_inf = float(np.abs(g).max())
    denominator = norm_1 * norm_inf
    if denominator < 1e-12:
        return 0.0
    integral = (g[0]**2 + g[-1]**2 +
                np.sum(g[:-1]**2 + g[:-1]*g[1:] + g[1:]**2)) / (3.0 * (g.size + 1))
    return float(integral / denominator)

def _decode(p, k, n):
    x = np.linspace(-0.25, 0.25, n, endpoint=False)
    y = np.zeros(n)
    for i in range(k):
        amp, center, width = p[3 * i:3 * i + 3]
        width = max(width, 0.0001)
        y += amp * (np.exp(-0.5 * ((x - center) / width) ** 2) + np.exp(-0.5 * ((x + center) / width) ** 2))
    return np.maximum(0.0, y)

def construct_function() -> List[float]:
    rng = np.random.default_rng(1409)
    k = 8
    dim = 3 * k
    lo = np.tile([0.0, 0.0, 0.002], k)
    hi = np.tile([5.0, 0.25, 0.25], k)
    pop = rng.uniform(lo, hi, (20, dim))
    best = pop[0]
    best_v = -1.0
    for it in range(42):
        n = 3500 if it < 24 else 7000
        scores = np.array([compute_c2(_decode(p, k, n)) for p in pop])
        for i in range(len(pop)):
            ids = rng.choice([j for j in range(len(pop)) if j != i], 3, replace=False)
            f = 0.8 - 0.5 * it / 42
            trial = np.clip(pop[ids[0]] + f * (pop[ids[1]] - pop[ids[2]]), lo, hi)
            v = compute_c2(_decode(trial, k, n))
            if v >= scores[i]:
                pop[i] = trial
                scores[i] = v
        j = int(np.argmax(scores))
        if scores[j] > best_v:
            best, best_v = (pop[j].copy(), float(scores[j]))

    def obj(p):
        return -compute_c2(_decode(p, k, 9000))
    res = minimize(obj, best, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 35})
    return _decode(res.x if res.success else best, k, 10000).tolist()
