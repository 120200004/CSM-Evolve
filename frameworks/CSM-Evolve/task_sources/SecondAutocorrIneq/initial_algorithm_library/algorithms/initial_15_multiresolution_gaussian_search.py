from typing import List
import numpy as np
from scipy.signal import fftconvolve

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

def _decode(p, k, n, lo=-0.25, hi=0.25):
    x = np.linspace(lo, hi, n, endpoint=False)
    y = np.zeros(n)
    for i in range(k):
        a, c, s = p[3 * i:3 * i + 3]
        y += max(0.0, a) * np.exp(-0.5 * ((x - c) / max(0.0001, s)) ** 2)
    return np.maximum(0.0, y)

def construct_function() -> List[float]:
    rng = np.random.default_rng(1511)
    k = 10
    dim = 3 * k
    lo = np.tile([0.0, -0.25, 0.002], k)
    hi = np.tile([5.0, 0.25, 0.25], k)
    pop = rng.uniform(lo, hi, (16, dim))
    best = pop[0]
    best_v = -1.0
    for n, steps in ((2000, 18), (5000, 24), (10000, 20)):
        pop[0] = best
        for it in range(steps):
            scores = np.array([compute_c2(_decode(p, k, n)) for p in pop])
            for i in range(len(pop)):
                ids = rng.choice([j for j in range(len(pop)) if j != i], 3, replace=False)
                trial = np.clip(pop[ids[0]] + (0.75 - 0.35 * it / max(1, steps)) * (pop[ids[1]] - pop[ids[2]]), lo, hi)
                v = compute_c2(_decode(trial, k, n))
                if v >= scores[i]:
                    pop[i] = trial
                    scores[i] = v
            j = int(np.argmax(scores))
            v = float(scores[j])
            if v > best_v:
                best, best_v = (pop[j].copy(), float(v))
    candidates = [best, *pop]
    best = max(candidates, key=lambda p: compute_c2(_decode(p, k, 12000)))
    return _decode(best, k, 12000).tolist()
