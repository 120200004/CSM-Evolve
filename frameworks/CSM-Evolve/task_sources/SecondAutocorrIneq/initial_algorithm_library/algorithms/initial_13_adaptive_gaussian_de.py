import time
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
    rng = np.random.default_rng(1307)
    start = time.time()
    best = None
    best_v = -1.0
    best_k = 8
    for k in (8, 12, 16):
        dim = 3 * k
        lo = np.tile([0.0, -0.25, 0.002], k)
        hi = np.tile([5.0, 0.25, 0.25], k)
        pop = rng.uniform(lo, hi, (18, dim))
        n = 3000
        for it in range(36):
            f = 0.85 * (1 - it / 36) + 0.25 * (it / 36)
            cr = 0.65 + 0.3 * it / 36
            scores = np.array([compute_c2(_decode(p, k, n)) for p in pop])
            for i in range(len(pop)):
                ids = rng.choice([j for j in range(len(pop)) if j != i], 3, replace=False)
                trial = np.clip(pop[ids[0]] + f * (pop[ids[1]] - pop[ids[2]]), lo, hi)
                mask = rng.random(dim) < cr
                mask[rng.integers(dim)] = True
                cand = np.where(mask, trial, pop[i])
                val = compute_c2(_decode(cand, k, n))
                if val >= scores[i]:
                    pop[i] = cand
                    scores[i] = val
            j = int(np.argmax(scores))
            if scores[j] > best_v:
                best_v = float(scores[j])
                best = pop[j].copy()
                best_k = k
            if time.time() - start > 45:
                break
        if time.time() - start > 45:
            break
    return _decode(best, best_k, 10000).tolist() if best is not None else [1.0] * 100
