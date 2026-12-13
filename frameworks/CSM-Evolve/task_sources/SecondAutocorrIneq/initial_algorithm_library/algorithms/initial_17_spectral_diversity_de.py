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

def _flat(y):
    z = np.abs(np.fft.rfft(y)) + 1e-12
    return float(np.exp(np.log(z).mean()) / z.mean())

def construct_function() -> List[float]:
    rng = np.random.default_rng(1717)
    k = 10
    dim = 3 * k
    lo = np.tile([0.0, -0.25, 0.002], k)
    hi = np.tile([5.0, 0.25, 0.25], k)
    pop = rng.uniform(lo, hi, (18, dim))
    best = pop[0]
    best_v = -1.0
    for it in range(48):
        n = 4000 if it < 28 else 9000
        scores = []
        for p in pop:
            y = _decode(p, k, n)
            scores.append(compute_c2(y) + 0.015 * _flat(y))
        for i in range(len(pop)):
            ids = rng.choice([j for j in range(len(pop)) if j != i], 3, replace=False)
            trial = np.clip(pop[ids[0]] + (0.8 - 0.45 * it / 48) * (pop[ids[1]] - pop[ids[2]]), lo, hi)
            y = _decode(trial, k, n)
            v = compute_c2(y) + 0.015 * _flat(y)
            if v >= scores[i]:
                pop[i] = trial
                scores[i] = v
        j = int(np.argmax(scores))
        y = _decode(pop[j], k, n)
        v = compute_c2(y)
        if v > best_v:
            best, best_v = (pop[j].copy(), float(v))
    return _decode(best, k, 12000).tolist()
