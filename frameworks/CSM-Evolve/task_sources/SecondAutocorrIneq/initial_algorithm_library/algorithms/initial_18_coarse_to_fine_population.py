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
    rng = np.random.default_rng(1819)
    k = 14
    dim = 3 * k
    lo = np.tile([0.0, -0.25, 0.001], k)
    hi = np.tile([5.0, 0.25, 0.3], k)
    pop = rng.uniform(lo, hi, (20, dim))
    best = pop[0]
    best_v = -1.0
    for n, rounds in ((2500, 16), (6000, 22), (10000, 18)):
        pop[0] = best
        for _ in range(rounds):
            scores = np.array([compute_c2(_decode(p, k, n)) for p in pop])
            j = int(np.argmax(scores))
            v = float(scores[j])
            if v > best_v:
                best, best_v = (pop[j].copy(), v)
            elite = pop[np.argsort(scores)[-4:]].copy()
            new = [*elite]
            while len(new) < len(pop):
                p = elite[rng.integers(len(elite))].copy()
                p += rng.normal(0, np.tile([0.15, 0.025, 0.012], k))
                new.append(np.clip(p, lo, hi))
            pop = np.asarray(new)
    candidates = [best, *pop]
    best = max(candidates, key=lambda p: compute_c2(_decode(p, k, 12000)))
    return _decode(best, k, 12000).tolist()
