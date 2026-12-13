import numpy as np
from scipy.signal import fftconvolve


def _score(x):
    return 2 * len(x) * float(np.max(fftconvolve(x, x))) / max(float(np.sum(x)) ** 2, 1e-12)


def search_for_best_sequence():
    rng = np.random.default_rng(417)
    n = 100
    x = np.exp(-np.arange(n) / 22) * (1 + 0.25 * np.sin(np.arange(n) * 0.23))
    x = np.maximum(x, 0.02)
    x *= 1000 / x.sum()
    best = x.copy()
    best_score = _score(best)
    for t in range(700):
        candidate = x.copy()
        count = 1 + int(5 * (1 - t / 700))
        indices = rng.choice(n, size=count, replace=False)
        candidate[indices] *= np.exp(rng.normal(0, 0.12 * (1 - t / 800) + 0.01, count))
        if t % 4 == 0:
            candidate = 0.75 * candidate + 0.25 * candidate[::-1]
        candidate = np.maximum(candidate, 0.0)
        candidate *= 1000 / candidate.sum()
        score = _score(candidate)
        if score < _score(x) or rng.random() < 0.02:
            x = candidate
        if score < best_score:
            best, best_score = candidate.copy(), score
    return best.tolist()
