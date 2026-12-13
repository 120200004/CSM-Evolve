import math
import numpy as np
from scipy.signal import fftconvolve


def _score(x):
    x = np.asarray(x, dtype=float)
    total = x.sum()
    return 1e6 if total <= 1e-12 else 2 * len(x) * fftconvolve(x, x).max() / total**2


def search_for_best_sequence():
    rng = np.random.default_rng(413)
    n = 100
    best = None
    best_score = float("inf")
    for decay, frequency, phase in [(0.08, 0.19, 0.0), (0.12, 0.27, 0.8), (0.05, 0.33, 1.7)]:
        idx = np.arange(n)
        seq = np.exp(-decay * idx) * (1 + 0.32 * np.cos(frequency * idx + phase))
        seq = np.maximum(seq, 0.015)
        seq *= 1000 / seq.sum()
        for _ in range(180):
            candidate = seq * np.exp(rng.normal(0, 0.035, n))
            candidate *= 1000 / candidate.sum()
            if _score(candidate) < _score(seq):
                seq = candidate
        score = _score(seq)
        if score < best_score:
            best, best_score = seq.copy(), score
    return best.tolist()
