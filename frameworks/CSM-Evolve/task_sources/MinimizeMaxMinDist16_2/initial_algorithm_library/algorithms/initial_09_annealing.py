"""Metropolis annealing of a square grid."""
import numpy as np
from scipy.spatial.distance import pdist


def run_packing():
    rng = np.random.default_rng(109)
    points = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                       for y in range(4) for x in range(4)], dtype=float)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    value = score(points)
    best, best_value = points.copy(), value
    for step in range(3000):
        temperature = 0.4 * (0.001 / 0.4) ** (step / 2999)
        trial = points.copy()
        i = rng.integers(16)
        trial[i] = np.clip(trial[i] + rng.normal(0, 0.04 * (temperature / 0.4) ** 0.4, 2), 0, 1)
        trial_value = score(trial)
        if trial_value < value or rng.random() < np.exp(min(0, (value - trial_value) / temperature)):
            points, value = trial, trial_value
        if value < best_value:
            best, best_value = points.copy(), value
    return best
