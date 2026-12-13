"""Target the closest point pair with iterated local search."""
import numpy as np
from scipy.spatial.distance import pdist, squareform


def run_packing():
    rng = np.random.default_rng(114)
    points = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                       for y in range(4) for x in range(4)], dtype=float)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-9)) ** 2)

    best, best_value = points.copy(), score(points)
    for scale in (0.08, 0.04, 0.02, 0.01):
        for _ in range(1200):
            distances = squareform(pdist(points))
            np.fill_diagonal(distances, np.inf)
            pair = np.unravel_index(np.argmin(distances), distances.shape)
            i = pair[rng.integers(2)] if rng.random() < 0.7 else rng.integers(16)
            trial = points.copy()
            trial[i] = np.clip(trial[i] + rng.normal(0, scale, 2), 0, 1)
            value = score(trial)
            if value < score(points) or rng.random() < 0.005:
                points = trial
            if value < best_value:
                best, best_value = trial.copy(), value
        points = best.copy()
    return best
