"""Particle swarm search over bounded point coordinates."""
import numpy as np
from scipy.spatial.distance import pdist


def run_packing():
    rng = np.random.default_rng(111)
    positions = rng.random((36, 16, 2))
    velocity = np.zeros_like(positions)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    local = positions.copy()
    local_scores = np.array([score(x) for x in positions])
    best = local[np.argmin(local_scores)].copy()
    best_score = local_scores.min()
    for _ in range(220):
        velocity = (0.65 * velocity + 1.3 * rng.random(velocity.shape) * (local - positions)
                    + 1.3 * rng.random(velocity.shape) * (best - positions))
        positions = np.clip(positions + velocity, 0, 1)
        for i, points in enumerate(positions):
            value = score(points)
            if value < local_scores[i]:
                local[i], local_scores[i] = points.copy(), value
                if value < best_score:
                    best, best_score = points.copy(), value
    return best
