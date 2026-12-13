"""Pairwise repulsion from a jittered grid."""
import numpy as np
from scipy.spatial.distance import pdist


def run_packing():
    rng = np.random.default_rng(108)
    grid = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                     for y in range(4) for x in range(4)], dtype=float)
    points = np.clip(grid + rng.normal(0, 0.025, (16, 2)), 0, 1)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    best, best_value = points.copy(), score(points)
    for step in range(400):
        delta = points[:, None] - points[None, :]
        d2 = np.sum(delta * delta, axis=2) + np.eye(16)
        force = np.sum(delta / np.maximum(d2, 1e-4)[..., None] ** 1.5, axis=1)
        points = np.clip(points + 0.0008 * force + rng.normal(0, 0.002, (16, 2)), 0, 1)
        value = score(points)
        if value < best_value:
            best, best_value = points.copy(), value
    return best
