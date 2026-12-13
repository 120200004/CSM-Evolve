"""Farthest-point construction followed by coordinate refinement."""
import numpy as np
from scipy.spatial.distance import pdist


def run_packing():
    rng = np.random.default_rng(105)
    candidates = np.vstack((rng.random((1200, 2)),
                            np.array([[0, 0], [0, 1], [1, 0], [1, 1]])))
    points = [candidates[-1]]
    for _ in range(15):
        distance = np.min(np.linalg.norm(candidates[:, None] - np.asarray(points), axis=2), axis=1)
        points.append(candidates[np.argmax(distance)])
    points = np.asarray(points, dtype=float)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    best = score(points)
    for scale in (0.05, 0.02, 0.008):
        for _ in range(250):
            trial = points.copy()
            i = rng.integers(16)
            trial[i] = np.clip(trial[i] + rng.normal(0, scale, 2), 0, 1)
            value = score(trial)
            if value < best:
                points, best = trial, value
    return points
