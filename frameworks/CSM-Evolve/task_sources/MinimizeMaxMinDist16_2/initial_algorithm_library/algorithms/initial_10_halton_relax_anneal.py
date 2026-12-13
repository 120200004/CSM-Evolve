"""Halton starts, repulsion, and bounded annealing for 16 planar points."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def run_packing():
    rng = np.random.default_rng(110)
    points = qmc.Halton(d=2, scramble=True, seed=110).random(16)
    for _ in range(60):
        delta = points[:, None] - points[None, :]
        distance = np.maximum(np.linalg.norm(delta, axis=2), 1e-3)
        np.fill_diagonal(distance, np.inf)
        points = np.clip(points + 0.001 * (delta / distance[:, :, None] ** 3).sum(axis=1), 0, 1)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-9)) ** 2)

    current = score(points)
    best, best_value = points.copy(), current
    for step in range(4000):
        temperature = 0.15 * (0.001 / 0.15) ** (step / 3999)
        trial = points.copy()
        i = rng.integers(16)
        trial[i] = np.clip(trial[i] + rng.normal(0, 0.04, 2), 0, 1)
        value = score(trial)
        if value < current or rng.random() < np.exp((current - value) / temperature):
            points, current = trial, value
        if current < best_value:
            best, best_value = points.copy(), current
    return best
