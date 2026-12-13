"""Deterministic coordinate pattern search from a 4-by-4 layout."""
import numpy as np
from scipy.spatial.distance import pdist


def run_packing():
    points = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                       for y in range(4) for x in range(4)], dtype=float)

    def score(x):
        d = pdist(x)
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    best = score(points)
    for step in (0.08, 0.04, 0.02, 0.01, 0.005):
        for _ in range(4):
            improved = False
            for i in range(16):
                for axis in (0, 1):
                    for sign in (-1, 1):
                        trial = points.copy()
                        trial[i, axis] = np.clip(trial[i, axis] + sign * step, 0, 1)
                        value = score(trial)
                        if value < best:
                            points, best, improved = trial, value, True
            if not improved:
                break
    return points
