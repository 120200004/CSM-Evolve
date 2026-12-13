"""Adaptive center relaxation followed by feasible radius allocation."""
import numpy as np
from scipy.optimize import linprog

N = 26
I, J = np.triu_indices(N, 1)


def _allocate(centers):
    distances = np.linalg.norm(centers[I] - centers[J], axis=1)
    matrix = np.zeros((len(I), N))
    matrix[np.arange(len(I)), I] = 1
    matrix[np.arange(len(I)), J] = 1
    wall = np.minimum(centers, 1 - centers).min(axis=1)
    result = linprog(-np.ones(N), A_ub=matrix, b_ub=np.maximum(0, distances - 1e-7),
                     bounds=[(0, float(limit)) for limit in wall], method="highs")
    if result.success:
        return result.x
    return np.maximum(0, np.minimum(wall, distances.min() / 2) * 0.9)


def _relax(centers, steps, scale):
    centers = centers.copy()
    for k in range(steps):
        delta = centers[:, None] - centers[None, :]
        distance = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(distance, np.inf)
        force = (delta / np.maximum(distance[:, :, None], 1e-9) ** 3).sum(axis=1)
        force /= np.maximum(np.linalg.norm(force, axis=1).max(), 1e-9)
        step = scale * (1 - 0.8 * k / steps)
        centers = np.clip(centers + step * force, 0.01, 0.99)
    return centers


def run_packing():
    best = None
    for columns, offset, scale in ((5, 0, 0.004), (5, 0.35, 0.006),
                                   (6, 0, 0.004), (6, 0.35, 0.006)):
        rows = int(np.ceil(N / columns))
        centers = np.array([((j + 0.5 + offset * (i % 2)) / columns,
                             (i + 0.5) / rows) for i in range(rows)
                            for j in range(columns)], dtype=float)[:N]
        centers = _relax(np.clip(centers, 0.01, 0.99), 80, scale)
        radii = _allocate(centers)
        score = float(radii.sum())
        if best is None or score > best[2]:
            best = centers, radii, score
    return best
