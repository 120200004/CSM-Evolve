"""Boundary-aware staggered centers with optimal radii for fixed centers."""
import numpy as np
from scipy.optimize import linprog

N = 32
I, J = np.triu_indices(N, 1)
A = np.zeros((len(I), N))
A[np.arange(len(I)), I] = 1
A[np.arange(len(I)), J] = 1


def _allocate(xy):
    wall = np.minimum(xy, 1 - xy).min(axis=1)
    distances = np.linalg.norm(xy[I] - xy[J], axis=1)
    result = linprog(-np.ones(N), A_ub=A, b_ub=np.maximum(0, distances - 1e-7),
                     bounds=list(zip(np.zeros(N), wall)), method="highs")
    if not result.success:
        return None
    return result.x


def run_packing():
    best = None
    for columns in (5, 6, 7):
        rows = int(np.ceil(N / columns))
        for stagger in (0.0, 0.2, 0.4):
            xy = np.array([((j + 0.5 + stagger * (i % 2)) / columns,
                            (i + 0.5) / rows) for i in range(rows)
                           for j in range(columns)], dtype=float)[:N]
            xy = np.clip(xy, 0.001, 0.999)
            radii = _allocate(xy)
            if radii is None:
                continue
            score = float(radii.sum())
            if best is None or score > best[2]:
                best = xy, radii, score
    return best
