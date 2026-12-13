"""Symmetry-breaking center perturbations with feasible radius allocation."""
import numpy as np
from scipy.optimize import linprog

N = 32
I, J = np.triu_indices(N, 1)
A = np.zeros((len(I), N))
A[np.arange(len(I)), I] = A[np.arange(len(I)), J] = 1


def _score(xy):
    wall = np.minimum(xy, 1 - xy).min(axis=1)
    distance = np.linalg.norm(xy[I] - xy[J], axis=1)
    solution = linprog(-np.ones(N), A_ub=A, b_ub=np.maximum(0, distance - 1e-7),
                       bounds=list(zip(np.zeros(N), wall)), method="highs")
    return solution.x if solution.success else None


def run_packing():
    rng = np.random.default_rng()
    best = None
    for columns in (5, 6):
        rows = int(np.ceil(N / columns))
        base = np.array([((j + 0.5 + 0.3 * (i % 2)) / columns,
                          (i + 0.5) / rows) for i in range(rows)
                         for j in range(columns)], dtype=float)[:N]
        for amplitude in (0.0, 0.004, 0.009, 0.015):
            xy = np.clip(base + rng.normal(0, amplitude, base.shape), 0.001, 0.999)
            radii = _score(xy)
            if radii is None:
                continue
            score = float(radii.sum())
            if best is None or score > best[2]:
                best = xy, radii, score
    return best
