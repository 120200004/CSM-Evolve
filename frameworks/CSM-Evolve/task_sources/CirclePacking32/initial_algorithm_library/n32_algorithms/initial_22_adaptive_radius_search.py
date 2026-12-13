"""Adaptive center moves scored by feasible radius allocation."""
import numpy as np
from scipy.optimize import linprog

N = 32
I, J = np.triu_indices(N, 1)
A = np.zeros((len(I), N))
A[np.arange(len(I)), I] = A[np.arange(len(I)), J] = 1


def _radii(xy):
    wall = np.minimum(xy, 1 - xy).min(axis=1)
    distances = np.linalg.norm(xy[I] - xy[J], axis=1)
    result = linprog(-np.ones(N), A_ub=A, b_ub=np.maximum(0, distances - 1e-7),
                     bounds=list(zip(np.zeros(N), wall)), method="highs")
    return result.x if result.success else None


def run_packing():
    rng = np.random.default_rng()
    best = None
    for columns in (5, 6):
        rows = int(np.ceil(N / columns))
        xy = np.array([((j + 0.5 + 0.35 * (i % 2)) / columns,
                        (i + 0.5) / rows) for i in range(rows)
                       for j in range(columns)], dtype=float)[:N]
        radii = _radii(xy)
        if radii is None:
            continue
        score = float(radii.sum())
        for step in range(60):
            trial = xy.copy()
            k = int(rng.integers(N))
            trial[k] = np.clip(trial[k] + rng.normal(0, 0.015 * (1 - step / 80), 2),
                               0.001, 0.999)
            candidate = _radii(trial)
            if candidate is not None and candidate.sum() > score:
                xy, radii, score = trial, candidate, float(candidate.sum())
        if best is None or score > best[2]:
            best = xy, radii, score
    return best
