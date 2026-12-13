"""Staggered layouts with block perturbations and radius reallocation."""
import numpy as np
from scipy.optimize import linprog

N = 26
I, J = np.triu_indices(N, 1)
MATRIX = np.zeros((len(I), N))
MATRIX[np.arange(len(I)), I] = 1
MATRIX[np.arange(len(I)), J] = 1


def _evaluate(centers):
    distance = np.linalg.norm(centers[I] - centers[J], axis=1)
    wall = np.minimum(centers, 1 - centers).min(axis=1)
    result = linprog(-np.ones(N), A_ub=MATRIX,
                     b_ub=np.maximum(0, distance - 1e-7),
                     bounds=[(0, float(x)) for x in wall], method="highs")
    radii = result.x if result.success else np.zeros(N)
    return float(radii.sum()), radii


def run_packing():
    rng = np.random.default_rng(2616)
    best = None
    for columns in (5, 6):
        rows = int(np.ceil(N / columns))
        centers = np.array([((j + 0.5 + 0.25 * (i % 2)) / columns,
                             (i + 0.5) / rows) for i in range(rows)
                            for j in range(columns)], dtype=float)[:N]
        centers = np.clip(centers, 0.01, 0.99)
        score, radii = _evaluate(centers)
        for scale in (0.02, 0.01, 0.004):
            for _ in range(90):
                proposal = centers.copy()
                chosen = rng.choice(N, size=3, replace=False)
                proposal[chosen] = np.clip(proposal[chosen] + rng.normal(0, scale, (3, 2)), 0.01, 0.99)
                new_score, new_radii = _evaluate(proposal)
                if new_score > score + 1e-9:
                    centers, radii, score = proposal, new_radii, new_score
        if best is None or score > best[2]:
            best = centers, radii, score
    return best
