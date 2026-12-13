# EVOLVE-BLOCK-START
"""Boundary-aware staggered starts with constrained radius refinement."""
import numpy as np
from scipy.optimize import minimize

N = 26
PAIRS = np.triu_indices(N, 1)


def _seed(columns, offset):
    rows = int(np.ceil(N / columns))
    centers = np.array([((j + 0.5 + offset * (i % 2)) / columns,
                         (i + 0.5) / rows)
                        for i in range(rows) for j in range(columns)], dtype=float)[:N]
    return np.clip(centers, 0.015, 0.985)


def _radii(centers):
    delta = centers[:, None, :] - centers[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distance, np.inf)
    wall = np.minimum(centers, 1 - centers).min(axis=1)
    return np.maximum(1e-5, np.minimum(wall, distance.min(axis=1) / 2) * 0.9)


def _refine(centers):
    initial = np.r_[centers.ravel(), _radii(centers)]

    def constraints(values):
        xy = values[:2 * N].reshape(N, 2)
        r = values[2 * N:]
        distance = np.linalg.norm(xy[PAIRS[0]] - xy[PAIRS[1]], axis=1)
        return np.r_[(xy - r[:, None]).ravel(),
                     (1 - xy - r[:, None]).ravel(),
                     distance - r[PAIRS[0]] - r[PAIRS[1]]]

    result = minimize(lambda values: -np.sum(values[2 * N:]), initial,
                      method="SLSQP", constraints=[{"type": "ineq", "fun": constraints}],
                      bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                      options={"maxiter": 180, "ftol": 1e-8})
    candidate = result.x if np.isfinite(result.x).all() and constraints(result.x).min() >= -1e-7 else initial
    return candidate[:2 * N].reshape(N, 2), candidate[2 * N:]


def run_packing():
    best = None
    for columns, offset in ((5, 0.0), (5, 0.3), (6, 0.0), (6, 0.35)):
        centers, radii = _refine(_seed(columns, offset))
        score = float(radii.sum())
        if best is None or score > best[2]:
            best = centers, radii, score
    return best

def circle_packing26() -> np.ndarray:
    centers, radii, *_ = run_packing()
    circles = np.column_stack((np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)))
    if circles.shape != (26, 3) or not np.isfinite(circles).all():
        raise ValueError("Expected 26 finite circles with x, y, radius")
    return circles

# EVOLVE-BLOCK-END
