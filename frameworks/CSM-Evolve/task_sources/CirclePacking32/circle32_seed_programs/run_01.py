# EVOLVE-BLOCK-START
"""Staggered starts with two feasible constrained refinement stages."""
import numpy as np
from scipy.optimize import minimize

N = 32
I, J = np.triu_indices(N, 1)


def _constraints(v):
    xy = v[:2 * N].reshape(N, 2)
    r = v[2 * N:]
    distance = np.linalg.norm(xy[I] - xy[J], axis=1)
    return np.r_[(xy - r[:, None]).ravel(),
                 (1 - xy - r[:, None]).ravel(), distance - r[I] - r[J]]


def _start(columns, stagger):
    rows = int(np.ceil(N / columns))
    xy = np.array([((j + 0.5 + stagger * (i % 2)) / columns,
                    (i + 0.5) / rows) for i in range(rows)
                   for j in range(columns)], dtype=float)[:N]
    xy = np.clip(xy, 0.01, 0.99)
    distances = np.linalg.norm(xy[I] - xy[J], axis=1)
    radius = min(np.min(xy), np.min(1 - xy), np.min(distances) / 2) * 0.8
    return np.r_[xy.ravel(), np.full(N, radius)]


def run_packing():
    best = None
    for columns, stagger in ((5, 0.0), (5, 0.35), (6, 0.0), (6, 0.35)):
        value = _start(columns, stagger)
        for limit, tolerance in ((80, 1e-6), (160, 1e-8)):
            result = minimize(lambda v: -v[2 * N:].sum(), value,
                              method="SLSQP", bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                              constraints={"type": "ineq", "fun": _constraints},
                              options={"maxiter": limit, "ftol": tolerance})
            if np.isfinite(result.x).all() and _constraints(result.x).min() >= -1e-7:
                value = result.x
        if _constraints(value).min() >= -1e-7:
            score = float(value[2 * N:].sum())
            if best is None or score > best[2]:
                best = value[:2 * N].reshape(N, 2), value[2 * N:], score
    return best


def circle_packing32() -> np.ndarray:
    centers, radii, _ = run_packing()
    return np.column_stack((centers, radii))
# EVOLVE-BLOCK-END
