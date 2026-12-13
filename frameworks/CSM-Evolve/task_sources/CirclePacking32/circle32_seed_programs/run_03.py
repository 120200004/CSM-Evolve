# EVOLVE-BLOCK-START
"""Multiple hexagonal layouts with vectorized non-overlap constraints."""
import numpy as np
from scipy.optimize import minimize

N = 32
I, J = np.triu_indices(N, 1)


def _constraints(v):
    xy = v[:2 * N].reshape(N, 2)
    r = v[2 * N:]
    return np.r_[(xy - r[:, None]).ravel(), (1 - xy - r[:, None]).ravel(),
                 np.linalg.norm(xy[I] - xy[J], axis=1) - r[I] - r[J]]


def run_packing():
    rng = np.random.default_rng()
    best = None
    for columns in (5, 6, 7):
        rows = int(np.ceil(N / columns))
        base = np.array([((j + 0.5 + 0.4 * (i % 2)) / columns,
                          (i + 0.5) / rows) for i in range(rows)
                         for j in range(columns)], dtype=float)[:N]
        for jitter in (0.0, 0.006):
            xy = np.clip(base + rng.normal(0, jitter, base.shape), 0.01, 0.99)
            d = np.linalg.norm(xy[I] - xy[J], axis=1)
            radius = min(np.min(xy), np.min(1 - xy), np.min(d) / 2) * 0.8
            start = np.r_[xy.ravel(), np.full(N, radius)]
            result = minimize(lambda v: -v[2 * N:].sum(), start, method="SLSQP",
                              bounds=[(0, 1)] * (2 * N) + [(0, 0.5)] * N,
                              constraints={"type": "ineq", "fun": _constraints},
                              options={"maxiter": 160, "ftol": 1e-7})
            value = result.x if np.isfinite(result.x).all() and _constraints(result.x).min() >= -1e-7 else start
            score = float(value[2 * N:].sum())
            if best is None or score > best[2]:
                best = value[:2 * N].reshape(N, 2), value[2 * N:], score
    return best


def circle_packing32() -> np.ndarray:
    centers, radii, _ = run_packing()
    return np.column_stack((centers, radii))
# EVOLVE-BLOCK-END
