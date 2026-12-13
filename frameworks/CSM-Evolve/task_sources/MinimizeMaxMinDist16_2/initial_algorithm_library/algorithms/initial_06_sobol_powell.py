"""Quasi-random starts with bounded Powell refinement."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def run_packing():
    starts = qmc.Sobol(d=32, scramble=True, seed=106).random_base2(m=5)

    def score(flat):
        d = pdist(np.asarray(flat).reshape(16, 2))
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    best = min(starts, key=score)
    best_value = score(best)
    for start in sorted(starts, key=score)[:4]:
        result = minimize(score, start, method="Powell", bounds=[(0, 1)] * 32,
                          options={"maxiter": 60, "maxfev": 3000})
        if result.fun < best_value:
            best, best_value = result.x, result.fun
    return np.clip(best.reshape(16, 2), 0, 1)
