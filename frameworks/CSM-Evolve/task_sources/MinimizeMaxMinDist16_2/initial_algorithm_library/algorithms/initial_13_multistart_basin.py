"""Quasi-random multi-start local search with occasional basin jumps."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def run_packing():
    rng = np.random.default_rng(113)
    grid = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                     for y in range(4) for x in range(4)]).reshape(-1)
    offsets = qmc.Sobol(d=32, scramble=True, seed=113).random_base2(4)
    starts = np.clip(grid + 0.08 * (offsets - 0.5), 0, 1)

    def score(flat):
        d = pdist(np.asarray(flat).reshape(16, 2))
        return float((d.max() / max(d.min(), 1e-9)) ** 2)

    best, best_value = grid.copy(), score(grid)
    for start in sorted(starts, key=score)[:4]:
        current = start
        for _ in range(5):
            result = minimize(score, current, method='Powell', bounds=[(0, 1)] * 32,
                              options={'maxfev': 1200, 'xtol': 1e-4})
            if result.fun < best_value:
                best, best_value = result.x.copy(), float(result.fun)
            current = np.clip(result.x + rng.normal(0, 0.035, 32), 0, 1)
    return best.reshape(16, 2)
