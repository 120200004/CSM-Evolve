# EVOLVE-BLOCK-START
"""Optimize a smooth approximation before checking the exact distance ratio."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist


def run_packing():
    rng = np.random.default_rng(115)
    grid = np.array([[(x + 0.5) / 4, (y + 0.5) / 4]
                     for y in range(4) for x in range(4)], dtype=float)

    def exact(flat):
        d = pdist(np.asarray(flat).reshape(16, 2))
        return float((d.max() / max(d.min(), 1e-9)) ** 2)

    def smooth(flat):
        d = np.maximum(pdist(np.asarray(flat).reshape(16, 2)), 1e-9)
        largest = np.log(np.exp(60 * (d - d.max())).sum()) / 60 + d.max()
        smallest = -np.log(np.exp(-60 * (d - d.min())).sum()) / 60 + d.min()
        return float(largest / max(smallest, 1e-6))

    best, best_value = grid.copy().reshape(-1), exact(grid)
    for _ in range(5):
        start = np.clip(grid + rng.normal(0, 0.04, grid.shape), 0, 1).reshape(-1)
        result = minimize(smooth, start, method='L-BFGS-B', bounds=[(0, 1)] * 32,
                          options={'maxiter': 200})
        value = exact(result.x)
        if value < best_value:
            best, best_value = result.x.copy(), value
    return best.reshape(16, 2)

def min_max_dist_dim2_16():
    return run_packing()
# EVOLVE-BLOCK-END
