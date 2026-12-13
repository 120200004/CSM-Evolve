import random
from typing import List

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.signal import fftconvolve


def compute_c2(sequence):
    """C2 from the original evaluator's zero-boundary linear integral."""
    x = np.asarray(sequence, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or np.any(x < -1e-6):
        return 0.0
    g = fftconvolve(np.maximum(x, 0.0), np.maximum(x, 0.0), mode="full")
    norm_1 = float(np.abs(g).sum() / (g.size + 1))
    norm_inf = float(np.abs(g).max())
    denominator = norm_1 * norm_inf
    if denominator < 1e-12:
        return 0.0
    integral = (g[0]**2 + g[-1]**2 +
                np.sum(g[:-1]**2 + g[:-1]*g[1:] + g[1:]**2)) / (3.0 * (g.size + 1))
    return float(integral / denominator)


def decode_gaussian_params(params, n_steps):
    num_gauss = len(params) // 3
    x = np.linspace(-0.25, 0.25, n_steps, endpoint=False)
    f = np.zeros(n_steps)
    for i in range(num_gauss):
        amp, mu, sigma = params[i * 3], params[i * 3 + 1], params[i * 3 + 2]
        f += amp * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    return np.maximum(0.0, f)


def construct_function() -> List[float]:
    np.random.seed(42)
    random.seed(42)
    n_steps, num_gauss = 5000, 10
    bounds = []
    for _ in range(num_gauss):
        bounds.extend([(0.0, 5.0), (-0.25, 0.25), (0.003, 0.2)])
    def objective_de(params):
        c2 = compute_c2(decode_gaussian_params(params, n_steps))
        return -c2 if c2 > 0 else 1.0
    result = differential_evolution(objective_de, bounds, strategy="best1bin", maxiter=24,
                                    popsize=6, mutation=(0.5, 1.0), recombination=0.7, seed=42)
    best_params = result.x
    def objective_local(params):
        return -compute_c2(decode_gaussian_params(params, n_steps))
    local = minimize(objective_local, best_params, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 100, "ftol": 1e-9})
    if local.success:
        best_params = local.x
    return decode_gaussian_params(best_params, n_steps).tolist()
