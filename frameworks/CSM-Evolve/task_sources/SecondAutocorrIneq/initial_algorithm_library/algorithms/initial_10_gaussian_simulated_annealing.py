import math
import random
import time
from typing import List

import numpy as np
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


def decode_gaussian_params(params, n_steps=5000):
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
    dim = num_gauss * 3
    bounds = np.array([(0, 3), (-0.25, 0.25), (0.005, 0.25)] * num_gauss)
    current = np.array([random.uniform(low, high) for low, high in bounds])
    current_score = compute_c2(decode_gaussian_params(current, n_steps).tolist())
    best, best_score = current.copy(), current_score
    temperature, t_min, alpha = 1.0, 1e-4, 0.99
    start_time = time.time()
    while temperature > t_min and time.time() - start_time < 170:
        neighbor = np.clip(current + np.random.normal(0, 0.05, dim), bounds[:, 0], bounds[:, 1])
        neighbor_score = compute_c2(decode_gaussian_params(neighbor, n_steps).tolist())
        if neighbor_score > current_score or random.random() < math.exp((neighbor_score - current_score) / temperature):
            current, current_score = neighbor, neighbor_score
            if current_score > best_score:
                best, best_score = current.copy(), current_score
        temperature *= alpha
    return decode_gaussian_params(best, n_steps).tolist()
