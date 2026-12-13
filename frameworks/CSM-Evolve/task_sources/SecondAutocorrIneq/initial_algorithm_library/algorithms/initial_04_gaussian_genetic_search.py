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
    dim = num_gauss * 3
    bounds = np.array([(0, 3), (-0.25, 0.25), (0.005, 0.25)] * num_gauss)
    pop_size = 30
    population = [np.array([random.uniform(low, high) for low, high in bounds]) for _ in range(pop_size)]
    scores = [compute_c2(decode_gaussian_params(ind, n_steps).tolist()) for ind in population]
    start_time = time.time()
    generations = 0
    while time.time() - start_time < 170 and generations < 30:
        order = np.argsort(scores)[::-1]
        population = [population[i] for i in order]
        scores = [scores[i] for i in order]
        elites = population[:5]
        offspring = []
        for _ in range(pop_size - 5):
            p1, p2 = random.sample(population[:15], 2)
            child = np.where(np.random.rand(dim) < 0.5, p1, p2)
            child += np.random.normal(0, 0.05, dim)
            child = np.clip(child, bounds[:, 0], bounds[:, 1])
            offspring.append(child)
        for _ in range(3):
            offspring.append(np.array([random.uniform(low, high) for low, high in bounds]))
        population = elites + offspring[:pop_size - len(elites)]
        scores = [compute_c2(decode_gaussian_params(ind, n_steps).tolist()) for ind in population]
        generations += 1
    best_idx = int(np.argmax(scores))
    return decode_gaussian_params(population[best_idx], n_steps).tolist()
