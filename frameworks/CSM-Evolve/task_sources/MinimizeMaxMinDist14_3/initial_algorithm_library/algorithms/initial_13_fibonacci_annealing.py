"""Fibonacci sphere starts with bounded single-point annealing."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize


def run_packing():
    rng = np.random.default_rng(42)
    i = np.arange(14)
    y = 1 - 2 * i / 13
    theta = i * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - y * y)
    points = np.column_stack((radius * np.cos(theta), y, radius * np.sin(theta))) * 0.48 + 0.5
    points = np.clip(points, 0, 1)

    def score(p):
        distances = pdist(p)
        return (distances.max() / max(distances.min(), 1e-9)) ** 2

    best = points.copy()
    best_score = current_score = score(points)
    for iteration in range(18000):
        temperature = max(0.0005, 0.035 * (1 - iteration / 18000))
        trial = points.copy()
        index = rng.integers(14)
        trial[index] = np.clip(trial[index] + rng.normal(0, 0.045 * temperature / 0.035, 3), 0, 1)
        value = score(trial)
        if value < current_score or rng.random() < np.exp(np.clip((current_score - value) / temperature, -50, 0)):
            points, current_score = trial, value
        if value < best_score:
            best, best_score = trial.copy(), value
        if iteration % 3000 == 2999:
            points, current_score = best.copy(), best_score
    result = minimize(lambda x: score(x.reshape(14, 3)), best.ravel(), method="L-BFGS-B",
                      bounds=[(0, 1)] * 42, options={"maxiter": 200})
    refined = np.clip(result.x.reshape(14, 3), 0, 1)
    return refined if score(refined) < best_score else best
