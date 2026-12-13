"""Reflected-boundary annealing from a cube-projected sphere."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize


def run_packing():
    rng = np.random.default_rng(177)
    i = np.arange(14)
    y = 1 - 2 * i / 13
    angle = i * np.pi * (3 - np.sqrt(5))
    sphere = np.column_stack((np.sqrt(1-y*y)*np.cos(angle), y, np.sqrt(1-y*y)*np.sin(angle)))
    points = np.clip(0.5 + sphere / (2 * np.max(np.abs(sphere), axis=1, keepdims=True)), 0, 1)

    def ratio(p):
        distances = pdist(p)
        return distances.min() / max(distances.max(), 1e-12)

    sphere_seed = np.clip(0.5 + 0.48 * sphere, 0, 1)
    if ratio(sphere_seed) > ratio(points):
        points = sphere_seed

    def reflect(p):
        folded = np.mod(p, 2)
        return np.where(folded > 1, 2 - folded, folded)

    current = ratio(points)
    best, best_ratio = points.copy(), current
    for step in range(30000):
        temperature = 0.02 * (1 - step / 30000) + 0.0003
        trial = points.copy()
        ids = rng.choice(14, size=1 + step % 3, replace=False)
        trial[ids] = reflect(trial[ids] + rng.normal(0, 0.04 * temperature / 0.02, (len(ids), 3)))
        value = ratio(trial)
        if value > current or rng.random() < np.exp(np.clip((value - current) / temperature, -50, 0)):
            points, current = trial, value
        if value > best_ratio:
            best, best_ratio = trial.copy(), value
        if step % 5000 == 4999:
            points, current = best.copy(), best_ratio
    result = minimize(lambda x: -ratio(x.reshape(14, 3)), best.ravel(), method="L-BFGS-B",
                      bounds=[(0, 1)] * 42, options={"maxiter": 180})
    candidate = np.clip(result.x.reshape(14, 3), 0, 1)
    return candidate if ratio(candidate) > best_ratio else best
