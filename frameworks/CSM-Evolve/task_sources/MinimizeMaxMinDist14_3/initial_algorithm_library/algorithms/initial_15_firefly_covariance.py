"""Compact firefly search with an adaptive perturbation covariance."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize


def run_packing():
    rng = np.random.default_rng(151)
    corners = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)])
    phi = np.arange(6) * np.pi * (3 - np.sqrt(5))
    h = np.linspace(-0.8, 0.8, 6)
    inner = 0.5 + 0.34 * np.column_stack((np.sqrt(1 - h*h) * np.cos(phi), h, np.sqrt(1 - h*h) * np.sin(phi)))
    seed = np.vstack((corners, inner))

    def score(p):
        d = pdist(p)
        return (d.max() / max(d.min(), 1e-9)) ** 2

    k = np.arange(14)
    height = 1 - 2 * k / 13
    angle = k * np.pi * (3 - np.sqrt(5))
    radial = np.sqrt(1 - height * height)
    sphere_seed = np.clip(0.5 + 0.48 * np.column_stack(
        (radial * np.cos(angle), height, radial * np.sin(angle))), 0, 1)
    if score(sphere_seed) < score(seed):
        seed = sphere_seed

    population = np.clip(seed + rng.normal(0, 0.025, (14, 14, 3)), 0, 1)
    values = np.array([score(p) for p in population])
    best = population[np.argmin(values)].copy()
    best_score = values.min()
    for iteration in range(120):
        leader = population[np.argmin(values)]
        spread = np.std(population.reshape(14, 42), axis=0).reshape(14, 3)
        for index in range(len(population)):
            attraction = 0.35 / (1 + np.sum((population[index] - leader) ** 2))
            trial = np.clip(population[index] + attraction * (leader - population[index])
                            + rng.normal(0, 1, (14, 3)) * np.maximum(0.008, spread) * (1 - iteration / 150), 0, 1)
            value = score(trial)
            if value < values[index]:
                population[index], values[index] = trial, value
            if value < best_score:
                best, best_score = trial.copy(), value
    result = minimize(lambda x: score(x.reshape(14, 3)), best.ravel(), method="L-BFGS-B",
                      bounds=[(0, 1)] * 42, options={"maxiter": 150})
    candidate = np.clip(result.x.reshape(14, 3), 0, 1)
    return candidate if score(candidate) < best_score else best
