"""Farthest-point cube selection followed by targeted pair relaxation."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize


def run_packing():
    rng = np.random.default_rng(163)
    indices = np.arange(42)
    h = 1 - 2 * indices / 41
    angle = indices * np.pi * (3 - np.sqrt(5))
    sphere = np.column_stack((np.sqrt(1-h*h)*np.cos(angle), h, np.sqrt(1-h*h)*np.sin(angle)))
    cube = 0.5 + sphere / (2 * np.max(np.abs(sphere), axis=1, keepdims=True))
    selected = [0]
    while len(selected) < 14:
        distances = np.linalg.norm(cube[:, None, :] - cube[selected][None, :, :], axis=2)
        distances[selected] = -1
        selected.append(int(np.argmax(distances.min(axis=1))))
    points = cube[selected].copy()

    def score(p):
        d = pdist(p)
        return (d.max() / max(d.min(), 1e-9)) ** 2

    base_h = 1 - 2 * np.arange(14) / 13
    base_angle = np.arange(14) * np.pi * (3 - np.sqrt(5))
    base_r = np.sqrt(1 - base_h * base_h)
    sphere_seed = np.clip(0.5 + 0.48 * np.column_stack(
        (base_r * np.cos(base_angle), base_h, base_r * np.sin(base_angle))), 0, 1)
    if score(sphere_seed) < score(points):
        points = sphere_seed

    best = points.copy()
    best_score = score(best)
    for step in range(3500):
        matrix = squareform(pdist(points))
        np.fill_diagonal(matrix, np.inf)
        a, b = np.unravel_index(np.argmin(matrix), matrix.shape)
        trial = points.copy()
        direction = points[a] - points[b] + rng.normal(0, 0.01, 3)
        direction /= max(np.linalg.norm(direction), 1e-9)
        trial[a] = np.clip(trial[a] + 0.015 * direction, 0, 1)
        trial[b] = np.clip(trial[b] - 0.015 * direction, 0, 1)
        value = score(trial)
        if value < score(points) or rng.random() < 0.02:
            points = trial
        if value < best_score:
            best, best_score = trial.copy(), value
    result = minimize(lambda x: score(x.reshape(14, 3)), best.ravel(), method="L-BFGS-B",
                      bounds=[(0, 1)] * 42, options={"maxiter": 180})
    candidate = np.clip(result.x.reshape(14, 3), 0, 1)
    return candidate if score(candidate) < best_score else best
