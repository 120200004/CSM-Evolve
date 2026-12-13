"""Multi-start sphere annealing with ratio-based local refinement."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize


def run_packing():
    rng = np.random.default_rng(143)
    k = np.arange(14)
    height = 1 - 2 * k / 13
    angle = k * np.pi * (3 - np.sqrt(5))
    radial = np.sqrt(1 - height * height)
    sphere = np.column_stack((radial * np.cos(angle), height, radial * np.sin(angle)))

    def ratio(p):
        d = pdist(p)
        return d.min() / max(d.max(), 1e-12)

    best = None
    best_ratio = -1.0
    for restart in range(4):
        current = np.clip(0.5 + 0.48 * sphere + rng.normal(0, 0.025, (14, 3)), 0, 1)
        value = ratio(current)
        for step in range(12000):
            temperature = 0.012 * (1 - step / 12000) + 0.0005
            trial = current.copy()
            index = rng.integers(14)
            trial[index] = np.clip(trial[index] + rng.normal(0, 0.035, 3), 0, 1)
            trial_value = ratio(trial)
            if trial_value > value or rng.random() < np.exp(np.clip((trial_value - value) / temperature, -50, 0)):
                current, value = trial, trial_value
            if value > best_ratio:
                best, best_ratio = current.copy(), value
    refined = minimize(lambda x: -ratio(x.reshape(14, 3)), best.ravel(), method="L-BFGS-B",
                       bounds=[(0, 1)] * 42, options={"maxiter": 250})
    candidate = np.clip(refined.x.reshape(14, 3), 0, 1)
    return candidate if ratio(candidate) > best_ratio else best
