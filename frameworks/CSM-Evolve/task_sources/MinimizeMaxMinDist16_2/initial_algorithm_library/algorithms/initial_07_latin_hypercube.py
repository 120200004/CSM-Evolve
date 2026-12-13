"""Latin-hypercube multistart with local random refinement."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def run_packing():
    rng = np.random.default_rng(107)
    designs = qmc.LatinHypercube(d=32, seed=107).random(64)

    def score(flat):
        d = pdist(flat.reshape(16, 2))
        return float((d.max() / max(d.min(), 1e-8)) ** 2)

    best = min(designs, key=score).copy()
    best_value = score(best)
    for scale in (0.12, 0.06, 0.025, 0.01):
        for _ in range(350):
            trial = best.copy()
            indices = rng.choice(16, size=2, replace=False)
            trial.reshape(16, 2)[indices] += rng.normal(0, scale, (2, 2))
            trial = np.clip(trial, 0, 1)
            value = score(trial)
            if value < best_value:
                best, best_value = trial, value
    return best.reshape(16, 2)
