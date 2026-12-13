import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    lo, hi = problem.lower, problem.upper
    x = rng.uniform(lo, hi)
    value = problem.evaluate(x)
    sigma = 0.18 * (hi - lo)
    accepted = 0
    tried = 0
    while problem.remaining > 0:
        batch = min(16, problem.remaining)
        children = np.clip(x + rng.normal(size=(batch, problem.dimension)) * sigma, lo, hi)
        scores = problem.evaluate(children)
        index = int(np.argmin(scores))
        if scores[index] < value:
            x, value = children[index].copy(), scores[index]
            accepted += 1
        tried += 1
        if tried >= 5:
            sigma *= 1.15 if accepted >= 2 else 0.82
            sigma = np.maximum(sigma, 1e-10 * (hi - lo))
            accepted = 0
            tried = 0
