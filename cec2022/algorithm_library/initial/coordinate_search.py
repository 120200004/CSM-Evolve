import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    lo, hi = problem.lower, problem.upper
    x = rng.uniform(lo, hi)
    value = problem.evaluate(x)
    step = 0.2 * (hi - lo)
    while problem.remaining > 0:
        directions = np.vstack((np.eye(problem.dimension), -np.eye(problem.dimension)))
        proposals = np.clip(x + directions * step, lo, hi)
        count = min(len(proposals), problem.remaining)
        scores = problem.evaluate(proposals[:count])
        index = int(np.argmin(scores))
        if scores[index] < value:
            x, value = proposals[index].copy(), scores[index]
        else:
            step *= 0.5
            if np.max(step) < 1e-12:
                step = 0.01 * (hi - lo) * rng.random(problem.dimension)
