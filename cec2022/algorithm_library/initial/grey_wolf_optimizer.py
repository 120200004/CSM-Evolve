import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(30, problem.remaining))
    wolves = rng.uniform(lo, hi, size=(size, d))
    fit = problem.evaluate(wolves)
    step = 0
    total = max(1, problem.max_evals // size)
    while problem.remaining > 0:
        order = np.argsort(fit)
        leaders = wolves[order[:min(3, size)]].copy()
        a = 2.0 * max(0.0, 1.0 - step / total)
        count = min(size, problem.remaining)
        proposals = np.zeros((count, d))
        for k in range(3):
            leader = leaders[min(k, len(leaders) - 1)]
            r1, r2 = rng.random((count, d)), rng.random((count, d))
            aa, cc = 2.0 * a * r1 - a, 2.0 * r2
            proposals += leader - aa * np.abs(cc * leader - wolves[:count])
        proposals = np.clip(proposals / 3.0, lo, hi)
        values = problem.evaluate(proposals)
        improved = values < fit[:count]
        wolves[:count][improved], fit[:count][improved] = proposals[improved], values[improved]
        step += 1
