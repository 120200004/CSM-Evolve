import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(32, problem.remaining))
    pop = rng.uniform(lo, hi, size=(size, d))
    fit = problem.evaluate(pop)
    while problem.remaining > 0:
        order = np.argsort(fit)
        elite = pop[order[:max(2, size // 4)]]
        count = min(size, problem.remaining)
        parents = elite[rng.integers(len(elite), size=(count, 2))]
        alpha = rng.random((count, 1))
        children = alpha * parents[:, 0] + (1.0 - alpha) * parents[:, 1]
        children += rng.normal(0.0, 0.08, size=(count, d)) * (hi - lo)
        children = np.clip(children, lo, hi)
        child_fit = problem.evaluate(children)
        combined = np.vstack((pop, children))
        combined_fit = np.concatenate((fit, child_fit))
        keep = np.argsort(combined_fit)[:size]
        pop, fit = combined[keep], combined_fit[keep]
