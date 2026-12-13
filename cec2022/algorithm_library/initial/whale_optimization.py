import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(28, problem.remaining))
    pop = rng.uniform(lo, hi, size=(size, d))
    fit = problem.evaluate(pop)
    step = 0
    total = max(1, problem.max_evals // size)
    while problem.remaining > 0:
        best = pop[int(np.argmin(fit))].copy()
        count = min(size, problem.remaining)
        a = 2.0 * (1.0 - step / total)
        r = rng.random((count, d))
        A = 2.0 * a * r - a
        C = 2.0 * r
        distance = np.abs(C * best - pop[:count])
        spiral = distance * np.exp(1.0 * rng.uniform(-1.0, 1.0, size=(count, d))) * np.cos(2.0 * np.pi * rng.random((count, d))) + best
        encircle = best - A * distance
        choose_spiral = rng.random((count, d)) < 0.5
        proposals = np.where(choose_spiral, spiral, encircle)
        proposals = np.where(np.abs(A) < 1.0, proposals, rng.uniform(lo, hi, size=(count, d)))
        proposals = np.clip(proposals, lo, hi)
        values = problem.evaluate(proposals)
        improved = values < fit[:count]
        pop[:count][improved], fit[:count][improved] = proposals[improved], values[improved]
        step += 1
