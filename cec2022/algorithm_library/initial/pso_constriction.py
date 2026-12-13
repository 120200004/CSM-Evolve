import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(28, problem.remaining))
    x = rng.uniform(lo, hi, size=(size, d))
    v = rng.uniform(-0.05 * (hi - lo), 0.05 * (hi - lo), size=(size, d))
    fit = problem.evaluate(x)
    pbest, pfit = x.copy(), fit.copy()
    chi = 0.7298
    while problem.remaining > 0:
        gbest = pbest[int(np.argmin(pfit))].copy()
        count = min(size, problem.remaining)
        v[:count] = chi * (v[:count] + 2.05 * rng.random((count, d)) * (pbest[:count] - x[:count]) + 2.05 * rng.random((count, d)) * (gbest - x[:count]))
        x[:count] = np.clip(x[:count] + v[:count], lo, hi)
        new_fit = problem.evaluate(x[:count])
        improved = new_fit < pfit[:count]
        pbest[:count][improved] = x[:count][improved]
        pfit[:count][improved] = new_fit[improved]
