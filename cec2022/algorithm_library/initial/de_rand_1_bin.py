import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = min(100, problem.remaining)
    if size == 0:
        return
    population = rng.uniform(lo, hi, size=(size, d))
    fitness = problem.evaluate(population)
    if size < 4:
        return
    while problem.remaining > 0:
        trials = []
        for i in range(min(size, problem.remaining)):
            choices = np.delete(np.arange(size), i)
            a, b, c = rng.choice(choices, 3, replace=False)
            mutant = np.clip(population[a] + 0.5 * (population[b] - population[c]), lo, hi)
            mask = rng.random(d) < 0.9
            mask[rng.integers(d)] = True
            trials.append(np.where(mask, mutant, population[i]))
        if not trials:
            break
        trial_f = problem.evaluate(np.asarray(trials))
        for j, value in enumerate(trial_f):
            if value < fitness[j]:
                population[j], fitness[j] = trials[j], value
