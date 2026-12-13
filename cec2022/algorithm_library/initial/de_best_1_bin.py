import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(28, problem.remaining))
    population = rng.uniform(lo, hi, size=(size, d))
    fitness = problem.evaluate(population)
    while problem.remaining > 0:
        best = population[int(np.argmin(fitness))]
        trials = []
        for i in range(min(size, problem.remaining)):
            choices = np.delete(np.arange(size), i)
            a, b = rng.choice(choices, 2, replace=False)
            mutant = np.clip(best + 0.65 * (population[a] - population[b]), lo, hi)
            mask = rng.random(d) < 0.8
            mask[rng.integers(d)] = True
            trials.append(np.where(mask, mutant, population[i]))
        trial_f = problem.evaluate(np.asarray(trials))
        for j, value in enumerate(trial_f):
            if value < fitness[j]:
                population[j], fitness[j] = trials[j], value
