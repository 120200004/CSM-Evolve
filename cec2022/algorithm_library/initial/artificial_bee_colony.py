import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(24, problem.remaining))
    food = rng.uniform(lo, hi, size=(size, d))
    fit = problem.evaluate(food)
    trials = np.zeros(size, dtype=int)
    while problem.remaining > 0:
        count = min(size, problem.remaining)
        candidates = []
        targets = []
        for i in range(count):
            k = int(rng.integers(size - 1))
            if k >= i:
                k += 1
            j = int(rng.integers(d))
            trial = food[i].copy()
            trial[j] += rng.uniform(-1.0, 1.0) * (food[i, j] - food[k, j])
            candidates.append(np.clip(trial, lo, hi))
            targets.append(i)
        values = problem.evaluate(np.asarray(candidates))
        for i, trial, score in zip(targets, candidates, values):
            if score < fit[i]:
                food[i], fit[i], trials[i] = trial, score, 0
            else:
                trials[i] += 1
        abandoned = np.where(trials >= max(5, d))[0]
        if abandoned.size and problem.remaining > 0:
            i = int(abandoned[0])
            food[i] = rng.uniform(lo, hi)
            fit[i] = problem.evaluate(food[i])
            trials[i] = 0
