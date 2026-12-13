import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d, lo, hi = problem.dimension, problem.lower, problem.upper
    size = max(4, min(24, problem.remaining))
    memory = rng.uniform(lo, hi, size=(size, d))
    values = problem.evaluate(memory)
    while problem.remaining > 0:
        count = min(size, problem.remaining)
        choose_memory = rng.random((count, d)) < 0.9
        rows = rng.integers(size, size=(count, d))
        cols = np.arange(d)[None, :]
        candidate = np.where(choose_memory, memory[rows, cols], rng.uniform(lo, hi, size=(count, d)))
        candidate += rng.normal(0.0, 0.02, size=(count, d)) * (hi - lo) * choose_memory
        candidate = np.clip(candidate, lo, hi)
        scores = problem.evaluate(candidate)
        for i, score in enumerate(scores):
            worst = int(np.argmax(values))
            if score < values[worst]:
                memory[worst], values[worst] = candidate[i], score
