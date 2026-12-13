import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    lo, hi = problem.lower, problem.upper
    x = rng.uniform(lo, hi)
    value = problem.evaluate(x)
    initial_temperature = 100.0
    step = 0.15 * (hi - lo)
    while problem.remaining > 0:
        count = min(8, problem.remaining)
        proposals = np.clip(x + rng.normal(size=(count, problem.dimension)) * step, lo, hi)
        scores = problem.evaluate(proposals)
        temperature = initial_temperature * max(1e-4, problem.remaining / problem.max_evals)
        for proposal, score in zip(proposals, scores):
            if score < value or rng.random() < np.exp(np.clip((value - score) / max(temperature, 1e-12), -700, 0)):
                x, value = proposal.copy(), score
        step *= 0.9995
