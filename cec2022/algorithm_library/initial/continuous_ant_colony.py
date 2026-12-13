import numpy as np


def optimize(problem, seed):
    """Rank-weighted Gaussian-kernel ant-colony search for continuous domains."""
    rng = np.random.default_rng(seed)
    dimension = problem.dimension
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    archive_size = min(50, problem.max_evals)
    initial_size = min(archive_size, problem.remaining)
    if initial_size == 0:
        return

    archive = rng.uniform(lower, upper, size=(initial_size, dimension))
    fitness = np.asarray(problem.evaluate(archive), dtype=float)
    if problem.remaining == 0:
        return

    selection_pressure = 0.15
    deviation_scale = 0.85
    ant_count = 25
    fallback_sigma = (upper - lower) * 1e-6

    while problem.remaining > 0:
        size = len(archive)
        ranks = np.arange(size, dtype=float)
        weights = np.exp(-ranks**2 / (2.0 * (selection_pressure * size) ** 2))
        weights /= np.sum(weights)
        centers = rng.choice(size, size=min(ant_count, problem.remaining), p=weights)
        samples = np.empty((len(centers), dimension), dtype=float)

        for row, center_index in enumerate(centers):
            center = archive[center_index]
            if size > 1:
                sigma = deviation_scale * np.mean(np.abs(archive - center), axis=0)
            else:
                sigma = (upper - lower) * 0.1
            sigma = np.maximum(sigma, fallback_sigma)
            samples[row] = np.clip(rng.normal(center, sigma), lower, upper)

        sample_fitness = np.asarray(problem.evaluate(samples), dtype=float)
        combined = np.vstack((archive, samples))
        combined_fitness = np.concatenate((fitness, sample_fitness))
        keep = np.argsort(combined_fitness)[:archive_size]
        archive = combined[keep]
        fitness = combined_fitness[keep]
