import numpy as np


def optimize(problem, seed):
    """L-SHADE: current-to-pbest/1/bin with success-history adaptation and linear reduction."""
    rng = np.random.default_rng(seed)
    dimension = problem.dimension
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    budget = problem.max_evals
    max_population = min(18 * dimension, budget)
    if max_population < 4:
        points = rng.uniform(lower, upper, size=(max_population, dimension))
        problem.evaluate(points)
        return

    population = rng.uniform(lower, upper, size=(max_population, dimension))
    fitness = np.asarray(problem.evaluate(population), dtype=float)
    finite = np.isfinite(fitness)
    population, fitness = population[finite], fitness[finite]
    if len(population) < 4 or problem.remaining == 0:
        return

    initial_population = len(population)
    minimum_population = 4
    memory_size = 6
    archive_capacity = int(round(initial_population * 2.6))
    p_best_rate = 0.11
    memory_f = np.full(memory_size, 0.5, dtype=float)
    memory_cr = np.full(memory_size, 0.5, dtype=float)
    memory_position = 0
    archive = []

    while problem.remaining > 0 and len(population) >= minimum_population:
        population_size = len(population)
        order = np.argsort(fitness)
        p_count = max(2, int(round(population_size * p_best_rate)))
        p_count = min(p_count, population_size)
        target_count = min(population_size, problem.remaining)
        targets = rng.choice(population_size, size=target_count, replace=False)
        trials = np.empty((target_count, dimension), dtype=float)
        factors = np.empty(target_count, dtype=float)
        crossovers = np.empty(target_count, dtype=float)

        for row, target in enumerate(targets):
            memory_index = int(rng.integers(memory_size))
            mean_f = memory_f[memory_index]
            mean_cr = memory_cr[memory_index]
            crossovers[row] = np.clip(rng.normal(mean_cr, 0.1), 0.0, 1.0)
            factor = -1.0
            while factor <= 0.0:
                factor = mean_f + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            factors[row] = min(factor, 1.0)

            p_best = int(order[int(rng.integers(p_count))])
            r1 = int(rng.integers(population_size - 1))
            if r1 >= target:
                r1 += 1
            r2_pool_size = population_size + len(archive)
            while True:
                r2 = int(rng.integers(r2_pool_size))
                if r2 != target and (r2 >= population_size or r2 != r1):
                    break
            x_r2 = population[r2] if r2 < population_size else archive[r2 - population_size]
            mutant = (
                population[target]
                + factors[row] * (population[p_best] - population[target])
                + factors[row] * (population[r1] - x_r2)
            )
            forced_dimension = int(rng.integers(dimension))
            mask = rng.random(dimension) < crossovers[row]
            mask[forced_dimension] = True
            trial = np.where(mask, mutant, population[target])
            outside = (trial < lower) | (trial > upper)
            trial[outside] = (population[target, outside] + np.clip(trial[outside], lower[outside], upper[outside])) / 2.0
            trials[row] = trial

        trial_fitness = np.asarray(problem.evaluate(trials), dtype=float)
        successful_f, successful_cr, improvements = [], [], []
        for row, target in enumerate(targets):
            value = trial_fitness[row]
            if np.isfinite(value) and value < fitness[target]:
                previous = population[target].copy()
                improvement = fitness[target] - value
                population[target] = trials[row]
                fitness[target] = value
                archive.append(previous)
                successful_f.append(factors[row])
                successful_cr.append(crossovers[row])
                improvements.append(improvement)

        if archive_capacity > 0 and len(archive) > archive_capacity:
            keep = rng.choice(len(archive), size=archive_capacity, replace=False)
            archive = [archive[index] for index in keep]

        if successful_f:
            weights = np.asarray(improvements, dtype=float)
            weights /= np.sum(weights)
            sf = np.asarray(successful_f, dtype=float)
            scr = np.asarray(successful_cr, dtype=float)
            denominator_f = np.sum(weights * sf)
            denominator_cr = np.sum(weights * scr)
            memory_f[memory_position] = np.sum(weights * sf * sf) / denominator_f
            memory_cr[memory_position] = (
                np.sum(weights * scr * scr) / denominator_cr if denominator_cr > 0.0 else -1.0
            )
            memory_position = (memory_position + 1) % memory_size

        planned_size = int(round(
            ((minimum_population - initial_population) / budget) * problem.nfe + initial_population
        ))
        planned_size = max(minimum_population, planned_size)
        if len(population) > planned_size:
            keep = np.argsort(fitness)[:planned_size]
            population, fitness = population[keep], fitness[keep]
            archive_capacity = int(round(len(population) * 2.6))
            if len(archive) > archive_capacity:
                keep_archive = rng.choice(len(archive), size=archive_capacity, replace=False)
                archive = [archive[index] for index in keep_archive]
