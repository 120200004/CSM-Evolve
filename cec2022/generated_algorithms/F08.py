import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d = problem.dimension
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    budget = problem.max_evals
    population_size = min(100, budget)
    if population_size < 4:
        problem.evaluate(rng.uniform(lower, upper, size=(population_size, d)))
        return

    population = rng.uniform(lower, upper, size=(population_size, d))
    fitness = np.asarray(problem.evaluate(population), dtype=float)
    maximum_population = population_size
    minimum_population = 6
    memory = np.full((2, 6), 0.5, dtype=float)
    memory_position = np.zeros(2, dtype=int)
    archive = []
    archive_capacity = int(population_size * 3.0)
    stagnation = np.zeros(population_size, dtype=int)
    best_operator = 0
    generation = 0
    consumed = np.zeros(2, dtype=float)
    improvement = np.zeros(2, dtype=float)
    stagnation_threshold = 150
    recent_successes = []

    # Track best solution for potential refinement
    best_idx = int(np.argmin(fitness))
    best_fitness = fitness[best_idx]
    best_point = population[best_idx].copy()
    no_improve_counter = 0

    while problem.remaining > 0:
        generation += 1
        population_size = len(population)
        order = np.argsort(fitness)
        pbest_count = max(2, int(round(population_size * 0.11)))
        pbest_count = min(population_size, pbest_count)
        count = min(population_size, problem.remaining)
        trials = np.empty((count, d), dtype=float)
        operators = np.empty(count, dtype=int)
        scaling_factors = np.empty(count, dtype=float)

        for i in range(count):
            draw = rng.random()
            if draw < 0.3:
                operator = 0
            elif draw < 0.6:
                operator = 1
            else:
                operator = best_operator
            operators[i] = operator
            consumed[operator] += 1

            memory_index = int(rng.integers(memory.shape[1]))
            center = memory[operator, memory_index]
            factor = center
            for _ in range(100):
                factor = center + 0.1 * rng.standard_cauchy()
                if factor > 0 and np.isfinite(factor):
                    break
            factor = min(float(factor), 1.0) if factor > 0 and np.isfinite(factor) else float(center)
            scaling_factors[i] = factor
            cross_rate = 0.0 if problem.max_evals - problem.remaining <= 0.5 * budget or operator == 0 else rng.random()

            first_choices = np.delete(np.arange(population_size), i)
            r1 = int(rng.choice(first_choices))
            combined_size = population_size + len(archive)
            second_choices = np.arange(combined_size)
            second_choices = second_choices[(second_choices != i) & (second_choices != r1)]
            r2 = int(rng.choice(second_choices))
            if r2 < population_size:
                second = population[r2]
            else:
                second = archive[r2 - population_size]

            if operator == 0:
                mutant = population[i] + factor * (population[r1] - second)
            else:
                pbest = int(order[int(rng.integers(pbest_count))])
                mutant = (
                    population[i]
                    + factor * (population[pbest] - population[i])
                    + factor * (population[r1] - second)
                )

            mask = rng.random(d) < cross_rate
            mask[int(rng.integers(d))] = True
            child = np.where(mask, mutant, population[i])
            child = np.where(child < lower, (lower + population[i]) * 0.5, child)
            child = np.where(child > upper, (upper + population[i]) * 0.5, child)
            trials[i] = child

        trial_fitness = np.asarray(problem.evaluate(trials), dtype=float)
        success_factors = [[], []]
        improvements = [[], []]
        evaluated = len(trial_fitness)
        for i in range(evaluated):
            old_value = fitness[i]
            new_value = trial_fitness[i]
            if new_value == old_value:
                population[i] = trials[i]
                if problem.max_evals - problem.remaining >= 0.5 * budget:
                    stagnation[i] += 1
            elif new_value < old_value:
                if archive_capacity > 1:
                    if len(archive) < archive_capacity:
                        archive.append(population[i].copy())
                    else:
                        archive[int(rng.integers(archive_capacity))] = population[i].copy()
                gain = float(old_value - new_value)
                operator = operators[i]
                success_factors[operator].append(float(scaling_factors[i]))
                improvements[operator].append(gain)
                improvement[operator] += gain
                population[i] = trials[i]
                fitness[i] = new_value
                stagnation[i] = 0
                if len(recent_successes) >= 50:
                    recent_successes.pop(0)
                recent_successes.append(trials[i].copy())
            elif problem.max_evals - problem.remaining >= 0.5 * budget:
                stagnation[i] += 1

        # Update global best tracking
        current_best_idx = int(np.argmin(fitness))
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_point = population[current_best_idx].copy()
            no_improve_counter = 0
        else:
            no_improve_counter += 1

        for operator in range(2):
            if success_factors[operator]:
                gains = np.asarray(improvements[operator], dtype=float)
                weights = gains / np.sum(gains)
                factors = np.asarray(success_factors[operator], dtype=float)
                denominator = float(np.sum(weights * factors))
                if denominator > 0:
                    memory[operator, memory_position[operator]] = float(
                        np.sum(weights * factors * factors) / denominator
                    )
                    memory_position[operator] = (memory_position[operator] + 1) % memory.shape[1]

        if generation % 8 == 0:
            rates = np.divide(improvement, consumed, out=np.zeros(2), where=consumed > 0)
            best_operator = int(np.argmax(rates)) if np.any(consumed > 0) else 0
            consumed.fill(0.0)
            improvement.fill(0.0)

        planned_size = int(round(
            ((minimum_population - maximum_population) / budget)
            * (problem.max_evals - problem.remaining)
            + maximum_population
        ))
        if population_size > planned_size:
            keep_count = max(minimum_population, planned_size)
            keep = np.argsort(fitness)[:keep_count]
            population = population[keep]
            fitness = fitness[keep]
            stagnation = stagnation[keep]
            archive_capacity = int(len(population) * 3.0)
            if len(archive) > archive_capacity:
                archive = archive[:archive_capacity]

        # Stagnation perturbation with covariance-guided direction
        if problem.max_evals - problem.remaining >= 0.5 * budget:
            progress = (problem.max_evals - problem.remaining) / budget
            for i in range(len(population)):
                if stagnation[i] <= stagnation_threshold or problem.remaining == 0:
                    continue
                candidate = population[i].copy()
                if len(recent_successes) >= 10:
                    success_matrix = np.asarray(recent_successes)
                    cov = np.cov(success_matrix.T)
                    cov += 1e-12 * np.eye(d)
                    try:
                        L = np.linalg.cholesky(cov)
                        scale = 0.2 * (1.0 - progress) + 0.05
                        noise = scale * (L @ rng.standard_normal(d))
                        candidate = candidate + noise
                    except np.linalg.LinAlgError:
                        perturb = rng.random(d) <= 0.5
                        random_point = rng.uniform(lower, upper)
                        candidate[perturb] = (
                            progress * candidate[perturb]
                            + (1.0 - progress) * random_point[perturb]
                        )
                else:
                    perturb = rng.random(d) <= 0.5
                    random_point = rng.uniform(lower, upper)
                    candidate[perturb] = (
                        progress * candidate[perturb]
                        + (1.0 - progress) * random_point[perturb]
                    )
                candidate = np.clip(candidate, lower, upper)
                value = float(problem.evaluate(candidate))
                population[i] = candidate
                fitness[i] = value
                stagnation[i] = 0

        # Adaptive local refinement of best point using covariance-guided sampling
        # Triggered when no improvement for a while in later phase
        if (no_improve_counter >= 80 and problem.remaining > 0 and
                problem.max_evals - problem.remaining >= 0.7 * budget):
            # Compute local curvature estimate from covariance eigenvalue ratio
            scale_factor = 0.01
            if len(recent_successes) >= 10:
                success_matrix = np.asarray(recent_successes)
                cov = np.cov(success_matrix.T)
                cov += 1e-12 * np.eye(d)
                try:
                    eigvals = np.linalg.eigvalsh(cov)
                    if eigvals[-1] > 0:
                        ratio = eigvals[-1] / max(eigvals[0], 1e-12)
                        # Adjust scale based on anisotropy: smaller steps if elongated
                        scale_factor = 0.01 * (1.0 + 0.5 * np.clip(ratio - 1.0, 0.0, 10.0))
                except np.linalg.LinAlgError:
                    pass

            # Try a few local perturbations around the best point
            for _ in range(5):
                if problem.remaining == 0:
                    break
                if len(recent_successes) >= 10:
                    success_matrix = np.asarray(recent_successes)
                    cov = np.cov(success_matrix.T)
                    cov += 1e-12 * np.eye(d)
                    try:
                        L = np.linalg.cholesky(cov)
                        scale = scale_factor * (1.0 - progress) + 0.001
                        candidate = best_point + scale * (L @ rng.standard_normal(d))
                        candidate = np.clip(candidate, lower, upper)
                        value = float(problem.evaluate(candidate))
                        if value < best_fitness:
                            best_fitness = value
                            best_point = candidate.copy()
                            # Replace worst individual with this better point
                            worst_idx = int(np.argmax(fitness))
                            population[worst_idx] = candidate
                            fitness[worst_idx] = value
                            stagnation[worst_idx] = 0
                    except np.linalg.LinAlgError:
                        break
                else:
                    break
            no_improve_counter = 0