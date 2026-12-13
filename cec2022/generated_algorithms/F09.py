import numpy as np
import math
import random

def optimize(problem, seed):
    rng = np.random.RandomState(seed)
    dim = problem.dimension
    lower = problem.lower
    upper = problem.upper
    bounds_range = upper - lower

    # Parameters
    memory_size = 6
    p_best_rate = 0.11
    activation_probability = 0.5
    archive_capacity_factor = 2.6
    min_pop_size = 4

    # Initialize population size
    pop_size = 100
    if pop_size > problem.remaining:
        pop_size = max(min_pop_size, problem.remaining)

    # Initialize population
    population = rng.uniform(low=lower, high=upper, size=(pop_size, dim))
    fitness = np.full(pop_size, np.inf)
    for i in range(pop_size):
        if problem.remaining <= 0:
            break
        fitness[i] = problem.evaluate(population[i])
    if problem.remaining <= 0:
        return population[np.argmin(fitness)]

    # Initialize memory for a (GWO parameter)
    memory_a = np.full(memory_size, 2.0)
    # Initialize memory for F and CR (L-SHADE)
    memory_f = np.full(memory_size, 0.5)
    memory_cr = np.full(memory_size, 0.5)
    memory_index = 0

    # Archive for L-SHADE
    archive = []
    archive_capacity = int(archive_capacity_factor * pop_size)

    # Best solution tracking
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx].copy()
    best_fitness = fitness[best_idx]

    # Linear population size reduction parameters
    max_evals = problem.max_evals
    initial_pop_size = pop_size

    while problem.remaining > 0 and pop_size >= min_pop_size:
        # Select alpha, beta, delta leaders
        sorted_indices = np.argsort(fitness)
        alpha_idx = sorted_indices[0]
        beta_idx = sorted_indices[1] if pop_size > 1 else alpha_idx
        delta_idx = sorted_indices[2] if pop_size > 2 else beta_idx

        alpha = population[alpha_idx]
        beta = population[beta_idx]
        delta = population[delta_idx]

        # Compute base a from memory or linear decay
        # Use memory-based a with random selection from memory
        mem_idx = rng.randint(0, memory_size)
        a_base = memory_a[mem_idx]
        # Ensure a is in reasonable range
        a_base = np.clip(a_base, 0.0, 2.0)

        # Generate GWO proposals
        gwo_proposals = np.zeros_like(population)
        for i in range(pop_size):
            r1 = rng.uniform(0, 1, dim)
            r2 = rng.uniform(0, 1, dim)

            A1 = 2.0 * a_base * r1 - a_base
            C1 = 2.0 * r2
            D_alpha = np.abs(C1 * alpha - population[i])
            X1 = alpha - A1 * D_alpha

            r1 = rng.uniform(0, 1, dim)
            r2 = rng.uniform(0, 1, dim)
            A2 = 2.0 * a_base * r1 - a_base
            C2 = 2.0 * r2
            D_beta = np.abs(C2 * beta - population[i])
            X2 = beta - A2 * D_beta

            r1 = rng.uniform(0, 1, dim)
            r2 = rng.uniform(0, 1, dim)
            A3 = 2.0 * a_base * r1 - a_base
            C3 = 2.0 * r2
            D_delta = np.abs(C3 * delta - population[i])
            X3 = delta - A3 * D_delta

            gwo_proposals[i] = (X1 + X2 + X3) / 3.0
            # Clip to bounds
            gwo_proposals[i] = np.clip(gwo_proposals[i], lower, upper)

        # Evaluate GWO proposals
        gwo_fitness = np.full(pop_size, np.inf)
        for i in range(pop_size):
            if problem.remaining <= 0:
                break
            gwo_fitness[i] = problem.evaluate(gwo_proposals[i])

        if problem.remaining <= 0:
            break

        # Arrays to store successful parameters for memory update
        successful_a = []
        successful_f = []
        successful_cr = []
        successful_improvements = []

        # Process each individual
        for i in range(pop_size):
            if problem.remaining <= 0:
                break

            # Coin flip for L-SHADE mutation activation
            if rng.rand() < activation_probability and pop_size >= 4:
                # L-SHADE mutation: current-to-pbest/1/bin
                # Select p-best individual
                p_num = max(1, int(pop_size * p_best_rate))
                p_best_indices = sorted_indices[:p_num]
                p_best_idx = p_best_indices[rng.randint(0, p_num)]

                # Select random indices for mutation
                candidates = list(range(pop_size))
                candidates.remove(i)
                r1_idx = candidates[rng.randint(0, len(candidates))]
                candidates.remove(r1_idx)
                r2_idx = candidates[rng.randint(0, len(candidates))]

                # Select from archive if available
                if len(archive) > 0 and rng.rand() < 0.5:
                    archive_idx = rng.randint(0, len(archive))
                    r2_vec = archive[archive_idx]
                else:
                    r2_vec = population[r2_idx]

                # Sample F and CR from memory
                mem_idx_f = rng.randint(0, memory_size)
                F = memory_f[mem_idx_f]
                # Regenerate F if outside bounds (as in L-SHADE)
                while F <= 0:
                    F = rng.standard_cauchy() * 0.1 + memory_f[mem_idx_f]
                    if F <= 0:
                        F = rng.uniform(0, 1)
                F = np.clip(F, 0.0, 1.0)

                mem_idx_cr = rng.randint(0, memory_size)
                CR = memory_cr[mem_idx_cr]
                CR = np.clip(CR, 0.0, 1.0)

                # Mutation: v = x_i + F * (x_pbest - x_i) + F * (x_r1 - x_r2)
                mutant = population[i] + F * (population[p_best_idx] - population[i]) + F * (population[r1_idx] - r2_vec)

                # Crossover: binomial
                trial = population[i].copy()
                j_rand = rng.randint(0, dim)
                for j in range(dim):
                    if rng.rand() < CR or j == j_rand:
                        trial[j] = mutant[j]

                # Bound repair: average with parent if out of bounds
                for j in range(dim):
                    if trial[j] < lower[j] or trial[j] > upper[j]:
                        trial[j] = (population[i][j] + trial[j]) / 2.0
                        # Clip again to be safe
                        trial[j] = np.clip(trial[j], lower[j], upper[j])

                # Evaluate trial
                if problem.remaining <= 0:
                    break
                trial_fitness = problem.evaluate(trial)

                # Selection
                if trial_fitness < fitness[i]:
                    # Successful: replace parent, update archive
                    if len(archive) >= archive_capacity:
                        # Remove random element
                        if len(archive) > 0:
                            del archive[rng.randint(0, len(archive))]
                    archive.append(population[i].copy())
                    population[i] = trial
                    improvement = fitness[i] - trial_fitness
                    fitness[i] = trial_fitness
                    successful_a.append(a_base)
                    successful_f.append(F)
                    successful_cr.append(CR)
                    successful_improvements.append(improvement)
                elif trial_fitness < gwo_fitness[i]:
                    # Use trial if better than GWO proposal
                    population[i] = trial
                    fitness[i] = trial_fitness
                else:
                    # Use GWO proposal if better than current
                    if gwo_fitness[i] < fitness[i]:
                        population[i] = gwo_proposals[i]
                        fitness[i] = gwo_fitness[i]
            else:
                # Fallback: use GWO proposal if better
                if gwo_fitness[i] < fitness[i]:
                    population[i] = gwo_proposals[i]
                    fitness[i] = gwo_fitness[i]

        # Update best solution
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_solution = population[current_best_idx].copy()

        # Update memory_a using successful a values
        if len(successful_a) > 0:
            # Weighted Lehmer mean
            weights = np.array(successful_improvements)
            weights = weights / np.sum(weights)
            a_values = np.array(successful_a)
            # Lehmer mean: sum(w * x^2) / sum(w * x)
            numerator = np.sum(weights * a_values**2)
            denominator = np.sum(weights * a_values)
            if denominator > 1e-10:
                new_a = numerator / denominator
            else:
                new_a = np.mean(a_values)
            memory_a[memory_index] = np.clip(new_a, 0.0, 2.0)

        # Update memory_f and memory_cr using successful F, CR
        if len(successful_f) > 0:
            weights = np.array(successful_improvements)
            weights = weights / np.sum(weights)
            f_values = np.array(successful_f)
            cr_values = np.array(successful_cr)

            # Weighted Lehmer mean for F
            numerator_f = np.sum(weights * f_values**2)
            denominator_f = np.sum(weights * f_values)
            if denominator_f > 1e-10:
                new_f = numerator_f / denominator_f
            else:
                new_f = np.mean(f_values)
            memory_f[memory_index] = np.clip(new_f, 0.0, 1.0)

            # Weighted Lehmer mean for CR
            numerator_cr = np.sum(weights * cr_values**2)
            denominator_cr = np.sum(weights * cr_values)
            if denominator_cr > 1e-10:
                new_cr = numerator_cr / denominator_cr
            else:
                new_cr = np.mean(cr_values)
            memory_cr[memory_index] = np.clip(new_cr, 0.0, 1.0)

            memory_index = (memory_index + 1) % memory_size

        # Sort population by fitness
        sorted_indices = np.argsort(fitness)
        population = population[sorted_indices]
        fitness = fitness[sorted_indices]

        # Linear population size reduction
        evals_used = max_evals - problem.remaining
        new_pop_size = max(min_pop_size, int(initial_pop_size - (initial_pop_size - min_pop_size) * evals_used / max_evals))
        if new_pop_size < pop_size:
            # Remove worst individuals
            pop_size = new_pop_size
            population = population[:pop_size]
            fitness = fitness[:pop_size]
            # Update archive capacity
            archive_capacity = int(archive_capacity_factor * pop_size)
            while len(archive) > archive_capacity:
                del archive[rng.randint(0, len(archive))]

    return best_solution