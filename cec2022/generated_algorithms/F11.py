import numpy as np
import math
import random

def optimize(problem, seed):
    rng = np.random.RandomState(seed)
    D = problem.dimension
    lower = problem.lower
    upper = problem.upper
    bounds_range = upper - lower

    # Parameters
    NP = max(20, 5 * D)
    p = 0.1
    H = 5
    K = 25
    M = max(100, 2 * NP)
    archive_max_size = NP

    # Initialize population uniformly in bounds
    population = lower + rng.rand(NP, D) * bounds_range
    fitness = np.empty(NP)
    for i in range(NP):
        if problem.remaining <= 0:
            break
        fitness[i] = problem.evaluate(population[i])
    best_idx = np.argmin(fitness)
    best_fitness = fitness[best_idx]
    best_solution = population[best_idx].copy()

    # Archive for diversity
    archive = []

    # Rotation matrix (identity initially)
    rotation_matrix = np.eye(D)
    successful_directions = []  # list of successful mutation vectors

    # Memory for CR and F
    memory_CR = np.full(H, 0.5)
    memory_F = np.full(H, 0.5)
    memory_index = 0

    generation = 0

    while problem.remaining > 0:
        generation += 1

        # Arrays to collect successful parameters this generation
        success_CR = []
        success_F = []
        success_weights = []  # improvement amounts

        # For each individual
        for i in range(NP):
            if problem.remaining <= 0:
                break

            # Sample CR and F from memory
            ri = rng.randint(0, H)
            cr = rng.normal(memory_CR[ri], 0.1)
            cr = np.clip(cr, 0.0, 1.0)
            f_val = memory_F[ri] + 0.1 * rng.standard_cauchy()
            while f_val <= 0:
                f_val = memory_F[ri] + 0.1 * rng.standard_cauchy()
            if f_val > 1.0:
                f_val = 1.0
            if np.isnan(cr) or np.isinf(cr):
                cr = 0.5
            if np.isnan(f_val) or np.isinf(f_val):
                f_val = 0.5

            # Select pbest
            p_num = max(2, int(p * NP))
            top_indices = np.argpartition(fitness, p_num)[:p_num]
            pbest_idx = top_indices[rng.randint(0, p_num)]
            x_pbest = population[pbest_idx]

            # Select a, b from population and archive
            candidates_pool = list(range(NP))
            candidates_pool.remove(i)
            if pbest_idx in candidates_pool:
                candidates_pool.remove(pbest_idx)
            a_idx = rng.choice(candidates_pool)
            candidates_pool.remove(a_idx)

            # Combine population and archive for b selection
            combined_pool = list(range(NP)) + list(range(NP, NP + len(archive)))
            exclude_set = {i, pbest_idx, a_idx}
            valid_combined = []
            for idx in range(NP):
                if idx not in exclude_set:
                    valid_combined.append(idx)
            for arch_idx in range(len(archive)):
                combined_idx = NP + arch_idx
                if combined_idx not in exclude_set:
                    valid_combined.append(combined_idx)

            if len(valid_combined) == 0:
                valid_combined = [idx for idx in range(NP) if idx not in exclude_set]
                if len(valid_combined) == 0:
                    valid_combined = [idx for idx in range(NP) if idx != i]

            b_choice = rng.choice(valid_combined)
            if b_choice < NP:
                b_vec = population[b_choice]
            else:
                b_vec = archive[b_choice - NP]

            a_vec = population[a_idx]

            # Compute difference vector
            d = a_vec - b_vec

            # Apply rotation if available
            if generation > 1 and not np.array_equal(rotation_matrix, np.eye(D)):
                d_rot = rotation_matrix @ d
            else:
                d_rot = d

            # Mutation: current-to-pbest/1
            x_i = population[i]
            mutant = x_i + f_val * (x_pbest - x_i) + f_val * d_rot

            # Binomial crossover
            trial = x_i.copy()
            j_rand = rng.randint(0, D)
            for j in range(D):
                if rng.rand() < cr or j == j_rand:
                    trial[j] = mutant[j]

            # Clip to bounds
            trial = np.clip(trial, lower, upper)

            # Evaluate trial
            if problem.remaining <= 0:
                break
            trial_fitness = problem.evaluate(trial)

            # Selection
            if trial_fitness <= fitness[i]:
                improvement = fitness[i] - trial_fitness

                # Add replaced parent to archive
                archive.append(x_i.copy())
                if len(archive) > archive_max_size:
                    del archive[rng.randint(0, len(archive))]

                # Record successful mutation vector before crossover and clipping
                mutation_vec = mutant - x_i
                successful_directions.append(mutation_vec)
                if len(successful_directions) > M:
                    successful_directions.pop(0)

                # Update population and fitness
                population[i] = trial
                fitness[i] = trial_fitness

                # Track success parameters
                success_CR.append(cr)
                success_F.append(f_val)
                success_weights.append(max(0.0, improvement))

                # Update best
                if trial_fitness < best_fitness:
                    best_fitness = trial_fitness
                    best_solution = trial.copy()

        # Update memory_CR and memory_F if there were successes
        if len(success_CR) > 0:
            weights = np.array(success_weights)
            if np.sum(weights) > 0:
                weights = weights / np.sum(weights)
                cr_sum = np.sum(weights * np.array(success_CR) ** 2)
                cr_denom = np.sum(weights * np.array(success_CR))
                if cr_denom > 0:
                    new_CR = cr_sum / cr_denom
                else:
                    new_CR = 0.5
                f_sum = np.sum(weights * np.array(success_F) ** 2)
                f_denom = np.sum(weights * np.array(success_F))
                if f_denom > 0:
                    new_F = f_sum / f_denom
                else:
                    new_F = 0.5

                memory_CR[memory_index] = new_CR
                memory_F[memory_index] = new_F
                memory_index = (memory_index + 1) % H

        # Rotation update every K generations
        if generation % K == 0 and len(successful_directions) >= D:
            try:
                dirs = np.array(successful_directions)
                mean_dir = np.mean(dirs, axis=0)
                centered = dirs - mean_dir
                cov = (centered.T @ centered) / (len(dirs) - 1)

                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                idx = np.argsort(eigenvalues)[::-1]
                eigenvectors = eigenvectors[:, idx]
                rotation_matrix = eigenvectors
                successful_directions = []
            except (np.linalg.LinAlgError, ValueError):
                pass

    return best_fitness, best_solution