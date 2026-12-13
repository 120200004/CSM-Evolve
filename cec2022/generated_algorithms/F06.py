import numpy as np
import math
import random

def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    
    dim = problem.dimension
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    max_evals = int(problem.max_evals)
    
    max_pop = min(100, max_evals)
    min_pop = 4
    memory_size = 6
    pbest_fraction = 0.11
    archive_capacity_factor = 2.6
    stagnation_individual_threshold = 80
    stagnation_global_threshold = 12  # more aggressive global restart trigger
    perturbation_probability = 0.5
    restart_fraction = 0.2  # slightly increased restart fraction
    refine_fraction = 0.08
    
    # Initialize population
    pop_size = max_pop
    population = rng.uniform(lower, upper, size=(pop_size, dim))
    fitness = np.full(pop_size, np.inf)
    
    # Evaluate initial population
    for i in range(pop_size):
        if problem.remaining <= 0:
            break
        fitness[i] = problem.evaluate(population[i])
    
    # Filter non-finite
    valid = np.isfinite(fitness)
    if np.sum(valid) < min_pop:
        population = rng.uniform(lower, upper, size=(min_pop, dim))
        fitness = np.full(min_pop, np.inf)
        for i in range(min_pop):
            if problem.remaining <= 0:
                break
            fitness[i] = problem.evaluate(population[i])
        pop_size = min_pop
    else:
        population = population[valid]
        fitness = fitness[valid]
        pop_size = len(population)
    
    # Initialize memories
    memory_f = np.full((2, memory_size), 0.5)
    memory_cr = np.full((2, memory_size), 0.5)
    memory_pos = np.zeros(2, dtype=int)
    
    # Initialize archive
    archive_capacity = int(archive_capacity_factor * max_pop)
    archive = np.empty((0, dim))
    
    # Operator probabilities
    op_probs = np.array([0.3, 0.3, 0.4])
    best_operator = 0
    op_improvements = np.zeros(2)
    op_success_counts = np.zeros(2)
    
    # Stagnation tracking
    individual_stagnation = np.zeros(pop_size, dtype=int)
    global_stagnation = 0
    best_fitness_ever = np.min(fitness) if np.isfinite(fitness).any() else np.inf
    
    generation = 0
    half_budget = max_evals / 2.0
    
    while problem.remaining > 0 and pop_size >= min_pop:
        # Sort by fitness
        order = np.argsort(fitness)
        population = population[order]
        fitness = fitness[order]
        individual_stagnation = individual_stagnation[order]
        
        pbest_count = max(2, int(round(pbest_fraction * pop_size)))
        pbest_idx = rng.integers(0, pbest_count)
        
        # Select targets
        target_count = min(pop_size, problem.remaining)
        targets = rng.permutation(pop_size)[:target_count]
        
        trials = []
        trial_fitness = np.full(target_count, np.inf)
        
        for t_idx, target in enumerate(targets):
            # Select operator
            op_choice = rng.random()
            if op_choice < op_probs[0]:
                op = 0
            elif op_choice < op_probs[0] + op_probs[1]:
                op = 1
            else:
                op = best_operator
            
            # Sample F and CR
            mem_idx = rng.integers(0, memory_size)
            F = memory_f[op, mem_idx] + 0.1 * rng.standard_cauchy()
            F = np.clip(F, 0.0, 1.0)
            if F <= 0:
                F = 0.5
            CR = np.clip(rng.normal(memory_cr[op, mem_idx], 0.1), 0.0, 1.0)
            
            # Select r1
            r1 = rng.integers(0, pop_size)
            while r1 == target:
                r1 = rng.integers(0, pop_size)
            
            # Select r2 from combined population and archive
            combined = population if archive.shape[0] == 0 else np.vstack((population, archive))
            r2 = rng.integers(0, len(combined))
            while r2 == target or (r2 < pop_size and r2 == r1):
                r2 = rng.integers(0, len(combined))
            
            # Mutation
            if op == 0:  # current-to-rand/1
                mutant = population[target] + F * (population[r1] - combined[r2])
            else:  # current-to-pbest/1
                mutant = population[target] + F * (population[pbest_idx] - population[target]) + F * (population[r1] - combined[r2])
            
            # Binomial crossover
            j_rand = rng.integers(0, dim)
            mask = rng.random(dim) < CR
            mask[j_rand] = True
            trial = np.where(mask, mutant, population[target])
            
            # Boundary repair: midpoint reflection then clip
            parent = population[target]
            for d in range(dim):
                if trial[d] < lower[d]:
                    trial[d] = (parent[d] + lower[d]) / 2.0
                elif trial[d] > upper[d]:
                    trial[d] = (parent[d] + upper[d]) / 2.0
            trial = np.clip(trial, lower, upper)
            
            trials.append((trial, F, CR, op, target))
        
        # Evaluate trials
        for i, (trial, F, CR, op, target) in enumerate(trials):
            if problem.remaining <= 0:
                break
            trial_fitness[i] = problem.evaluate(trial)
        
        # Selection
        for i, (trial, F, CR, op, target) in enumerate(trials):
            if not np.isfinite(trial_fitness[i]):
                continue
            if trial_fitness[i] < fitness[target]:
                # Add old to archive
                if archive.shape[0] < archive_capacity:
                    archive = np.vstack((archive, population[target].reshape(1, -1)))
                else:
                    if archive.shape[0] > 0:
                        replace_idx = rng.integers(0, archive.shape[0])
                        archive[replace_idx] = population[target]
                
                improvement = fitness[target] - trial_fitness[i]
                fitness[target] = trial_fitness[i]
                population[target] = trial
                individual_stagnation[target] = 0
                
                op_improvements[op] += improvement
                op_success_counts[op] += 1
                
                memory_f[op, memory_pos[op]] = F
                memory_cr[op, memory_pos[op]] = CR
                memory_pos[op] = (memory_pos[op] + 1) % memory_size
                
                if improvement > 1e-12:
                    global_stagnation = 0
            else:
                if problem.remaining < half_budget:
                    individual_stagnation[target] += 1
        
        # Update best operator every 20 generations
        generation += 1
        if generation % 20 == 0:
            total_improvements = np.sum(op_improvements)
            if total_improvements > 0:
                best_operator = int(np.argmax(op_improvements))
            op_improvements = np.zeros(2)
            op_success_counts = np.zeros(2)
        
        # Linear population size reduction
        planned_size = int(round(((min_pop - max_pop) / max_evals) * (max_evals - problem.remaining) + max_pop))
        planned_size = max(min_pop, min(pop_size, planned_size))
        if planned_size < pop_size:
            keep = planned_size
            population = population[:keep]
            fitness = fitness[:keep]
            individual_stagnation = individual_stagnation[:keep]
            pop_size = keep
            archive_capacity = int(archive_capacity_factor * pop_size)
            if archive.shape[0] > archive_capacity:
                archive = archive[:archive_capacity]
        
        # Global restart after half budget (more aggressive)
        if problem.remaining < half_budget and global_stagnation >= stagnation_global_threshold:
            num_restart = max(1, int(restart_fraction * pop_size))
            for i in range(pop_size - num_restart, pop_size):
                if problem.remaining <= 0:
                    break
                # Mix with best solution to retain some progress information
                best_sol = population[0]  # sorted, best is first
                new_ind = rng.uniform(lower, upper, size=dim)
                # 50% chance to use pure random, 50% to use a perturbed best
                if rng.random() < 0.5:
                    new_ind = best_sol + 0.1 * (upper - lower) * rng.standard_normal(dim)
                    new_ind = np.clip(new_ind, lower, upper)
                new_fit = problem.evaluate(new_ind)
                if np.isfinite(new_fit):
                    population[i] = new_ind
                    fitness[i] = new_fit
                    individual_stagnation[i] = 0
            global_stagnation = 0
        
        # Stagnation perturbation after half budget
        if problem.remaining < half_budget:
            progress = 1.0 - (problem.remaining / max_evals)
            for i in range(pop_size):
                if individual_stagnation[i] > stagnation_individual_threshold:
                    candidate = population[i].copy()
                    for d in range(dim):
                        if rng.random() < perturbation_probability:
                            rand_val = rng.uniform(lower[d], upper[d])
                            candidate[d] = progress * population[i][d] + (1 - progress) * rand_val
                    candidate = np.clip(candidate, lower, upper)
                    if problem.remaining <= 0:
                        break
                    cand_fit = problem.evaluate(candidate)
                    if np.isfinite(cand_fit) and cand_fit < fitness[i]:
                        population[i] = candidate
                        fitness[i] = cand_fit
                        individual_stagnation[i] = 0
        
        # Update global stagnation
        current_best = np.min(fitness)
        if current_best < best_fitness_ever - 1e-12:
            best_fitness_ever = current_best
            global_stagnation = 0
        else:
            global_stagnation += 1
        
        # Ensure finite fitness
        for i in range(pop_size):
            if not np.isfinite(fitness[i]):
                if problem.remaining <= 0:
                    break
                population[i] = rng.uniform(lower, upper, size=dim)
                fitness[i] = problem.evaluate(population[i])
                individual_stagnation[i] = 0
    
    # Final local refinement with adaptive step size and early stopping
    if problem.remaining > 0 and pop_size > 0:
        best_idx = int(np.argmin(fitness))
        best_sol = population[best_idx].copy()
        best_val = fitness[best_idx]
        
        refine_budget = int(refine_fraction * max_evals)
        refine_evals = 0
        
        # Generate a random orthogonal basis (rotation-invariant)
        A = rng.standard_normal((dim, dim))
        Q, _ = np.linalg.qr(A)
        
        step_size = 0.1 * (upper - lower)
        step_size = np.maximum(step_size, 1e-6)
        
        no_progress_streak = 0
        max_no_progress_streak = 10  # stop if no improvement for 10 full sweeps
        
        while problem.remaining > 0 and refine_evals < refine_budget and no_progress_streak < max_no_progress_streak:
            improved = False
            for d in range(dim):
                if problem.remaining <= 0 or refine_evals >= refine_budget:
                    break
                direction = Q[:, d]
                # Positive direction
                candidate = best_sol + step_size * direction
                candidate = np.clip(candidate, lower, upper)
                cand_fit = problem.evaluate(candidate)
                refine_evals += 1
                if np.isfinite(cand_fit) and cand_fit < best_val:
                    best_sol = candidate
                    best_val = cand_fit
                    improved = True
                    continue
                # Negative direction
                candidate = best_sol - step_size * direction
                candidate = np.clip(candidate, lower, upper)
                cand_fit = problem.evaluate(candidate)
                refine_evals += 1
                if np.isfinite(cand_fit) and cand_fit < best_val:
                    best_sol = candidate
                    best_val = cand_fit
                    improved = True
            
            if improved:
                step_size = step_size * 1.2
                no_progress_streak = 0
            else:
                step_size = step_size * 0.5
                no_progress_streak += 1
                if np.max(step_size) < 1e-8:
                    break
        
        if best_val < fitness[best_idx]:
            population[best_idx] = best_sol
            fitness[best_idx] = best_val
    
    # Return best individual
    best_idx = int(np.argmin(fitness))
    return population[best_idx]