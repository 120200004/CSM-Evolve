import numpy as np
import math
import random

def optimize(problem, seed):
    rng = np.random.RandomState(seed)
    random.seed(seed)
    
    dim = problem.dimension
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    max_evals = problem.max_evals
    
    NP_init = 50
    NP_min = 4
    mem_size = 6
    p_best = 0.11
    archive_rate = 2.6
    cauchy_scale = 0.1 * (upper - lower)
    refine_interval = 30
    refine_budget_threshold = 100
    strategy_prob = 0.5
    
    # Initialize population
    NP = NP_init
    pop = lower + rng.rand(NP, dim) * (upper - lower)
    fitness = np.array([problem.evaluate(ind) for ind in pop])
    
    best_idx = np.argmin(fitness)
    best = pop[best_idx].copy()
    best_f = fitness[best_idx]
    
    # Memory for F and CR
    mem_F = np.full(mem_size, 0.5)
    mem_CR = np.full(mem_size, 0.5)
    mem_idx = 0
    
    # Archive
    archive = np.empty((0, dim))
    archive_fit = np.empty(0)
    archive_cap = int(archive_rate * NP)
    
    gen = 0
    
    while problem.remaining > 0 and NP >= NP_min:
        # Sort fitness for pbest selection
        sorted_idx = np.argsort(fitness)
        
        # Generate F and CR for each individual
        F_vals = np.zeros(NP)
        CR_vals = np.zeros(NP)
        for i in range(NP):
            mi = rng.randint(mem_size)
            F_vals[i] = np.clip(rng.standard_cauchy() * 0.1 + mem_F[mi], 0, 1)
            CR_vals[i] = np.clip(rng.normal(mem_CR[mi], 0.1), 0, 1)
        
        # Arrays to store successful parameters
        success_F = []
        success_CR = []
        success_delta = []
        
        new_pop = pop.copy()
        new_fitness = fitness.copy()
        
        for i in range(NP):
            if problem.remaining <= 0:
                break
            
            target = pop[i]
            target_f = fitness[i]
            
            # Select mutation strategy
            if rng.rand() < strategy_prob:
                # current-to-rand/1 (rotation-invariant)
                r1, r2, r3 = rng.choice(NP, 3, replace=False)
                while r1 == i:
                    r1 = rng.randint(NP)
                while r2 == i or r2 == r1:
                    r2 = rng.randint(NP)
                while r3 == i or r3 == r1 or r3 == r2:
                    r3 = rng.randint(NP)
                
                diff1 = pop[r1] - pop[r2]
                diff2 = pop[r3] - target
                noise = F_vals[i] * (diff1 + diff2)
                mutant = target + noise
            else:
                # current-to-pbest/1 with archive
                pbest_max = max(2, int(p_best * NP))
                pbest_idx = sorted_idx[rng.randint(pbest_max)]
                
                r1 = rng.randint(NP)
                while r1 == i or r1 == pbest_idx:
                    r1 = rng.randint(NP)
                
                # Choose from union of population and archive
                if archive.shape[0] > 0:
                    r2 = rng.randint(NP + archive.shape[0])
                    if r2 < NP:
                        x2 = pop[r2]
                    else:
                        x2 = archive[r2 - NP]
                else:
                    r2 = rng.randint(NP)
                    while r2 == i or r2 == pbest_idx or r2 == r1:
                        r2 = rng.randint(NP)
                    x2 = pop[r2]
                
                mutant = target + F_vals[i] * (pop[pbest_idx] - target) + F_vals[i] * (pop[r1] - x2)
            
            # Binomial crossover with forced dimension
            j_rand = rng.randint(dim)
            mask = rng.rand(dim) < CR_vals[i]
            mask[j_rand] = True
            trial = np.where(mask, mutant, target)
            
            # Reflective boundary repair with clipping fallback
            trial = np.clip(trial, lower, upper)
            
            trial_f = problem.evaluate(trial)
            
            if trial_f < target_f:
                # Success - replace target, add old to archive
                new_pop[i] = trial
                new_fitness[i] = trial_f
                
                # Add to archive
                if archive.shape[0] >= archive_cap:
                    # Remove random element
                    remove_idx = rng.randint(archive.shape[0])
                    archive = np.delete(archive, remove_idx, axis=0)
                    archive_fit = np.delete(archive_fit, remove_idx)
                archive = np.vstack([archive, target])
                archive_fit = np.append(archive_fit, target_f)
                
                success_F.append(F_vals[i])
                success_CR.append(CR_vals[i])
                success_delta.append(target_f - trial_f)
                
                if trial_f < best_f:
                    best = trial.copy()
                    best_f = trial_f
        
        # Update population
        pop = new_pop
        fitness = new_fitness
        
        # Update memory with successful parameters
        if len(success_F) > 0:
            weights = np.array(success_delta) / np.sum(success_delta)
            mem_F[mem_idx] = np.sum(weights * np.array(success_F)**2) / np.sum(weights * np.array(success_F))
            mem_CR[mem_idx] = np.sum(weights * np.array(success_CR))
            mem_idx = (mem_idx + 1) % mem_size
        
        # Update best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_f:
            best = pop[current_best_idx].copy()
            best_f = fitness[current_best_idx]
        
        gen += 1
        
        # Linear population size reduction (more aggressive)
        if NP > NP_min:
            # Use a faster reduction: reduce to minimum earlier in the budget
            reduction_progress = min(1.0, (max_evals - problem.remaining) / (max_evals * 0.7))
            planned_size = max(NP_min, int(round(NP_init - (NP_init - NP_min) * reduction_progress)))
            if planned_size < NP:
                # Sort by fitness and keep best
                sorted_idx = np.argsort(fitness)
                keep_idx = sorted_idx[:planned_size]
                pop = pop[keep_idx]
                fitness = fitness[keep_idx]
                NP = planned_size
                
                # Update archive capacity
                archive_cap = int(archive_rate * NP)
                if archive.shape[0] > archive_cap:
                    # Keep random subset
                    keep_archive = rng.choice(archive.shape[0], archive_cap, replace=False)
                    archive = archive[keep_archive]
                    archive_fit = archive_fit[keep_archive]
        
        # Cauchy refinement with adaptive scale and directed improvement
        if gen % refine_interval == 0 and problem.remaining > refine_budget_threshold:
            # Adaptive scale: larger early, smaller later for fine-tuning
            progress = (max_evals - problem.remaining) / max_evals
            # More aggressive scale reduction: from 1.0 to 0.1 of initial scale
            current_scale = cauchy_scale * (1.0 - 0.9 * progress)  # Reduce scale as we converge
            
            # Try multiple refinement candidates (up to 5) to improve chances
            for _ in range(5):
                if problem.remaining <= 0:
                    break
                # Use a mix of Cauchy and Gaussian perturbations for robustness
                if rng.rand() < 0.5:
                    candidate = best + rng.standard_cauchy(size=dim) * current_scale
                else:
                    candidate = best + rng.normal(0, 1, size=dim) * current_scale * 0.5
                # Reflective repair with clipping
                candidate = np.clip(candidate, lower, upper)
                
                cand_f = problem.evaluate(candidate)
                if cand_f < best_f:
                    best = candidate.copy()
                    best_f = cand_f
                    # Replace worst population member
                    worst_idx = np.argmax(fitness)
                    pop[worst_idx] = candidate
                    fitness[worst_idx] = cand_f
                else:
                    # If not better, still replace worst if candidate is better than worst
                    worst_idx = np.argmax(fitness)
                    if cand_f < fitness[worst_idx]:
                        pop[worst_idx] = candidate
                        fitness[worst_idx] = cand_f
        
        # Fallback: if population size drops below minimum, reinitialize
        if NP < NP_min:
            NP = NP_min
            pop = lower + rng.rand(NP, dim) * (upper - lower)
            fitness = np.array([problem.evaluate(ind) for ind in pop])
            archive = np.empty((0, dim))
            archive_fit = np.empty(0)
            archive_cap = int(archive_rate * NP)
            mem_F = np.full(mem_size, 0.5)
            mem_CR = np.full(mem_size, 0.5)
            mem_idx = 0
            
            current_best_idx = np.argmin(fitness)
            if fitness[current_best_idx] < best_f:
                best = pop[current_best_idx].copy()
                best_f = fitness[current_best_idx]
    
    return best