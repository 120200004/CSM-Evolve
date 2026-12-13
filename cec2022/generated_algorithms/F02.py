import numpy as np
import math
import random

def optimize(problem, seed):
    rng = random.Random(seed)
    np.random.seed(seed)
    
    D = problem.dimension
    lb = np.array(problem.lower, dtype=float)
    ub = np.array(problem.upper, dtype=float)
    NP = 50
    H = 10
    p = 0.2
    lambda_shrink = 0.1
    step_scale = 0.5
    step_scale_min = 0.1
    step_scale_max = 2.0
    restart_threshold = 5000
    diversity_threshold = 1e-4
    restart_fraction = 0.2
    
    # Initialize population
    pop = np.array([lb + (ub - lb) * np.array([rng.random() for _ in range(D)]) for _ in range(NP)])
    fitness = np.array([problem.evaluate(ind) for ind in pop])
    
    # Initialize state
    F = np.full(NP, 0.5)
    CR = np.full(NP, 0.5)
    memory_F = np.full(H, 0.5)
    memory_CR = np.full(H, 0.5)
    success_F = []
    success_CR = []
    C = np.eye(D)
    valley_direction = np.ones(D) / np.sqrt(D)
    step_scale = 0.5
    generation = 0
    stagnation_counter = 0
    
    best_idx = np.argmin(fitness)
    best_point = pop[best_idx].copy()
    best_fitness = fitness[best_idx]
    
    p_strategy = 0.5  # probability of using current-to-pbest/1
    
    recent_success_points = []
    
    while problem.remaining > 0:
        # Update covariance matrix (only every 5 generations to save time, but keep quality)
        if generation % 5 == 0 and len(recent_success_points) >= 2:
            sample_cov = np.cov(np.array(recent_success_points).T)
            if np.all(np.isfinite(sample_cov)):
                C = (1 - lambda_shrink) * sample_cov + lambda_shrink * np.eye(D)
            else:
                C = np.eye(D)
        
        # Compute principal eigenvector via power iteration (only when covariance updated)
        if generation % 5 == 0 and np.all(np.isfinite(C)):
            v = valley_direction.copy()
            for _ in range(10):
                v_new = C @ v
                norm = np.linalg.norm(v_new)
                if norm > 1e-12:
                    v = v_new / norm
                else:
                    break
            if np.all(np.isfinite(v)):
                valley_direction = v
            # else keep previous valley_direction
        
        # Generate offspring
        new_pop = pop.copy()
        new_fitness = fitness.copy()
        gen_success_F = []
        gen_success_CR = []
        gen_success_pbest = 0
        gen_success_rand = 0
        gen_attempts_pbest = 0
        gen_attempts_rand = 0
        
        # Sort indices for pbest selection
        sorted_idx = np.argsort(fitness)
        pbest_num = max(1, int(NP * p))
        
        for i in range(NP):
            if problem.remaining <= 0:
                break
            
            # Select strategy
            use_pbest = rng.random() < p_strategy
            if use_pbest:
                gen_attempts_pbest += 1
            else:
                gen_attempts_rand += 1
            
            # Select random indices
            r1 = rng.randrange(NP)
            while r1 == i:
                r1 = rng.randrange(NP)
            r2 = rng.randrange(NP)
            while r2 == i or r2 == r1:
                r2 = rng.randrange(NP)
            
            if use_pbest:
                # current-to-pbest/1
                pbest_idx = sorted_idx[rng.randrange(pbest_num)]
                base = pop[i].copy()
                diff = (pop[pbest_idx] - pop[i]) + F[i] * (pop[r1] - pop[r2])
            else:
                # current-to-rand/1
                r3 = rng.randrange(NP)
                while r3 == i or r3 == r1 or r3 == r2:
                    r3 = rng.randrange(NP)
                base = pop[i].copy()
                diff = F[i] * (pop[r1] - pop[r2]) + F[i] * (pop[r3] - pop[i])
            
            # Project differential onto valley direction
            diff_parallel = np.dot(diff, valley_direction) * valley_direction
            diff_perp = diff - diff_parallel
            
            # Adaptive scaling
            F_parallel = F[i] * (1 + step_scale)
            F_perp = F[i] * (1 - step_scale)
            diff_parallel *= F_parallel
            diff_perp *= F_perp
            
            # Form trial vector
            trial = base + diff_parallel + diff_perp
            
            # Crossover
            jrand = rng.randrange(D)
            for j in range(D):
                if rng.random() >= CR[i] and j != jrand:
                    trial[j] = base[j]
            
            # Clip to bounds
            trial = np.clip(trial, lb, ub)
            
            # Evaluate
            trial_fitness = problem.evaluate(trial)
            if not np.isfinite(trial_fitness):
                continue
            
            if trial_fitness <= fitness[i]:
                new_pop[i] = trial
                new_fitness[i] = trial_fitness
                gen_success_F.append(F[i])
                gen_success_CR.append(CR[i])
                recent_success_points.append(trial.copy())
                if len(recent_success_points) > 50:
                    recent_success_points.pop(0)
                if use_pbest:
                    gen_success_pbest += 1
                else:
                    gen_success_rand += 1
            else:
                new_pop[i] = pop[i]
                new_fitness[i] = fitness[i]
        
        # Update population
        pop = new_pop
        fitness = new_fitness
        
        # Update best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_point = pop[current_best_idx].copy()
            stagnation_counter = 0
        else:
            stagnation_counter += 1
        
        # Update memory
        if gen_success_F:
            success_F.extend(gen_success_F)
            success_CR.extend(gen_success_CR)
            
            # Weighted Lehmer mean
            weights = np.array(gen_success_F)
            if np.sum(weights) > 0:
                mean_F = np.sum(weights**2) / np.sum(weights)
            else:
                mean_F = 0.5
            mean_CR = np.mean(gen_success_CR) if gen_success_CR else 0.5
            
            # Update memory (circular)
            mem_idx = generation % H
            memory_F[mem_idx] = mean_F
            memory_CR[mem_idx] = mean_CR
            
            # Clear success lists for next generation
            success_F = []
            success_CR = []
        
        # Sample new F and CR
        for i in range(NP):
            mem_idx = rng.randrange(H)
            F[i] = np.clip(np.random.standard_cauchy() * 0.1 + memory_F[mem_idx], 0, 1)
            if F[i] > 1:
                F[i] = 1.0
            CR[i] = np.clip(np.random.normal(memory_CR[mem_idx], 0.1), 0, 1)
        
        # Update step_scale more aggressively based on improvement rate
        if fitness[current_best_idx] < best_fitness:
            step_scale *= 1.1  # more aggressive increase
        else:
            step_scale *= 0.93  # slightly faster decrease
        step_scale = np.clip(step_scale, step_scale_min, step_scale_max)
        
        # Update p_strategy
        if gen_attempts_pbest + gen_attempts_rand > 0:
            rate_pbest = gen_success_pbest / max(gen_attempts_pbest, 1)
            rate_rand = gen_success_rand / max(gen_attempts_rand, 1)
            if rate_pbest + rate_rand > 0:
                p_strategy = rate_pbest / (rate_pbest + rate_rand)
            # else keep previous p_strategy
        
        # Restart mechanism
        if stagnation_counter >= restart_threshold:
            # Check diversity
            mean_point = np.mean(pop, axis=0)
            diversity = np.mean(np.sqrt(np.sum((pop - mean_point)**2, axis=1)))
            if diversity < diversity_threshold:
                num_restart = int(NP * restart_fraction)
                restart_indices = rng.sample(range(NP), num_restart)
                for idx in restart_indices:
                    noise = np.random.normal(0, step_scale * (ub - lb) * 0.01, D)
                    new_point = np.clip(best_point + noise, lb, ub)
                    new_fit = problem.evaluate(new_point)
                    if np.isfinite(new_fit):
                        pop[idx] = new_point
                        fitness[idx] = new_fit
                        F[idx] = 0.5
                        CR[idx] = 0.5
                stagnation_counter = 0
        
        generation += 1
    
    # Final refinement: line search along valley direction using remaining budget
    if problem.remaining > 0:
        # Try small perturbations along valley direction
        num_refine = min(20, problem.remaining)
        refine_step = 0.1 * (ub - lb)
        for _ in range(num_refine):
            if problem.remaining <= 0:
                break
            # Move along valley direction in both directions
            for direction in [1.0, -1.0]:
                if problem.remaining <= 0:
                    break
                new_point = np.clip(best_point + direction * refine_step * valley_direction, lb, ub)
                new_fit = problem.evaluate(new_point)
                if np.isfinite(new_fit) and new_fit < best_fitness:
                    best_fitness = new_fit
                    best_point = new_point.copy()
                # Adjust step size adaptively
                if new_fit < best_fitness:
                    refine_step *= 1.1
                else:
                    refine_step *= 0.9
    
    return best_point