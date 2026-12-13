import numpy as np
import math
import random

def optimize(problem, seed):
    """
    L-SHADE with delayed replacement, linear population size reduction,
    success-history parameter adaptation, external archive, stagnation-triggered
    restarts, and coordinate-wise local refinement around the best individual.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    dim = problem.dimension
    lower = problem.lower
    upper = problem.upper
    bounds_range = upper - lower

    # ---------- parameters ----------
    # L-SHADE parameters
    initial_pop_size = 18 * dim
    min_pop_size = 4
    memory_size = 6
    p_best_rate = 0.11
    archive_rate = 1.4
    # stagnation restart parameters
    stagnation_threshold = int(0.2 * problem.max_evals / initial_pop_size)
    # coordinate refinement parameters
    coord_step_init = 0.2 * bounds_range
    coord_step_shrink = 0.5
    coord_step_reset_threshold = 1e-12
    coord_step_reset_scale = 0.01 * bounds_range
    coord_activation_budget_progress = 0.5
    coord_activation_pop_ratio = 0.5

    # ---------- initialization ----------
    pop_size = initial_pop_size
    # population and fitness
    population = np.zeros((pop_size, dim))
    fitness = np.empty(pop_size)
    for i in range(pop_size):
        x = lower + (upper - lower) * np.random.rand(dim)
        population[i] = x
        fitness[i] = problem.evaluate(x)
        if problem.remaining <= 0:
            break

    # archive
    archive = np.empty((0, dim))
    # memory for F and CR
    memory_F = np.full(memory_size, 0.5)
    memory_CR = np.full(memory_size, 0.5)
    memory_index = 0

    # stagnation counters
    stagnation_counter = np.zeros(pop_size, dtype=int)

    # coordinate step vector
    coord_step = coord_step_init.copy()

    # best solution tracking
    best_idx = np.argmin(fitness)
    best_x = population[best_idx].copy()
    best_f = fitness[best_idx]

    # ---------- helper functions ----------
    def clip(x):
        return np.clip(x, lower, upper)

    def evaluate(x):
        nonlocal best_x, best_f
        if problem.remaining <= 0:
            return None
        f = problem.evaluate(x)
        if f is not None and f < best_f:
            best_f = f
            best_x = x.copy()
        return f

    # ---------- main loop ----------
    while problem.remaining > 0 and pop_size >= min_pop_size:
        # snapshot parent population and fitness for delayed replacement
        parent_pop = population.copy()
        parent_fit = fitness.copy()

        # success recording for this generation
        S_F = []
        S_CR = []
        S_delta_f = []

        # trial vectors and their fitness
        trial_pop = np.empty((pop_size, dim))
        trial_fit = np.empty(pop_size)

        for i in range(pop_size):
            if problem.remaining <= 0:
                break

            # sample F and CR from memory
            r = rng.randint(0, memory_size - 1)
            # F: Cauchy with location memory_F[r], scale 0.1, truncated to [0,1]
            F = memory_F[r] + 0.1 * math.tan(math.pi * (rng.random() - 0.5))
            while F <= 0:
                F = memory_F[r] + 0.1 * math.tan(math.pi * (rng.random() - 0.5))
            if F > 1.0:
                F = 1.0
            # CR: Normal with mean memory_CR[r], std 0.1, truncated to [0,1]
            CR = rng.gauss(memory_CR[r], 0.1)
            CR = max(0.0, min(1.0, CR))

            # current-to-pbest/1 mutation
            p_num = max(2, int(pop_size * p_best_rate))
            # select pbest from parent population
            pbest_indices = np.argpartition(parent_fit, p_num)[:p_num]
            pbest_idx = rng.choice(pbest_indices)
            pbest = parent_pop[pbest_idx]

            # select r1 != i
            r1 = rng.randrange(pop_size)
            while r1 == i:
                r1 = rng.randrange(pop_size)
            # select r2 from population union archive, r2 != i != r1
            union = np.vstack((parent_pop, archive)) if len(archive) > 0 else parent_pop
            r2 = rng.randrange(len(union))
            while r2 == i or (r2 < pop_size and r2 == r1):
                r2 = rng.randrange(len(union))
            x_r2 = union[r2]

            # mutation
            mutant = parent_pop[i] + F * (pbest - parent_pop[i]) + F * (parent_pop[r1] - x_r2)

            # binomial crossover
            cross_mask = np.random.rand(dim) < CR
            if not np.any(cross_mask):
                cross_mask[rng.randrange(dim)] = True
            trial = np.where(cross_mask, mutant, parent_pop[i])
            trial = clip(trial)

            # evaluate trial
            ft = evaluate(trial)
            if problem.remaining <= 0:
                break
            trial_pop[i] = trial
            trial_fit[i] = ft

            # compare with parent
            if ft <= parent_fit[i]:
                S_F.append(F)
                S_CR.append(CR)
                S_delta_f.append(abs(parent_fit[i] - ft))
                stagnation_counter[i] = 0
            else:
                stagnation_counter[i] += 1

        # delayed replacement: update population and archive using parent snapshot
        if problem.remaining > 0:
            for i in range(pop_size):
                if trial_fit[i] <= parent_fit[i]:
                    # archive the replaced parent
                    if len(archive) >= int(archive_rate * pop_size):
                        # remove random from archive
                        remove_idx = rng.randrange(len(archive))
                        archive = np.delete(archive, remove_idx, axis=0)
                    archive = np.vstack((archive, parent_pop[i]))
                    # replace in population
                    population[i] = trial_pop[i]
                    fitness[i] = trial_fit[i]
                else:
                    population[i] = parent_pop[i]
                    fitness[i] = parent_fit[i]

        # update memory
        if len(S_F) > 0:
            S_delta_f = np.array(S_delta_f)
            if np.sum(S_delta_f) > 0:
                weights = S_delta_f / np.sum(S_delta_f)
                mean_F = np.sum(weights * np.array(S_F) ** 2) / np.sum(weights * np.array(S_F)) if np.sum(weights * np.array(S_F)) > 0 else 0.5
                mean_CR = np.sum(weights * np.array(S_CR) ** 2) / np.sum(weights * np.array(S_CR)) if np.sum(weights * np.array(S_CR)) > 0 else 0.5
            else:
                mean_F = 0.5
                mean_CR = 0.5
            memory_F[memory_index] = mean_F
            memory_CR[memory_index] = mean_CR
            memory_index = (memory_index + 1) % memory_size

        # linear population size reduction
        fe_used = problem.max_evals - problem.remaining
        new_pop_size = max(min_pop_size, int(initial_pop_size - (initial_pop_size - min_pop_size) * fe_used / problem.max_evals))
        if new_pop_size < pop_size:
            # remove worst individuals
            sorted_indices = np.argsort(fitness)
            keep_indices = sorted_indices[:new_pop_size]
            population = population[keep_indices]
            fitness = fitness[keep_indices]
            stagnation_counter = stagnation_counter[keep_indices]
            pop_size = new_pop_size

        # stagnation-triggered restarts in second half of budget
        if fe_used > 0.5 * problem.max_evals:
            for i in range(pop_size):
                if stagnation_counter[i] >= stagnation_threshold:
                    # reinitialize this individual
                    x_new = lower + (upper - lower) * np.random.rand(dim)
                    population[i] = x_new
                    fitness[i] = evaluate(x_new)
                    stagnation_counter[i] = 0
                    if problem.remaining <= 0:
                        break

        # coordinate refinement activation
        budget_progress = fe_used / problem.max_evals
        if (budget_progress > coord_activation_budget_progress and
            pop_size <= coord_activation_pop_ratio * initial_pop_size):
            # perform coordinate refinement on best individual
            improved = True
            while improved and problem.remaining > 0:
                improved = False
                # random permutation of dimensions
                dims = list(range(dim))
                rng.shuffle(dims)
                for d in dims:
                    if problem.remaining <= 0:
                        break
                    step = coord_step[d]
                    # probe positive
                    x_pos = best_x.copy()
                    x_pos[d] += step
                    x_pos = clip(x_pos)
                    f_pos = evaluate(x_pos)
                    if problem.remaining <= 0:
                        break
                    if f_pos < best_f:
                        best_f = f_pos
                        best_x = x_pos.copy()
                        improved = True
                        continue
                    # probe negative
                    x_neg = best_x.copy()
                    x_neg[d] -= step
                    x_neg = clip(x_neg)
                    f_neg = evaluate(x_neg)
                    if problem.remaining <= 0:
                        break
                    if f_neg < best_f:
                        best_f = f_neg
                        best_x = x_neg.copy()
                        improved = True
                    else:
                        # halve step
                        coord_step[d] *= coord_step_shrink
                        if coord_step[d] < coord_step_reset_threshold:
                            coord_step[d] = coord_step_reset_scale[d]
                if not improved:
                    break

    return best_x