import numpy as np

def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    D = problem.dimension
    lower = problem.lower
    upper = problem.upper
    bounds_range = upper - lower

    pop_size = min(100, 10 * D)
    archive_size = pop_size
    memory_size = 5
    eigen_update_interval = 25

    neighbor_count = min(pop_size - 1, max(D + 2, 2 * D + 5))
    if neighbor_count < 2:
        neighbor_count = min(pop_size - 1, 2)

    # Initialize population uniformly
    pop = lower + rng.random((pop_size, D)) * bounds_range
    fitness = np.full(pop_size, np.inf)

    evaluated_count = 0
    for i in range(pop_size):
        if problem.remaining <= 0:
            break
        fitness[i] = problem.evaluate(pop[i])
        evaluated_count += 1

    if evaluated_count == 0:
        return lower + rng.random(D) * bounds_range

    best_idx = int(np.argmin(fitness[:evaluated_count]))
    best_x = pop[best_idx].copy()
    best_f = fitness[best_idx]

    if evaluated_count < pop_size:
        return best_x

    # Archive initialization
    archive = np.empty((0, D))

    # Memory for success-history adaptation
    memory_f = np.full(memory_size, 0.5)
    memory_cr = np.full(memory_size, 0.5)
    mem_idx = 0
    mu_f = 0.5
    mu_cr = 0.5

    # Local eigen decomposition state: one covariance model per population member
    local_eigenvalues = np.ones((pop_size, D))
    local_eigenvectors = np.tile(np.eye(D), (pop_size, 1, 1))
    eigen_iter_counter = 0

    while problem.remaining > 0:
        # Periodic local covariance refresh
        if eigen_iter_counter % eigen_update_interval == 0:
            for i in range(pop_size):
                diff_all = pop - pop[i]
                dist2 = np.sum(diff_all * diff_all, axis=1)
                neighbor_idx = np.argsort(dist2)[1:neighbor_count + 1]
                local_pop = pop[neighbor_idx]

                centered = local_pop - np.mean(local_pop, axis=0)
                cov = (centered.T @ centered) / (len(neighbor_idx) - 1)
                cov = cov + np.eye(D) * 1e-6

                try:
                    evals, evecs = np.linalg.eigh(cov)
                    evals = np.maximum(evals, 1e-12)
                    local_eigenvalues[i] = evals
                    local_eigenvectors[i] = evecs
                except np.linalg.LinAlgError:
                    local_eigenvalues[i] = np.ones(D)
                    local_eigenvectors[i] = np.eye(D)

        # Per-generation accumulators for improvement-weighted update
        weight_sum = 0.0
        weighted_f_num = 0.0
        weighted_f_den = 0.0
        weighted_cr_num = 0.0
        success_count = 0

        for i in range(pop_size):
            if problem.remaining <= 0:
                break

            # Sample F and CR with bounded repair
            F = mu_f + 0.1 * rng.standard_cauchy()
            for _ in range(20):
                if 0.0 < F <= 1.0:
                    break
                F = mu_f + 0.1 * rng.standard_cauchy()
            else:
                F = min(max(mu_f, 0.01), 1.0)

            CR = float(np.clip(mu_cr + 0.1 * rng.normal(), 0.0, 1.0))

            # Select r1 from population, r2 from population + archive
            candidates = np.arange(pop_size)
            candidates = candidates[candidates != i]
            r1 = int(rng.choice(candidates))

            if len(archive) > 0:
                pool = np.concatenate([pop, archive], axis=0)
            else:
                pool = pop
            pool_indices = np.arange(len(pool))

            r2 = int(rng.choice(pool_indices))
            for _ in range(20):
                r2 = int(rng.choice(pool_indices))
                if not np.array_equal(pool[r2], pop[i]):
                    break

            # Rotation-aware mutation using local covariance geometry
            base = pop[i]
            target = pop[r1]
            donor = pool[r2]

            ev = local_eigenvectors[i]
            ew = local_eigenvalues[i]

            diff = target - donor
            diff_rot = ev.T @ diff
            perturbation = (0.1 * F) * rng.normal(0.0, np.sqrt(ew), D)
            mutant = base + F * (ev @ (diff_rot + perturbation))

            # Binomial crossover
            cross_mask = rng.random(D) < CR
            if not np.any(cross_mask):
                cross_mask[int(rng.integers(D))] = True
            trial = np.where(cross_mask, mutant, pop[i])

            # Clip to bounds
            trial = np.clip(trial, lower, upper)

            # Evaluate trial
            f_trial = problem.evaluate(trial)

            # Use the final evaluated point even if the budget is exhausted
            if f_trial < best_f:
                best_f = f_trial
                best_x = trial.copy()

            if problem.remaining <= 0:
                break

            # Greedy replacement
            if f_trial < fitness[i]:
                improvement = fitness[i] - f_trial
                if np.isfinite(improvement) and improvement > 0.0:
                    weight_sum += improvement
                    weighted_f_num += improvement * F * F
                    weighted_f_den += improvement * F
                    weighted_cr_num += improvement * CR
                    success_count += 1

                # Update archive
                if len(archive) >= archive_size:
                    remove_idx = int(rng.integers(len(archive)))
                    archive = np.delete(archive, remove_idx, axis=0)
                if len(archive) == 0:
                    archive = pop[i].copy()[np.newaxis, :]
                else:
                    archive = np.vstack([archive, pop[i].copy()])

                # Replace individual
                pop[i] = trial
                fitness[i] = f_trial

        # Memory update after generation
        if success_count > 0 and problem.remaining > 0:
            if weighted_f_den > 0:
                mu_f_new = weighted_f_num / weighted_f_den
            else:
                mu_f_new = 0.5
            mu_f_new = float(np.clip(mu_f_new, 0.01, 1.0))

            if weight_sum > 0:
                mu_cr_new = weighted_cr_num / weight_sum
            else:
                mu_cr_new = 0.5
            mu_cr_new = float(np.clip(mu_cr_new, 0.0, 1.0))

            memory_f[mem_idx] = mu_f_new
            memory_cr[mem_idx] = mu_cr_new
            mem_idx = (mem_idx + 1) % memory_size

            mu_f = memory_f[int(rng.integers(memory_size))]
            mu_cr = memory_cr[int(rng.integers(memory_size))]

        eigen_iter_counter += 1

    return best_x