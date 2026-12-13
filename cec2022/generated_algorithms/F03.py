import numpy as np

def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d = problem.dimension
    lo = problem.lower
    hi = problem.upper

    # Population size bounded between 4 and 30, respecting remaining budget
    size = max(4, min(30, problem.remaining))
    population = rng.uniform(lo, hi, size=(size, d))
    fitness = problem.evaluate(population)

    mean_f = 0.5
    mean_cr = 0.5
    archive = []  # Archive of replaced parents for diversity enhancement

    while problem.remaining > 0:
        trials = []
        fs = []
        crs = []

        # Identify best individual for pbest-guided mutation
        best_idx = int(np.argmin(fitness))
        best = population[best_idx]

        # Generate trial vectors for each individual
        for i in range(min(size, problem.remaining)):
            # Sample F from Cauchy with location mean_f, clipped to [0.1, 1.0]
            f = float(np.clip(rng.standard_cauchy() * 0.1 + mean_f, 0.1, 1.0))
            # Sample CR from Normal with mean mean_cr, clipped to [0.0, 1.0]
            cr = float(np.clip(rng.normal(mean_cr, 0.1), 0.0, 1.0))

            # pbest is the current best (greedy selection)
            pbest = best

            # Select two distinct random parents different from i
            # Use archive with probability 0.1 for one parent to enhance diversity
            choices = np.delete(np.arange(size), i)
            if archive and rng.random() < 0.1:
                # Select one parent from archive, one from population
                a = rng.choice(choices)
                b_idx = rng.integers(len(archive))
                b = archive[b_idx]
            else:
                a, b_idx = rng.choice(choices, 2, replace=False)
                b = population[b_idx]

            # current-to-pbest/1 mutation
            mutant = population[i] + f * (pbest - population[i]) + f * (population[a] - b)
            # Boundary clipping
            mutant = np.clip(mutant, lo, hi)

            # Binomial crossover with guaranteed at least one dimension changed
            mask = rng.random(d) < cr
            mask[rng.integers(d)] = True
            trial = np.where(mask, mutant, population[i])

            trials.append(trial)
            fs.append(f)
            crs.append(cr)

        # Evaluate all trial vectors in one batch
        trial_f = problem.evaluate(np.asarray(trials))

        successful_f = []
        successful_cr = []

        # Greedy selection: replace parent if trial is better
        for j, value in enumerate(trial_f):
            if value < fitness[j]:
                # Archive replaced parent for diversity
                if len(archive) >= size:
                    # Remove random element if archive is full
                    archive.pop(rng.integers(len(archive)))
                archive.append(population[j].copy())
                population[j] = trials[j]
                fitness[j] = value
                successful_f.append(fs[j])
                successful_cr.append(crs[j])

        # Update adaptation means using weighted Lehmer mean of successful parameters
        if successful_f:
            # Lehmer mean for F: sum(F^2) / sum(F)
            sum_f = float(np.sum(successful_f))
            sum_f2 = float(np.sum(np.square(successful_f)))
            mean_f = 0.9 * mean_f + 0.1 * (sum_f2 / max(1e-12, sum_f))

            # Arithmetic mean for CR
            mean_cr = 0.9 * mean_cr + 0.1 * float(np.mean(successful_cr))