import numpy as np


def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    d = problem.dimension
    lo = problem.lower
    hi = problem.upper

    if problem.remaining <= 0:
        return

    size = int(min(30, problem.remaining))
    if size < 4:
        problem.evaluate(rng.uniform(lo, hi, size=(size, d)))
        return

    population = rng.uniform(lo, hi, size=(size, d))
    fitness = problem.evaluate(population)
    mean_f = 0.5
    mean_cr = 0.5

    while problem.remaining > 0:
        trials = []
        fs = []
        crs = []

        ranked = np.argsort(fitness)
        pbest_pool = ranked[:max(1, int(size * 0.2))]

        for i in range(int(min(size, problem.remaining))):
            f = float(np.clip(rng.standard_cauchy() * 0.1 + mean_f, 0.1, 1.0))
            cr = float(np.clip(rng.normal(mean_cr, 0.1), 0.0, 1.0))

            pbest = population[int(rng.choice(pbest_pool))]
            choices = np.delete(np.arange(size), i)
            a, b = rng.choice(choices, 2, replace=False)

            mutant = np.clip(
                population[i]
                + f * (pbest - population[i])
                + f * (population[a] - population[b]),
                lo,
                hi,
            )

            mask = rng.random(d) < cr
            mask[rng.integers(d)] = True
            trials.append(np.where(mask, mutant, population[i]))
            fs.append(f)
            crs.append(cr)

        trial_f = problem.evaluate(np.asarray(trials))
        successful_f = []
        successful_cr = []

        for j, value in enumerate(trial_f):
            if value < fitness[j]:
                population[j] = trials[j]
                fitness[j] = value
                successful_f.append(fs[j])
                successful_cr.append(crs[j])

        if successful_f:
            mean_f = 0.9 * mean_f + 0.1 * (
                float(np.mean(np.square(successful_f)))
                / max(1e-12, float(np.mean(successful_f)))
            )
            mean_cr = 0.9 * mean_cr + 0.1 * float(np.mean(successful_cr))