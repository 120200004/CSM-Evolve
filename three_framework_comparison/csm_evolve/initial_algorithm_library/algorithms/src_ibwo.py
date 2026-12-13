import numpy as np
import random
import math


def solve_tsp(dist_matrix):
    """
    Improved beluga whale optimization algorithm for the TSP.
    """
    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        """Compute the total tour length."""
        if len(path) != n:
            return float('inf')
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    # IBWO parameters
    population_size = min(40, max(20, n * 4))
    max_iterations = 1000
    B0_range = [0, 1]  # Initial range of the balance factor
    Wf_range = [0.1, 0.05]  # Range of whale-fall probabilities

    # Initialize the population using a Bernoulli chaotic map
    population = initialize_population_bernoulli(population_size, n)

    # Compute fitness
    fitness = [calculate_distance(ind) for ind in population]

    # Record the best solution
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx].copy()
    best_fitness = fitness[best_idx]

    # Elite pool (top 10% by fitness)
    elite_pool_size = max(1, population_size // 10)

    for iteration in range(max_iterations):
        # Update parameters
        B0 = random.uniform(B0_range[0], B0_range[1])
        Bf = B0 * (1 - iteration / (2 * max_iterations))
        Wf = Wf_range[0] - (Wf_range[0] - Wf_range[1]) * iteration / max_iterations

        # Update the elite pool
        sorted_indices = np.argsort(fitness)
        elite_pool = [population[i] for i in sorted_indices[:elite_pool_size]]

        for i in range(population_size):
            if random.random() < Bf:
                # Exploration phase: adaptive sine or cosine learning
                r = random.randint(0, population_size - 1)
                while r == i:
                    r = random.randint(0, population_size - 1)

                # Adaptive weight
                w = 1 - (max(fitness) - fitness[i]) / (max(fitness) - min(fitness) + 1e-10)

                if random.random() < 0.5:
                    # Sine strategy
                    new_individual = exploration_sine_strategy(population[i], population[r], w)
                else:
                    # Cosine strategy
                    new_individual = exploration_cosine_strategy(population[i], population[r], w)
            else:
                # Exploitation phase: Gaussian walk guided by the elite pool
                elite_individual = random.choice(elite_pool)
                new_individual = exploitation_gaussian_strategy(population[i], elite_individual,
                                                                iteration, max_iterations)

            # Whale-fall phase
            if random.random() < Wf:
                r = random.randint(0, population_size - 1)
                while r == i:
                    r = random.randint(0, population_size - 1)
                new_individual = whale_fall_strategy(population[i], population[r],
                                                     iteration, max_iterations, n)

            # Repair and evaluate the tour
            new_individual = repair_path(new_individual)
            new_fitness = calculate_distance(new_individual)

            # Update the individual
            if new_fitness < fitness[i]:
                population[i] = new_individual
                fitness[i] = new_fitness

        # Update the global best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_solution = population[current_best_idx].copy()
            best_fitness = fitness[current_best_idx]

    return two_opt_local_search(best_solution, dist_matrix), max_iterations


def initialize_population_bernoulli(pop_size, n):
    """Initialize the population using a Bernoulli chaotic map."""
    population = []
    alpha = 0.4  # Bernoulli-map parameter

    for _ in range(pop_size):
        # Generate a chaotic sequence
        chaotic_seq = [random.random() for _ in range(n)]
        for j in range(1, n):
            if 0 < chaotic_seq[j - 1] <= 1 - alpha:
                chaotic_seq[j] = chaotic_seq[j - 1] / (1 - alpha)
            else:
                chaotic_seq[j] = (chaotic_seq[j - 1] - 1 + alpha) / alpha

        # Map the chaotic sequence to a tour
        path = list(range(n))
        # Sort the tour using values from the chaotic sequence
        sorted_indices = np.argsort(chaotic_seq)
        path = [path[i] for i in sorted_indices]
        population.append(path)

    return population


def exploration_sine_strategy(current, exemplar, w):
    """Apply the sine exploration strategy."""
    n = len(current)
    new_individual = current.copy()

    # Choose the segment to replace
    start = random.randint(0, n - 2)
    length = max(1, int(w * n * 0.3))
    end = min(n, start + length)

    # Sine strategy: partial replacement
    replacement = exemplar[start:end]
    new_individual[start:end] = replacement

    return new_individual


def exploration_cosine_strategy(current, exemplar, w):
    """Apply the cosine exploration strategy."""
    n = len(current)
    new_individual = current.copy()

    # Choose an insertion position
    insert_pos = random.randint(0, n - 1)
    segment_length = max(1, int(w * n * 0.2))

    # Choose a segment from the exemplar for insertion
    exemplar_start = random.randint(0, n - segment_length)
    segment = exemplar[exemplar_start:exemplar_start + segment_length]

    # Remove duplicate cities before insertion
    for city in segment:
        if city in new_individual:
            new_individual.remove(city)

    # Insert the segment
    new_individual = new_individual[:insert_pos] + segment + new_individual[insert_pos:]

    return new_individual[:n]  # Ensure the required length


def exploitation_gaussian_strategy(current, elite, iteration, max_iter):
    """Apply the Gaussian-walk exploitation strategy."""
    n = len(current)
    new_individual = current.copy()

    # Gaussian-perturbation parameter
    mu = math.exp(-iteration / max_iter) * 0.5

    # Perturb a subset of positions
    num_mutations = max(1, int(mu * n))
    mutation_positions = random.sample(range(n), num_mutations)

    for pos in mutation_positions:
        # Search near an elite individual
        if random.random() < 0.7:
            # Adopt the elite individual's value with a fixed probability
            target_city = elite[pos]
            if target_city in new_individual:
                current_pos = new_individual.index(target_city)
                # Swap positions
                new_individual[pos], new_individual[current_pos] = new_individual[current_pos], new_individual[pos]

    return new_individual


def whale_fall_strategy(current, random_individual, iteration, max_iter, n):
    """Apply the whale-fall strategy."""
    new_individual = current.copy()

    # Randomly replace part of the tour
    replace_length = max(1, int(0.3 * n * (1 - iteration / max_iter)))
    start = random.randint(0, n - replace_length)

    # Obtain a replacement segment from a random individual
    replacement = random_individual[start:start + replace_length]

    # Apply the replacement
    for i, city in enumerate(replacement):
        pos = start + i
        if pos < n:
            # Swap cities
            if city in new_individual:
                current_pos = new_individual.index(city)
                new_individual[current_pos] = new_individual[pos]
            new_individual[pos] = city

    return new_individual


def repair_path(path):
    """Repair duplicate cities in the tour."""
    n = len(path)
    missing = set(range(n)) - set(path)
    duplicates = []
    seen = set()

    for i, city in enumerate(path):
        if city in seen:
            duplicates.append(i)
        seen.add(city)

    for idx in duplicates:
        if missing:
            path[idx] = missing.pop()

    return path


def two_opt_local_search(path, dist_matrix):
    """Improve the tour using 2-opt local search."""
    n = len(path)
    improved = True
    max_iter = 50

    for _ in range(max_iter):
        if not improved:
            break
        improved = False
        current_distance = calculate_distance(path, dist_matrix)

        for i in range(n):
            for j in range(i + 2, n + 1):
                if j - i == 1:
                    continue

                new_path = path.copy()
                new_path[i:j] = reversed(new_path[i:j])
                new_distance = calculate_distance(new_path, dist_matrix)

                if new_distance < current_distance:
                    path = new_path
                    improved = True
                    break
            if improved:
                break

    return path


def calculate_distance(path, dist_matrix):
    """Compute the tour length."""
    total = 0.0
    n = len(path)
    for i in range(n):
        total += dist_matrix[path[i]][path[(i + 1) % n]]
    return total
