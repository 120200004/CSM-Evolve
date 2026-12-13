import random


def solve_tsp(dist_matrix):
    """
    Bounded IWHBO-style solver for the TSP initial algorithm pool.
    """
    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    population_size = min(24, max(10, n // 12))
    max_iterations = min(70, max(30, n // 5))

    seed_min = 1
    seed_max = 4
    sigma_initial = 0.35
    sigma_final = 0.03
    nonlinear_modulation = 3

    def initialize_population(size):
        population = []
        for _ in range(size):
            individual = list(range(n))
            random.shuffle(individual)
            population.append(individual)
        return population

    def hybrid_operation(parent1, parent2):
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))

        child = [-1] * size
        child[start : end + 1] = parent1[start : end + 1]

        pos = (end + 1) % size
        for city in parent2:
            if city not in child:
                child[pos] = city
                pos = (pos + 1) % size
        return child

    population = initialize_population(population_size)
    best_solution = population[0][:]
    best_distance = calculate_distance(best_solution)

    for iteration in range(max_iterations):
        scored = []
        for individual in population:
            dist = calculate_distance(individual)
            scored.append((dist, individual))
            if dist < best_distance:
                best_solution = individual[:]
                best_distance = dist

        scored.sort(key=lambda x: x[0])
        ordered_population = [individual for _, individual in scored]

        maintainer_count = max(1, population_size // 3)
        sterile_count = maintainer_count
        restorer_count = population_size - maintainer_count - sterile_count

        maintainer = ordered_population[:maintainer_count]
        sterile = ordered_population[-sterile_count:]
        restorer = ordered_population[maintainer_count : maintainer_count + restorer_count]

        new_sterile = []
        for sterile_individual in sterile:
            parent1 = random.choice(maintainer)
            new_sterile.append(hybrid_operation(parent1, sterile_individual))

        current_sigma = (
            ((max_iterations - iteration) ** nonlinear_modulation)
            / (max_iterations**nonlinear_modulation)
        ) * (sigma_initial - sigma_final) + sigma_final

        temp_restorer = []
        restorer_scored = [(calculate_distance(ind), ind) for ind in restorer]
        restorer_distances = [dist for dist, _ in restorer_scored]
        worst_distance = max(restorer_distances) if restorer_distances else best_distance
        best_restorer_distance = min(restorer_distances) if restorer_distances else best_distance

        for dist, individual in restorer_scored:
            if worst_distance == best_restorer_distance:
                seed_num = seed_min
            else:
                quality = (worst_distance - dist) / max(
                    1e-9, worst_distance - best_restorer_distance
                )
                seed_num = int(round(seed_min + quality * (seed_max - seed_min)))
                seed_num = max(seed_min, min(seed_max, seed_num))

            mutation_strength = max(1, int(current_sigma * n))
            for _ in range(seed_num):
                seed = individual[:]
                for _ in range(mutation_strength):
                    pos1, pos2 = random.sample(range(n), 2)
                    seed[pos1], seed[pos2] = seed[pos2], seed[pos1]
                temp_restorer.append(seed)

        combined_restorer = restorer + temp_restorer
        combined_restorer.sort(key=calculate_distance)
        new_restorer = combined_restorer[:restorer_count]

        population = maintainer + new_sterile + new_restorer

    return best_solution
