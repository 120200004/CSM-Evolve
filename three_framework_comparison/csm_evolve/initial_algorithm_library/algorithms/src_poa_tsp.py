def solve_tsp(dist_matrix):
    """
    Improved pelican optimization algorithm for the TSP.
    """
    import random
    import numpy as np

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    def path_crossover(path1, path2):
        """Apply heuristic crossover."""
        if len(path1) != n or len(path2) != n:
            return path1

        # Choose a random starting city
        start_city = random.randint(0, n - 1)
        new_path = [start_city]
        visited = set([start_city])

        current_city = start_city

        while len(new_path) < n:
            # Find the nearest unvisited city suggested by either tour
            candidates = []

            # Find the next city in path1
            idx1 = path1.index(current_city)
            next1 = path1[(idx1 + 1) % n]
            if next1 not in visited:
                candidates.append((next1, dist_matrix[current_city][next1]))

            # Find the next city in path2
            idx2 = path2.index(current_city)
            next2 = path2[(idx2 + 1) % n]
            if next2 not in visited:
                candidates.append((next2, dist_matrix[current_city][next2]))

            if not candidates:
                # If neither tour provides a candidate, choose randomly
                unvisited = [i for i in range(n) if i not in visited]
                if unvisited:
                    next_city = random.choice(unvisited)
                else:
                    break
            else:
                # Choose the nearest candidate city
                next_city = min(candidates, key=lambda x: x[1])[0]

            new_path.append(next_city)
            visited.add(next_city)
            current_city = next_city

        return new_path

    def reverse_mutation(path, mutation_prob=0.2):
        """Apply reversal mutation."""
        if random.random() > mutation_prob or len(path) < 3:
            return path.copy()

        new_path = path.copy()
        p = random.randint(0, n - 1)
        q = random.randint(0, n - 1)

        if p == q:
            return new_path

        if p < q:
            new_path[p:q + 1] = reversed(new_path[p:q + 1])
        else:
            # Reverse the segments at both ends
            part1 = new_path[p:]
            part2 = new_path[:q + 1]
            reversed_part = list(reversed(part1 + part2))
            new_path = reversed_part[len(part1):] + new_path[q + 1:p] + reversed_part[:len(part1)]

        return new_path

    # Algorithm parameters
    population_size = min(50, max(20, n * 5))
    max_iterations = 1000
    mutation_prob = 0.2

    # Initialize the population
    population = []
    for _ in range(population_size):
        path = list(range(n))
        random.shuffle(path)
        population.append(path)

    best_solution = None
    best_distance = float('inf')

    for iteration in range(max_iterations):
        # Compute fitness
        fitness = []
        for path in population:
            distance = calculate_distance(path)
            fitness.append(1.0 / distance)  # Fitness is the reciprocal of tour length

            if distance < best_distance:
                best_solution = path.copy()
                best_distance = distance

        new_population = []

        for i in range(population_size):
            current_path = population[i]
            current_fitness = fitness[i]

            # Prey-approach phase
            prey_idx = random.randint(0, population_size - 1)
            prey_path = population[prey_idx]
            prey_fitness = fitness[prey_idx]

            if prey_fitness > current_fitness:
                # Cross with the prey tour
                new_path = path_crossover(current_path, prey_path)
            else:
                # Cross with a random tour
                random_path = list(range(n))
                random.shuffle(random_path)
                new_path = path_crossover(current_path, random_path)

            # Apply reversal mutation
            new_path = reverse_mutation(new_path, mutation_prob)
            new_distance = calculate_distance(new_path)

            # Apply greedy selection
            if new_distance < calculate_distance(current_path):
                new_population.append(new_path)
            else:
                new_population.append(current_path)

        # Surface-flight phase (repeated reversal mutations)
        for i in range(population_size):
            current_path = new_population[i]
            improved = False

            for _ in range(10):  # Limit the number of attempts
                mutated_path = reverse_mutation(current_path, 1.0)  # Force mutation
                mutated_distance = calculate_distance(mutated_path)

                if mutated_distance < calculate_distance(current_path):
                    new_population[i] = mutated_path
                    improved = True
                    break

            if improved:
                current_distance = calculate_distance(new_population[i])
                if current_distance < best_distance:
                    best_solution = new_population[i].copy()
                    best_distance = current_distance

        population = new_population

    return best_solution, max_iterations
