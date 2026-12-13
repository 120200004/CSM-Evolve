def solve_tsp(dist_matrix):
    """
    Adaptive hybrid genetic algorithm for the TSP with PPO-inspired parameter updates.
    The implementation adapts genetic-algorithm parameters and uses a two-population hybridization mechanism.
    """
    import numpy as np
    import random

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        """Compute the total tour length."""
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    # AHGA parameters
    population_size = min(28, max(12, n // 8))
    max_iterations = min(70, max(25, n // 4))

    # Initial parameters adapted during the search
    Pc = 0.8  # Crossover probability
    Pm = 0.1  # Mutation probability
    Ph = 0.3  # Hybridization probability

    # Initialize two populations
    def initialize_population(size):
        population = []
        for _ in range(size):
            individual = list(range(n))
            random.shuffle(individual)
            population.append(individual)
        return population

    population1 = initialize_population(population_size)
    population2 = initialize_population(population_size)

    best_solution = None
    best_distance = float('inf')

    # PPO state variables
    prev_best_fitness = 0
    prev_diversity = 0

    for iteration in range(max_iterations):
        # Compute fitness
        def compute_fitness(population):
            fitness = []
            for ind in population:
                dist = calculate_distance(ind)
                fitness.append(1.0 / dist if dist > 0 else 1e10)
            return fitness

        fitness1 = compute_fitness(population1)
        fitness2 = compute_fitness(population2)

        # Update the global best
        for i, (ind, fit) in enumerate(zip(population1, fitness1)):
            dist = 1.0 / fit
            if dist < best_distance:
                best_solution = ind.copy()
                best_distance = dist

        for i, (ind, fit) in enumerate(zip(population2, fitness2)):
            dist = 1.0 / fit
            if dist < best_distance:
                best_solution = ind.copy()
                best_distance = dist

        # Select individuals by tournament selection
        def selection(population, fitness, size):
            selected = []
            for _ in range(size):
                idx1, idx2 = random.sample(range(len(population)), 2)
                if fitness[idx1] > fitness[idx2]:
                    selected.append(population[idx1].copy())
                else:
                    selected.append(population[idx2].copy())
            return selected

        selected1 = selection(population1, fitness1, population_size)
        selected2 = selection(population2, fitness2, population_size)

        # Apply ordered crossover (OX)
        def crossover(parent1, parent2):
            if random.random() > Pc:
                return parent1.copy(), parent2.copy()

            size = len(parent1)
            start, end = sorted(random.sample(range(size), 2))

            child1 = [-1] * size
            child2 = [-1] * size

            # Copy the crossover segment
            child1[start:end + 1] = parent1[start:end + 1]
            child2[start:end + 1] = parent2[start:end + 1]

            # Fill the remaining positions
            def fill_child(child, parent):
                pos = (end + 1) % size
                for city in parent:
                    if city not in child:
                        child[pos] = city
                        pos = (pos + 1) % size
                return child

            child1 = fill_child(child1, parent2)
            child2 = fill_child(child2, parent1)

            return child1, child2

        # Perform crossover
        offspring1 = []
        offspring2 = []
        for i in range(0, population_size, 2):
            if i + 1 < population_size:
                child1, child2 = crossover(selected1[i], selected1[i + 1])
                offspring1.extend([child1, child2])
            else:
                offspring1.append(selected1[i].copy())

        for i in range(0, population_size, 2):
            if i + 1 < population_size:
                child1, child2 = crossover(selected2[i], selected2[i + 1])
                offspring2.extend([child1, child2])
            else:
                offspring2.append(selected2[i].copy())

        # Apply swap mutation
        def mutation(individual):
            if random.random() < Pm:
                pos1, pos2 = random.sample(range(n), 2)
                individual[pos1], individual[pos2] = individual[pos2], individual[pos1]
            return individual

        offspring1 = [mutation(ind) for ind in offspring1]
        offspring2 = [mutation(ind) for ind in offspring2]

        # Exchange individuals between the two populations
        if random.random() < Ph:
            num_hybrid = max(1, int(population_size * 0.1))
            for _ in range(num_hybrid):
                idx1 = random.randint(0, len(offspring1) - 1)
                idx2 = random.randint(0, len(offspring2) - 1)
                offspring1[idx1], offspring2[idx2] = offspring2[idx2].copy(), offspring1[idx1].copy()

        population1 = offspring1
        population2 = offspring2

        # Simplified PPO-inspired parameter adaptation
        current_best_fitness = max(fitness1 + fitness2)
        if current_best_fitness > prev_best_fitness:
            # Increase crossover probability and reduce mutation probability
            Pc = min(0.95, Pc * 1.05)
            Pm = max(0.01, Pm * 0.95)
        else:
            # Increase mutation probability to encourage exploration
            Pm = min(0.3, Pm * 1.1)
            Pc = max(0.6, Pc * 0.95)

        prev_best_fitness = current_best_fitness

    return best_solution
