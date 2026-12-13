def solve_tsp(dist_matrix):
    """
    Genetic algorithm for the TSP.
    """
    import random
    import math

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        """Compute the tour length."""
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    def validate_path(path):
        """Check whether the tour is a valid permutation."""
        if len(path) != n:
            return False
        if len(set(path)) != n:
            return False
        if min(path) != 0 or max(path) != n - 1:
            return False
        return True

    # Genetic algorithm parameters
    population_size = min(100, n * 10)
    generations = 1000
    mutation_rate = 0.1
    elite_size = max(1, population_size // 10)

    def create_individual():
        """Create an individual."""
        individual = list(range(n))
        random.shuffle(individual)
        return individual

    def calculate_fitness(individual):
        """Compute fitness."""
        distance = calculate_distance(individual)
        return 1.0 / (distance + 1e-10)

    def selection(population, fitnesses):
        """Select an individual by roulette-wheel sampling."""
        total_fitness = sum(fitnesses)
        if total_fitness == 0:
            return random.choice(population)

        pick = random.uniform(0, total_fitness)
        current = 0
        for i, individual in enumerate(population):
            current += fitnesses[i]
            if current >= pick:
                return individual.copy()
        return population[-1].copy()

    def ordered_crossover(parent1, parent2):
        """Perform ordered crossover."""
        if n < 3:
            return parent1.copy()

        # Choose crossover points
        i, j = sorted(random.sample(range(1, n - 1), 2))

        # Create an offspring
        child = [-1] * n

        # Copy a segment from parent 1
        child[i:j + 1] = parent1[i:j + 1]

        # Fill the remaining cities from parent 2
        pos = (j + 1) % n
        for city in parent2:
            if city not in child:
                while child[pos] != -1:
                    pos = (pos + 1) % n
                child[pos] = city

        return child

    def partially_mapped_crossover(parent1, parent2):
        """Perform partially mapped crossover."""
        if n < 3:
            return parent1.copy()

        # Choose crossover points
        i, j = sorted(random.sample(range(n), 2))

        # Create an offspring
        child = [-1] * n

        # Copy a segment from parent 1
        child[i:j + 1] = parent1[i:j + 1]

        # Build the mapping
        mapping = {}
        for k in range(i, j + 1):
            mapping[parent1[k]] = parent2[k]

        # Fill the remaining positions
        for k in range(n):
            if child[k] == -1:
                city = parent2[k]
                while city in child:
                    city = mapping.get(city, city)
                child[k] = city

        return child

    def swap_mutation(individual):
        """Apply swap mutation."""
        if n < 2:
            return individual.copy()

        i, j = random.sample(range(n), 2)
        new_individual = individual.copy()
        new_individual[i], new_individual[j] = new_individual[j], new_individual[i]
        return new_individual

    def inversion_mutation(individual):
        """Apply inversion mutation."""
        if n < 3:
            return individual.copy()

        i, j = sorted(random.sample(range(1, n - 1), 2))
        new_individual = individual.copy()
        new_individual[i:j + 1] = reversed(new_individual[i:j + 1])
        return new_individual

    def scramble_mutation(individual):
        """Apply scramble mutation."""
        if n < 3:
            return individual.copy()

        i, j = sorted(random.sample(range(n), 2))
        segment = individual[i:j + 1]
        random.shuffle(segment)
        new_individual = individual.copy()
        new_individual[i:j + 1] = segment
        return new_individual

    # Initialize the population
    population = []
    for _ in range(population_size):
        population.append(create_individual())

    best_solution = None
    best_fitness = -float('inf')

    for generation in range(generations):
        # Compute fitness
        fitnesses = [calculate_fitness(ind) for ind in population]

        # Update the best solution
        for i, fitness in enumerate(fitnesses):
            if fitness > best_fitness:
                best_fitness = fitness
                best_solution = population[i].copy()

        # Preserve the elite individuals
        sorted_indices = sorted(range(len(fitnesses)), key=lambda x: fitnesses[x], reverse=True)
        elites = [population[i].copy() for i in sorted_indices[:elite_size]]

        # Create the new population
        new_population = elites.copy()

        # Generate the remaining individuals
        while len(new_population) < population_size:
            # Select parents
            parent1 = selection(population, fitnesses)
            parent2 = selection(population, fitnesses)

            # Crossover
            if random.random() < 0.7:  # Crossover probability
                if random.random() < 0.7:  # Probability of using ordered crossover
                    child = ordered_crossover(parent1, parent2)
                else:
                    child = partially_mapped_crossover(parent1, parent2)
            else:
                child = parent1.copy()

            # Mutation
            if random.random() < mutation_rate:
                mutation_type = random.random()
                if mutation_type < 0.4:
                    child = swap_mutation(child)
                elif mutation_type < 0.7:
                    child = inversion_mutation(child)
                else:
                    child = scramble_mutation(child)

            # Add the offspring to the new population
            new_population.append(child)

        population = new_population

        # Adapt the parameters
        if generation % 50 == 0 and generation > 0:
            mutation_rate = max(0.01, mutation_rate * 0.95)

    # Validate the final tour
    if not validate_path(best_solution):
        best_solution = list(range(n))
        random.shuffle(best_solution)

    return best_solution, generations
