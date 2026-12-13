def solve_tsp(dist_matrix):
    """
    Artificial bee colony algorithm for the TSP.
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

    # ABC parameters
    colony_size = min(50, n * 5)  # Colony size
    employed_bees = colony_size // 2  # Number of employed bees
    onlooker_bees = colony_size // 2  # Number of onlooker bees
    max_cycles = 1000  # Maximum number of cycles
    limit = max(10, n * 2)  # Abandonment limit for a food source

    def create_food_source():
        """Create a food source (solution)."""
        food_source = list(range(n))
        random.shuffle(food_source)
        return food_source

    def neighborhood_search(source, partner):
        """Perform a neighborhood search."""
        if n < 3:
            return source.copy()

        # Choose a random position to modify
        k = random.randint(0, n - 1)

        # Combine two neighborhood operators
        new_source = source.copy()

        if random.random() < 0.7:
            # 2-opt move
            i = k
            j = random.randint(0, n - 1)
            while j == i:
                j = random.randint(0, n - 1)

            i, j = sorted([i, j])
            if j - i >= 2:
                new_source[i:j + 1] = reversed(new_source[i:j + 1])
        else:
            # Insertion move
            i = k
            j = random.randint(0, n - 1)
            while j == i:
                j = random.randint(0, n - 1)

            city = new_source.pop(i)
            if j < i:
                new_source.insert(j, city)
            else:
                new_source.insert(j - 1 if j > i else j, city)

        # Exchange information with the partner solution
        if random.random() < 0.3:
            exchange_point = random.randint(0, n - 1)
            # Copy part of the partner solution
            for idx in range(exchange_point, min(exchange_point + random.randint(1, 3), n)):
                if idx < n and new_source[idx] != partner[idx]:
                    # Swap cities
                    city1 = new_source[idx]
                    city2 = partner[idx]
                    pos1 = new_source.index(city1)
                    pos2 = new_source.index(city2)
                    new_source[pos1], new_source[pos2] = new_source[pos2], new_source[pos1]

        return new_source

    # Initialize food sources
    food_sources = [create_food_source() for _ in range(employed_bees)]
    fitness_values = [1.0 / (calculate_distance(src) + 1e-10) for src in food_sources]
    trial_counts = [0] * employed_bees

    best_solution = None
    best_fitness = -float('inf')

    # Record the fitness of each food source
    for i, fitness in enumerate(fitness_values):
        if fitness > best_fitness:
            best_fitness = fitness
            best_solution = food_sources[i].copy()

    for cycle in range(max_cycles):
        # Employed-bee phase
        for i in range(employed_bees):
            # Choose a partner at random
            partner_idx = random.randint(0, employed_bees - 1)
            while partner_idx == i:
                partner_idx = random.randint(0, employed_bees - 1)

            # Perform a neighborhood search
            new_source = neighborhood_search(food_sources[i], food_sources[partner_idx])

            if not validate_path(new_source):
                new_source = create_food_source()

            new_fitness = 1.0 / (calculate_distance(new_source) + 1e-10)

            # Apply greedy selection
            if new_fitness > fitness_values[i]:
                food_sources[i] = new_source
                fitness_values[i] = new_fitness
                trial_counts[i] = 0
            else:
                trial_counts[i] += 1

            # Update the global best
            if new_fitness > best_fitness:
                best_fitness = new_fitness
                best_solution = new_source.copy()

        # Compute selection probabilities
        total_fitness = sum(fitness_values)
        probabilities = [fit / total_fitness if total_fitness > 0 else 1.0 / employed_bees
                         for fit in fitness_values]

        # Onlooker-bee phase
        for _ in range(onlooker_bees):
            # Select a food source by roulette-wheel sampling
            selected_idx = -1
            if total_fitness > 0:
                r = random.random()
                cumulative = 0.0
                for idx, prob in enumerate(probabilities):
                    cumulative += prob
                    if cumulative >= r:
                        selected_idx = idx
                        break

            if selected_idx == -1:
                selected_idx = random.randint(0, employed_bees - 1)

            # Choose a partner at random
            partner_idx = random.randint(0, employed_bees - 1)
            while partner_idx == selected_idx:
                partner_idx = random.randint(0, employed_bees - 1)

            # Perform a neighborhood search
            new_source = neighborhood_search(food_sources[selected_idx], food_sources[partner_idx])

            if not validate_path(new_source):
                new_source = create_food_source()

            new_fitness = 1.0 / (calculate_distance(new_source) + 1e-10)

            # Apply greedy selection
            if new_fitness > fitness_values[selected_idx]:
                food_sources[selected_idx] = new_source
                fitness_values[selected_idx] = new_fitness
                trial_counts[selected_idx] = 0
            else:
                trial_counts[selected_idx] += 1

            # Update the global best
            if new_fitness > best_fitness:
                best_fitness = new_fitness
                best_solution = new_source.copy()

        # Scout-bee phase
        max_trials = max(trial_counts)
        if max_trials > limit:
            # Abandon the food source with the largest trial count
            worst_idx = trial_counts.index(max_trials)
            food_sources[worst_idx] = create_food_source()
            fitness_values[worst_idx] = 1.0 / (calculate_distance(food_sources[worst_idx]) + 1e-10)
            trial_counts[worst_idx] = 0

        # Adapt the abandonment limit
        if cycle % 20 == 0 and cycle > 0:
            limit = max(5, limit * 0.95)  # Gradually reduce the limit

    # Validate the final tour
    if not validate_path(best_solution):
        best_solution = list(range(n))
        random.shuffle(best_solution)

    return best_solution, max_cycles
