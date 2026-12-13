def solve_tsp(dist_matrix):
    """
    Discrete firefly algorithm for the TSP.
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

    # FA parameters
    population_size = min(40, n * 4)
    max_generations = 1000
    alpha = 0.2  # Randomization parameter
    beta0 = 1.0  # Initial attractiveness
    gamma = 0.1  # Light absorption coefficient

    def create_firefly():
        """Create a firefly (solution)."""
        firefly = list(range(n))
        random.shuffle(firefly)
        return firefly

    def calculate_brightness(firefly):
        """Compute brightness as reciprocal distance; shorter tours are better."""
        distance = calculate_distance(firefly)
        return 1.0 / (distance + 1e-10)

    def hamming_distance(firefly1, firefly2):
        """Compute Hamming distance as the number of positions with different cities."""
        distance = 0
        for i in range(n):
            if firefly1[i] != firefly2[i]:
                distance += 1
        return distance

    def move_toward(firefly, brighter_firefly, attractiveness):
        """Move toward a brighter firefly."""
        if attractiveness <= 0:
            return firefly.copy()

        # Create a new solution
        new_firefly = firefly.copy()

        # Compute the fraction of positions to learn
        learning_rate = min(1.0, attractiveness)

        # Determine the number of positions to learn
        num_positions = max(1, int(learning_rate * n * 0.5))

        # Randomly choose the positions to learn
        positions = random.sample(range(n), min(num_positions, n))

        for pos in positions:
            # Get the city at this position in the brighter firefly
            target_city = brighter_firefly[pos]

            if new_firefly[pos] != target_city:
                # Find the target city's position in the current firefly
                target_pos = new_firefly.index(target_city)

                # Swap cities
                new_firefly[pos], new_firefly[target_pos] = new_firefly[target_pos], new_firefly[pos]

        # Apply a random perturbation
        if random.random() < alpha:
            # Randomly swap two cities
            if n >= 2:
                i, j = random.sample(range(n), 2)
                new_firefly[i], new_firefly[j] = new_firefly[j], new_firefly[i]

        return new_firefly

    # Initialize the firefly population
    fireflies = [create_firefly() for _ in range(population_size)]
    brightness_values = [calculate_brightness(fly) for fly in fireflies]

    best_firefly = None
    best_brightness = -float('inf')

    # Record the initial best
    for i, brightness in enumerate(brightness_values):
        if brightness > best_brightness:
            best_brightness = brightness
            best_firefly = fireflies[i].copy()

    for generation in range(max_generations):
        # Process each firefly
        for i in range(population_size):
            current_brightness = brightness_values[i]

            # Find brighter fireflies
            brighter_indices = [j for j in range(population_size)
                                if brightness_values[j] > current_brightness]

            if not brighter_indices:
                # If none is brighter, move randomly
                if random.random() < alpha:
                    # Randomly swap two cities
                    if n >= 2:
                        j = random.randint(0, population_size - 1)
                        while j == i:
                            j = random.randint(0, population_size - 1)

                        # Learn from a randomly chosen firefly
                        attractiveness = random.random()
                        new_firefly = move_toward(fireflies[i], fireflies[j], attractiveness)

                        if validate_path(new_firefly):
                            new_brightness = calculate_brightness(new_firefly)

                            if new_brightness > current_brightness:
                                fireflies[i] = new_firefly
                                brightness_values[i] = new_brightness

                continue

            # Move toward each brighter firefly
            for j in brighter_indices:
                # Compute the distance
                distance = hamming_distance(fireflies[i], fireflies[j])

                # Compute attractiveness
                attractiveness = beta0 * math.exp(-gamma * distance * distance)

                # Move
                new_firefly = move_toward(fireflies[i], fireflies[j], attractiveness)

                if not validate_path(new_firefly):
                    continue

                new_brightness = calculate_brightness(new_firefly)

                # Update if the new position is brighter
                if new_brightness > brightness_values[i]:
                    fireflies[i] = new_firefly
                    brightness_values[i] = new_brightness
                    current_brightness = new_brightness

        # Update the global best
        for i, brightness in enumerate(brightness_values):
            if brightness > best_brightness:
                best_brightness = brightness
                best_firefly = fireflies[i].copy()

        # Adapt parameters
        if generation % 20 == 0 and generation > 0:
            alpha = max(0.01, alpha * 0.95)  # Gradually reduce random perturbations
            gamma = min(1.0, gamma * 1.05)  # Gradually increase light absorption

        # Introduce a random firefly for exploration
        if generation % 10 == 0:
            # Replace the worst firefly
            worst_idx = min(range(len(brightness_values)), key=lambda x: brightness_values[x])
            fireflies[worst_idx] = create_firefly()
            brightness_values[worst_idx] = calculate_brightness(fireflies[worst_idx])

    # Apply local search
    def two_opt_local_search(solution):
        """Perform 2-opt local search."""
        best = solution.copy()
        best_distance = calculate_distance(best)
        improved = True

        while improved:
            improved = False

            for i in range(n - 1):
                for j in range(i + 2, n + (i > 0)):
                    # Create a new solution
                    new_solution = best.copy()

                    if j < n:
                        new_solution[i:j + 1] = reversed(new_solution[i:j + 1])
                    else:
                        segment = best[i:] + best[:j - n]
                        segment.reverse()
                        new_solution[i:] = segment[:n - i]
                        new_solution[:j - n] = segment[n - i:]

                    new_distance = calculate_distance(new_solution)

                    if new_distance < best_distance:
                        best = new_solution
                        best_distance = new_distance
                        improved = True

        return best

    best_firefly = two_opt_local_search(best_firefly)

    # Validate the final tour
    if not validate_path(best_firefly):
        best_firefly = list(range(n))
        random.shuffle(best_firefly)

    return best_firefly, max_generations
