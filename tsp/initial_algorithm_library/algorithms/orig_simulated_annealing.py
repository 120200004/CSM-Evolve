def solve_tsp(dist_matrix):
    """
    Simulated annealing for the TSP with path validation.
    """
    import math
    import random

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        """Compute the tour length, returning infinity for an invalid path length."""
        if len(path) != n:
            return float('inf')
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

    def generate_neighbor_2opt(path):
        """Generate a 2-opt neighbor while preserving path validity."""
        if n < 4:
            return path.copy()

        i, j = sorted(random.sample(range(1, n - 1), 2))
        if j - i < 2:
            return path.copy()

        new_path = path.copy()
        new_path[i:j + 1] = reversed(new_path[i:j + 1])
        return new_path

    def generate_neighbor_swap(path):
        """Generate a swap neighbor while preserving path validity."""
        if n < 3:
            return path.copy()

        i, j = random.sample(range(n), 2)
        new_path = path.copy()
        new_path[i], new_path[j] = new_path[j], new_path[i]
        return new_path

    def generate_neighbor_insert(path):
        """Generate an insertion neighbor while preserving path validity."""
        if n < 3:
            return path.copy()

        i = random.randint(0, n - 1)
        j = random.randint(0, n - 1)
        while j == i:
            j = random.randint(0, n - 1)

        new_path = path.copy()
        city = new_path.pop(i)
        if j < i:
            new_path.insert(j, city)
        else:
            new_path.insert(j - 1 if j > i else j, city)
        return new_path

    # Generate a valid initial solution
    current_solution = list(range(n))
    random.shuffle(current_solution)
    current_cost = calculate_distance(current_solution)

    best_solution = current_solution.copy()
    best_cost = current_cost

    # Adaptive annealing parameters
    initial_temperature = 1000.0
    final_temperature = 1e-8
    alpha = 0.90
    max_iterations = min(1000, n * 10)
    iterations_per_temperature = min(50, n)

    temperature = initial_temperature
    iteration = 0
    consecutive_rejects = 0
    max_consecutive_rejects = 100

    while (temperature > final_temperature and
           iteration < max_iterations and
           consecutive_rejects < max_consecutive_rejects):

        improved = False
        for _ in range(iterations_per_temperature):
            # Randomly choose a neighborhood operator
            rand_val = random.random()
            if rand_val < 0.6:  # 60% probability of using 2-opt
                new_solution = generate_neighbor_2opt(current_solution)
            elif rand_val < 0.9:  # 30% probability of using swap
                new_solution = generate_neighbor_swap(current_solution)
            else:  # 10% probability of using insertion
                new_solution = generate_neighbor_insert(current_solution)

            # Validate the new solution
            if not validate_path(new_solution):
                consecutive_rejects += 1
                continue

            new_cost = calculate_distance(new_solution)
            cost_difference = new_cost - current_cost

            # Apply the acceptance criterion
            if cost_difference < 0 or random.random() < math.exp(-cost_difference / max(temperature, 1e-10)):
                current_solution = new_solution
                current_cost = new_cost
                consecutive_rejects = 0
                improved = True

                if new_cost < best_cost:
                    best_solution = new_solution.copy()
                    best_cost = new_cost
            else:
                consecutive_rejects += 1

        # Adapt the cooling schedule
        if improved:
            temperature *= alpha
        else:
            temperature *= 0.95  # Cool faster

        iteration += 1

    # Validate the final tour
    if not validate_path(best_solution):
        # If the final solution is invalid, return a shuffled permutation
        best_solution = list(range(n))
        random.shuffle(best_solution)

    return best_solution
