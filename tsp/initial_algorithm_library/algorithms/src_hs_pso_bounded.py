import numpy as np
import random


def solve_tsp(dist_matrix):
    """
    Hybrid symbiotic particle swarm optimization for the TSP.

    Args:
        dist_matrix: Two-dimensional NumPy distance matrix.

    Returns:
        best_path: Best tour as a list of city indices.
    """
    n_cities = len(dist_matrix)

    # Algorithm parameters
    population_size = min(28, max(12, n_cities // 8))
    max_iterations = min(80, max(30, n_cities // 3))
    w_max = 0.9
    w_min = 0.4
    c1 = 1.5
    c2 = 1.5

    # 1. Obstacle-aware good-point-set initialization
    def good_point_set_initialization(size, dim):
        """Initialize the population using a simplified good-point-set method."""
        # Use a simplified uniform initialization
        population = []
        for _ in range(size):
            path = list(range(dim))
            np.random.shuffle(path)
            population.append(path)
        return population

    # 2. Fitness function
    def calculate_fitness(path):
        total_distance = 0
        for i in range(len(path)):
            total_distance += dist_matrix[path[i - 1]][path[i]]
        return total_distance

    # 3. Nonlinear adaptive inertia weight
    def nonlinear_inertia_weight(iteration, max_iter):
        if iteration <= 0.3 * max_iter:
            return w_min + (w_max - w_min) / (1 + np.exp(0.15 * (iteration - max_iter / 3)))
        else:
            return w_min + (w_max - w_min) / (1 + np.exp(0.05 * (iteration - max_iter / 3)))

    # 4. Distance-memory-based learning factor
    def adaptive_learning_factor(distance, alpha=0.1, beta=1.5, gamma=50):
        return beta / (1 + np.exp(-alpha * (distance - gamma)))

    # 5. Cooperative multi-population strategy
    def classify_population(positions, velocities, fitness_values, best_fitness):
        """Partition the population using velocity and fitness differences."""
        global_search = []
        local_search = []

        max_velocity = max([len(set(v)) for v in velocities])  # Simplified velocity measure

        for i, (pos, vel, fit) in enumerate(zip(positions, velocities, fitness_values)):
            norm_velocity = len(set(vel)) / max_velocity if max_velocity > 0 else 0
            norm_fitness_diff = abs(fit - best_fitness) / (best_fitness + 1e-8)

            if norm_velocity > 0.7 and norm_fitness_diff < 0.3:
                global_search.append(i)
            else:
                local_search.append(i)

        return global_search, local_search

    # 6. Particle position and velocity representations
    # Position: tour permutation
    # Velocity: sequence of swap operations

    def path_to_velocity(path1, path2):
        """Compute the velocity (swap sequence) between two tours."""
        velocity = []
        temp_path = path1.copy()

        for i in range(len(path1)):
            if temp_path[i] != path2[i]:
                j = temp_path.index(path2[i])
                velocity.append((i, j))
                temp_path[i], temp_path[j] = temp_path[j], temp_path[i]

        return velocity

    def apply_velocity(path, velocity):
        """Apply velocity to a tour."""
        new_path = path.copy()
        for swap in velocity:
            i, j = swap
            new_path[i], new_path[j] = new_path[j], new_path[i]
        return new_path

    def multiply_velocity(velocity, factor):
        """Scale the velocity."""
        if factor >= 1:
            return velocity * int(factor)
        else:
            return velocity[:int(len(velocity) * factor)]

    def add_velocities(vel1, vel2):
        """Add two velocities."""
        return vel1 + vel2

    # Initialize the population
    population = good_point_set_initialization(population_size, n_cities)
    personal_best = [path.copy() for path in population]
    personal_best_fitness = [calculate_fitness(path) for path in population]

    velocities = [[] for _ in range(population_size)]  # Initialize velocities as empty lists

    # Global best
    global_best_idx = np.argmin(personal_best_fitness)
    global_best = population[global_best_idx].copy()
    global_best_fitness = personal_best_fitness[global_best_idx]

    # Main loop
    for iteration in range(max_iterations):
        # Update the inertia weight
        w = nonlinear_inertia_weight(iteration, max_iterations)

        # Partition the population
        global_indices, local_indices = classify_population(
            population, velocities, personal_best_fitness, global_best_fitness
        )

        # Exchange information every 10 generations
        if iteration % 10 == 0 and global_indices and local_indices:
            # Choose the best individual from the global-search group
            best_global_idx = min(global_indices, key=lambda i: personal_best_fitness[i])
            # Exchange information with individuals in the local-search group
            for local_idx in local_indices[:3]:  # Use the first three local-search individuals
                exchange_velocity = path_to_velocity(
                    population[local_idx], personal_best[best_global_idx]
                )
                population[local_idx] = apply_velocity(population[local_idx], exchange_velocity)

        # Update particles
        for i in range(population_size):
            current_path = population[i]
            current_fitness = calculate_fitness(current_path)

            # Compute distances to the personal and global bests
            dist_personal = len(path_to_velocity(current_path, personal_best[i]))
            dist_global = len(path_to_velocity(current_path, global_best))

            # Adaptive learning factors
            c1_adaptive = adaptive_learning_factor(dist_personal)
            c2_adaptive = adaptive_learning_factor(dist_global)

            if iteration % 10 == 0:
                # Symbiotic particle-swarm phase
                if i in global_indices:
                    j = random.choice([idx for idx in global_indices if idx != i])

                    # Compute the mutual vector
                    mutual_vector = path_to_velocity(current_path, population[j])

                    # Compute benefit factors
                    fitness_i = 1 / (current_fitness + 1e-8)
                    fitness_j = 1 / (calculate_fitness(population[j]) + 1e-8)
                    BF1 = fitness_i / (fitness_i + fitness_j)
                    BF2 = fitness_j / (fitness_i + fitness_j)

                    # Update positions
                    velocity1 = multiply_velocity(mutual_vector, BF1)
                    velocity2 = multiply_velocity(mutual_vector, BF2)

                    new_path1 = apply_velocity(current_path, velocity1)
                    new_path2 = apply_velocity(population[j], velocity2)

                    population[i] = new_path1
                    population[j] = new_path2
            else:
                # Commensalism and parasitism phases
                if i in local_indices:
                    j = random.choice([idx for idx in local_indices if idx != i])

                    # Commensalism update
                    rand_val = random.uniform(-1, 1)
                    parasite_vector = path_to_velocity(
                        current_path,
                        apply_velocity(global_best, [(0, 0)])  # Simplified perturbation of the global best
                    )

                    new_path = apply_velocity(current_path,
                                              multiply_velocity(parasite_vector, rand_val))

                    new_fitness = calculate_fitness(new_path)

                    # Parasitism replacement strategy
                    if new_fitness < current_fitness:
                        population[i] = new_path
                        current_fitness = new_fitness

            # Update the personal best
            if current_fitness < personal_best_fitness[i]:
                personal_best[i] = current_path.copy()
                personal_best_fitness[i] = current_fitness

                # Update the global best
                if current_fitness < global_best_fitness:
                    global_best = current_path.copy()
                    global_best_fitness = current_fitness

    return global_best
