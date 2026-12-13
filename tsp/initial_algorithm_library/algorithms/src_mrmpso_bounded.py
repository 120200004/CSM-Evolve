import numpy as np
import random


def solve_tsp(dist_matrix):
    """
    Multi-population random-mean particle swarm optimization for the TSP.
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

    # MRMPSO parameters
    num_particles = min(24, max(12, n // 10))
    max_iterations = min(60, max(20, n // 4))
    w_min, w_max = 0.4, 0.9  # Inertia-weight range
    c1, c2 = 1.1, 1.1  # Learning factors
    K = 10  # Threshold for the escape strategy

    # Initialize the particle swarm
    particles = []
    velocities = []
    pbest_positions = []
    pbest_distances = []
    stagnation_counters = [0] * num_particles

    for i in range(num_particles):
        # Generate a random tour
        path = list(range(n))
        random.shuffle(path)
        particles.append(path)
        velocities.append([0] * n)  # Simplified velocity representation
        pbest_positions.append(path.copy())
        pbest_distances.append(calculate_distance(path))

    gbest_position = min(pbest_positions, key=calculate_distance)
    gbest_distance = calculate_distance(gbest_position)

    for iteration in range(max_iterations):
        # Adapt the population partition
        alpha = int(num_particles / 4 * iteration / max_iterations)

        # Compute fitness and sort the particles
        distances = [calculate_distance(p) for p in particles]
        sorted_indices = np.argsort(distances)

        # Partition the population
        elite_indices = sorted_indices[:alpha]
        middle_indices = sorted_indices[alpha:num_particles // 2]
        ordinary_indices = sorted_indices[num_particles // 2:]

        # Update each subpopulation
        for idx in range(num_particles):
            current_particle = particles[idx]
            current_distance = distances[idx]

            if idx in elite_indices:
                # Elite group: learn from a randomly chosen exemplar
                rl = random.randint(0, alpha - 1)
                exemplar = particles[sorted_indices[rl]]

                # Simplified update: adopt an exemplar tour segment with a fixed probability
                if random.random() < 0.7:
                    start = random.randint(0, n - 2)
                    end = random.randint(start + 1, n - 1)
                    current_particle[start:end] = exemplar[start:end]

            elif idx in middle_indices:
                # Middle group: random-mean strategy
                l = random.randint(0, len(middle_indices) - 1)
                r = random.randint(l, len(middle_indices) - 1)

                # Simplified update: learn from a randomly chosen middle-group individual
                if len(middle_indices) > 0:
                    exemplar_idx = random.choice(middle_indices)
                    exemplar = particles[exemplar_idx]

                    if random.random() < 0.6:
                        start = random.randint(0, n - 2)
                        end = random.randint(start + 1, n - 1)
                        current_particle[start:end] = exemplar[start:end]

            else:
                # Ordinary group: random-exemplar learning
                p = int(idx * (1 - iteration / max_iterations))
                if p > 0:
                    rp = random.randint(0, p - 1)
                    exemplar = particles[sorted_indices[rp]]

                    if random.random() < 0.5:
                        start = random.randint(0, n - 2)
                        end = random.randint(start + 1, n - 1)
                        current_particle[start:end] = exemplar[start:end]

            # Repair duplicate cities
            current_particle = repair_path(current_particle)
            particles[idx] = current_particle

            # Update the personal best
            new_distance = calculate_distance(current_particle)
            if new_distance < pbest_distances[idx]:
                pbest_positions[idx] = current_particle.copy()
                pbest_distances[idx] = new_distance
                stagnation_counters[idx] = 0
            else:
                stagnation_counters[idx] += 1

            # Use information-based crossover to escape stagnation
            if stagnation_counters[idx] > K:
                ri = random.randint(0, num_particles - 1)
                random_particle = particles[ri]

                # Apply crossover to escape a local optimum
                crossover_point = random.randint(1, n - 2)
                new_particle = pbest_positions[idx][:crossover_point] + \
                               random_particle[crossover_point:]
                new_particle = repair_path(new_particle)
                particles[idx] = new_particle
                stagnation_counters[idx] = 0

        # Update the global best
        current_best_idx = np.argmin(pbest_distances)
        if pbest_distances[current_best_idx] < gbest_distance:
            gbest_position = pbest_positions[current_best_idx].copy()
            gbest_distance = pbest_distances[current_best_idx]

    # Apply 2-opt local search
    return two_opt_local_search(gbest_position, dist_matrix)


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
