def solve_tsp(dist_matrix):
    """
    Discrete particle swarm optimization for the TSP.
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

    # PSO parameters
    particle_count = min(30, n * 5)
    iterations = 1000
    w = 0.9  # Inertia weight
    c1 = 2.0  # Cognitive learning coefficient
    c2 = 2.0  # Social learning coefficient

    def create_particle():
        """Create a particle (tour)."""
        particle = list(range(n))
        random.shuffle(particle)
        return particle

    def swap_sequence_operator(position, best_position):
        """Apply the swap-sequence operator."""
        new_position = position.copy()

        # Identify the differences
        differences = []
        for i in range(n):
            if position[i] != best_position[i]:
                # Find the target position
                for j in range(i + 1, n):
                    if position[j] == best_position[i]:
                        differences.append((i, j))
                        break

        # Apply a subset of the swaps
        if differences:
            # Randomly choose a subset of differing positions to swap
            swap_count = random.randint(1, min(3, len(differences)))
            swaps = random.sample(differences, swap_count)

            for i, j in swaps:
                new_position[i], new_position[j] = new_position[j], new_position[i]

        return new_position

    def order_crossover_operator(position, best_position):
        """Apply the ordered-crossover operator."""
        if n < 3:
            return position.copy()

        # Choose crossover points
        i, j = sorted(random.sample(range(n), 2))

        # Create a new particle
        new_position = [-1] * n

        # Copy a segment from the current particle
        new_position[i:j + 1] = position[i:j + 1]

        # Fill the remaining cities from the best position
        pos = (j + 1) % n
        for city in best_position:
            if city not in new_position:
                while new_position[pos] != -1:
                    pos = (pos + 1) % n
                new_position[pos] = city

        return new_position

    class Particle:
        def __init__(self):
            self.position = create_particle()
            self.velocity = []  # In discrete PSO, velocity is a sequence of swap operations
            self.best_position = self.position.copy()
            self.best_value = calculate_distance(self.position)
            self.value = self.best_value

        def update_velocity(self, global_best_position):
            """Update velocity, represented as a sequence of swap operations."""
            # Cognitive component: learn from the personal best
            cognitive_part = []
            if random.random() < c1 / (c1 + c2):
                cognitive_part = self.get_swap_sequence(self.position, self.best_position)

            # Social component: learn from the global best
            social_part = []
            if random.random() < c2 / (c1 + c2):
                social_part = self.get_swap_sequence(self.position, global_best_position)

            # Combine the velocity components
            self.velocity = []
            if cognitive_part:
                self.velocity.extend(cognitive_part)
            if social_part:
                self.velocity.extend(social_part)

            # Limit the velocity length
            max_velocity_length = min(10, n)
            if len(self.velocity) > max_velocity_length:
                self.velocity = self.velocity[:max_velocity_length]

        def update_position(self):
            """Update the particle position."""
            if not self.velocity:
                return

            # Apply velocity as swap operations
            new_position = self.position.copy()
            for i, j in self.velocity:
                if i < n and j < n:  # Ensure indices are valid
                    new_position[i], new_position[j] = new_position[j], new_position[i]

            # Ensure the new position is valid
            if validate_path(new_position):
                self.position = new_position
                self.value = calculate_distance(self.position)

                # Update the personal best
                if self.value < self.best_value:
                    self.best_position = self.position.copy()
                    self.best_value = self.value

        def get_swap_sequence(self, pos1, pos2):
            """Get a swap sequence that transforms pos1 into pos2."""
            swaps = []
            pos1 = pos1.copy()

            # Find a swap sequence greedily
            for i in range(n):
                if pos1[i] != pos2[i]:
                    # Find the position of pos2[i] in pos1
                    for j in range(i + 1, n):
                        if pos1[j] == pos2[i]:
                            swaps.append((i, j))
                            pos1[i], pos1[j] = pos1[j], pos1[i]
                            break

            # Randomize the swap sequence
            if swaps and random.random() > 0.5:
                random.shuffle(swaps)

            return swaps

    # Initialize the particle swarm
    particles = [Particle() for _ in range(particle_count)]

    # Initialize the global best
    global_best_position = None
    global_best_value = float('inf')

    for particle in particles:
        if particle.best_value < global_best_value:
            global_best_value = particle.best_value
            global_best_position = particle.best_position.copy()

    # Run the iterative optimization
    for iteration in range(iterations):
        # Update each particle
        for particle in particles:
            # Update velocity
            particle.update_velocity(global_best_position)

            # Update position
            particle.update_position()

            # Update the global best
            if particle.best_value < global_best_value:
                global_best_value = particle.best_value
                global_best_position = particle.best_position.copy()

        # Adapt the inertia weight
        w = max(0.4, w * 0.99)

        # Apply random perturbations to mitigate premature convergence
        if iteration % 20 == 0 and iteration > 0:
            for particle in particles:
                if random.random() < 0.1:
                    # Perturb the particle
                    i, j = random.sample(range(n), 2)
                    particle.position[i], particle.position[j] = particle.position[j], particle.position[i]

                    # Reevaluate the particle
                    particle.value = calculate_distance(particle.position)
                    if particle.value < particle.best_value:
                        particle.best_position = particle.position.copy()
                        particle.best_value = particle.value

    # Validate the final tour
    if not validate_path(global_best_position):
        global_best_position = list(range(n))
        random.shuffle(global_best_position)

    return global_best_position, iterations
