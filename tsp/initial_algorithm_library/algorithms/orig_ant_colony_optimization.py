def solve_tsp(dist_matrix):
    """
    Ant colony optimization for the TSP.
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

    # Ant colony optimization parameters
    ant_count = min(50, n * 5)
    iterations = min(200, n * 20)
    alpha = 1.0  # Pheromone importance
    beta = 2.0  # Heuristic-information importance
    evaporation = 0.5  # Pheromone evaporation rate
    Q = 100.0  # Pheromone scale

    # Initialize the pheromone matrix
    initial_pheromone = 1.0 / n if n > 0 else 1.0
    pheromone = [[initial_pheromone for _ in range(n)] for _ in range(n)]

    # Compute heuristic information as the reciprocal of distance
    heuristic = [[0.0 if i == j else 1.0 / (dist_matrix[i][j] + 1e-10)
                  for j in range(n)] for i in range(n)]

    best_solution = None
    best_distance = float('inf')

    for iteration in range(iterations):
        ant_solutions = []
        ant_distances = []

        # Each ant constructs a tour
        for ant in range(ant_count):
            # Choose a random starting city
            start_city = random.randint(0, n - 1)
            current_city = start_city
            visited = [False] * n
            visited[current_city] = True
            path = [current_city]

            # Construct a complete tour
            for _ in range(n - 1):
                # Compute probabilities for selecting the next city
                probabilities = []
                total = 0.0

                for next_city in range(n):
                    if not visited[next_city]:
                        # Compute the transition probability
                        tau = pheromone[current_city][next_city] ** alpha
                        eta = heuristic[current_city][next_city] ** beta
                        prob = tau * eta
                        probabilities.append((next_city, prob))
                        total += prob

                # Select the next city by roulette-wheel sampling
                if total > 0:
                    pick = random.uniform(0, total)
                    current_sum = 0.0
                    for city, prob in probabilities:
                        current_sum += prob
                        if current_sum >= pick:
                            next_city = city
                            break
                    else:
                        next_city = probabilities[-1][0]
                else:
                    # If no transition weight is available, choose an unvisited city at random
                    unvisited = [city for city in range(n) if not visited[city]]
                    next_city = random.choice(unvisited)

                # Move to the next city
                current_city = next_city
                visited[current_city] = True
                path.append(current_city)

            # Compute the tour length
            distance = calculate_distance(path)
            ant_solutions.append(path)
            ant_distances.append(distance)

            # Update the best solution
            if distance < best_distance:
                best_distance = distance
                best_solution = path.copy()

        # Update pheromone levels, starting with evaporation
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1.0 - evaporation)

        # Deposit pheromone for each ant
        for ant in range(ant_count):
            path = ant_solutions[ant]
            distance = ant_distances[ant]

            # Scale the pheromone deposit by tour quality
            delta_pheromone = Q / (distance + 1e-10)

            for i in range(n):
                city_from = path[i]
                city_to = path[(i + 1) % n]
                pheromone[city_from][city_to] += delta_pheromone
                pheromone[city_to][city_from] += delta_pheromone  # Keep the matrix symmetric

        # Let the elite ant deposit additional pheromone
        if best_solution is not None:
            elite_delta = Q / (best_distance + 1e-10) * 2.0  # The elite ant deposits more pheromone

            for i in range(n):
                city_from = best_solution[i]
                city_to = best_solution[(i + 1) % n]
                pheromone[city_from][city_to] += elite_delta
                pheromone[city_to][city_from] += elite_delta

        # Bound pheromone values
        min_pheromone = 0.001
        max_pheromone = 10.0
        for i in range(n):
            for j in range(n):
                pheromone[i][j] = max(min_pheromone, min(max_pheromone, pheromone[i][j]))

        # Adapt parameters
        if iteration % 20 == 0 and iteration > 0:
            evaporation = min(0.9, evaporation * 1.05)  # Gradually increase the evaporation rate

    # Validate the final tour
    if not validate_path(best_solution):
        best_solution = list(range(n))
        random.shuffle(best_solution)

    return best_solution
