import math

import numpy as np


def solve_tsp(dist_matrix):
    """
    Bounded MSAOA-style population-update solver for the TSP.
    """
    dist_matrix = np.asarray(dist_matrix)
    n_cities = int(dist_matrix.shape[0])
    if n_cities <= 1:
        return list(range(n_cities))

    def repair_path(path_array):
        path_list = [int(x) for x in list(path_array)]
        seen = set()
        cleaned = []
        for city in path_list:
            if 0 <= city < n_cities and city not in seen:
                cleaned.append(city)
                seen.add(city)
        for city in range(n_cities):
            if city not in seen:
                cleaned.append(city)
        return np.asarray(cleaned[:n_cities], dtype=int)

    def tour_length(path_array):
        total = 0.0
        for idx in range(n_cities):
            total += dist_matrix[path_array[idx]][path_array[(idx + 1) % n_cities]]
        return total

    def calculate_fitness(path_array):
        return 1.0 / max(1.0, tour_length(path_array))

    def levy_flight(beta):
        u = np.random.normal(0, 1)
        v = np.random.normal(0, 1)
        return u / max(1e-9, abs(v) ** (1 / beta))

    def imoa(current_iter, max_iter, low=0.2, high=1.0):
        return low + (high - low) / (1 + math.exp(-10 * (current_iter - max_iter / 2) / max_iter))

    def dynamic_weight(current_iter, max_iter):
        return 0.2 * math.cos((2 / math.pi) * math.sin(math.sqrt(max(1, current_iter) / max_iter)))

    pop_size = min(18, max(10, n_cities // 14))
    max_iter = min(60, max(24, n_cities // 4))
    population = [repair_path(np.random.permutation(n_cities)) for _ in range(pop_size)]

    best_solution = min(population, key=tour_length).copy()
    best_fitness = calculate_fitness(best_solution)

    for iteration in range(max_iter):
        current_imoa = imoa(iteration, max_iter)
        omega = dynamic_weight(iteration, max_iter)

        beta1 = 1 + 0.75 * math.sin((math.pi / 2) * (iteration / max_iter) ** 2)
        beta2 = 2 + 0.75 * math.cos((math.pi / 2) * (iteration / max_iter) ** 2 + math.pi / 2)

        new_best_solution = repair_path(best_solution.copy())
        r = np.random.random()
        for j in range(n_cities):
            beta = beta1 if r > iteration / max_iter else beta2
            if np.random.random() < 0.08:
                levy_step = levy_flight(beta)
                swap_idx = (j + int(abs(levy_step) * n_cities)) % n_cities
                new_best_solution[j], new_best_solution[swap_idx] = (
                    new_best_solution[swap_idx],
                    new_best_solution[j],
                )
        new_best_solution = repair_path(new_best_solution)
        new_fitness = calculate_fitness(new_best_solution)
        if new_fitness > best_fitness:
            best_fitness = new_fitness
            best_solution = new_best_solution.copy()

        for i in range(pop_size):
            r1 = np.random.random()
            current = repair_path(population[i].copy())

            if r1 > current_imoa:
                r2 = np.random.random()
                for j in range(n_cities):
                    if r2 < 0.5:
                        if np.random.random() < 0.22:
                            swap_idx = (j + np.random.randint(1, n_cities)) % n_cities
                            current[j], current[swap_idx] = current[swap_idx], current[j]
                    else:
                        if np.random.random() < 0.18:
                            idx1 = np.random.randint(0, n_cities)
                            idx2 = np.random.randint(0, n_cities)
                            current[idx1], current[idx2] = current[idx2], current[idx1]
                if np.random.random() < max(0.0, omega):
                    population[i] = repair_path(current)
            else:
                r3 = np.random.random()
                for j in range(n_cities - 3):
                    if r3 < 0.5:
                        if np.random.random() < 0.14:
                            a = current[j]
                            b = current[j + 1]
                            c = current[j + 2]
                            d = current[j + 3]
                            if dist_matrix[a][b] + dist_matrix[c][d] > dist_matrix[a][c] + dist_matrix[b][d]:
                                current[j + 1], current[j + 2] = current[j + 2], current[j + 1]
                    else:
                        if np.random.random() < 0.20:
                            start = np.random.randint(0, n_cities)
                            length = np.random.randint(2, min(5, n_cities) + 1)
                            for k in range(length):
                                idx = (start + k) % n_cities
                                city = best_solution[idx]
                                pos = int(np.where(current == city)[0][0])
                                current[pos], current[idx] = current[idx], current[pos]
                if np.random.random() < max(0.0, 1 - omega):
                    population[i] = repair_path(current)

            population[i] = repair_path(population[i])
            current_fitness = calculate_fitness(population[i])
            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_solution = population[i].copy()

    return repair_path(best_solution).tolist()
