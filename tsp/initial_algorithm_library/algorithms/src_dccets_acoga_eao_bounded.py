import random


def solve_tsp(dist_matrix):
    """
    Bounded TSP solver based on the DC-CETS, ACO-GA, and EAO fusion idea.
    """
    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def tour_length(path):
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    def repair(path):
        seen = set()
        cleaned = []
        for city in path:
            if isinstance(city, int) and 0 <= city < n and city not in seen:
                cleaned.append(city)
                seen.add(city)
        for city in range(n):
            if city not in seen:
                cleaned.append(city)
        return cleaned[:n]

    def nearest_neighbor(start):
        remaining = set(range(n))
        path = [start]
        remaining.remove(start)
        while remaining:
            last = path[-1]
            nxt = min(remaining, key=lambda city: dist_matrix[last][city])
            path.append(nxt)
            remaining.remove(nxt)
        return path

    def bounded_two_opt(path, passes=1, window=10):
        best = path[:]
        best_cost = tour_length(best)
        for _ in range(max(1, passes)):
            improved = False
            for i in range(1, n - 2):
                upper = min(n, i + window)
                for j in range(i + 1, upper):
                    candidate = best[:]
                    candidate[i : j + 1] = reversed(candidate[i : j + 1])
                    candidate_cost = tour_length(candidate)
                    if candidate_cost < best_cost:
                        best = candidate
                        best_cost = candidate_cost
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return best

    def order_crossover(parent1, parent2):
        left, right = sorted(random.sample(range(n), 2))
        child = [-1] * n
        child[left : right + 1] = parent1[left : right + 1]
        pointer = 0
        for idx in range(n):
            if child[idx] != -1:
                continue
            while parent2[pointer] in child:
                pointer += 1
            child[idx] = parent2[pointer]
        return repair(child)

    def mild_shuffle(path):
        candidate = path[:]
        i, j = sorted(random.sample(range(n), 2))
        candidate[i], candidate[j] = candidate[j], candidate[i]
        if random.random() < 0.4 and j - i > 2:
            candidate[i : j + 1] = reversed(candidate[i : j + 1])
        return repair(candidate)

    def attention_score(path):
        base = tour_length(path)
        edge_variation = 0.0
        for i in range(n):
            a = path[i]
            b = path[(i + 1) % n]
            c = path[(i + 2) % n]
            edge_variation += abs(dist_matrix[a][b] - dist_matrix[b][c])
        return (1.0 / max(1.0, base)) + 0.02 * (edge_variation / max(1, n))

    seeds = []
    for start in range(min(6, n)):
        seeds.append(nearest_neighbor(start))
    while len(seeds) < max(8, min(14, n // 16 + 8)):
        seeds.append(mild_shuffle(nearest_neighbor(random.randrange(n))))

    population_size = len(seeds)
    line_a = [bounded_two_opt(path, passes=1) for path in seeds]
    line_b = [path[:] for path in seeds]
    line_c = [path[:] for path in seeds]

    best_path = min(line_a + line_b + line_c, key=tour_length)
    best_cost = tour_length(best_path)

    max_iterations = min(18, max(8, n // 16))
    for _ in range(max_iterations):
        for idx in range(population_size):
            if random.random() < 0.6:
                line_a[idx] = bounded_two_opt(line_a[idx], passes=1)

        ranked_b = sorted(line_b, key=tour_length)
        elites_b = ranked_b[: max(2, population_size // 3)]
        new_line_b = []
        while len(new_line_b) < population_size:
            parent1 = random.choice(elites_b)
            parent2 = random.choice(ranked_b)
            child = order_crossover(parent1, parent2)
            if random.random() < 0.5:
                child = mild_shuffle(child)
            child = bounded_two_opt(child, passes=1)
            new_line_b.append(child)
        line_b = new_line_b

        ranked_c = sorted(line_c, key=attention_score, reverse=True)
        elites_c = ranked_c[: max(2, population_size // 2)]
        new_line_c = elites_c[:]
        while len(new_line_c) < population_size:
            parent1 = random.choice(elites_c)
            parent2 = random.choice(line_a)
            child = order_crossover(parent1, parent2)
            if random.random() < 0.35:
                child = mild_shuffle(child)
            new_line_c.append(child)
        line_c = new_line_c[:population_size]

        merged = line_a + line_b + line_c
        candidate = min(merged, key=tour_length)
        candidate_cost = tour_length(candidate)
        if candidate_cost < best_cost:
            best_path = candidate[:]
            best_cost = candidate_cost

        if random.random() < 0.4:
            worst_idx = max(range(population_size), key=lambda idx: tour_length(line_b[idx]))
            restart = nearest_neighbor(random.randrange(n))
            line_b[worst_idx] = mild_shuffle(restart)

    return repair(best_path)
