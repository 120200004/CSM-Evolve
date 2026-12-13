def solve_tsp(distances):
    """
    Hybrid multi-start TSP solver using nearest-neighbor, farthest-insertion,
    and aggressive 2-opt with don't-look bits and random restarts.
    """
    import random
    import math

    n = len(distances)
    if n <= 1:
        return list(range(n))
    if n == 2:
        return [0, 1]

    def tour_length(tour):
        total = 0
        for i in range(n):
            total += distances[tour[i]][tour[(i + 1) % n]]
        return total

    def nearest_neighbor(start):
        tour = [start]
        unvisited = set(range(n))
        unvisited.remove(start)
        current = start
        while unvisited:
            next_city = min(unvisited, key=lambda c: distances[current][c])
            tour.append(next_city)
            unvisited.remove(next_city)
            current = next_city
        return tour

    def farthest_insertion():
        start = random.randrange(n)
        tour = [start]
        unvisited = set(range(n))
        unvisited.remove(start)

        while unvisited:
            farthest_city = None
            max_dist = -1
            for city in unvisited:
                min_dist_to_tour = min(distances[city][t] for t in tour)
                if min_dist_to_tour > max_dist:
                    max_dist = min_dist_to_tour
                    farthest_city = city

            best_pos = 0
            best_increase = float('inf')
            m = len(tour)
            for i in range(m):
                a = tour[i]
                b = tour[(i + 1) % m]
                increase = distances[a][farthest_city] + distances[farthest_city][b] - distances[a][b]
                if increase < best_increase:
                    best_increase = increase
                    best_pos = i + 1
            tour.insert(best_pos, farthest_city)
            unvisited.remove(farthest_city)
        return tour

    def two_opt(tour, max_passes=100):
        improved = True
        passes = 0
        n_local = len(tour)
        dont_look = [False] * n_local

        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(n_local):
                if dont_look[i]:
                    continue
                i_improved = False
                for j in range(i + 2, n_local):
                    if j == n_local - 1 and i == 0:
                        continue
                    a, b = tour[i], tour[(i + 1) % n_local]
                    c, d = tour[j], tour[(j + 1) % n_local]
                    delta = (distances[a][c] + distances[b][d] -
                             distances[a][b] - distances[c][d])
                    if delta < -1e-12:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
                        i_improved = True
                        dont_look[(i - 1) % n_local] = False
                        dont_look[(j + 1) % n_local] = False
                if not i_improved:
                    dont_look[i] = True
                else:
                    dont_look[i] = False
            if improved:
                dont_look = [False] * n_local
        return tour

    def double_bridge(tour):
        """Random 4-opt perturbation"""
        n_local = len(tour)
        if n_local < 8:
            return tour
        # Pick 4 random cut points
        cuts = sorted(random.sample(range(1, n_local), 4))
        a, b, c, d = cuts
        # Reorder segments: [0:a] + [c:d] + [b:c] + [a:b] + [d:]
        new_tour = tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]
        return new_tour

    best_tour = None
    best_len = float('inf')

    # Deterministic starts
    starts = set()
    starts.add(0)
    starts.add(n // 2)
    starts.add(n - 1)

    # Add random starts
    num_starts = min(30, max(10, n // 5))
    while len(starts) < num_starts:
        starts.add(random.randrange(n))

    # Phase 1: Construction + 2-opt
    for start in starts:
        # Nearest neighbor
        tour = nearest_neighbor(start)
        tour = two_opt(tour, max_passes=50)
        length = tour_length(tour)
        if length < best_len:
            best_len = length
            best_tour = tour[:]

        # Farthest insertion
        tour = farthest_insertion()
        tour = two_opt(tour, max_passes=50)
        length = tour_length(tour)
        if length < best_len:
            best_len = length
            best_tour = tour[:]

    # Phase 2: Perturbation + 2-opt refinement
    if best_tour is not None:
        for _ in range(15):
            perturbed = best_tour[:]
            # Random perturbation
            if random.random() < 0.7:
                # Double bridge
                perturbed = double_bridge(perturbed)
            else:
                # Random segment reversal
                i = random.randrange(n)
                j = random.randrange(n)
                if i > j:
                    i, j = j, i
                if j - i > 1:
                    perturbed[i:j] = reversed(perturbed[i:j])
            
            perturbed = two_opt(perturbed, max_passes=40)
            length = tour_length(perturbed)
            if length < best_len:
                best_len = length
                best_tour = perturbed[:]

    return best_tour