def solve_tsp(dist_matrix):
    """
    Enhanced hybrid simulated annealing for TSP with 2-opt, Or-opt, double-bridge,
    and 3-opt moves, adaptive cooling, kick perturbations, and multi-restart strategy.
    """
    import math
    import random

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    # Precompute distance matrix as list of lists for faster access
    dist = [list(row) for row in dist_matrix]

    def tour_length(path):
        """Compute total tour length including closing edge."""
        total = 0
        for i in range(n):
            total += dist[path[i]][path[(i + 1) % n]]
        return total

    def two_opt_improve(path, max_passes=5):
        """Apply 2-opt local search with limited passes."""
        improved = True
        passes = 0
        best = path[:]
        best_len = tour_length(best)
        
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if j - i == 1:
                        continue
                    a, b = best[i - 1], best[i]
                    c, d = best[j], best[(j + 1) % n]
                    old_len = dist[a][b] + dist[c][d]
                    new_len = dist[a][c] + dist[b][d]
                    if new_len < old_len:
                        best[i:j + 1] = reversed(best[i:j + 1])
                        best_len = best_len - old_len + new_len
                        improved = True
        return best, best_len

    def three_opt_improve(path, max_passes=2):
        """Apply 3-opt local search with limited passes."""
        best = path[:]
        best_len = tour_length(best)
        improved = True
        passes = 0
        
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(1, n - 2):
                for j in range(i + 1, n - 1):
                    for k in range(j + 1, n):
                        # Try all 4 possible reconnections (excluding original)
                        a, b = best[i - 1], best[i]
                        c, d = best[j - 1], best[j]
                        e, f = best[k - 1], best[k]
                        
                        # Original: a-b, c-d, e-f
                        old_len = dist[a][b] + dist[c][d] + dist[e][f]
                        
                        # Case 1: a-c, b-d, e-f (swap segments 1 and 2)
                        new_len1 = dist[a][c] + dist[b][d] + dist[e][f]
                        if new_len1 < old_len - 1e-9:
                            new_path = best[:i] + best[j-1:k-1] + best[i:j] + best[k-1:]
                            if len(new_path) == n:
                                new_len = tour_length(new_path)
                                if new_len < best_len:
                                    best = new_path
                                    best_len = new_len
                                    improved = True
                                    continue
                        
                        # Case 2: a-b, c-e, d-f (swap segments 2 and 3)
                        new_len2 = dist[a][b] + dist[c][e] + dist[d][f]
                        if new_len2 < old_len - 1e-9:
                            new_path = best[:j] + best[k-1:] + best[j-1:k-1]
                            if len(new_path) == n:
                                new_len = tour_length(new_path)
                                if new_len < best_len:
                                    best = new_path
                                    best_len = new_len
                                    improved = True
                                    continue
                        
                        # Case 3: a-d, c-b, e-f (reverse middle)
                        new_len3 = dist[a][d] + dist[c][b] + dist[e][f]
                        if new_len3 < old_len - 1e-9:
                            new_path = best[:i] + list(reversed(best[i:j])) + best[j:k] + best[k:]
                            if len(new_path) == n:
                                new_len = tour_length(new_path)
                                if new_len < best_len:
                                    best = new_path
                                    best_len = new_len
                                    improved = True
                                    continue
                        
                        # Case 4: a-e, d-c, b-f (full reversal)
                        new_len4 = dist[a][e] + dist[d][c] + dist[b][f]
                        if new_len4 < old_len - 1e-9:
                            new_path = best[:i] + list(reversed(best[i:j])) + list(reversed(best[j:k])) + best[k:]
                            if len(new_path) == n:
                                new_len = tour_length(new_path)
                                if new_len < best_len:
                                    best = new_path
                                    best_len = new_len
                                    improved = True
                                    continue
        return best, best_len

    def or_opt_improve(path, max_passes=2):
        """Apply Or-opt moves (relocate segments of length 1, 2, 3)."""
        best = path[:]
        best_len = tour_length(best)
        improved = True
        passes = 0
        
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for seg_len in [3, 2, 1]:
                for i in range(n):
                    seg_end = (i + seg_len - 1) % n
                    if i <= seg_end:
                        segment = best[i:seg_end + 1]
                        remaining = best[:i] + best[seg_end + 1:]
                    else:
                        segment = best[i:] + best[:seg_end + 1]
                        remaining = best[seg_end + 1:i]
                    
                    for pos in range(len(remaining) + 1):
                        if pos == i and len(segment) == len(best):
                            continue
                        new_path = remaining[:pos] + segment + remaining[pos:]
                        if len(new_path) != n:
                            continue
                        new_len = tour_length(new_path)
                        if new_len < best_len:
                            best = new_path
                            best_len = new_len
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
        return best, best_len

    def double_bridge(path):
        """Generate a double-bridge move for perturbation."""
        if n < 8:
            return path[:]
        cuts = sorted(random.sample(range(1, n - 1), 4))
        a, b, c, d = cuts
        new_path = path[:a] + path[c:d] + path[b:c] + path[a:b] + path[d:]
        if len(new_path) != n:
            return path[:]
        return new_path

    def kick(path, strength=3):
        """Apply random kicks (multiple 2-opt moves) for perturbation."""
        new_path = path[:]
        for _ in range(strength):
            i, j = sorted(random.sample(range(1, n), 2))
            if j - i < 2:
                continue
            new_path[i:j + 1] = reversed(new_path[i:j + 1])
        return new_path

    # Initial solution using nearest neighbor heuristic
    current = [0]
    unvisited = set(range(1, n))
    while unvisited:
        last = current[-1]
        next_city = min(unvisited, key=lambda x: dist[last][x])
        current.append(next_city)
        unvisited.remove(next_city)
    
    # Apply initial local search
    current, current_len = two_opt_improve(current, max_passes=5)
    current, current_len = three_opt_improve(current, max_passes=2)
    current, current_len = or_opt_improve(current, max_passes=2)
    
    best = current[:]
    best_len = current_len

    # Simulated annealing parameters
    initial_temp = max(100.0, best_len * 0.08)
    final_temp = 0.05
    alpha = 0.997
    max_iterations = 1000
    restart_threshold = 150
    no_improve_count = 0
    restart_count = 0

    temp = initial_temp
    iteration = 0

    while iteration < max_iterations and temp > final_temp:
        # Generate neighbor using different moves
        rand_val = random.random()
        if rand_val < 0.5:
            # 2-opt move
            i, j = sorted(random.sample(range(1, n), 2))
            if j - i < 2:
                continue
            new_path = current[:]
            new_path[i:j + 1] = reversed(new_path[i:j + 1])
        elif rand_val < 0.75:
            # Or-opt move (relocate single city)
            i = random.randint(0, n - 1)
            j = random.randint(0, n - 1)
            if i == j:
                continue
            new_path = current[:]
            city = new_path.pop(i)
            new_path.insert(j, city)
        elif rand_val < 0.9:
            # Double-bridge perturbation
            new_path = double_bridge(current)
        else:
            # Random 3-opt move
            i, j, k = sorted(random.sample(range(1, n), 3))
            if j - i < 2 or k - j < 2:
                continue
            new_path = current[:]
            # Randomly choose one of the 3-opt reconnections
            case = random.randint(0, 3)
            if case == 0:
                new_path = current[:i] + current[j:k] + current[i:j] + current[k:]
            elif case == 1:
                new_path = current[:j] + current[k:] + current[j:k]
            elif case == 2:
                new_path = current[:i] + list(reversed(current[i:j])) + current[j:k] + current[k:]
            else:
                new_path = current[:i] + list(reversed(current[i:j])) + list(reversed(current[j:k])) + current[k:]

        new_len = tour_length(new_path)
        delta = new_len - current_len

        if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-10)):
            current = new_path
            current_len = new_len
            if current_len < best_len:
                best = current[:]
                best_len = current_len
                no_improve_count = 0
            else:
                no_improve_count += 1
        else:
            no_improve_count += 1

        # Periodic local search intensification
        if iteration % 30 == 0:
            current, current_len = two_opt_improve(current, max_passes=3)
            current, current_len = three_opt_improve(current, max_passes=1)
            if current_len < best_len:
                best = current[:]
                best_len = current_len
                no_improve_count = 0

        # Restart mechanism with kick
        if no_improve_count >= restart_threshold:
            restart_count += 1
            if restart_count % 3 == 0:
                # Stronger perturbation from best
                current = kick(best, strength=5)
            else:
                current = double_bridge(best)
            current_len = tour_length(current)
            temp = initial_temp * (0.7 ** restart_count)
            no_improve_count = 0

        temp *= alpha
        iteration += 1

    # Final local search on best solution
    best, best_len = two_opt_improve(best, max_passes=5)
    best, best_len = three_opt_improve(best, max_passes=2)
    best, best_len = or_opt_improve(best, max_passes=2)

    return best