def solve_tsp(dist_matrix):
    """
    Multi-start 2-opt with nearest-neighbor construction, double-bridge perturbation,
    adaptive restart, and enhanced edge-exchange refinement with time-bounded search.
    """
    import random
    import numpy as np
    import time

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    # Precompute distances as numpy array for fast access
    dist = np.array(dist_matrix, dtype=np.float64)
    
    # Time budget management
    start_time = time.time()
    time_limit = 590  # seconds

    def tour_length(tour):
        """Compute total tour length including closing edge."""
        if len(tour) < 2:
            return 0.0
        total = 0.0
        for i in range(len(tour)):
            total += dist[tour[i]][tour[(i + 1) % len(tour)]]
        return total

    def greedy_nearest_neighbor(start):
        """Construct a tour using greedy nearest-neighbor from given start."""
        tour = [start]
        unvisited = set(range(n))
        unvisited.remove(start)
        current = start
        while unvisited:
            best_next = None
            best_d = float('inf')
            for city in unvisited:
                d = dist[current][city]
                if d < best_d:
                    best_d = d
                    best_next = city
            tour.append(best_next)
            unvisited.remove(best_next)
            current = best_next
        return tour

    def two_opt_improve(tour, max_passes=100):
        """Apply 2-opt local search with bounded passes and early termination."""
        improved = True
        passes = 0
        best = tour[:]
        best_len = tour_length(best)
        
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if j == i + 1:
                        continue
                    a, b = best[i - 1], best[i]
                    c, d = best[j], best[(j + 1) % n]
                    old_len = dist[a][b] + dist[c][d]
                    new_len = dist[a][c] + dist[b][d]
                    if new_len < old_len:
                        best[i:j + 1] = reversed(best[i:j + 1])
                        best_len = best_len - old_len + new_len
                        improved = True
                        if time.time() - start_time > time_limit:
                            return best, best_len
                if time.time() - start_time > time_limit:
                    return best, best_len
        return best, best_len

    def double_bridge(tour):
        """Apply double-bridge perturbation for diversification."""
        if n < 8:
            return tour[:]
        points = sorted(random.sample(range(1, n), 4))
        p1, p2, p3, p4 = points
        new_tour = (tour[:p1] + tour[p3:p4] + tour[p2:p3] + 
                    tour[p1:p2] + tour[p4:])
        return new_tour

    def or_opt_improve(tour, max_segment=3):
        """Apply Or-opt moves: relocate segments of length 1-3."""
        best = tour[:]
        best_len = tour_length(best)
        improved = True
        
        while improved:
            improved = False
            for seg_len in range(1, max_segment + 1):
                for i in range(n):
                    if time.time() - start_time > time_limit:
                        return best, best_len
                    # Extract segment
                    seg = [best[(i + k) % n] for k in range(seg_len)]
                    remaining = [x for x in best if x not in seg]
                    
                    # Try inserting segment at each position
                    for pos in range(len(remaining) + 1):
                        new_tour = remaining[:pos] + seg + remaining[pos:]
                        new_len = tour_length(new_tour)
                        if new_len < best_len:
                            best = new_tour
                            best_len = new_len
                            improved = True
        return best, best_len

    # Main algorithm with multi-start and adaptive restart
    best_tour = None
    best_len = float('inf')
    
    # Number of restarts based on problem size and time
    num_starts = min(30, max(8, n // 8))
    
    # Track improvement for adaptive restart
    no_improve_count = 0
    
    for start_idx in range(num_starts):
        if time.time() - start_time > time_limit:
            break
            
        # Generate initial tour with diversification
        if start_idx == 0:
            tour = greedy_nearest_neighbor(0)
        elif start_idx == 1:
            tour = greedy_nearest_neighbor(random.randint(0, n - 1))
        elif start_idx == 2:
            # Greedy from farthest city
            farthest = max(range(n), key=lambda x: dist[0][x])
            tour = greedy_nearest_neighbor(farthest)
        else:
            # Random tour with some greedy bias
            tour = list(range(n))
            random.shuffle(tour)
            # Apply partial greedy improvement
            for _ in range(min(3, n // 20)):
                i = random.randint(0, n - 1)
                j = random.randint(0, n - 1)
                if i != j:
                    tour[i], tour[j] = tour[j], tour[i]
        
        # Apply 2-opt improvement
        tour, tour_len = two_opt_improve(tour, max_passes=50)
        
        # Apply Or-opt refinement
        tour, tour_len = or_opt_improve(tour, max_segment=3)
        
        # Try perturbation and re-optimization
        for _ in range(5):
            if time.time() - start_time > time_limit:
                break
            perturbed = double_bridge(tour)
            improved_tour, improved_len = two_opt_improve(perturbed, max_passes=30)
            improved_tour, improved_len = or_opt_improve(improved_tour, max_segment=2)
            if improved_len < tour_len:
                tour, tour_len = improved_tour, improved_len
                no_improve_count = 0
            else:
                no_improve_count += 1
        
        # Update best solution
        if tour_len < best_len:
            best_tour = tour[:]
            best_len = tour_len
        
        # Adaptive restart: if no improvement for several starts, use more aggressive perturbation
        if no_improve_count > 3 and start_idx < num_starts - 1:
            # Generate a completely random tour for next iteration
            tour = list(range(n))
            random.shuffle(tour)
            tour, tour_len = two_opt_improve(tour, max_passes=20)
            if tour_len < best_len:
                best_tour = tour[:]
                best_len = tour_len
            no_improve_count = 0
    
    # Final intensive refinement on best tour
    if best_tour is not None and time.time() - start_time < time_limit:
        best_tour, best_len = two_opt_improve(best_tour, max_passes=100)
        best_tour, best_len = or_opt_improve(best_tour, max_segment=3)
    
    # Final verification
    final_len = tour_length(best_tour)
    if final_len != best_len:
        best_len = final_len
    
    return best_tour