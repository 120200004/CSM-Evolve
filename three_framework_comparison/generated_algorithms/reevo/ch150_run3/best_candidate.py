import numpy as np
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

def heuristics_v2(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    if n < 3:
        return 1.0 / (distance_matrix + 1e-9)
    
    max_dist = distance_matrix.max()
    if max_dist == 0:
        max_dist = 1.0
    D = distance_matrix / max_dist
    
    inv = 1.0 / (D + 1e-9)
    np.fill_diagonal(inv, 0.0)
    
    # MST boost
    mst = minimum_spanning_tree(D).toarray()
    mst_edges = (mst > 0).astype(float)
    mst_boost = 1.0 + 2.0 * mst_edges
    
    # Multiple greedy starts with adaptive k and strong weighting
    num_starts = min(120, n * 2)  # more starts
    rng = np.random.default_rng(123)
    start_nodes = rng.choice(n, size=num_starts, replace=False)
    greedy_freq = np.zeros((n, n))
    
    # Adaptive k for nearest neighbor: 8-12 based on n
    k_nn = min(max(8, int(np.sqrt(n)) + 2), 12)
    k_nn = min(k_nn, n - 1)
    
    for start in start_nodes:
        # Greedy with adaptive k-nearest candidate pool
        visited = [start]
        current = start
        for _ in range(n - 1):
            # Get k nearest unvisited neighbors
            dists = D[current].copy()
            dists[visited] = np.inf
            order = np.argsort(dists)
            candidates = [j for j in order if j not in visited][:k_nn]
            if not candidates:
                # fallback to nearest unvisited
                candidates = [j for j in range(n) if j not in visited]
            if not candidates:
                break
            # pick best among candidates (nearest)
            best = min(candidates, key=lambda j: D[current, j])
            visited.append(best)
            current = best
        if len(visited) == n:
            visited.append(start)
        
        # Bounded 2-opt with limited passes and window
        if len(visited) == n + 1:
            tour = visited[:-1]
            improved = True
            passes = 0
            max_passes = 3  # slightly more passes
            window = min(30, n)  # slightly larger window
            while improved and passes < max_passes:
                improved = False
                passes += 1
                for i in range(n - 1):
                    for j in range(i + 1, min(i + window, n - 1)):
                        a, b = tour[i], tour[i + 1]
                        c, d = tour[j], tour[(j + 1) % n]
                        old_len = D[a, b] + D[c, d]
                        new_len = D[a, c] + D[b, d]
                        if new_len < old_len - 1e-12:
                            tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                            improved = True
                if not improved:
                    break
            for i in range(n):
                u = tour[i]
                v = tour[(i + 1) % n]
                greedy_freq[u, v] += 1
                greedy_freq[v, u] += 1
    
    greedy_freq = greedy_freq / num_starts
    
    # Adaptive k-nearest neighbors for sparsification
    k = min(max(8, int(np.sqrt(n)) + 2), n - 1)
    k = min(k, 12)
    knn_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        order = np.argsort(D[i])
        order = order[order != i][:k]
        knn_mask[i, order] = True
        knn_mask[order, i] = True
    
    # Combine signals: stronger greedy weight, plus degree-based boost
    # Add a factor for edges that appear in many greedy tours (frequency^2)
    freq_boost = greedy_freq ** 2
    combined = inv * (mst_boost + 3.0 * greedy_freq + 1.5 * freq_boost)
    
    # Apply mask
    sparsified = combined * knn_mask
    
    # Degree balancing: ensure at least 2 edges per node, but also add top-3 nearest if degree low
    min_degree = min(2, n - 1)
    for i in range(n):
        degree = np.sum(sparsified[i] > 0)
        if degree < min_degree:
            missing = np.where((sparsified[i] == 0) & (np.arange(n) != i))[0]
            if len(missing) > 0:
                missing_sorted = missing[np.argsort(D[i, missing])]
                for j in missing_sorted[:min_degree - degree]:
                    sparsified[i, j] = combined[i, j]
                    sparsified[j, i] = combined[j, i]
    
    # Additional: ensure each node has at least 3 edges if n > 3 (helps connectivity)
    if n > 3:
        min_degree_extra = min(3, n - 1)
        for i in range(n):
            degree = np.sum(sparsified[i] > 0)
            if degree < min_degree_extra:
                missing = np.where((sparsified[i] == 0) & (np.arange(n) != i))[0]
                if len(missing) > 0:
                    missing_sorted = missing[np.argsort(D[i, missing])]
                    for j in missing_sorted[:min_degree_extra - degree]:
                        sparsified[i, j] = combined[i, j]
                        sparsified[j, i] = combined[j, i]
    
    np.fill_diagonal(sparsified, 0.0)
    
    # Fallback
    for i in range(n):
        if np.sum(sparsified[i]) == 0:
            sparsified[i] = inv[i]
            sparsified[i, i] = 0.0
    
    # Normalize rows to sum to 1
    row_sums = sparsified.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    sparsified = sparsified / row_sums
    
    return sparsified
