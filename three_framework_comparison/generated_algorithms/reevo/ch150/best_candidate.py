import numpy as np
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

def heuristics_v2(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    if n < 3:
        return 1.0 / (distance_matrix + 1e-9)

    # Normalize distances to [0,1]
    max_dist = distance_matrix.max()
    if max_dist > 0:
        D = distance_matrix / max_dist
    else:
        D = distance_matrix.copy()
    np.fill_diagonal(D, 0)

    # Inverse distance (closeness)
    inv = 1.0 / (D + 1e-9)
    np.fill_diagonal(inv, 0.0)

    # Adaptive kNN sparsification: keep top k nearest per node (moderate k)
    k = max(4, min(int(np.ceil(np.log2(n) * 1.8)), n - 1))
    sparse = np.zeros_like(inv)
    for i in range(n):
        order = np.argsort(D[i])
        neighbors = order[1:k+1]
        sparse[i, neighbors] = inv[i, neighbors]
        sparse[neighbors, i] = inv[neighbors, i]

    # Edge frequency from diverse 2-opt tours (more tours, focused)
    edge_count = np.zeros((n, n))
    num_tours = min(15, max(6, n // 4))  # slightly more tours for diversity
    rng = np.random.default_rng(42)
    starts = rng.choice(n, size=num_tours, replace=False)

    for start in starts:
        # Greedy nearest neighbor from random start
        visited = [start]
        current = start
        for _ in range(n - 1):
            dists = D[current].copy()
            dists[visited] = np.inf
            nxt = np.argmin(dists)
            visited.append(nxt)
            current = nxt
        visited.append(start)
        tour = np.array(visited)

        # Bounded 2-opt: 4 passes, full neighborhood scan (bounded by n)
        for _ in range(4):
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if j - i == 1:
                        continue
                    a, b = tour[i - 1], tour[i]
                    c, d = tour[j], tour[(j + 1) % n]
                    delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                    if delta < -1e-9:
                        tour[i:j + 1] = tour[i:j + 1][::-1]
                        improved = True
            if not improved:
                break

        # Record edges in improved tour
        for idx in range(n):
            u = tour[idx]
            v = tour[(idx + 1) % n]
            edge_count[u, v] += 1
            edge_count[v, u] += 1

    # Normalize edge frequency and emphasize high-frequency edges (strong power)
    if edge_count.max() > 0:
        edge_freq = (edge_count / edge_count.max()) ** 8.0  # even stronger emphasis
    else:
        edge_freq = np.zeros_like(edge_count)

    # Combine: inverse * (1 + 20.0*edge_freq) * sparsity mask
    combined = inv * (1.0 + 20.0 * edge_freq)

    # Mask: keep edges in kNN OR used in greedy tours
    mask = (sparse > 0) | (edge_freq > 0)
    combined = combined * mask

    # Add small exploration baseline on masked edges
    combined = combined + 0.02 * inv * mask

    # Row normalization to max 1 (preserve relative differences)
    row_max = combined.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    combined = combined / row_max

    np.fill_diagonal(combined, 0.0)

    return combined
