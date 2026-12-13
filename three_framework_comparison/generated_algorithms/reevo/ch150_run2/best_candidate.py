import numpy as np
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

def heuristics_v2(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    if n < 3:
        return 1.0 / (distance_matrix + 1e-9)
    
    inv = 1.0 / (distance_matrix + 1e-9)
    np.fill_diagonal(inv, 0.0)
    
    # 1. Mutual k-NN sparsification with k = sqrt(n) (min 3, max n-1)
    k = max(3, int(np.ceil(np.sqrt(n))))
    k = min(k, n - 1)
    sparse = np.zeros_like(inv)
    for i in range(n):
        order_i = np.argsort(distance_matrix[i])
        neighbors_i = order_i[1:k+1]
        for j in neighbors_i:
            order_j = np.argsort(distance_matrix[j])
            if i in order_j[1:k+1]:
                sparse[i, j] = inv[i, j]
                sparse[j, i] = inv[j, i]
    
    # 2. MST edges strong boost (factor 4.0)
    mst = minimum_spanning_tree(distance_matrix).toarray()
    mst_edges = (mst > 0).astype(float)
    sparse = sparse * (1.0 + 3.0 * mst_edges)
    
    # 3. Fewer greedy starts (2) with very deep 2-opt (150 passes, early stop)
    num_starts = min(2, n)
    start_nodes = np.linspace(0, n-1, num_starts, dtype=int)
    for start in start_nodes:
        visited = np.zeros(n, dtype=bool)
        tour = [int(start)]
        visited[int(start)] = True
        current = int(start)
        for _ in range(n-1):
            dists = distance_matrix[current].copy()
            dists[visited] = np.inf
            nxt = np.argmin(dists)
            tour.append(int(nxt))
            visited[nxt] = True
            current = int(nxt)
        # 2-opt local search (bounded: 150 passes, scan all pairs)
        for _ in range(150):
            improved = False
            for i in range(n-1):
                for j in range(i+2, n):
                    a, b = tour[i], tour[(i+1)%n]
                    c, d = tour[j], tour[(j+1)%n]
                    old = distance_matrix[a,b] + distance_matrix[c,d]
                    new = distance_matrix[a,c] + distance_matrix[b,d]
                    if new < old - 1e-9:
                        tour[i+1:j+1] = reversed(tour[i+1:j+1])
                        improved = True
            if not improved:
                break
        # mark tour edges with very strong boost (6.0)
        for i in range(n):
            a = tour[i]
            b = tour[(i+1)%n]
            sparse[a,b] *= 6.0
            sparse[b,a] *= 6.0
    
    # 4. Local-average threshold with moderate factor (0.2) and boost 3.0
    mean_k = np.zeros(n)
    for i in range(n):
        order = np.argsort(distance_matrix[i])
        neighbors = order[1:k+1]
        mean_k[i] = np.mean(distance_matrix[i, neighbors])
    for i in range(n):
        for j in range(i+1, n):
            if distance_matrix[i,j] < 0.2 * min(mean_k[i], mean_k[j]):
                sparse[i,j] *= 3.0
                sparse[j,i] *= 3.0
    
    # 5. Scale boost by instance size: larger n → slightly higher boost
    size_factor = 1.0 + 0.2 * np.log(n)
    sparse *= size_factor
    
    # 6. Normalize rows
    row_max = sparse.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    sparse = sparse / row_max
    
    # 7. Sparsify: keep top 6 per row (slightly more than before to retain diversity)
    for i in range(n):
        row = sparse[i].copy()
        if np.count_nonzero(row) > 6:
            threshold = np.sort(row[row > 0])[-6] if np.count_nonzero(row) >= 6 else 0
            row[row < threshold] = 0.0
            sparse[i] = row
    
    np.fill_diagonal(sparse, 0.0)
    return sparse
