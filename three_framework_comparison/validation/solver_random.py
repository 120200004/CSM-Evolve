import numpy as np


def solve_tsp(distances, iterations):
    best = np.arange(len(distances))
    best_length = float("inf")
    completed = 0
    for _ in range(iterations):
        candidate = np.random.permutation(len(distances))
        length = sum(distances[candidate[i], candidate[(i + 1) % len(candidate)]]
                     for i in range(len(candidate)))
        if length < best_length:
            best = candidate
            best_length = length
        completed += 1
    return best, completed
