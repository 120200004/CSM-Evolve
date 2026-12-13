"""Evaluate one ReEvo edge heuristic in the fixed, adapted TSP ACO solver."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
from numba import njit


@njit
def run_aco(distances, heuristic, seed, iterations):
    np.random.seed(seed)
    n = distances.shape[0]
    ants = 30
    pheromone = np.ones((n, n), dtype=np.float64)
    best_tour = np.arange(n, dtype=np.int64)
    best_cost = np.iinfo(np.int64).max
    for _ in range(iterations):
        paths = np.empty((ants, n), dtype=np.int64)
        costs = np.zeros(ants, dtype=np.int64)
        for ant in range(ants):
            visited = np.zeros(n, dtype=np.uint8)
            start = np.random.randint(n)
            paths[ant, 0] = start
            visited[start] = 1
            previous = start
            for step in range(1, n):
                total_weight = 0.0
                for city in range(n):
                    if visited[city] == 0:
                        total_weight += pheromone[previous, city] * heuristic[previous, city]
                threshold = np.random.random() * total_weight
                next_city = -1
                for city in range(n):
                    if visited[city] == 0:
                        threshold -= pheromone[previous, city] * heuristic[previous, city]
                        if threshold <= 0:
                            next_city = city
                            break
                if next_city < 0:
                    for city in range(n - 1, -1, -1):
                        if visited[city] == 0:
                            next_city = city
                            break
                paths[ant, step] = next_city
                visited[next_city] = 1
                costs[ant] += distances[previous, next_city]
                previous = next_city
            costs[ant] += distances[previous, start]
            if costs[ant] < best_cost:
                best_cost = costs[ant]
                best_tour[:] = paths[ant]
        pheromone *= 0.9
        for ant in range(ants):
            if costs[ant] <= 0:
                raise ValueError("ACO encountered a nonpositive tour cost")
            deposit = 1.0 / costs[ant]
            for step in range(n):
                src = paths[ant, step - 1]
                dst = paths[ant, step]
                pheromone[src, dst] += deposit
                pheromone[dst, src] += deposit
    return best_tour


def main():
    candidate_path = Path(sys.argv[1])
    seed = int(sys.argv[2])
    random.seed(seed)
    np.random.seed(seed)
    distances = np.load("distances.npy")
    spec = importlib.util.spec_from_file_location("reevo_candidate", candidate_path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load ReEvo candidate")
    module = importlib.util.module_from_spec(spec)
    module.np = np
    spec.loader.exec_module(module)
    names = ("heuristics", "heuristics_v1", "heuristics_v2", "heuristics_v3")
    function = next((getattr(module, name) for name in names if callable(getattr(module, name, None))), None)
    if function is None:
        raise ValueError("ReEvo candidate has no heuristics function")
    candidate_distances = distances.astype(np.float64)
    np.fill_diagonal(candidate_distances, 1.0)
    heuristic = np.asarray(function(candidate_distances.copy()), dtype=np.float64)
    if heuristic.shape != distances.shape:
        raise ValueError("ReEvo heuristic returned the wrong matrix shape")
    if not np.isfinite(heuristic).all():
        raise ValueError("ReEvo heuristic returned a nonfinite value")
    heuristic = np.maximum(heuristic, 1e-9)
    np.fill_diagonal(heuristic, 1e-9)
    tour = run_aco(distances, heuristic, seed, 1000)
    print(json.dumps({"tour": tour.tolist(), "completed_outer_iterations": 1000}))


if __name__ == "__main__":
    main()
