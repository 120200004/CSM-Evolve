# EVOLVE-BLOCK-START
"""Anneal an eleven-hexagon lattice patch; adapted from attachment f82df1c1-a552-4017-b694-84d164cd7591."""
import itertools
import math
import random
import numpy as np


def run_packing():
    rng = random.Random(11)
    root3 = math.sqrt(3)
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3), math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(3)])
    vertices = np.array([(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)])
    core = [(q, r) for q in range(-1, 2) for r in range(-1, 2) if max(abs(q), abs(r), abs(q + r)) <= 1]
    ring = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if max(abs(q), abs(r), abs(q + r)) == 2]

    def outer(centers):
        return 2 * np.max((centers[:, None, :] + vertices) @ np.vstack((normals, -normals)).T) / root3 + 1e-5

    def valid(centers):
        for i in range(11):
            for j in range(i):
                if np.max(np.abs((centers[i] - centers[j]) @ normals.T)) < root3 + 1e-5:
                    return False
        return True

    current, current_side = None, math.inf
    for subset in itertools.combinations(ring, 4):
        points = core + list(subset)
        candidate = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in points]) * 1.03
        candidate -= candidate.mean(axis=0)
        score = outer(candidate)
        if score < current_side:
            current, current_side = candidate, score
    best, best_side = current.copy(), current_side
    temperature = 0.03
    for iteration in range(100):
        candidate = current.copy()
        index = rng.randrange(11)
        step = 0.025 * (1 - iteration / 1700)
        candidate[index] += [rng.uniform(-step, step), rng.uniform(-step, step)]
        candidate -= candidate.mean(axis=0)
        if not valid(candidate):
            continue
        score = outer(candidate)
        delta = score - current_side
        if delta < 0 or rng.random() < math.exp(-delta / max(temperature, 1e-9)):
            current, current_side = candidate, score
            if score < best_side:
                best, best_side = candidate.copy(), score
        temperature *= 0.996
    return best, np.ones(11), float(best_side), np.zeros(11)

def hexagon_packing_11():
    centers, side_lengths, outer_side, angles = run_packing()
    import numpy as np
    inner = np.column_stack((centers, angles)).astype(float)
    if inner.shape != (11, 3) or not np.allclose(side_lengths, 1.0):
        raise ValueError("Expected 11 unit hexagons")
    return inner, np.array([0.0, 0.0, 0.0]), float(outer_side)

# EVOLVE-BLOCK-END
