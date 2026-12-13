# EVOLVE-BLOCK-START
"""Anneal lattice-cell choices while keeping every hexagon disjoint."""
import math
import numpy as np


def run_packing():
    rng = np.random.default_rng(1216)
    root3 = math.sqrt(3.0)
    cells = [(q, r) for q in range(-2, 3) for r in range(-2, 3)
             if max(abs(q), abs(r), abs(q + r)) <= 2]
    lattice = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in cells]) * 1.001
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                         math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])

    def measure(indices, angle):
        centers = lattice[indices] - lattice[indices].mean(axis=0)
        theta = math.radians(angle)
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]])
        centers = centers @ rotation.T
        corners = np.array([(math.cos(theta + k * math.pi / 3),
                             math.sin(theta + k * math.pi / 3)) for k in range(6)])
        side = 2 * np.max((centers[:, None, :] + corners) @ normals.T) / root3 + 1e-5
        return float(side), centers

    chosen = rng.choice(len(lattice), size=12, replace=False)
    angle = 0
    current, _ = measure(chosen, angle)
    best = (current, chosen.copy(), angle)
    for step in range(2400):
        candidate = chosen.copy()
        candidate[int(rng.integers(12))] = int(rng.choice(np.setdiff1d(np.arange(len(lattice)), chosen)))
        candidate_angle = int((angle + rng.integers(-5, 6)) % 60)
        score, _ = measure(candidate, candidate_angle)
        temperature = max(0.003, 0.12 * (1 - step / 2400))
        if score < current or rng.random() < math.exp((current - score) / temperature):
            chosen, angle, current = candidate, candidate_angle, score
            if score < best[0]:
                best = (score, chosen.copy(), angle)
    side, centers = measure(best[1], best[2])
    return centers, np.ones(12), side, np.full(12, best[2])

def hexagon_packing_12():
    centers, side_lengths, outer_side, angles = run_packing()
    import numpy as np
    inner = np.column_stack((centers, angles)).astype(float)
    if inner.shape != (12, 3) or not np.allclose(side_lengths, 1.0):
        raise ValueError("Expected 12 unit hexagons")
    return inner, np.array([0.0, 0.0, 0.0]), float(outer_side)

# EVOLVE-BLOCK-END
