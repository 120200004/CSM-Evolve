# EVOLVE-BLOCK-START
"""Select a compact twelve-cell patch from a triangular hexagon lattice."""
import itertools
import math
import numpy as np


def run_packing():
    root3 = math.sqrt(3.0)
    core = [(q, r) for q in range(-1, 2) for r in range(-1, 2)
            if max(abs(q), abs(r), abs(q + r)) <= 1]
    ring = [(q, r) for q in range(-2, 3) for r in range(-2, 3)
            if max(abs(q), abs(r), abs(q + r)) == 2]
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                         math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])
    best_side = math.inf
    best = None
    for subset in itertools.combinations(ring, 5):
        points = core + list(subset)
        centers = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in points]) * 1.001
        centers -= centers.mean(axis=0)
        for angle in range(0, 60, 10):
            theta = math.radians(angle)
            rotation = np.array([[math.cos(theta), -math.sin(theta)],
                                 [math.sin(theta), math.cos(theta)]])
            rotated = centers @ rotation.T
            vertices = rotated[:, None, :] + np.array([
                (math.cos(theta + k * math.pi / 3), math.sin(theta + k * math.pi / 3))
                for k in range(6)])[None, :, :]
            side = 2 * np.max(vertices @ normals.T) / root3 + 1e-5
            if side < best_side:
                best_side, best = float(side), (rotated.copy(), angle)
    return best[0], np.ones(12), best_side, np.full(12, best[1])

def hexagon_packing_12():
    centers, side_lengths, outer_side, angles = run_packing()
    import numpy as np
    inner = np.column_stack((centers, angles)).astype(float)
    if inner.shape != (12, 3) or not np.allclose(side_lengths, 1.0):
        raise ValueError("Expected 12 unit hexagons")
    return inner, np.array([0.0, 0.0, 0.0]), float(outer_side)

# EVOLVE-BLOCK-END
