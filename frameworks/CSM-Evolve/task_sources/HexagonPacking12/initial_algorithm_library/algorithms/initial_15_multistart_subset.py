"""Search diverse twelve-cell lattice subsets with reproducible starts."""
import math
import numpy as np


def run_packing():
    rng = np.random.default_rng(1215)
    root3 = math.sqrt(3.0)
    cells = [(q, r) for q in range(-2, 3) for r in range(-2, 3)
             if max(abs(q), abs(r), abs(q + r)) <= 2]
    lattice = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in cells]) * 1.001
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                         math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])
    best_side = math.inf
    best = None
    for _ in range(1600):
        indices = rng.choice(len(lattice), size=12, replace=False)
        centers = lattice[indices] - lattice[indices].mean(axis=0)
        angle = int(rng.integers(0, 60))
        theta = math.radians(angle)
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]])
        rotated = centers @ rotation.T
        corners = np.array([(math.cos(theta + k * math.pi / 3),
                             math.sin(theta + k * math.pi / 3)) for k in range(6)])
        side = 2 * np.max((rotated[:, None, :] + corners) @ normals.T) / root3 + 1e-5
        if side < best_side:
            best_side, best = float(side), (rotated.copy(), angle)
    return best[0], np.ones(12), best_side, np.full(12, best[1])
