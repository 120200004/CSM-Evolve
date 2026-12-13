# EVOLVE-BLOCK-START
"""Use bounded differential evolution to select a compact lattice patch."""
import math
import numpy as np
from scipy.optimize import differential_evolution


def run_packing():
    root3 = math.sqrt(3.0)
    cells = [(q, r) for q in range(-2, 3) for r in range(-2, 3)
             if max(abs(q), abs(r), abs(q + r)) <= 2]
    lattice = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in cells]) * 1.001
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                         math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])

    def layout(params):
        selected = np.argsort(params[:len(cells)])[:12]
        centers = lattice[selected] - lattice[selected].mean(axis=0)
        theta = float(params[-1])
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]])
        centers = centers @ rotation.T
        corners = np.array([(math.cos(theta + k * math.pi / 3),
                             math.sin(theta + k * math.pi / 3)) for k in range(6)])
        side = 2 * np.max((centers[:, None, :] + corners) @ normals.T) / root3 + 1e-5
        return float(side), centers, theta

    result = differential_evolution(lambda x: layout(x)[0],
                                    [(0, 1)] * len(cells) + [(0, math.pi / 3)],
                                    maxiter=35, popsize=5, polish=False, seed=1217)
    side, centers, theta = layout(result.x)
    return centers, np.ones(12), side, np.full(12, math.degrees(theta))

def hexagon_packing_12():
    centers, side_lengths, outer_side, angles = run_packing()
    import numpy as np
    inner = np.column_stack((centers, angles)).astype(float)
    if inner.shape != (12, 3) or not np.allclose(side_lengths, 1.0):
        raise ValueError("Expected 12 unit hexagons")
    return inner, np.array([0.0, 0.0, 0.0]), float(outer_side)

# EVOLVE-BLOCK-END
