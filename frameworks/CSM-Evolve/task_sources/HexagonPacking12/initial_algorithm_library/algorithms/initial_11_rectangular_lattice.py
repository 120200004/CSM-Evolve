"""Four-column lattice with stagger-free spacing."""
import math
import os
import numpy as np


def run_packing():
    n = int(os.environ.get("CSM_EVOLVE_HEXAGON_N", "11"))
    if n not in (11, 12):
        raise ValueError("Expected 11 or 12 hexagons")
    centers = np.array([((i % 4 - 1.5) * 2.2, (i // 4 - 1) * 2.2)
                        for i in range(n)], dtype=float)
    side_lengths = np.ones(n)
    angles = np.zeros(n)
    offsets = np.array([(math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)) for i in range(6)])
    vertices = centers[:, None, :] + offsets
    outer_side = max(np.max(np.abs(vertices[..., 0]) + np.abs(vertices[..., 1]) / math.sqrt(3)),
                     np.max(2 * np.abs(vertices[..., 1]) / math.sqrt(3))) + 1e-4
    return centers, side_lengths, float(outer_side), angles
