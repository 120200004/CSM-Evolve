"""First 12 sites of an expanding triangular lattice spiral."""
import math
import os
import numpy as np


def run_packing():
    n = int(os.environ.get("CSM_EVOLVE_HEXAGON_N", "11"))
    if n not in (11, 12):
        raise ValueError("Expected 11 or 12 hexagons")
    directions = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
    sites = [(0, 0)]
    for radius in (1, 2):
        q, r = radius, 0
        for dq, dr in directions[2:] + directions[:2]:
            for _ in range(radius):
                sites.append((q, r))
                q, r = q + dq, r + dr
    sites = sites[:n]
    spacing = 2.05
    centers = np.array([(spacing * (q + r / 2), spacing * math.sqrt(3) * r / 2)
                        for q, r in sites], dtype=float)
    centers -= centers.mean(axis=0)
    side_lengths = np.ones(n)
    angles = np.zeros(n)
    offsets = np.array([(math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)) for i in range(6)])
    vertices = centers[:, None, :] + offsets
    outer_side = max(np.max(np.abs(vertices[..., 0]) + np.abs(vertices[..., 1]) / math.sqrt(3)),
                     np.max(2 * np.abs(vertices[..., 1]) / math.sqrt(3))) + 1e-4
    return centers, side_lengths, float(outer_side), angles
