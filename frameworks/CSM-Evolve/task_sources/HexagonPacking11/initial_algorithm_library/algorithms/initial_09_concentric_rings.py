"""Concentric rings with a large enough separation for unit hexagons."""
import math
import os
import numpy as np


def run_packing():
    n = int(os.environ.get("CSM_EVOLVE_HEXAGON_N", "11"))
    if n not in (11, 12):
        raise ValueError("Expected 11 or 12 hexagons")
    inner = [(2.2 * math.cos(i * math.pi / 3), 2.2 * math.sin(i * math.pi / 3)) for i in range(6)]
    outer = [(5.2 * math.cos(i * math.pi / 3), 5.2 * math.sin(i * math.pi / 3)) for i in range(6)]
    centers = np.array([(0.0, 0.0), *inner, *outer[:n - 7]])
    side_lengths = np.ones(n)
    angles = np.zeros(n)
    offsets = np.array([(math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)) for i in range(6)])
    vertices = centers[:, None, :] + offsets
    outer_side = max(np.max(np.abs(vertices[..., 0]) + np.abs(vertices[..., 1]) / math.sqrt(3)),
                     np.max(2 * np.abs(vertices[..., 1]) / math.sqrt(3))) + 1e-4
    return centers, side_lengths, float(outer_side), angles
