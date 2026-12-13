"""Construct compact 11-cell hexagonal patches.

Adapted from the geometry in attachment a882d34d-9288-415e-9731-ef17e9a24dd4.
"""
import math
import numpy as np


def run_packing():
    root3 = math.sqrt(3.0)
    cells = [(q, r) for q in range(-1, 2) for r in range(-1, 3)]
    best = None
    best_side = math.inf
    for omitted in cells:
        patch = [cell for cell in cells if cell != omitted]
        centers = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in patch]) * 1.03
        centers -= centers.mean(axis=0)
        for rotation in range(0, 60, 30):
            theta = math.radians(rotation)
            matrix = np.array([[math.cos(theta), -math.sin(theta)],
                               [math.sin(theta), math.cos(theta)]])
            rotated = centers @ matrix.T
            vertices = np.array([
                rotated + np.array([math.cos(theta + i * math.pi / 3),
                                    math.sin(theta + i * math.pi / 3)])
                for i in range(6)
            ])
            normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                                 math.sin(math.pi / 6 + k * math.pi / 3))
                                for k in range(6)])
            side = 2 * np.max(vertices @ normals.T) / root3 + 1e-5
            if side < best_side:
                best = rotated.copy(), np.full(11, float(rotation))
                best_side = float(side)
    return best[0], np.ones(11), best_side, best[1]
