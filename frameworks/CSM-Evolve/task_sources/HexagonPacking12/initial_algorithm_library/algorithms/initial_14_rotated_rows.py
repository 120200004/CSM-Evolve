"""Compare full twelve-cell row patches and their orientations."""
import math
import numpy as np


def run_packing():
    root3 = math.sqrt(3.0)
    normals = np.array([(math.cos(math.pi / 6 + k * math.pi / 3),
                         math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])
    best_side = math.inf
    best = None
    for width, height in ((3, 4), (4, 3), (2, 6)):
        points = [(q, r) for q in range(width) for r in range(height)]
        centers = np.array([(1.5 * q, root3 * (r + q / 2)) for q, r in points]) * 1.001
        centers -= centers.mean(axis=0)
        for angle in range(0, 60, 5):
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
