"""Density-guided center moves with feasible radius optimization."""
import numpy as np
from scipy.optimize import linprog

N = 26
I, J = np.triu_indices(N, 1)
MATRIX = np.zeros((len(I), N))
MATRIX[np.arange(len(I)), I] = 1
MATRIX[np.arange(len(I)), J] = 1


def _allocate(centers):
    distance = np.linalg.norm(centers[I] - centers[J], axis=1)
    wall = np.minimum(centers, 1 - centers).min(axis=1)
    result = linprog(-np.ones(N), A_ub=MATRIX,
                     b_ub=np.maximum(0, distance - 1e-7),
                     bounds=[(0, float(x)) for x in wall], method="highs")
    radii = result.x if result.success else np.zeros(N)
    return float(radii.sum()), radii


def run_packing():
    rng = np.random.default_rng(2617)
    centers = np.array([((j + 0.5) / 6, (i + 0.5) / 5)
                        for i in range(5) for j in range(6)], dtype=float)[:N]
    best_score, best_radii = _allocate(centers)
    best_centers = centers.copy()
    for scale in (0.025, 0.012, 0.006):
        for _ in range(120):
            distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
            np.fill_diagonal(distances, np.inf)
            crowding = 1 / np.maximum(distances.min(axis=1), 1e-4)
            index = int(rng.choice(N, p=crowding / crowding.sum()))
            proposal = centers.copy()
            proposal[index] = np.clip(proposal[index] + rng.normal(0, scale, 2), 0.005, 0.995)
            score, radii = _allocate(proposal)
            if score > best_score + 1e-9:
                centers, best_centers, best_radii, best_score = proposal, proposal.copy(), radii, score
    return best_centers, best_radii, best_score
