"""Corner-anchored center search with exact linear radius optimization."""
import numpy as np
from scipy.optimize import linprog

N = 32
I, J = np.triu_indices(N, 1)


def _score(centers):
    distances = np.linalg.norm(centers[I] - centers[J], axis=1)
    matrix = np.zeros((len(I), N))
    matrix[np.arange(len(I)), I] = 1
    matrix[np.arange(len(I)), J] = 1
    wall = np.minimum(centers, 1 - centers).min(axis=1)
    result = linprog(-np.ones(N), A_ub=matrix, b_ub=np.maximum(0, distances - 1e-7),
                     bounds=[(0, float(x)) for x in wall], method="highs")
    radii = result.x if result.success else np.zeros(N)
    return float(radii.sum()), radii


def run_packing():
    rng = np.random.default_rng(2603)
    centers = np.array([((j + 0.5) / 6, (i + 0.5) / 6)
                        for i in range(6) for j in range(6)], dtype=float)[:N]
    best_score, radii = _score(centers)
    best_centers, best_radii = centers.copy(), radii.copy()
    for scale in (0.025, 0.012, 0.006):
        for _ in range(90):
            proposal = centers.copy()
            index = int(rng.integers(N))
            proposal[index] = np.clip(proposal[index] + rng.normal(0, scale, 2), 0.005, 0.995)
            score, candidate_radii = _score(proposal)
            if score > best_score + 1e-9:
                centers = proposal
                best_centers, best_radii, best_score = proposal.copy(), candidate_radii.copy(), score
    return best_centers, best_radii, best_score
