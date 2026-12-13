import numpy as np
import random
import math
from scipy.spatial.distance import pdist, cdist
from scipy.optimize import minimize, differential_evolution

def compute_min_max_ratio(points):
    if len(points) < 2:
        return 0.0
    distances = pdist(points)
    if len(distances) == 0:
        return 0.0
    d_min = np.min(distances)
    d_max = np.max(distances)
    if d_max == 0 or d_min == 0:
        return 0.0
    return d_min / d_max

def compute_combined_score(points):
    ratio = compute_min_max_ratio(points)
    if ratio == 0:
        return 1e10
    val = (1.0 / ratio) ** 2
    return min(val, 1e10)

def is_valid_points(points):
    if points is None:
        return False
    if not isinstance(points, np.ndarray):
        return False
    if points.shape != (14, 3):
        return False
    if np.any(points < -1e-9) or np.any(points > 1+1e-9):
        return False
    pts_clipped = np.clip(points, 0.0, 1.0)
    if np.allclose(points, pts_clipped, atol=1e-7):
        return True
    return True

def _halton_sequence(n, dim=3):
    bases = [2,3,5]
    sequence = []
    for i in range(1, n+1):
        point = []
        for d in range(dim):
            base = bases[d % len(bases)]
            f = 1.0
            r = 0.0
            index = i
            while index > 0:
                f /= base
                r += f * (index % base)
                index //= base
            point.append(r)
        sequence.append(point)
    return np.array(sequence)

def _get_distance_matrix(points):
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dists, np.inf)
    return dists

def _get_min_pair_indices(dists):
    return np.unravel_index(np.argmin(dists), dists.shape)

def _get_max_pair_indices(dists):
    return np.unravel_index(np.argmax(dists), dists.shape)

def _repair_points(points):
    return np.clip(points, 0.0, 1.0)

def _objective_function(x_flat):
    points = x_flat.reshape(-1, 3)
    points = _repair_points(points)
    score = compute_combined_score(points)
    penalty = 0.0
    if np.any(points < 0) or np.any(points > 1):
        penalty = 1e6 * (np.sum(np.maximum(0, -points)) + np.sum(np.maximum(0, points-1)))
    return score + penalty

def _simulated_annealing(initial_points, n_iter=45000, seed=None):
    if seed is not None:
        np.random.seed(seed)
    points = initial_points.copy()
    current_score = compute_combined_score(points)
    best_points = points.copy()
    best_score = current_score
    temp_start = 1.6
    temp_end = 1e-10
    switch_ratio = 0.6
    switch_iter = int(n_iter * switch_ratio)
    decay_rate = 0.999996
    stale_counter = 0
    history_best = best_score
    for i in range(n_iter):
        if i < switch_iter:
            temp = temp_start * (decay_rate ** i)
        else:
            progress = (i - switch_iter) / (n_iter - switch_iter)
            temp = max(temp_end, temp_start * (decay_rate ** switch_iter) * (1 - progress))
        if temp < 1e-12:
            temp = 1e-12
        dists = _get_distance_matrix(points)
        d_min = np.min(dists)
        base_step = max(0.005, d_min * 0.15)
        idx = np.random.randint(0, 14)
        delta = np.random.normal(0, base_step, size=3)
        new_points = points.copy()
        new_points[idx] += delta
        new_points = _repair_points(new_points)
        new_score = compute_combined_score(new_points)
        delta_e = new_score - current_score
        accept_prob = 1.0
        if delta_e > 0:
            accept_prob = math.exp(-delta_e / (temp * 0.05))
        if np.random.rand() < accept_prob:
            points = new_points
            current_score = new_score
            if current_score < best_score:
                best_score = current_score
                best_points = points.copy()
                stale_counter = 0
            else:
                stale_counter += 1
        else:
            stale_counter += 1
        if stale_counter > 600:
            points = best_points.copy()
            current_score = best_score
            stale_counter = 0
            if i < n_iter * 0.8:
                noise_scale = max(0.02, d_min * 0.5)
                points += np.random.normal(0, noise_scale, points.shape)
                points = _repair_points(points)
                current_score = compute_combined_score(points)
    return best_points, best_score

def _cma_es_refine(initial_points, max_iter=55, popsize=10, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n_dim = 42
    x_mean = initial_points.flatten()
    sigma = 0.12
    mu = popsize // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu+1))
    weights /= np.sum(weights)
    mueff = np.sum(weights)**2 / np.sum(weights**2)
    cc = (4 + mueff/n_dim) / (n_dim + 4)
    cs = (mueff + 2) / (n_dim + mueff + 5)
    c1 = 2 / ((n_dim + 1.3)**2 + mueff)
    cmu = min(1 - c1, 2*(mueff - 2 + 1/mueff) / ((n_dim+2)**2 + mueff))
    p_c = np.zeros(n_dim)
    p_s = np.zeros(n_dim)
    C = np.eye(n_dim)
    sqrt_C = np.eye(n_dim)
    best_x = x_mean.copy()
    best_val = _objective_function(x_mean)
    stagnation_count = 0
    for gen in range(max_iter):
        population = []
        scores = []
        for k in range(popsize):
            z = np.random.randn(n_dim)
            dz = sqrt_C @ z
            x_candidate = x_mean + sigma * dz
            pts = x_candidate.reshape(-1,3)
            pts = _repair_points(pts)
            dists = _get_distance_matrix(pts)
            min_pair = _get_min_pair_indices(dists)
            vec = pts[min_pair[0]] - pts[min_pair[1]]
            norm_vec = vec / (np.linalg.norm(vec)+1e-9)
            push = max(0.002, np.min(dists)*0.1)
            if np.random.rand() > 0.5:
                pts[min_pair[0]] += norm_vec * push
            else:
                pts[min_pair[1]] -= norm_vec * push
            pts = _repair_points(pts)
            x_candidate = pts.flatten()
            val = _objective_function(x_candidate)
            population.append(x_candidate)
            scores.append(val)
            if val < best_val:
                best_val = val
                best_x = x_candidate.copy()
        idx_sorted = np.argsort(scores)
        population = [population[i] for i in idx_sorted]
        scores_sorted = [scores[i] for i in idx_sorted]
        x_old = x_mean.copy()
        x_mean = np.sum([weights[i] * population[i] for i in range(mu)], axis=0)
        step_vec = (x_mean - x_old) / sigma
        p_s = (1 - cs) * p_s + math.sqrt(cs * (2 - cs)) * (sqrt_C @ step_vec)
        diff_mat = np.array([population[i] - x_old for i in range(mu)])
        C_update = c1 * np.outer(p_c, p_c) + cmu * (diff_mat.T @ np.diag(weights[:mu]) @ diff_mat)
        C = (1 - c1 - cmu) * C + C_update
        C = (C + C.T) / 2
        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-9)
        C = eigvecs @ np.diag(eigvals) @ eigvecs.T
        sqrt_C = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        if gen > 5 and abs(scores_sorted[0] - scores_sorted[min(4, mu-1)]) < 1e-9:
            stagnation_count += 1
            if stagnation_count > 3:
                sigma *= 1.15
                stagnation_count = 0
        else:
            stagnation_count = 0
    return best_x.reshape(-1,3), best_val

def _differential_evolution_refine(initial_points, maxiter=20, popsize=15, seed=None):
    bounds = [(0,1)] * 42
    def obj_wrapper(x):
        pts = x.reshape(-1,3)
        return compute_combined_score(_repair_points(pts))
    np.random.seed(seed)
    pop = []
    base_pts = initial_points.flatten()
    span = 0.08
    for _ in range(popsize):
        candidate = base_pts + np.random.uniform(-span, span, size=42)
        candidate = np.clip(candidate, 0, 1)
        pop.append(candidate)
    best_x = base_pts
    best_val = obj_wrapper(best_x)
    F = 0.8
    CR = 0.9
    for _ in range(maxiter):
        new_pop = []
        for i in range(popsize):
            r1, r2, r3 = np.random.choice([j for j in range(popsize) if j != i], 3, replace=False)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            mutant = np.clip(mutant, 0, 1)
            trial = np.zeros(42)
            j_rand = np.random.randint(0, 42)
            for j in range(42):
                if np.random.rand() < CR or j == j_rand:
                    trial[j] = mutant[j]
                else:
                    trial[j] = pop[i][j]
            trial_val = obj_wrapper(trial)
            curr_val = obj_wrapper(pop[i])
            if trial_val < curr_val:
                new_pop.append(trial)
                if trial_val < best_val:
                    best_val = trial_val
                    best_x = trial.copy()
            else:
                new_pop.append(pop[i])
        pop = new_pop
    return best_x.reshape(-1,3), best_val

def _gradient_polish(initial_points):
    x0 = initial_points.flatten()
    bounds = [(0,1)] * 42
    res1 = minimize(_objective_function, x0, method='L-BFGS-B', bounds=bounds,
                    options={'ftol':1e-15, 'gtol':1e-11, 'maxiter':2000})
    x_inter = res1.x
    res2 = minimize(_objective_function, x_inter, method='SLSQP', bounds=bounds,
                    options={'ftol':1e-14, 'maxiter':1000})
    final_pts = res2.x.reshape(-1,3)
    final_pts = _repair_points(final_pts)
    return final_pts, compute_combined_score(final_pts)

def _iterative_local_search(points, n_iter=60):
    current_pts = points.copy()
    current_score = compute_combined_score(current_pts)
    best_pts = current_pts.copy()
    best_score = current_score
    for i in range(n_iter):
        dists = _get_distance_matrix(current_pts)
        min_pair = _get_min_pair_indices(dists)
        max_pair = _get_max_pair_indices(dists)
        d_min = dists[min_pair]
        step = max(0.003, d_min * 0.1) * (1 - i/n_iter)
        vec = current_pts[min_pair[0]] - current_pts[min_pair[1]]
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            direction = vec / norm
            for idx in [min_pair[0], min_pair[1]]:
                for sign in [1, -1]:
                    new_pts = current_pts.copy()
                    move = direction * step * sign
                    if idx == min_pair[1]:
                        move = -move
                    new_pts[idx] += move
                    new_pts = _repair_points(new_pts)
                    s = compute_combined_score(new_pts)
                    if s < best_score:
                        best_score = s
                        best_pts = new_pts.copy()
                        current_pts = new_pts
                        current_score = s
    return best_pts, best_score

def run_packing():
    n = 14
    np.random.seed(42)
    random.seed(42)
    best_global_points = None
    best_global_score = float('inf')
    templates = []
    # Halton
    halton_pts = _halton_sequence(n, 3)
    templates.append(halton_pts)
    # 3x3x3 网格近似 (需要14个点，取部分)
    grid_pts = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                grid_pts.append([(i+0.5)/3.0, (j+0.5)/3.0, (k+0.5)/3.0])
    grid_pts = np.array(grid_pts[:14])
    noise_sigma = 0.008
    for _ in range(2):
        noisy_grid = grid_pts + np.random.normal(0, noise_sigma, grid_pts.shape)
        templates.append(_repair_points(noisy_grid))
    # 角落锚定 + 内部
    corner_pts = np.array([
        [0.05,0.05,0.05], [0.05,0.05,0.95], [0.05,0.95,0.05], [0.05,0.95,0.95],
        [0.95,0.05,0.05], [0.95,0.05,0.95], [0.95,0.95,0.05], [0.95,0.95,0.95],
        [0.5,0.5,0.1], [0.5,0.5,0.9], [0.5,0.1,0.5], [0.5,0.9,0.5],
        [0.1,0.5,0.5], [0.9,0.5,0.5]
    ])
    templates.append(_repair_points(corner_pts))
    for i, init_pts in enumerate(templates):
        sa_pts, sa_score = _simulated_annealing(init_pts, n_iter=45000, seed=42+i)
        cma_pts, cma_score = _cma_es_refine(sa_pts, max_iter=55, popsize=10, seed=42+i)
        de_pts, de_score = _differential_evolution_refine(cma_pts, maxiter=20, popsize=15, seed=42+i)
        grad_pts, grad_score = _gradient_polish(de_pts)
        ils_pts, ils_score = _iterative_local_search(grad_pts, n_iter=60)
        if ils_score < best_global_score:
            best_global_score = ils_score
            best_global_points = ils_pts.copy()
    final_points = _repair_points(best_global_points)
    final_points, final_score = _gradient_polish(final_points)
    final_points = _repair_points(final_points)
    if not is_valid_points(final_points):
        final_points = grid_pts
    result = np.array(final_points, dtype=np.float64)
    assert result.shape == (14,3), "Shape mismatch"
    assert is_valid_points(result), "Validity check failed"
    return result