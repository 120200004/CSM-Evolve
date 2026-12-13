import numpy as np
import random
import math
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

def compute_min_max_ratio(points):
    if len(points) < 2:
        return 0.0
    distances = pdist(points)
    d_min = np.min(distances)
    d_max = np.max(distances)
    if d_max == 0:
        return 0.0
    return d_min / d_max

def compute_combined_score(points):
    ratio = compute_min_max_ratio(points)
    if ratio == 0:
        return 1e6
    return (1.0 / ratio) ** 2

def is_valid_points(points):
    if points.shape != (14, 3):
        return False
    if np.any(points < 0) or np.any(points > 1):
        return False
    return True

def lse_smooth_objective(params, k=50):
    n = 14
    points = params.reshape((n, 3))
    points = np.clip(points, 0, 1)
    distances = pdist(points)
    log_sum_exp_max = np.log(np.sum(np.exp(k * distances))) / k
    log_sum_exp_min = -np.log(np.sum(np.exp(-k * distances))) / k
    if log_sum_exp_min <= 0:
        return 1e6
    return (log_sum_exp_max / log_sum_exp_min) ** 2

def golden_spiral_3d(n, scale=0.45, offset=0.5):
    points = []
    phi = np.pi * (3 - np.sqrt(5))
    for i in range(n):
        y = 1 - (i / float(n-1)) * 2
        radius = np.sqrt(1 - y*y)
        theta = phi * i
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        points.append([x, y, z])
    points = np.array(points) * scale + offset
    return points

def force_directed_relaxation(points, iterations=50):
    points = points.copy()
    n = len(points)
    for _ in range(iterations):
        forces = np.zeros_like(points)
        for i in range(n):
            for j in range(i+1, n):
                diff = points[i] - points[j]
                dist_sq = np.sum(diff**2)
                if dist_sq < 1e-10:
                    dist_sq = 1e-10
                dist = np.sqrt(dist_sq)
                force_magnitude = 1.0 / dist_sq
                force_dir = diff / dist
                force = force_magnitude * force_dir
                forces[i] += force
                forces[j] -= force
        points += 0.01 * forces
        points = np.clip(points, 0.01, 0.99)
    return points

def cma_es_covariance_update(population, weights, mean_old, cov_old, step_size):
    mean_new = np.average(population, axis=0, weights=weights)
    diff = population - mean_old
    cov_new = np.cov(population.T, aweights=weights)
    return mean_new, cov_new

def firefly_cma_es_optimization(n=14, pop_size=30, max_iter=200):
    initial_points = np.zeros((n, 3))
    # 8个角落点
    corners = [[0.02,0.02,0.02], [0.98,0.02,0.02], [0.02,0.98,0.02], [0.98,0.98,0.02],
               [0.02,0.02,0.98], [0.98,0.02,0.98], [0.02,0.98,0.98], [0.98,0.98,0.98]]
    for i in range(min(8, n)):
        initial_points[i] = corners[i]
    inner_points = golden_spiral_3d(n-8, scale=0.4, offset=0.5)
    inner_points += np.random.normal(0, 0.01, inner_points.shape)
    inner_points = np.clip(inner_points, 0.05, 0.95)
    initial_points[8:] = inner_points
    initial_points = force_directed_relaxation(initial_points)
    population = []
    for _ in range(pop_size):
        perturbed = initial_points.copy()
        perturbed[8:] += np.random.normal(0, 0.05, (n-8, 3))
        perturbed = np.clip(perturbed, 0, 1)
        population.append(perturbed)
    mean = initial_points.copy()
    cov_matrix = np.eye(n*3) * 0.01
    try:
        chol_decomp = np.linalg.cholesky(cov_matrix)
    except:
        chol_decomp = np.eye(n*3) * np.sqrt(0.01)
    best_solution = initial_points.copy()
    best_score = compute_combined_score(best_solution)
    taboo_list = []
    taboo_size = 10
    alpha = 0.5
    gamma = 1.0
    for iteration in range(max_iter):
        alpha = 0.5 * (0.95 ** iteration)
        new_population = []
        for i in range(pop_size):
            agent = population[i].copy().flatten()
            current_score = compute_combined_score(agent.reshape((n,3)))
            for j in range(pop_size):
                other_agent = population[j].copy().flatten()
                other_score = compute_combined_score(other_agent.reshape((n,3)))
                if other_score < current_score:
                    distance_sq = np.sum((agent - other_agent)**2)
                    distance = np.sqrt(distance_sq)
                    beta = 1.0 / (1 + gamma * distance_sq)
                    agent += beta * (other_agent - agent) + alpha * (chol_decomp @ np.random.randn(n*3))
            agent = np.clip(agent, 0, 1)
            new_population.append(agent.reshape((n,3)))
        population = new_population
        if iteration % 10 == 0:
            flat_pop = np.array([p.flatten() for p in population])
            weights = np.ones(len(flat_pop)) / len(flat_pop)
            try:
                mean, cov_matrix = cma_es_covariance_update(flat_pop, weights, mean.flatten(), cov_matrix, 1.0)
                try:
                    chol_decomp = np.linalg.cholesky(cov_matrix + 1e-8*np.eye(cov_matrix.shape[0]))
                except:
                    chol_decomp = np.eye(cov_matrix.shape[0]) * np.sqrt(np.mean(np.diag(cov_matrix)))
            except:
                pass
        for agent in population:
            score = compute_combined_score(agent)
            if score < best_score:
                best_score = score
                best_solution = agent.copy()
        if iteration > 50 and iteration % 50 == 0:
            distances = pdist(best_solution)
            min_idx = np.argmin(distances)
            n_points = len(best_solution)
            # 索引还原
            def idx_to_pair(k, n):
                i = int((2*n-1 - np.sqrt((2*n-1)**2 - 8*k)) // 2)
                j = k - i*(2*n-1-i)//2 + i + 1
                return i, j
            if min_idx < (n_points*(n_points-1)//2):
                row, col = idx_to_pair(min_idx, n_points)
                if col < n_points:
                    diff = best_solution[row] - best_solution[col]
                    dist = np.linalg.norm(diff)
                    if dist > 0:
                        direction = diff / dist
                        best_solution[row] += 0.05 * direction
                        best_solution[col] -= 0.05 * direction
                        best_solution = np.clip(best_solution, 0, 1)
                        if len(taboo_list) >= taboo_size:
                            taboo_list.pop(0)
                        taboo_list.extend([row, col])
    return best_solution

def lse_smoothing_refinement(points, k_values=[20,50,100]):
    refined_points = points.copy()
    for k in k_values:
        result = minimize(lambda x: lse_smooth_objective(x, k), refined_points.flatten(),
                          method='L-BFGS-B', bounds=[(0,1)]*(len(refined_points)*3),
                          options={'ftol':1e-15, 'gtol':1e-11})
        refined_points = result.x.reshape((-1,3))
        refined_points = np.clip(refined_points, 0, 1)
    return refined_points

def run_packing():
    n = 14
    best_overall_score = float('inf')
    best_overall_points = None
    for seed in range(3):
        np.random.seed(seed)
        random.seed(seed)
        solution = firefly_cma_es_optimization(n=14, pop_size=30, max_iter=200)
        refined_solution = lse_smoothing_refinement(solution)
        score = compute_combined_score(refined_solution)
        if score < best_overall_score:
            best_overall_score = score
            best_overall_points = refined_solution.copy()
    final_points = best_overall_points
    if not is_valid_points(final_points):
        default_points = np.array([
            [0.0,0.0,0.0], [1.0,0.0,0.0], [0.0,1.0,0.0], [1.0,1.0,0.0],
            [0.0,0.0,1.0], [1.0,0.0,1.0], [0.0,1.0,1.0], [1.0,1.0,1.0],
            [0.2,0.2,0.2], [0.4,0.4,0.4], [0.6,0.6,0.6], [0.8,0.8,0.8],
            [0.5,0.5,0.0], [0.5,0.5,1.0]
        ])
        final_points = default_points
    final_points = np.clip(final_points, 0, 1)
    return final_points