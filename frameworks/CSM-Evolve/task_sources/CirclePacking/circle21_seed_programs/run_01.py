# EVOLVE-BLOCK-START

"""
Algorithm name: Genetic Algorithm with SLSQP Refinement
Description: Uses a genetic algorithm to search circle-center layouts, followed by SLSQP refinement of the radii and container width.
Container: A rectangle with perimeter 4, variable width w, and height h = 2 - w.
"""

import numpy as np
from scipy.optimize import minimize
import random
import math

PERIMETER = 4.0
W_MIN = 0.5
W_MAX = 1.5
N_CIRCLES = 21

def validate_packing(centers, radii, w, h):
    n = len(centers)
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        if cx - r < 0 or cx + r > w or cy - r < 0 or cy + r > h:
            return False
        for j in range(i+1, n):
            if math.hypot(cx - centers[j][0], cy - centers[j][1]) < r + radii[j]:
                return False
    return True

def voronoi_radius_estimation(centers, w, h):
    n = len(centers)
    radii = []
    for i in range(n):
        cx, cy = centers[i]
        min_boundary = min(cx, w - cx, cy, h - cy)
        min_other = float('inf')
        for j in range(n):
            if i != j:
                dist = math.hypot(cx - centers[j][0], cy - centers[j][1])
                if dist < min_other:
                    min_other = dist
        if min_other == float('inf'):
            radius = min_boundary
        else:
            radius = min(min_boundary, min_other / 2.0)
        radii.append(radius * 0.95)
    return radii

def random_initialization(w, h):
    centers = []
    for _ in range(N_CIRCLES):
        x = random.uniform(0.05 * w, 0.95 * w)
        y = random.uniform(0.05 * h, 0.95 * h)
        centers.append([x, y])
    return centers

def repair_overlap(centers, radii, w, h):
    n = N_CIRCLES
    for _ in range(10):
        moved = False
        for i in range(n):
            for j in range(i+1, n):
                cx1, cy1 = centers[i]
                cx2, cy2 = centers[j]
                r1, r2 = radii[i], radii[j]
                dist = math.hypot(cx1 - cx2, cy1 - cy2)
                if dist < r1 + r2:
                    overlap = (r1 + r2 - dist) / 2.0
                    if dist > 0:
                        dx = (cx2 - cx1) / dist
                        dy = (cy2 - cy1) / dist
                        move = overlap / 2.0
                        centers[i][0] -= move * dx
                        centers[i][1] -= move * dy
                        centers[j][0] += move * dx
                        centers[j][1] += move * dy
                        for k in (i, j):
                            cx, cy = centers[k]
                            r = radii[k]
                            centers[k][0] = max(r, min(w - r, cx))
                            centers[k][1] = max(r, min(h - r, cy))
                        moved = True
        if not moved:
            break
    return centers

def evaluate_individual(centers, w, h):
    radii = voronoi_radius_estimation(centers, w, h)
    centers = repair_overlap(centers, radii, w, h)
    radii = voronoi_radius_estimation(centers, w, h)
    score = np.sum(radii)
    return score, centers, radii

def crossover(parent1, parent2):
    child = []
    for i in range(N_CIRCLES):
        if random.random() < 0.5:
            child.append(parent1[i][:])
        else:
            child.append(parent2[i][:])
    return child

def mutate(centers, w, h, mutation_rate=0.1):
    new_centers = [c[:] for c in centers]
    for i in range(N_CIRCLES):
        if random.random() < mutation_rate:
            new_centers[i][0] += random.uniform(-0.05 * w, 0.05 * w)
            new_centers[i][1] += random.uniform(-0.05 * h, 0.05 * h)
            new_centers[i][0] = max(0.01, min(w - 0.01, new_centers[i][0]))
            new_centers[i][1] = max(0.01, min(h - 0.01, new_centers[i][1]))
    return new_centers

def genetic_algorithm(w, h, pop_size=30, generations=50):
    population = [random_initialization(w, h) for _ in range(pop_size)]
    scores = []
    for ind in population:
        score, _, _ = evaluate_individual(ind, w, h)
        scores.append(score)
    best_centers = population[np.argmax(scores)][:]
    best_score = max(scores)
    for gen in range(generations):
        new_population = []
        for _ in range(pop_size):
            # Select parents by pairwise tournaments.
            idx1 = random.randint(0, pop_size-1)
            idx2 = random.randint(0, pop_size-1)
            parent1 = population[idx1] if scores[idx1] > scores[idx2] else population[idx2]
            idx1 = random.randint(0, pop_size-1)
            idx2 = random.randint(0, pop_size-1)
            parent2 = population[idx1] if scores[idx1] > scores[idx2] else population[idx2]
            child = crossover(parent1, parent2)
            child = mutate(child, w, h)
            new_population.append(child)
        population = new_population
        scores = []
        for ind in population:
            score, _, _ = evaluate_individual(ind, w, h)
            scores.append(score)
        best_idx = np.argmax(scores)
        if scores[best_idx] > best_score:
            best_centers = population[best_idx][:]
            best_score = scores[best_idx]
        # Inject randomly initialized individuals.
        for i in range(2):
            idx = random.randint(0, pop_size-1)
            population[idx] = random_initialization(w, h)
            scores[idx], _, _ = evaluate_individual(population[idx], w, h)
    best_centers, best_radii = evaluate_individual(best_centers, w, h)[1:]
    return best_centers, best_radii, best_score

def slsqp_refine(centers, radii, w, h):
    n = N_CIRCLES
    def objective(x):
        w_val = x[0]
        radii_vals = x[1 + 2 * n:]
        return -np.sum(radii_vals)

    def constr_lower_x(x, i):
        w_val = x[0]
        cx = x[1 + 2 * i]
        r = x[1 + 2 * n + i]
        return cx - r

    def constr_upper_x(x, i):
        w_val = x[0]
        cx = x[1 + 2 * i]
        r = x[1 + 2 * n + i]
        return w_val - cx - r

    def constr_lower_y(x, i):
        w_val = x[0]
        cy = x[1 + 2 * i + 1]
        r = x[1 + 2 * n + i]
        return cy - r

    def constr_upper_y(x, i):
        w_val = x[0]
        h_val = 2.0 - w_val
        cy = x[1 + 2 * i + 1]
        r = x[1 + 2 * n + i]
        return h_val - cy - r

    def constr_non_overlap(x, i, j):
        cx1 = x[1 + 2 * i]
        cy1 = x[1 + 2 * i + 1]
        r1 = x[1 + 2 * n + i]
        cx2 = x[1 + 2 * j]
        cy2 = x[1 + 2 * j + 1]
        r2 = x[1 + 2 * n + j]
        return (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 - (r1 + r2) ** 2

    def constr_width_range(x):
        w_val = x[0]
        return [w_val - W_MIN, W_MAX - w_val]

    constraints = [{'type': 'ineq', 'fun': constr_width_range}]
    for i in range(n):
        constraints.append({'type': 'ineq', 'fun': lambda x, i=i: constr_lower_x(x, i)})
        constraints.append({'type': 'ineq', 'fun': lambda x, i=i: constr_upper_x(x, i)})
        constraints.append({'type': 'ineq', 'fun': lambda x, i=i: constr_lower_y(x, i)})
        constraints.append({'type': 'ineq', 'fun': lambda x, i=i: constr_upper_y(x, i)})
    for i in range(n):
        for j in range(i + 1, n):
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i, j=j: constr_non_overlap(x, i, j)})

    x0 = [w]
    for i in range(n):
        x0.append(centers[i][0])
        x0.append(centers[i][1])
    x0.extend(radii)

    bounds = [(W_MIN, W_MAX)]
    for _ in range(n):
        bounds.append((0.0, 2.0))
        bounds.append((0.0, 2.0))
    for _ in range(n):
        bounds.append((0.001, 0.5))

    result = minimize(objective, x0, method='SLSQP',
                      constraints=constraints, bounds=bounds,
                      options={'maxiter': 1500, 'ftol': 1e-9})
    if result.success:
        opt_x = result.x
        opt_w = opt_x[0]
        opt_h = 2.0 - opt_w
        opt_centers = [[opt_x[1 + 2 * i], opt_x[1 + 2 * i + 1]] for i in range(n)]
        opt_radii = opt_x[1 + 2 * n:]
        return opt_centers, opt_radii, opt_w, opt_h
    else:
        return centers, radii, w, h

def construct_packing():
    best_centers = None
    best_radii = None
    best_w = None
    best_sum = 0.0
    for restart in range(18):
        w = random.uniform(W_MIN, W_MAX)
        h = 2.0 - w
        centers, radii, score = genetic_algorithm(w, h, pop_size=24, generations=40)
        centers, radii, w_opt, h_opt = slsqp_refine(centers, radii, w, h)
        if validate_packing(centers, radii, w_opt, h_opt):
            total = np.sum(radii)
            if total > best_sum:
                best_centers = [c[:] for c in centers]
                best_radii = radii[:]
                best_w = w_opt
                best_sum = total
    # Use a fallback layout if no valid solution was found.
    if best_centers is None:
        best_w = 1.0
        h = 2.0 - best_w
        best_centers = random_initialization(best_w, h)
        best_radii = voronoi_radius_estimation(best_centers, best_w, h)
        best_centers = repair_overlap(best_centers, best_radii, best_w, h)
        best_radii = voronoi_radius_estimation(best_centers, best_w, h)
        best_sum = np.sum(best_radii)
    return best_centers, best_radii, best_sum, best_w

def run_packing():
    centers, radii, sum_radii, w = construct_packing()
    return centers, radii, sum_radii, w

def circle_packing21() -> np.ndarray:
    centers, radii, *_ = run_packing()
    circles = np.column_stack((np.asarray(centers, dtype=float),
                               np.asarray(radii, dtype=float)))
    if circles.shape != (21, 3) or not np.isfinite(circles).all():
        raise ValueError("Expected 21 finite circles with x, y, radius")
    return circles

# EVOLVE-BLOCK-END
