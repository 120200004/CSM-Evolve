import math
import random
import copy
import numpy as np

def validate_packing(centers, radii):
    n = len(centers)
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        if cx - r < 0 or cx + r > 1 or cy - r < 0 or cy + r > 1:
            return False
        for j in range(i + 1, n):
            cx2, cy2 = centers[j]
            r2 = radii[j]
            dist = math.sqrt((cx - cx2) ** 2 + (cy - cy2) ** 2)
            if dist < r + r2:
                return False
    return True

def geometric_projection(centers, radii):
    n = len(centers)
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        centers[i][0] = max(r, min(1 - r, cx))
        centers[i][1] = max(r, min(1 - r, cy))
    max_iter = 15
    for _ in range(max_iter):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                cx1, cy1 = centers[i]
                r1 = radii[i]
                cx2, cy2 = centers[j]
                r2 = radii[j]
                dist = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
                if dist < r1 + r2:
                    overlap = (r1 + r2 - dist) / 2
                    dx = (cx2 - cx1) / dist if dist > 0 else 1
                    dy = (cy2 - cy1) / dist if dist > 0 else 0
                    centers[i][0] -= overlap * dx
                    centers[i][1] -= overlap * dy
                    centers[j][0] += overlap * dx
                    centers[j][1] += overlap * dy
                    moved = True
        if not moved:
            break
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        centers[i][0] = max(r, min(1 - r, cx))
        centers[i][1] = max(r, min(1 - r, cy))
    return centers, radii

def random_initialization(n_circles = 26):
    centers = []
    radii = []
    for _ in range(n_circles):
        r = random.uniform(0.03, 0.08)
        cx = random.uniform(r, 1 - r)
        cy = random.uniform(r, 1 - r)
        centers.append([cx, cy])
        radii.append(r)
    return centers, radii

def encode(centers, radii):
    n = len(centers)
    vec = []
    for i in range(n):
        vec.extend(centers[i])
        vec.append(radii[i])
    return np.array(vec)

def decode(vec):
    n = len(vec) // 3
    centers = []
    radii = []
    for i in range(n):
        centers.append([vec[3*i], vec[3*i+1]])
        radii.append(vec[3*i+2])
    return centers, radii

def optimize_single_solution(centers, radii):
    n = len(centers)
    dim = 3 * n
    pop_size = 10
    max_gen = 15
    F = 0.7
    CR = 0.9

    # Initialize the population.
    population = []
    scores = []
    for _ in range(pop_size):
        c, r = random_initialization(n)
        c, r = geometric_projection(c, r)
        if validate_packing(c, r):
            pop = encode(c, r)
            population.append(pop)
            scores.append(sum(r))
        else:
            # Use the supplied solution as a fallback.
            pop = encode(centers, radii)
            population.append(pop)
            scores.append(sum(radii))

    for gen in range(max_gen):
        new_population = []
        new_scores = []
        for i in range(pop_size):
            # Select three distinct candidates.
            indices = list(range(pop_size))
            indices.remove(i)
            a, b, c = random.sample(indices, 3)
            # Differential mutation.
            mutant = population[a] + F * (population[b] - population[c])
            # Clip to bounds.
            for d in range(dim):
                if d % 3 == 2:  # Radius.
                    mutant[d] = max(0.01, min(0.2, mutant[d]))
                else:  # Coordinate.
                    mutant[d] = max(0.0, min(1.0, mutant[d]))
            # Crossover.
            trial = np.copy(population[i])
            j_rand = random.randrange(dim)
            for d in range(dim):
                if random.random() < CR or d == j_rand:
                    trial[d] = mutant[d]
            # Decode and project.
            c_trial, r_trial = decode(trial)
            c_trial, r_trial = geometric_projection(c_trial, r_trial)
            if validate_packing(c_trial, r_trial):
                score_trial = sum(r_trial)
                if score_trial >= scores[i]:
                    new_population.append(encode(c_trial, r_trial))
                    new_scores.append(score_trial)
                else:
                    new_population.append(population[i])
                    new_scores.append(scores[i])
            else:
                new_population.append(population[i])
                new_scores.append(scores[i])
        population = new_population
        scores = new_scores

    best_idx = np.argmax(scores)
    best_centers, best_radii = decode(population[best_idx])
    best_centers, best_radii = geometric_projection(best_centers, best_radii)
    total_radius = sum(best_radii)
    return best_centers, best_radii, total_radius

def construct_packing():
    n_circles = 26
    max_attempts = 2
    best_solution = None
    best_score = 0
    for attempt in range(max_attempts):
        centers, radii = random_initialization(n_circles)
        opt_centers, opt_radii, score = optimize_single_solution(centers, radii)
        if score > best_score:
            best_score = score
            best_solution = (opt_centers, opt_radii)
    if best_solution is None:
        centers, radii = random_initialization(n_circles)
        centers, radii = geometric_projection(centers, radii)
        best_score = sum(radii)
        best_solution = (centers, radii)
    centers, radii = best_solution
    final_sum_radii = sum(radii)
    return centers, radii, final_sum_radii

def run_packing():
    centers, radii, sum_radii = construct_packing()
    centers = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    radii = np.maximum(np.asarray(radii, dtype=float), 0.0)
    radii = np.minimum(radii, np.min(np.stack((centers, 1.0 - centers), axis=-1), axis=(1, 2)))
    i, j = np.triu_indices(len(radii), 1)
    distance = np.linalg.norm(centers[i] - centers[j], axis=1)
    pair_sum = radii[i] + radii[j]
    factor = np.minimum(1.0, (distance - 1e-5) / np.maximum(pair_sum, 1e-12))
    factor = np.maximum(factor, 0.0)
    per_circle = np.ones(len(radii))
    np.minimum.at(per_circle, i, factor)
    np.minimum.at(per_circle, j, factor)
    radii *= per_circle
    return centers, radii, float(np.sum(radii))
