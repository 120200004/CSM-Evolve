import math
import random
import copy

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

def grid_initialization(n_circles):
    columns = math.ceil(math.sqrt(n_circles))
    rows = math.ceil(n_circles / columns)
    radius = 0.24 / max(columns, rows)
    centers = [
        [(i % columns + 0.5) / columns, (i // columns + 0.5) / rows]
        for i in range(n_circles)
    ]
    return centers, [radius] * n_circles

def encode(centers, radii):
    n = len(centers)
    chrom = []
    for i in range(n):
        chrom.extend(centers[i])
        chrom.append(radii[i])
    return chrom

def decode(chrom):
    n = len(chrom) // 3
    centers = []
    radii = []
    for i in range(n):
        centers.append([chrom[3*i], chrom[3*i+1]])
        radii.append(chrom[3*i+2])
    return centers, radii

def crossover(parent1, parent2):
    n = len(parent1) // 3
    point = random.randint(1, n-1)
    child1 = parent1[:3*point] + parent2[3*point:]
    child2 = parent2[:3*point] + parent1[3*point:]
    return child1, child2

def mutate(chrom, mutation_rate=0.1):
    new_chrom = chrom[:]
    for i in range(len(chrom)):
        if random.random() < mutation_rate:
            if i % 3 == 2:
                new_chrom[i] += random.uniform(-0.01, 0.01)
                new_chrom[i] = max(0.01, min(0.2, new_chrom[i]))
            else:
                new_chrom[i] += random.uniform(-0.05, 0.05)
                new_chrom[i] = max(0.0, min(1.0, new_chrom[i]))
    return new_chrom

def optimize_single_solution(centers, radii):
    n = len(centers)
    pop_size = 10
    generations = 15

    # Initialize a feasible population.
    population = []
    scores = []
    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 20:
        attempts += 1
        c, r = random_initialization(n)
        c, r = geometric_projection(c, r)
        if validate_packing(c, r):
            population.append(encode(c, r))
            scores.append(sum(r))

    while len(population) < pop_size:
        c, r = grid_initialization(n)
        population.append(encode(c, r))
        scores.append(sum(r))

    for gen in range(generations):
        new_population = []
        new_scores = []

        total_score = sum(scores)
        if total_score == 0:
            break

        # Weighted parent selection.
        for _ in range(pop_size // 2):
            # Select parents.
            idx1 = random.choices(range(pop_size), weights=scores, k=1)[0]
            idx2 = random.choices(range(pop_size), weights=scores, k=1)[0]
            parent1 = population[idx1]
            parent2 = population[idx2]

            # Crossover.
            child1, child2 = crossover(parent1, parent2)
            # Mutation.
            child1 = mutate(child1)
            child2 = mutate(child2)

            # Decode and project.
            c1, r1 = decode(child1)
            c2, r2 = decode(child2)
            c1, r1 = geometric_projection(c1, r1)
            c2, r2 = geometric_projection(c2, r2)

            if validate_packing(c1, r1):
                new_population.append(encode(c1, r1))
                new_scores.append(sum(r1))
            else:
                # Retain the parent when the child is infeasible.
                new_population.append(parent1)
                new_scores.append(scores[idx1])

            if validate_packing(c2, r2):
                new_population.append(encode(c2, r2))
                new_scores.append(sum(r2))
            else:
                new_population.append(parent2)
                new_scores.append(scores[idx2])

        # Replace the population.
        population = new_population[:pop_size]
        scores = new_scores[:pop_size]

    # Select the best candidate.
    best_idx = scores.index(max(scores))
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
