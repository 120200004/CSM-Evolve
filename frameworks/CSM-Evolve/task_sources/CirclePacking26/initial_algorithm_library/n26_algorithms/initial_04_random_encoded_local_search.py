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

def encode(centers, radii):
    n = len(centers)
    vec = []
    for i in range(n):
        vec.extend(centers[i])
        vec.append(radii[i])
    return vec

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
    swarm_size = 30
    max_iter = 150
    w = 0.7
    c1 = 1.5
    c2 = 1.5

    positions = []
    velocities = []
    best_positions = []
    best_scores = []

    # Initialize feasible swarm particles.
    for _ in range(swarm_size):
        c, r = random_initialization(n)
        c, r = geometric_projection(c, r)
        if validate_packing(c, r):
            pos = encode(c, r)
            positions.append(pos)
            velocities.append([random.uniform(-0.05, 0.05) for _ in range(dim)])
            best_positions.append(pos[:])
            best_scores.append(sum(r))

    swarm_size = len(positions)

    # Fall back to the supplied solution if no feasible particle was found.
    if not positions:
        c, r = geometric_projection(centers, radii)
        pos = encode(c, r)
        positions = [pos]
        velocities = [[0]*dim]
        best_positions = [pos]
        best_scores = [sum(r)]
        swarm_size = 1

    global_best_idx = best_scores.index(max(best_scores))
    global_best_position = best_positions[global_best_idx][:]
    global_best_score = best_scores[global_best_idx]

    for iteration in range(max_iter):
        for i in range(swarm_size):
            # Update velocity.
            for d in range(dim):
                r1 = random.random()
                r2 = random.random()
                velocities[i][d] = w * velocities[i][d] + c1 * r1 * (best_positions[i][d] - positions[i][d]) + c2 * r2 * (global_best_position[d] - positions[i][d])
                positions[i][d] += velocities[i][d]

            # Decode and project.
            c, r = decode(positions[i])
            c, r = geometric_projection(c, r)
            positions[i] = encode(c, r)

            # Validate and update the particle best.
            if validate_packing(c, r):
                score = sum(r)
                if score > best_scores[i]:
                    best_scores[i] = score
                    best_positions[i] = positions[i][:]
                    if score > global_best_score:
                        global_best_score = score
                        global_best_position = positions[i][:]

    best_centers, best_radii = decode(global_best_position)
    best_centers, best_radii = geometric_projection(best_centers, best_radii)
    total_radius = sum(best_radii)
    return best_centers, best_radii, total_radius

def construct_packing():
    n_circles = 26
    max_attempts = 30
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
