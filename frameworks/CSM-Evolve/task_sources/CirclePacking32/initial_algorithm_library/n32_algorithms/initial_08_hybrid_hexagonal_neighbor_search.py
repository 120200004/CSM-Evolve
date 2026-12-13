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

def random_initialization(n_circles = 32):
    centers = []
    radii = []
    for _ in range(n_circles):
        r = random.uniform(0.03, 0.08)
        cx = random.uniform(r, 1 - r)
        cy = random.uniform(r, 1 - r)
        centers.append([cx, cy])
        radii.append(r)
    return centers, radii

def hexagonal_grid_initialization(n_circles = 32):
    centers = []
    radii = []
    boundary_count = 6
    for i in range(boundary_count):
        if i % 2 == 0:
            x = random.uniform(0.1, 0.9)
            y = 0.05 if i < boundary_count // 2 else 0.95
        else:
            x = 0.05 if i < boundary_count // 2 else 0.95
            y = random.uniform(0.1, 0.9)
        centers.append([x, y])
        radii.append(random.uniform(0.04, 0.08))
    remaining_circles = n_circles - len(centers)
    if remaining_circles > 0:
        avg_radius = 0.07
        spacing = 2 * avg_radius * math.sqrt(3) / 2
        rows = int(math.sqrt(remaining_circles * spacing / 0.5))
        cols = int(remaining_circles / rows) + 1
        start_x = 0.1
        start_y = 0.1
        count = 0
        for row in range(rows):
            for col in range(cols):
                if count >= remaining_circles:
                    break
                x = start_x + col * spacing
                y = start_y + row * spacing * math.sqrt(3) / 2
                if row % 2 == 1:
                    x += spacing / 2
                if 0.1 < x < 0.9 and 0.1 < y < 0.9:
                    centers.append([x, y])
                    radii.append(random.uniform(0.03, 0.07))
                    count += 1
            if count >= remaining_circles:
                break
    while len(centers) < n_circles:
        x = random.uniform(0.1, 0.9)
        y = random.uniform(0.1, 0.9)
        centers.append([x, y])
        radii.append(random.uniform(0.03, 0.07))
    centers = centers[:n_circles]
    radii = radii[:n_circles]
    return centers, radii

def encode(centers, radii):
    n = len(centers)
    state = []
    for i in range(n):
        state.extend(centers[i])
        state.append(radii[i])
    return tuple(state)

def decode(state):
    n = len(state) // 3
    centers = []
    radii = []
    for i in range(n):
        centers.append([state[3*i], state[3*i+1]])
        radii.append(state[3*i+2])
    return centers, radii

def get_neighbors(state, tabu_set, max_neighbors=20):
    """生成邻域解，避开禁忌解"""
    n = len(state) // 3
    neighbors = []
    attempts = 0
    while len(neighbors) < max_neighbors and attempts < max_neighbors * 5:
        idx = random.randrange(n)
        new_state = list(state)
        # 随机扰动圆心和半径
        new_state[3*idx] += random.uniform(-0.02, 0.02)
        new_state[3*idx+1] += random.uniform(-0.02, 0.02)
        new_state[3*idx+2] += random.uniform(-0.005, 0.005)
        # 边界裁剪
        new_state[3*idx] = max(0.0, min(1.0, new_state[3*idx]))
        new_state[3*idx+1] = max(0.0, min(1.0, new_state[3*idx+1]))
        new_state[3*idx+2] = max(0.01, min(0.2, new_state[3*idx+2]))
        new_state = tuple(new_state)
        if new_state not in tabu_set:
            # 投影确保可行性
            c, r = decode(new_state)
            c, r = geometric_projection(c, r)
            if validate_packing(c, r):
                new_state = encode(c, r)
                if new_state not in tabu_set:
                    neighbors.append(new_state)
        attempts += 1
    return neighbors

def optimize_single_solution(centers, radii):
    current_state = encode(centers, radii)
    current_score = sum(radii)
    best_state = current_state
    best_score = current_score

    tabu_set = set()
    tabu_tenure = 20
    tabu_queue = []
    max_iter = 500

    for it in range(max_iter):
        neighbors = get_neighbors(current_state, tabu_set, max_neighbors=15)
        if not neighbors:
            break

        # 选择最佳邻域解
        best_neighbor = None
        best_neighbor_score = -1
        for nb in neighbors:
            c, r = decode(nb)
            s = sum(r)
            if s > best_neighbor_score:
                best_neighbor_score = s
                best_neighbor = nb

        if best_neighbor is None:
            break

        # 移动
        current_state = best_neighbor
        current_score = best_neighbor_score

        # 更新禁忌表
        tabu_set.add(current_state)
        tabu_queue.append(current_state)
        if len(tabu_queue) > tabu_tenure:
            removed = tabu_queue.pop(0)
            tabu_set.discard(removed)

        if current_score > best_score:
            best_score = current_score
            best_state = current_state

    best_centers, best_radii = decode(best_state)
    best_centers, best_radii = geometric_projection(best_centers, best_radii)
    total_radius = sum(best_radii)
    return best_centers, best_radii, total_radius

def construct_packing():
    n_circles = 32
    max_attempts = 30
    best_solution = None
    best_score = 0
    for attempt in range(max_attempts):
        centers, radii = hexagonal_grid_initialization(n_circles)
        centers, radii = geometric_projection(centers, radii)
        if validate_packing(centers, radii):
            opt_centers, opt_radii, score = optimize_single_solution(centers, radii)
            if score > best_score:
                best_score = score
                best_solution = (opt_centers, opt_radii)
    if best_solution is None:
        centers, radii = hexagonal_grid_initialization(n_circles)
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
