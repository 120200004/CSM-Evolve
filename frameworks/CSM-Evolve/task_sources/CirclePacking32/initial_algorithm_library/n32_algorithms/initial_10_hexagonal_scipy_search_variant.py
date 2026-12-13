import math
import random
import numpy as np
from scipy.optimize import minimize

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

def optimize_single_solution(centers, radii):
    n = len(centers)
    x0 = []
    for i in range(n):
        x0.extend(centers[i])
        x0.append(radii[i])

    def objective(x):
        total_radius = 0
        for i in range(n):
            total_radius -= x[3*i+2]  # 负号为了最大化
        return total_radius

    # 边界约束：仅坐标和半径范围，不处理重叠约束，因为投影会强制可行
    bounds = []
    for i in range(n):
        bounds.extend([(0, 1), (0, 1), (0.01, 0.2)])

    # 使用L-BFGS-B，但需要保证解可行，我们使用投影后评估
    # 定义带投影的目标函数
    def obj_with_projection(x):
        c, r = decode(x)
        c, r = geometric_projection(c, r)
        if validate_packing(c, r):
            return -sum(r)
        else:
            return 1e6  # 大惩罚

    def decode(x):
        c = []
        r = []
        for i in range(n):
            c.append([x[3*i], x[3*i+1]])
            r.append(x[3*i+2])
        return c, r

    result = minimize(obj_with_projection, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 500, 'ftol': 1e-8})

    if result.success:
        x_opt = result.x
        best_centers, best_radii = decode(x_opt)
        best_centers, best_radii = geometric_projection(best_centers, best_radii)
        total_radius = sum(best_radii)
        return best_centers, best_radii, total_radius
    else:
        total_radius = sum(radii)
        return centers, radii, total_radius

def construct_packing():
    n_circles = 32
    max_attempts = 50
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
