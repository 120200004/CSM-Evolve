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

def hexagonal_grid_initialization(n_circles = 26):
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

def voronoi_adjustment(centers, radii, max_iter=20):
    """基于Voronoi思想的调整：使每个圆向空旷区域移动"""
    n = len(centers)
    for _ in range(max_iter):
        new_centers = [c[:] for c in centers]
        moved = False
        for i in range(n):
            cx, cy = centers[i]
            r = radii[i]
            # 计算到边界的距离
            dist_to_boundary = min(cx, 1 - cx, cy, 1 - cy)
            # 计算到其他圆的最小距离
            min_dist_to_others = float('inf')
            for j in range(n):
                if i != j:
                    cx2, cy2 = centers[j]
                    dist = math.sqrt((cx - cx2) ** 2 + (cy - cy2) ** 2)
                    min_dist_to_others = min(min_dist_to_others, dist - radii[j])
            # 调整因子
            adjustment = min(dist_to_boundary, min_dist_to_others) * 0.3
            if adjustment > 0.005:
                # 向空旷区域移动
                angle = random.uniform(0, 2 * math.pi)
                dx = math.cos(angle) * adjustment
                dy = math.sin(angle) * adjustment
                new_centers[i][0] += dx
                new_centers[i][1] += dy
                moved = True
        if moved:
            centers, radii = geometric_projection(new_centers, radii)
        else:
            break
    return centers, radii

def optimize_single_solution(centers, radii):
    """结合Voronoi调整和局部搜索"""
    # 先进行Voronoi调整
    centers, radii = voronoi_adjustment(centers, radii)
    # 再进行局部搜索微调
    n = len(centers)
    best_centers = [c[:] for c in centers]
    best_radii = radii[:]
    best_score = sum(radii)

    for iteration in range(100):
        improved = False
        for i in range(n):
            for _ in range(3):
                new_centers = [c[:] for c in best_centers]
                new_radii = best_radii[:]
                new_radii[i] += random.uniform(-0.002, 0.002)
                new_radii[i] = max(0.01, min(0.2, new_radii[i]))
                new_centers[i][0] += random.uniform(-0.005, 0.005)
                new_centers[i][1] += random.uniform(-0.005, 0.005)
                r = new_radii[i]
                new_centers[i][0] = max(r, min(1 - r, new_centers[i][0]))
                new_centers[i][1] = max(r, min(1 - r, new_centers[i][1]))

                new_centers, new_radii = geometric_projection(new_centers, new_radii)
                if validate_packing(new_centers, new_radii):
                    score = sum(new_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = new_centers
                        best_radii = new_radii
                        improved = True
        if not improved:
            break

    return best_centers, best_radii, best_score

def construct_packing():
    n_circles = 26
    max_attempts = 100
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
