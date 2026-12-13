import math
import random
import numpy as np
from scipy.interpolate import RBFInterpolator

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

def evaluate_real(x):
    c, r = decode(x)
    c, r = geometric_projection(c, r)
    if validate_packing(c, r):
        return sum(r)
    else:
        return 0

def optimize_single_solution(centers, radii):
    n = len(centers)
    dim = 3 * n
    initial = encode(centers, radii)
    bounds = [(0, 1)] * (2*n) + [(0.01, 0.2)] * n

    # 初始样本点：拉丁超立方采样
    n_initial = 30
    X = np.random.uniform(0, 1, (n_initial, dim))
    # 调整半径边界
    for i in range(n_initial):
        for d in range(dim):
            if d % 3 == 2:
                X[i, d] = 0.01 + 0.19 * X[i, d]  # 映射到[0.01,0.2]
    Y = np.array([evaluate_real(x) for x in X])

    # 主循环
    max_eval = 150
    n_eval = n_initial
    best_x = X[np.argmax(Y)]
    best_y = np.max(Y)

    while n_eval < max_eval:
        # 构建RBF代理模型
        try:
            rbf = RBFInterpolator(X, Y, kernel='thin_plate_spline')
        except:
            rbf = RBFInterpolator(X, Y, kernel='linear')

        # 优化代理模型寻找候选点
        n_candidates = 20
        candidates = []
        for _ in range(n_candidates):
            x_cand = np.random.uniform(0, 1, dim)
            for d in range(dim):
                if d % 3 == 2:
                    x_cand[d] = 0.01 + 0.19 * x_cand[d]
            candidates.append(x_cand)
        preds = rbf(candidates)
        best_candidate = candidates[np.argmax(preds)]

        # 真实评估
        real_y = evaluate_real(best_candidate)
        n_eval += 1
        X = np.vstack([X, best_candidate])
        Y = np.append(Y, real_y)

        if real_y > best_y:
            best_y = real_y
            best_x = best_candidate

    best_centers, best_radii = decode(best_x)
    best_centers, best_radii = geometric_projection(best_centers, best_radii)
    total_radius = sum(best_radii)
    return best_centers, best_radii, total_radius

def construct_packing():
    n_circles = 26
    max_attempts = 20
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
