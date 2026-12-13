# EVOLVE-BLOCK-START
import numpy as np
import random
import math
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize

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

def repair_points(points, iterations=6):
    points = np.clip(points, 0.0, 1.0)
    n = len(points)
    for _ in range(iterations):
        dists = squareform(pdist(points))
        np.fill_diagonal(dists, np.inf)
        min_idx = np.unravel_index(np.argmin(dists), dists.shape)
        min_d = dists[min_idx]
        if min_d < 0.012:
            i, j = min_idx
            vec = points[i] - points[j]
            norm = np.linalg.norm(vec)
            if norm > 1e-9:
                push = (0.012 - min_d) / 2.0
                points[i] += (vec / norm) * push
                points[j] -= (vec / norm) * push
                points = np.clip(points, 0.0, 1.0)
        else:
            break
    return points

def generate_templates(n=14):
    templates = []
    # 1. 3x3x3 网格 (取前14个)
    grid = np.linspace(0.1, 0.9, 3)
    xx, yy, zz = np.meshgrid(grid, grid, grid)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])[:n]
    templates.append(grid_pts)
    # 2. Halton 3D
    halton = []
    bases = [2,3,5]
    for i in range(1, n+1):
        pt = []
        for base in bases:
            x = 0.0
            f = 1.0 / base
            idx = i
            while idx > 0:
                x += f * (idx % base)
                idx //= base
                f /= base
            pt.append(x)
        halton.append(pt)
    templates.append(np.array(halton))
    # 3. 斐波那契球体
    golden_angle = np.pi * (3 - np.sqrt(5))
    spiral = []
    for i in range(n):
        y = 1 - (i / float(n-1)) * 2
        radius = np.sqrt(1 - y*y)
        theta = i * golden_angle
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        spiral.append([x,y,z])
    spiral = np.array(spiral) * 0.4 + 0.5
    templates.append(spiral)
    # 4. 角落固定 + 内部环
    corners = [[0.1,0.1,0.1], [0.1,0.1,0.9], [0.1,0.9,0.1], [0.1,0.9,0.9],
               [0.9,0.1,0.1], [0.9,0.1,0.9], [0.9,0.9,0.1], [0.9,0.9,0.9]]
    inner_ring = []
    for i in range(6):
        theta = 2*np.pi*i/6
        phi = np.pi*i/6
        r = 0.3
        x = 0.5 + r * np.sin(phi)*np.cos(theta)
        y = 0.5 + r * np.sin(phi)*np.sin(theta)
        z = 0.5 + r * np.cos(phi)
        inner_ring.append([x,y,z])
    templates.append(np.vstack([corners, np.array(inner_ring)]))
    # 5. 同心球壳
    ring1 = []
    for i in range(4):
        theta = 2*np.pi*i/4
        phi = np.pi/4
        x = 0.5 + 0.15*np.sin(phi)*np.cos(theta)
        y = 0.5 + 0.15*np.sin(phi)*np.sin(theta)
        z = 0.5 + 0.15*np.cos(phi)
        ring1.append([x,y,z])
    ring2 = []
    for i in range(10):
        theta = 2*np.pi*i/10
        phi = np.pi/3
        x = 0.5 + 0.35*np.sin(phi)*np.cos(theta)
        y = 0.5 + 0.35*np.sin(phi)*np.sin(theta)
        z = 0.5 + 0.35*np.cos(phi)
        ring2.append([x,y,z])
    templates.append(np.vstack([np.array(ring1), np.array(ring2)]))
    return templates

def add_noise(points, sigma):
    return np.clip(points + np.random.normal(0, sigma, points.shape), 0.0, 1.0)

def lse_objective(flat_points, k=50):
    points = flat_points.reshape(-1,3)
    points = np.clip(points, 0.0, 1.0)
    dists = pdist(points)
    if len(dists)==0 or np.max(dists)==0:
        return 1e10
    max_d = np.log(np.sum(np.exp(k * dists))) / k
    min_d = -np.log(np.sum(np.exp(-k * dists))) / k
    if min_d <= 1e-9:
        return 1e10
    ratio = max_d / min_d
    return ratio**2

def simulated_annealing(initial_points, n_iter=60000, seed=42):
    np.random.seed(seed)
    points = initial_points.copy()
    current_score = compute_combined_score(points)
    best_points = points.copy()
    best_score = current_score
    T = 1.0
    cooling_rate = 0.999998
    step_size = 0.03
    accept_count = 0
    n = len(points)
    for i in range(n_iter):
        if i>0 and i%1000==0:
            rate = accept_count / 1000.0
            if rate < 0.35:
                step_size *= 1.05
            elif rate > 0.55:
                step_size *= 0.95
            accept_count = 0
            step_size = np.clip(step_size, 0.001, 0.05)
            T *= (cooling_rate ** 1000)
        candidate = points.copy()
        if np.random.random() < 0.6:
            dists = pdist(candidate)
            if len(dists)>0 and np.min(dists)>1e-9:
                sq_dists = squareform(dists)
                np.fill_diagonal(sq_dists, np.inf)
                r,c = np.unravel_index(np.argmin(sq_dists), sq_dists.shape)
                vec = candidate[r] - candidate[c]
                norm = np.linalg.norm(vec)
                if norm > 1e-9:
                    push = step_size * 0.5
                    candidate[r] += (vec/norm) * push
                    candidate[c] -= (vec/norm) * push
        else:
            idx = np.random.randint(0,n)
            move = np.random.normal(0, step_size, 3)
            candidate[idx] += move
        candidate = np.clip(candidate, 0.0, 1.0)
        candidate = repair_points(candidate, iterations=1)
        candidate_score = compute_combined_score(candidate)
        if candidate_score < current_score:
            points = candidate
            current_score = candidate_score
            accept_count += 1
            if current_score < best_score:
                best_score = current_score
                best_points = points.copy()
        else:
            if T > 1e-9:
                prob = np.exp(-(candidate_score - current_score) / T)
                if np.random.random() < prob:
                    points = candidate
                    current_score = candidate_score
                    accept_count += 1
        if i % 5000 == 0 and best_score == current_score:
            points = best_points.copy()
            points = add_noise(points, 0.01)
            current_score = compute_combined_score(points)
    return best_points, best_score

def lbfgs_refine(points, k_values=[20,50,100]):
    best_points = points.copy()
    best_score = compute_combined_score(points)
    bounds = [(0.0,1.0)] * 42
    for k in k_values:
        res = minimize(lse_objective, best_points.ravel(), args=(k,), method='L-BFGS-B', bounds=bounds,
                       options={'ftol':1e-15, 'gtol':1e-11, 'maxiter':1000})
        candidate = res.x.reshape(-1,3)
        candidate = repair_points(candidate, iterations=3)
        score = compute_combined_score(candidate)
        if score < best_score:
            best_score = score
            best_points = candidate
    return best_points

def symmetry_check(points):
    best_points = points.copy()
    best_score = compute_combined_score(points)
    # 8种对称变换 (3D)
    transforms = [
        lambda p: p,
        lambda p: np.column_stack([1-p[:,0], p[:,1], p[:,2]]),
        lambda p: np.column_stack([p[:,0], 1-p[:,1], p[:,2]]),
        lambda p: np.column_stack([p[:,0], p[:,1], 1-p[:,2]]),
        lambda p: np.column_stack([1-p[:,0], 1-p[:,1], p[:,2]]),
        lambda p: np.column_stack([1-p[:,0], p[:,1], 1-p[:,2]]),
        lambda p: np.column_stack([p[:,0], 1-p[:,1], 1-p[:,2]]),
        lambda p: np.column_stack([1-p[:,0], 1-p[:,1], 1-p[:,2]]),
    ]
    for t in transforms:
        try:
            candidate = t(points)
            candidate = np.clip(candidate, 0.0, 1.0)
            score = compute_combined_score(candidate)
            if score < best_score:
                best_score = score
                best_points = candidate
        except:
            continue
    return best_points

def micro_tune(points, rounds=20):
    best_points = points.copy()
    best_score = compute_combined_score(points)
    for _ in range(rounds):
        dists = pdist(best_points)
        if len(dists)==0:
            break
        sq_dists = squareform(dists)
        np.fill_diagonal(sq_dists, np.inf)
        min_idx = np.unravel_index(np.argmin(sq_dists), sq_dists.shape)
        candidate = best_points.copy()
        i,j = min_idx
        vec = candidate[i] - candidate[j]
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            delta = 0.0001
            candidate[i] += (vec/norm) * delta
            candidate[j] -= (vec/norm) * delta
            candidate = np.clip(candidate, 0.0, 1.0)
            score = compute_combined_score(candidate)
            if score < best_score:
                best_score = score
                best_points = candidate
    return best_points

def run_packing():
    n = 14
    np.random.seed(42)
    templates = generate_templates(n)
    candidates = []
    noise_scales = [0.005, 0.015, 0.025]
    for tmpl in templates:
        for sigma in noise_scales:
            pts = add_noise(tmpl, sigma)
            pts = repair_points(pts, iterations=3)
            score = compute_combined_score(pts)
            candidates.append((pts, score))
    candidates.sort(key=lambda x: x[1])
    top_candidates = [c[0] for c in candidates[:4]]
    global_best_points = None
    global_best_score = 1e10
    for i, start_pts in enumerate(top_candidates):
        pts, score = simulated_annealing(start_pts, n_iter=60000, seed=42+i)
        if score < global_best_score:
            global_best_score = score
            global_best_points = pts
    for i in range(5):
        if global_best_points is not None:
            restart_pts = add_noise(global_best_points, 0.01*(i+1))
            pts, score = simulated_annealing(restart_pts, n_iter=40000, seed=100+i)
            if score < global_best_score:
                global_best_score = score
                global_best_points = pts
    if global_best_points is None:
        global_best_points = top_candidates[0]
    refined_points = lbfgs_refine(global_best_points, k_values=[20,50,100])
    repaired_points = repair_points(refined_points, iterations=6)
    sym_points = symmetry_check(repaired_points)
    final_points = micro_tune(sym_points, rounds=20)
    final_points = repair_points(final_points, iterations=3)
    if not is_valid_points(final_points):
        grid = np.linspace(0.1, 0.9, 3)
        xx, yy, zz = np.meshgrid(grid, grid, grid)
        final_points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])[:14]
    return final_points

def min_max_dist_dim3_14():
    return run_packing()
# EVOLVE-BLOCK-END
