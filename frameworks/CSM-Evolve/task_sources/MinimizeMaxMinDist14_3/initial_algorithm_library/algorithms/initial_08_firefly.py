import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize
import random

def run_packing() -> np.ndarray:
    np.random.seed(42)
    random.seed(42)

    def compute_min_max_ratio(points):
        if len(points) < 2:
            return 0.0
        distances = pdist(points)
        d_min = np.min(distances)
        d_max = np.max(distances)
        if d_max == 0:
            return 0.0
        return d_min / d_max

    def objective(x_flat):
        points = x_flat.reshape(-1, 3)
        points = np.clip(points, 0, 1)
        ratio = compute_min_max_ratio(points)
        if ratio == 0:
            return 1e6
        return (1.0 / ratio) ** 2

    def firefly_algorithm(n_fireflies=40, max_iter=300, alpha=0.5, beta0=1.0, gamma=1.0):
        dim = 42  # 14 * 3
        fireflies = np.random.uniform(0.05, 0.95, (n_fireflies, dim))
        # 结构化初始化: 斐波那契球体
        def sphere_flat():
            points = []
            phi = np.pi * (3 - np.sqrt(5))
            for i in range(14):
                y = 1 - (i / 13.0) * 2
                radius = np.sqrt(1 - y*y)
                theta = phi * i
                x = np.cos(theta) * radius
                z = np.sin(theta) * radius
                points.extend([x, y, z])
            pts = np.array(points).reshape(-1,3)
            pts = pts * 0.45 + 0.5
            return np.clip(pts, 0, 1).flatten()
        fireflies[0] = sphere_flat()
        # Halton 初始化
        def halton_flat():
            def halton(idx, base):
                res = 0.0
                f = 1.0 / base
                i = idx
                while i > 0:
                    res += f * (i % base)
                    i //= base
                    f /= base
                return res
            pts = np.array([[halton(i+1,2), halton(i+1,3), halton(i+1,5)] for i in range(14)])
            return np.clip(pts, 0, 1).flatten()
        fireflies[1] = halton_flat()
        light_intensity = np.array([objective(f) for f in fireflies])
        best_idx = np.argmin(light_intensity)
        best_firefly = fireflies[best_idx].copy()
        best_intensity = light_intensity[best_idx]
        for iteration in range(max_iter):
            alpha_t = alpha * (0.9 ** iteration)
            for i in range(n_fireflies):
                for j in range(n_fireflies):
                    if light_intensity[j] < light_intensity[i]:
                        r = np.linalg.norm(fireflies[i] - fireflies[j])
                        beta = beta0 * np.exp(-gamma * r ** 2)
                        fireflies[i] = fireflies[i] + beta * (fireflies[j] - fireflies[i]) + \
                                       alpha_t * (np.random.random(dim) - 0.5)
                        fireflies[i] = np.clip(fireflies[i], 0, 1)
                        light_intensity[i] = objective(fireflies[i])
            current_best_idx = np.argmin(light_intensity)
            if light_intensity[current_best_idx] < best_intensity:
                best_intensity = light_intensity[current_best_idx]
                best_firefly = fireflies[current_best_idx].copy()
            if iteration % 50 == 0:
                worst_indices = np.argsort(light_intensity)[-5:]
                for idx in worst_indices:
                    fireflies[idx] = best_firefly + np.random.normal(0, 0.1, dim)
                    fireflies[idx] = np.clip(fireflies[idx], 0, 1)
                    light_intensity[idx] = objective(fireflies[idx])
        return best_firefly.reshape(-1, 3), best_intensity

    best_points, best_score = firefly_algorithm(n_fireflies=50, max_iter=400)
    for _ in range(3):
        result_points, result_score = firefly_algorithm(n_fireflies=35, max_iter=250)
        if result_score < best_score:
            best_score = result_score
            best_points = result_points.copy()
    bounds = [(0,1)] * 42
    for _ in range(10):
        try:
            result = minimize(objective, best_points.flatten(), method='L-BFGS-B', bounds=bounds,
                              options={'maxiter':500, 'ftol':1e-12})
            if result.fun < best_score:
                best_score = result.fun
                best_points = result.x.reshape(-1,3)
                best_points = np.clip(best_points, 0, 1)
        except:
            pass
        x0 = best_points.flatten() + np.random.normal(0, 0.03, 42)
        x0 = np.clip(x0, 0, 1)
        try:
            result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds, options={'maxiter':300})
            if result.fun < best_score:
                best_score = result.fun
                best_points = result.x.reshape(-1,3)
                best_points = np.clip(best_points, 0, 1)
        except:
            pass
    try:
        result = minimize(objective, best_points.flatten(), method='SLSQP', bounds=bounds,
                          options={'maxiter':300, 'ftol':1e-12})
        if result.fun < best_score:
            best_points = result.x.reshape(-1,3)
            best_points = np.clip(best_points, 0, 1)
    except:
        pass
    return best_points