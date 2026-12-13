import numpy as np
import random
import math
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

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

def halton_sequence_3d(n, b1=2, b2=3, b3=5):
    def halton_1d(i, base):
        result = 0
        f = 1.0 / base
        while i > 0:
            result += f * (i % base)
            i //= base
            f /= base
        return result
    points = []
    for i in range(1, n+1):
        x = halton_1d(i, b1)
        y = halton_1d(i, b2)
        z = halton_1d(i, b3)
        points.append([x, y, z])
    return np.array(points)

def compute_distances_smoothed(points, k=30):
    distances = pdist(points)
    d_min_smooth = -np.log(np.sum(np.exp(-k * distances))) / k
    d_max_smooth = np.log(np.sum(np.exp(k * distances))) / k
    return d_min_smooth, d_max_smooth

def objective_smoothed(points_flat, k=30, barrier_weight=100):
    points = points_flat.reshape(-1, 3)
    n = len(points)
    d_min_smooth, d_max_smooth = compute_distances_smoothed(points, k)
    if d_min_smooth <= 0:
        return 1e10
    obj_value = (d_max_smooth / d_min_smooth)**2
    for i in range(n):
        for coord in points[i]:
            if coord <= 0 or coord >= 1:
                return 1e10
            obj_value -= barrier_weight * (math.log(coord) + math.log(1-coord))
    return obj_value

def add_coulomb_noise(points, strength=0.01):
    n = len(points)
    new_points = points.copy()
    for i in range(n):
        force = np.zeros(3)
        for j in range(n):
            if i != j:
                delta = points[i] - points[j]
                dist_sq = np.sum(delta**2)
                if dist_sq > 1e-10:
                    force += strength / dist_sq * delta
        new_points[i] += force * 0.001
    return np.clip(new_points, 0.001, 0.999)

def simulated_annealing_with_refinement(initial_points, max_iter=5000):
    current_points = initial_points.copy().flatten()
    current_obj = objective_smoothed(current_points)
    best_points = current_points.copy()
    best_obj = current_obj
    temp_initial = current_obj * 0.1
    temperature = temp_initial
    cooling_rate = 0.999
    k_start, k_end = 30, 80
    k_current = k_start
    d_min_history = []
    for iteration in range(max_iter):
        k_current = k_start + (k_end - k_start) * iteration / max_iter
        candidate_points = current_points + np.random.normal(0, 0.01, size=current_points.shape)
        candidate_points = np.clip(candidate_points, 0.001, 0.999)
        candidate_obj = objective_smoothed(candidate_points, k=k_current)
        delta = candidate_obj - current_obj
        if delta < 0 or random.random() < math.exp(-delta / temperature):
            current_points = candidate_points
            current_obj = candidate_obj
            if current_obj < best_obj:
                best_points = current_points.copy()
                best_obj = current_obj
        points_reshaped = current_points.reshape(-1, 3)
        distances = pdist(points_reshaped)
        d_min = np.min(distances)
        d_min_history.append(d_min)
        if len(d_min_history) > 100:
            d_min_history.pop(0)
            if len(d_min_history) >= 50:
                recent_avg = np.mean(d_min_history[-25:])
                earlier_avg = np.mean(d_min_history[-50:-25])
                if abs(recent_avg - earlier_avg) < 1e-6:
                    temperature *= 1.5
                    reshaped = current_points.reshape(-1,3)
                    noisy = add_coulomb_noise(reshaped, strength=0.005)
                    current_points = noisy.flatten()
        temperature *= cooling_rate
        if temperature < temp_initial * 0.01 and iteration % 200 == 0:
            try:
                result = minimize(objective_smoothed, current_points, method='L-BFGS-B',
                                  args=(k_current,50), bounds=[(0.001,0.999)]*len(current_points))
                if result.success and result.fun < current_obj:
                    current_points = result.x
                    current_obj = result.fun
                    if current_obj < best_obj:
                        best_points = current_points.copy()
                        best_obj = current_obj
            except:
                pass
        if temperature < 1e-6:
            break
    return best_points.reshape(-1, 3)

def run_packing():
    n = 14
    initial_halton = halton_sequence_3d(n)
    noise_scale = 0.05
    initial_points = initial_halton + np.random.normal(0, noise_scale, size=initial_halton.shape)
    initial_points = np.clip(initial_points, 0.01, 0.99)
    optimized_points = simulated_annealing_with_refinement(initial_points)
    final_points = np.clip(optimized_points, 0.001, 0.999)
    if not is_valid_points(final_points):
        final_points = initial_points
    if not is_valid_points(final_points):
        final_points = halton_sequence_3d(n)
    return final_points