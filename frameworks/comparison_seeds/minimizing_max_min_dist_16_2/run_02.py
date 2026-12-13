# EVOLVE-BLOCK-START
# simulated_annealing_optimizer.py - 模拟退火 + 局部搜索优化
# MinimizeMaxMinDist(n=16, d=2): 最小化 (d_max/d_min)²

import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize
import random
import math


def run_packing() -> np.ndarray:
    """
    使用模拟退火 + L-BFGS-B 局部精修求解点分布问题。
    目标：最小化 combined_score = (d_max/d_min)²

    Returns:
        points: np.ndarray of shape (16, 2)，坐标范围 [0, 1]
    """
    np.random.seed(42)
    random.seed(42)

    def compute_min_max_ratio(points):
        """计算 min_dist / max_dist 比值"""
        if len(points) < 2:
            return 0.0
        distances = pdist(points)
        d_min = np.min(distances)
        d_max = np.max(distances)
        if d_max == 0:
            return 0.0
        return d_min / d_max

    def compute_combined_score(points):
        """计算 combined_score = (d_max/d_min)²"""
        ratio = compute_min_max_ratio(points)
        if ratio == 0:
            return 1e6
        return (1.0 / ratio) ** 2

    def neighbor_move(points, step_size=0.03):
        """生成邻域解：随机扰动一个点"""
        new_points = points.copy()
        idx = random.randint(0, len(points) - 1)
        new_points[idx] += np.random.normal(0, step_size, 2)
        new_points[idx] = np.clip(new_points[idx], 0, 1)
        return new_points

    def simulated_annealing(initial_points, max_iter=60000):
        """模拟退火主循环"""
        current_points = initial_points.copy()
        current_ratio = compute_min_max_ratio(current_points)

        # 退火参数
        temperature = 1.0
        cooling_rate = 0.99975
        min_temperature = 1e-12

        best_points = current_points.copy()
        best_ratio = current_ratio

        for iteration in range(max_iter):
            # 动态步长：温度越低步长越小
            step_size = 0.015 * (temperature ** 0.3) + 0.005

            new_points = neighbor_move(current_points, step_size)
            new_ratio = compute_min_max_ratio(new_points)

            # 接受或拒绝新解
            if new_ratio > current_ratio:
                current_points = new_points
                current_ratio = new_ratio
                if new_ratio > best_ratio:
                    best_points = new_points.copy()
                    best_ratio = new_ratio
            else:
                delta = new_ratio - current_ratio
                if delta < 0:
                    acceptance_prob = math.exp(delta * 100 / max(temperature, 1e-10))
                    if random.random() < acceptance_prob:
                        current_points = new_points
                        current_ratio = new_ratio

            # 降温
            temperature *= cooling_rate
            if temperature < min_temperature:
                temperature = min_temperature

            # 周期性重置到最优解
            if iteration % 3000 == 0 and iteration > 0:
                current_points = best_points.copy()
                current_ratio = best_ratio

        return best_points

    # 六角网格初始化
    def hex_init():
        points = []
        for i in range(4):
            for j in range(4):
                offset = 0.125 if i % 2 == 1 else 0
                x = (j + 0.5) / 4.0 + offset * 0.5
                y = (i + 0.5) / 4.0
                points.append([x, y])
        points = np.array(points[:16])
        points += np.random.normal(0, 0.02, points.shape)
        return np.clip(points, 0.02, 0.98)

    # 初始化
    initial_points = hex_init()

    # 模拟退火
    sa_points = simulated_annealing(initial_points)
    best_score = compute_combined_score(sa_points)
    best_points = sa_points.copy()

    # 多次重启
    for restart in range(5):
        restart_points = best_points + np.random.normal(0, 0.015, (16, 2))
        restart_points = np.clip(restart_points, 0, 1)

        sa_result = simulated_annealing(restart_points, 40000)
        score = compute_combined_score(sa_result)

        if score < best_score:
            best_score = score
            best_points = sa_result.copy()

    # L-BFGS-B 精修
    bounds = [(0, 1)] * 32

    def objective(x_flat):
        points = x_flat.reshape(-1, 2)
        points = np.clip(points, 0, 1)
        return compute_combined_score(points)

    for _ in range(5):
        try:
            result = minimize(
                objective,
                best_points.flatten(),
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 500, 'ftol': 1e-12}
            )

            if result.fun < best_score:
                best_score = result.fun
                best_points = result.x.reshape(-1, 2)
                best_points = np.clip(best_points, 0, 1)
        except:
            pass

        # 扰动重启
        x0 = best_points.flatten() + np.random.normal(0, 0.03, 32)
        x0 = np.clip(x0, 0, 1)

        try:
            result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds,
                              options={'maxiter': 300, 'ftol': 1e-12})
            if result.fun < best_score:
                best_score = result.fun
                best_points = result.x.reshape(-1, 2)
                best_points = np.clip(best_points, 0, 1)
        except:
            pass

    return best_points

# EVOLVE-BLOCK-END

def min_max_dist_dim2_16():
    return run_packing()
# EVOLVE-BLOCK-END
