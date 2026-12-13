# EVOLVE-BLOCK-START
# firefly_optimizer.py - 萤火虫算法优化器 (Firefly Algorithm)
# MinimizeMaxMinDist(n=16, d=2): 最小化 (d_max/d_min)²

import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize
import random


def run_packing() -> np.ndarray:
    """
    使用萤火虫算法 (Firefly Algorithm) 求解点分布问题。
    萤火虫算法模拟萤火虫之间的吸引行为，亮度高的吸引亮度低的。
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

    def objective(x_flat):
        """目标函数：最小化 (d_max/d_min)²"""
        points = x_flat.reshape(-1, 2)
        points = np.clip(points, 0, 1)
        ratio = compute_min_max_ratio(points)
        if ratio == 0:
            return 1e6
        return (1.0 / ratio) ** 2

    def firefly_algorithm(n_fireflies=40, max_iter=300, alpha=0.5, beta0=1.0, gamma=1.0):
        """
        萤火虫算法

        参数:
            n_fireflies: 萤火虫数量
            max_iter: 最大迭代次数
            alpha: 随机因子
            beta0: 最大吸引度
            gamma: 光吸收系数
        """
        dim = 32  # 16 points * 2 coordinates

        # 初始化萤火虫位置
        fireflies = np.random.uniform(0.05, 0.95, (n_fireflies, dim))

        # 添加结构化初始化
        # 六角网格
        hex_init = []
        for i in range(4):
            for j in range(4):
                offset = 0.125 if i % 2 == 1 else 0
                x = (j + 0.5) / 4.0 + offset * 0.5
                y = (i + 0.5) / 4.0
                hex_init.extend([x, y])
        fireflies[0] = np.array(hex_init) + np.random.normal(0, 0.02, dim)
        fireflies[0] = np.clip(fireflies[0], 0, 1)

        # 螺旋初始化
        import math
        golden_ratio = (1 + math.sqrt(5)) / 2
        spiral_init = []
        for i in range(16):
            theta = 2 * math.pi * i / golden_ratio
            radius = math.sqrt(i / 15) if i > 0 else 0
            x = 0.5 + 0.4 * radius * math.cos(theta)
            y = 0.5 + 0.4 * radius * math.sin(theta)
            spiral_init.extend([x, y])
        fireflies[1] = np.array(spiral_init)
        fireflies[1] = np.clip(fireflies[1], 0, 1)

        # 计算初始亮度（适应度的倒数，越小越亮）
        light_intensity = np.array([objective(f) for f in fireflies])

        # 记录最优
        best_idx = np.argmin(light_intensity)
        best_firefly = fireflies[best_idx].copy()
        best_intensity = light_intensity[best_idx]

        for iteration in range(max_iter):
            # 自适应参数
            alpha_t = alpha * (0.9 ** iteration)  # 递减随机因子

            for i in range(n_fireflies):
                for j in range(n_fireflies):
                    # 如果 j 比 i 更亮（目标值更小）
                    if light_intensity[j] < light_intensity[i]:
                        # 计算距离
                        r = np.linalg.norm(fireflies[i] - fireflies[j])

                        # 计算吸引度
                        beta = beta0 * np.exp(-gamma * r ** 2)

                        # 移动 i 向 j
                        fireflies[i] = fireflies[i] + beta * (fireflies[j] - fireflies[i]) + \
                                       alpha_t * (np.random.random(dim) - 0.5)

                        # 边界处理
                        fireflies[i] = np.clip(fireflies[i], 0, 1)

                        # 更新亮度
                        light_intensity[i] = objective(fireflies[i])

            # 更新全局最优
            current_best_idx = np.argmin(light_intensity)
            if light_intensity[current_best_idx] < best_intensity:
                best_intensity = light_intensity[current_best_idx]
                best_firefly = fireflies[current_best_idx].copy()

            # 周期性地将最差的萤火虫移动到最优附近
            if iteration % 50 == 0:
                worst_indices = np.argsort(light_intensity)[-5:]
                for idx in worst_indices:
                    fireflies[idx] = best_firefly + np.random.normal(0, 0.1, dim)
                    fireflies[idx] = np.clip(fireflies[idx], 0, 1)
                    light_intensity[idx] = objective(fireflies[idx])

        return best_firefly.reshape(-1, 2), best_intensity

    # 运行萤火虫算法
    best_points, best_score = firefly_algorithm(n_fireflies=50, max_iter=400)

    # 多次运行
    for _ in range(3):
        result_points, result_score = firefly_algorithm(n_fireflies=35, max_iter=250)
        if result_score < best_score:
            best_score = result_score
            best_points = result_points.copy()

    # L-BFGS-B 精修
    bounds = [(0, 1)] * 32

    for _ in range(10):
        try:
            result = minimize(
                objective, best_points.flatten(),
                method='L-BFGS-B', bounds=bounds,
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
                              options={'maxiter': 300})
            if result.fun < best_score:
                best_score = result.fun
                best_points = result.x.reshape(-1, 2)
                best_points = np.clip(best_points, 0, 1)
        except:
            pass

    # SLSQP 最终精修
    try:
        result = minimize(
            objective, best_points.flatten(),
            method='SLSQP', bounds=bounds,
            options={'maxiter': 300, 'ftol': 1e-12}
        )
        if result.fun < best_score:
            best_points = result.x.reshape(-1, 2)
            best_points = np.clip(best_points, 0, 1)
    except:
        pass

    return best_points

# EVOLVE-BLOCK-END