# EVOLVE-BLOCK-START
# cmaes_optimizer.py - CMA-ES 协方差矩阵自适应进化策略
# MinimizeMaxMinDist(n=16, d=2): 最小化 (d_max/d_min)²

import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import minimize
import random


def run_packing() -> np.ndarray:
    """
    使用 CMA-ES (协方差矩阵自适应进化策略) 求解点分布问题。
    CMA-ES 是目前最强大的无导数优化算法之一。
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

    def cmaes_optimize(x0, sigma0=0.3, max_iter=500):
        """
        简化版 CMA-ES 实现

        参数:
            x0: 初始解
            sigma0: 初始步长
            max_iter: 最大迭代次数
        """
        n = len(x0)

        # 策略参数
        lambda_ = 4 + int(3 * np.log(n))  # 种群大小
        mu = lambda_ // 2  # 父代数量

        # 权重
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights = weights / np.sum(weights)
        mu_eff = 1.0 / np.sum(weights ** 2)

        # 学习率
        cc = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        cs = (mu_eff + 2) / (n + mu_eff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        cmu = min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
        damps = 1 + 2 * max(0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + cs

        # 初始化
        xmean = x0.copy()
        sigma = sigma0
        C = np.eye(n)
        pc = np.zeros(n)
        ps = np.zeros(n)

        chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

        best_x = x0.copy()
        best_f = objective(x0)

        for iteration in range(max_iter):
            # 生成候选解
            arz = np.random.randn(lambda_, n)

            try:
                # Cholesky 分解
                B = np.linalg.cholesky(C).T
            except:
                C = np.eye(n)
                B = np.eye(n)

            arx = np.zeros((lambda_, n))
            for k in range(lambda_):
                arx[k] = xmean + sigma * B.dot(arz[k])
                # 边界处理
                arx[k] = np.clip(arx[k], 0, 1)

            # 评估
            arfitness = np.array([objective(x) for x in arx])

            # 排序
            arindex = np.argsort(arfitness)

            # 更新最优
            if arfitness[arindex[0]] < best_f:
                best_f = arfitness[arindex[0]]
                best_x = arx[arindex[0]].copy()

            # 更新均值
            xold = xmean.copy()
            xmean = np.zeros(n)
            for i in range(mu):
                xmean += weights[i] * arx[arindex[i]]

            # 更新进化路径
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mu_eff) * np.linalg.solve(B, (xmean - xold) / sigma)

            hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (iteration + 1))) < (1.4 + 2 / (n + 1)) * chiN

            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mu_eff) * (xmean - xold) / sigma

            # 更新协方差矩阵
            artmp = (arx[arindex[:mu]] - xold) / sigma
            C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)

            for i in range(mu):
                C += cmu * weights[i] * np.outer(artmp[i], artmp[i])

            # 更新步长
            sigma = sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            sigma = min(sigma, 0.5)  # 限制步长

            # 收敛检查
            if sigma < 1e-10:
                break

        return best_x, best_f

    # 多种初始化
    def hex_init():
        points = []
        for i in range(4):
            for j in range(4):
                offset = 0.125 if i % 2 == 1 else 0
                x = (j + 0.5) / 4.0 + offset * 0.5
                y = (i + 0.5) / 4.0
                points.extend([x, y])
        return np.clip(np.array(points) + np.random.normal(0, 0.02, 32), 0.02, 0.98)

    def spiral_init():
        import math
        golden_ratio = (1 + math.sqrt(5)) / 2
        points = []
        for i in range(16):
            theta = 2 * math.pi * i / golden_ratio
            radius = math.sqrt(i / 15) if i > 0 else 0
            x = 0.5 + 0.4 * radius * math.cos(theta)
            y = 0.5 + 0.4 * radius * math.sin(theta)
            points.extend([x, y])
        return np.clip(np.array(points), 0.02, 0.98)

    best_points = None
    best_score = float('inf')

    # 从多个初始点运行 CMA-ES
    init_methods = [hex_init, spiral_init]

    for init_func in init_methods:
        x0 = init_func()

        for sigma in [0.2, 0.3, 0.4]:
            try:
                result_x, result_f = cmaes_optimize(x0, sigma0=sigma, max_iter=400)
                if result_f < best_score:
                    best_score = result_f
                    best_points = result_x.reshape(-1, 2)
                    best_points = np.clip(best_points, 0, 1)
            except:
                pass

    if best_points is None:
        best_points = hex_init().reshape(-1, 2)
        best_score = objective(best_points.flatten())

    # L-BFGS-B 精修
    bounds = [(0, 1)] * 32

    for _ in range(15):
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

    return best_points

# EVOLVE-BLOCK-END

def min_max_dist_dim2_16():
    return run_packing()
# EVOLVE-BLOCK-END
