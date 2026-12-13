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

    def cmaes_optimize(x0, sigma0=0.3, max_iter=500):
        n = len(x0)
        lambda_ = 4 + int(3 * np.log(n))
        mu = lambda_ // 2
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights = weights / np.sum(weights)
        mu_eff = 1.0 / np.sum(weights ** 2)
        cc = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        cs = (mu_eff + 2) / (n + mu_eff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        cmu = min(1 - c1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
        damps = 1 + 2 * max(0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + cs
        xmean = x0.copy()
        sigma = sigma0
        C = np.eye(n)
        pc = np.zeros(n)
        ps = np.zeros(n)
        chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        best_x = x0.copy()
        best_f = objective(x0)
        for iteration in range(max_iter):
            arz = np.random.randn(lambda_, n)
            try:
                B = np.linalg.cholesky(C).T
            except:
                C = np.eye(n)
                B = np.eye(n)
            arx = np.zeros((lambda_, n))
            for k in range(lambda_):
                arx[k] = xmean + sigma * B.dot(arz[k])
                arx[k] = np.clip(arx[k], 0, 1)
            arfitness = np.array([objective(x) for x in arx])
            arindex = np.argsort(arfitness)
            if arfitness[arindex[0]] < best_f:
                best_f = arfitness[arindex[0]]
                best_x = arx[arindex[0]].copy()
            xold = xmean.copy()
            xmean = np.zeros(n)
            for i in range(mu):
                xmean += weights[i] * arx[arindex[i]]
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mu_eff) * np.linalg.solve(B, (xmean - xold) / sigma)
            hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (iteration + 1))) < (1.4 + 2 / (n + 1)) * chiN
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mu_eff) * (xmean - xold) / sigma
            artmp = (arx[arindex[:mu]] - xold) / sigma
            C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
            for i in range(mu):
                C += cmu * weights[i] * np.outer(artmp[i], artmp[i])
            sigma = sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            sigma = min(sigma, 0.5)
            if sigma < 1e-10:
                break
        return best_x, best_f

    def sphere_init():
        points = []
        phi = np.pi * (3 - np.sqrt(5))
        for i in range(14):
            y = 1 - (i / 13.0) * 2
            radius = np.sqrt(1 - y*y)
            theta = phi * i
            x = np.cos(theta) * radius
            z = np.sin(theta) * radius
            points.extend([x, y, z])
        points = np.array(points).reshape(-1,3)
        points = points * 0.45 + 0.5
        points += np.random.normal(0, 0.02, points.shape)
        return np.clip(points, 0.02, 0.98)

    def halton_init():
        def halton(idx, base):
            res = 0.0
            f = 1.0 / base
            i = idx
            while i > 0:
                res += f * (i % base)
                i //= base
                f /= base
            return res
        points = np.array([[halton(i+1,2), halton(i+1,3), halton(i+1,5)] for i in range(14)])
        return np.clip(points, 0.02, 0.98)

    best_points = None
    best_score = float('inf')
    init_methods = [sphere_init, halton_init]
    for init_func in init_methods:
        x0 = init_func().flatten()
        for sigma in [0.2, 0.3, 0.4]:
            try:
                result_x, result_f = cmaes_optimize(x0, sigma0=sigma, max_iter=400)
                if result_f < best_score:
                    best_score = result_f
                    best_points = result_x.reshape(-1, 3)
                    best_points = np.clip(best_points, 0, 1)
            except:
                pass
    if best_points is None:
        best_points = sphere_init()
        best_score = objective(best_points.flatten())
    bounds = [(0,1)] * 42
    for _ in range(15):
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
    return best_points