import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.distance import pdist
import random
import math


# ===== 点分布辅助函数 =====
import numpy as np
from scipy.spatial.distance import pdist

def compute_min_max_ratio(points):
    """计算点集的最小距离与最大距离之比"""
    if len(points) < 2:
        return 0.0
    distances = pdist(points)
    d_min = np.min(distances)
    d_max = np.max(distances)
    if d_max == 0:
        return 0.0
    return d_min / d_max

def compute_combined_score(points):
    """计算 combined_score = (d_max / d_min)^2"""
    ratio = compute_min_max_ratio(points)
    if ratio == 0:
        return 1e6
    return (1.0 / ratio) ** 2

def is_valid_points(points):
    """验证点集是否合法（16个点，坐标在[0,1]内）"""
    if points.shape != (16, 2):
        return False
    if np.any(points < 0) or np.any(points > 1):
        return False
    return True
# ===== 点分布辅助函数结束 =====


def generate_hexagonal_grid(n=16):
    """生成六角网格扰动初始解"""
    points = []
    rows = int(np.sqrt(n))
    cols = int(np.ceil(n / rows))

    dx = 1.0 / (cols + 1)
    dy = 1.0 / (rows + 1)

    for i in range(rows):
        for j in range(cols):
            x = (j + 0.5) * dx
            y = (i + 0.5) * dy
            if len(points) >= n:
                break
            points.append([x, y])
        if len(points) >= n:
            break

    # 添加扰动
    for i in range(len(points)):
        points[i][0] += np.random.uniform(-0.02, 0.02)
        points[i][1] += np.random.uniform(-0.02, 0.02)

    points = np.clip(points, 0.01, 0.99)
    return np.array(points[:n])

def generate_golden_spiral(n=16):
    """生成黄金螺旋初始解"""
    points = []
    golden_angle = np.pi * (3 - np.sqrt(5))
    for i in range(n):
        theta = i * golden_angle
        r = np.sqrt(i / float(n))
        x = 0.5 + 0.45 * r * np.cos(theta)
        y = 0.5 + 0.45 * r * np.sin(theta)
        points.append([x, y])
    return np.clip(np.array(points), 0.01, 0.99)

def generate_distorted_grid(n=16):
    """生成扭曲4x4网格初始解"""
    points = []
    grid_size = 4
    step = 1.0 / (grid_size + 1)

    for i in range(grid_size):
        for j in range(grid_size):
            base_x = (j + 1) * step
            base_y = (i + 1) * step
            # 添加扭曲
            x = base_x + 0.05 * np.sin(base_x * np.pi) * np.cos(base_y * np.pi)
            y = base_y + 0.05 * np.cos(base_x * np.pi) * np.sin(base_y * np.pi)
            points.append([x, y])

    return np.clip(np.array(points), 0.01, 0.99)

def generate_boundary_internal_mix(n=16):
    """生成边界-内部混合初始解"""
    points = []
    # 4个角落点
    corner_points = [[0.02, 0.02], [0.98, 0.02], [0.02, 0.98], [0.98, 0.98]]
    points.extend(corner_points)

    # 4条边上的点
    edge_points = [
        [0.25, 0.02], [0.5, 0.02], [0.75, 0.02],  # 底边
        [0.02, 0.25], [0.02, 0.5], [0.02, 0.75],  # 左边
        [0.98, 0.25], [0.98, 0.5], [0.98, 0.75],  # 右边
        [0.25, 0.98], [0.5, 0.98], [0.75, 0.98]   # 顶边
    ]
    points.extend(edge_points)

    # 内部点
    internal_count = n - len(points)
    for _ in range(internal_count):
        x = np.random.uniform(0.15, 0.85)
        y = np.random.uniform(0.15, 0.85)
        points.append([x, y])

    return np.clip(np.array(points), 0.01, 0.99)

def generate_halton_relaxed(n=16):
    """生成Halton序列松弛初始解"""
    def halton_2d(index, base1=2, base2=3):
        def halton_1d(index, base):
            result = 0
            f = 1.0 / base
            i = index
            while i > 0:
                result += f * (i % base)
                i = i // base
                f = f / base
            return result

        x = halton_1d(index, base1)
        y = halton_1d(index, base2)
        return x, y

    points = []
    for i in range(n):
        x, y = halton_2d(i + 1)
        points.append([x, y])

    # 添加轻微扰动
    for i in range(len(points)):
        points[i][0] += np.random.uniform(-0.01, 0.01)
        points[i][1] += np.random.uniform(-0.01, 0.01)

    return np.clip(np.array(points), 0.01, 0.99)

def generate_circular_projection(n=16):
    """生成环形投影初始解"""
    points = []
    # 中心点
    points.append([0.5, 0.5])

    # 环形分布
    remaining = n - 1
    for i in range(remaining):
        angle = 2 * np.pi * i / remaining
        radius = 0.4 * np.sqrt(i / (remaining - 1))  # 渐进半径
        x = 0.5 + radius * np.cos(angle)
        y = 0.5 + radius * np.sin(angle)
        points.append([x, y])

    return np.clip(np.array(points), 0.01, 0.99)

def repair_points(points):
    """修复点集，确保没有重合点和边界违规"""
    points = np.copy(points)
    n = len(points)

    # 确保边界合规
    points = np.clip(points, 0.01, 0.99)

    # 检查并分离重合点
    distances = pdist(points)
    min_dist_threshold = 0.005  # 最小允许距离

    # 如果存在太近的点，稍微移动它们
    coords = points.copy()
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < min_dist_threshold:
                # 沿着两点连线方向推开
                direction = coords[i] - coords[j]
                if np.linalg.norm(direction) == 0:
                    direction = np.random.rand(2) - 0.5
                direction = direction / np.linalg.norm(direction)

                coords[i] += direction * (min_dist_threshold - dist) / 2
                coords[j] -= direction * (min_dist_threshold - dist) / 2

    # 再次确保边界合规
    coords = np.clip(coords, 0.01, 0.99)
    return coords

def configuration_hash(points):
    """生成配置哈希用于去重"""
    # 计算距离分位数特征
    distances = pdist(points)
    dist_features = tuple(np.round(np.percentile(distances, [25, 50, 75]), decimals=4))

    # 计算边界签名
    boundary_signature = tuple(
        sorted([(round(p[0], 3), round(p[1], 3)) for p in points if
                p[0] < 0.05 or p[0] > 0.95 or p[1] < 0.05 or p[1] > 0.95])
    )

    return hash((dist_features, boundary_signature))

def light_relax(points):
    """轻量级松弛操作"""
    points = np.copy(points)
    n = len(points)

    for _ in range(3):  # 迭代次数
        forces = np.zeros_like(points)

        for i in range(n):
            for j in range(i + 1, n):
                vec = points[i] - points[j]
                dist = np.linalg.norm(vec)
                if dist < 0.05 and dist > 0:  # 排斥近距离点
                    force_mag = 0.001 * (0.05 - dist) / dist
                    forces[i] += force_mag * vec
                    forces[j] -= force_mag * vec

        # 应用力
        points += forces
        points = np.clip(points, 0.01, 0.99)

    return points

def get_closest_and_farthest_pairs(points):
    """获取最近和最远点对索引"""
    distances = pdist(points)
    dist_matrix = np.zeros((len(points), len(points)))
    k = 0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dist_matrix[i, j] = dist_matrix[j, i] = distances[k]
            k += 1

    # 找到最近点对
    closest_idx = np.unravel_index(np.argmin(dist_matrix + np.eye(len(points)) * 1e6), dist_matrix.shape)
    # 找到最远点对
    farthest_idx = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)

    return closest_idx, farthest_idx

def active_mutation_lite(points):
    """轻量级活跃约束变异"""
    points = np.copy(points)
    n = len(points)

    # 获取最近和最远点对
    closest_idx, farthest_idx = get_closest_and_farthest_pairs(points)

    # 分离最近点对
    if closest_idx[0] != closest_idx[1]:
        vec = points[closest_idx[0]] - points[closest_idx[1]]
        dist = np.linalg.norm(vec)
        if dist > 0:
            push_vec = 0.01 * vec / dist  # 推开向量
            points[closest_idx[0]] += push_vec
            points[closest_idx[1]] -= push_vec

    # 轻微收缩最远点对
    if farthest_idx[0] != farthest_idx[1]:
        center = (points[farthest_idx[0]] + points[farthest_idx[1]]) / 2
        pull_factor = 0.005
        points[farthest_idx[0]] = (1 - pull_factor) * points[farthest_idx[0]] + pull_factor * center
        points[farthest_idx[1]] = (1 - pull_factor) * points[farthest_idx[1]] + pull_factor * center

    # 边界滑移：对于靠近边界的点，如果内部空间较大，可以适当调整
    for i in range(n):
        if points[i][0] < 0.05 or points[i][0] > 0.95 or points[i][1] < 0.05 or points[i][1] > 0.95:
            # 尝试向中心方向轻微移动
            center_dir = np.array([0.5, 0.5]) - points[i]
            center_dir_norm = center_dir / (np.linalg.norm(center_dir) + 1e-8)
            points[i] += 0.005 * center_dir_norm

    points = np.clip(points, 0.01, 0.99)
    return points

def force_refine(points, iterations=10):
    """力导向细化"""
    points = np.copy(points)
    n = len(points)

    for _ in range(iterations):
        forces = np.zeros_like(points)

        # 排斥力（基于距离的平方反比）
        for i in range(n):
            for j in range(i + 1, n):
                diff = points[i] - points[j]
                dist_sq = np.sum(diff**2)
                if dist_sq < 1e-6:
                    dist_sq = 1e-6
                force_magnitude = 0.001 / dist_sq
                forces[i] += force_magnitude * diff
                forces[j] -= force_magnitude * diff

        # 边界力（防止点离开边界）
        for i in range(n):
            if points[i][0] < 0.05:
                forces[i][0] += (0.05 - points[i][0]) * 0.1
            elif points[i][0] > 0.95:
                forces[i][0] -= (points[i][0] - 0.95) * 0.1

            if points[i][1] < 0.05:
                forces[i][1] += (0.05 - points[i][1]) * 0.1
            elif points[i][1] > 0.95:
                forces[i][1] -= (points[i][1] - 0.95) * 0.1

        points += forces
        points = np.clip(points, 0.01, 0.99)

    return points

def cma_es_optimize(points, sigma, generations=60):
    """简化的CMA-ES优化"""
    try:
        from scipy.optimize import minimize
        import warnings
        warnings.filterwarnings("ignore")

        def obj_func(flat_points):
            reshaped_points = flat_points.reshape(-1, 2)
            reshaped_points = np.clip(reshaped_points, 0.01, 0.99)
            return compute_combined_score(reshaped_points)

        initial_flat = points.flatten()
        bounds = [(0.01, 0.99)] * len(initial_flat)

        result = minimize(
            obj_func,
            initial_flat,
            method='Powell',  # 使用更稳定的优化器
            options={'maxiter': generations}
        )

        optimized_points = result.x.reshape(-1, 2)
        optimized_points = np.clip(optimized_points, 0.01, 0.99)
        return optimized_points
    except ImportError:
        # 如果无法导入CMA-ES，使用简单的局部搜索
        current_points = np.copy(points)
        best_score = compute_combined_score(current_points)

        for _ in range(generations):
            # 随机扰动
            perturbed = np.copy(current_points)
            noise = np.random.normal(0, sigma, current_points.shape)
            perturbed += noise
            perturbed = np.clip(perturbed, 0.01, 0.99)

            new_score = compute_combined_score(perturbed)
            if new_score < best_score:
                current_points = perturbed
                best_score = new_score

        return current_points

def run_packing():
    n = 16

    # 生成多模板初始候选
    initial_candidates = []

    # 六角网格扰动
    initial_candidates.append(generate_hexagonal_grid())
    initial_candidates.append(repair_points(light_relax(generate_hexagonal_grid())))

    # 黄金螺旋
    initial_candidates.append(generate_golden_spiral())
    initial_candidates.append(repair_points(light_relax(generate_golden_spiral())))

    # 扭曲4x4网格
    initial_candidates.append(generate_distorted_grid())
    initial_candidates.append(repair_points(light_relax(generate_distorted_grid())))

    # 边界-内部混合
    initial_candidates.append(generate_boundary_internal_mix())
    initial_candidates.append(repair_points(light_relax(generate_boundary_internal_mix())))

    # Halton序列松弛
    initial_candidates.append(generate_halton_relaxed())
    initial_candidates.append(repair_points(light_relax(generate_halton_relaxed())))

    # 环形投影
    initial_candidates.append(generate_circular_projection())
    initial_candidates.append(repair_points(light_relax(generate_circular_projection())))

    # 镜像变体
    for candidate in initial_candidates[:6]:  # 只对前6个生成镜像
        mirrored = np.copy(candidate)
        mirrored[:, 0] = 1.0 - mirrored[:, 0]  # 水平翻转
        initial_candidates.append(repair_points(light_relax(mirrored)))

    # 使用配置哈希去重
    unique_candidates = []
    seen_hashes = set()

    for candidate in initial_candidates:
        config_hash = configuration_hash(candidate)
        if config_hash not in seen_hashes:
            seen_hashes.add(config_hash)
            unique_candidates.append(candidate)

    # 保留前12个最优候选
    scored_candidates = [(compute_combined_score(cand), cand) for cand in unique_candidates]
    scored_candidates.sort(key=lambda x: x[0])
    top_candidates = [cand for _, cand in scored_candidates[:12]]

    # 初始化萤火虫算法种群
    population_size = 40
    population = []

    # 使用top_candidates填充部分种群
    for cand in top_candidates:
        population.append(cand)

    # 随机补充剩余个体
    while len(population) < population_size:
        random_candidate = np.random.rand(n, 2)
        random_candidate = repair_points(random_candidate)
        population.append(random_candidate)

    # 萤火虫算法参数
    alpha = 0.35  # 初始吸引力参数
    beta0 = 1.0   # 初始亮度参数
    gamma = 0.65  # 吸引系数
    max_gen = 200

    best_solution = None
    best_score = float('inf')

    for gen in range(max_gen):
        # 更新alpha
        alpha *= 0.98  # 缓慢衰减

        # 计算每个个体的亮度（适应度的倒数）
        fitness_values = [compute_combined_score(ind) for ind in population]
        brightness = [1.0 / (f + 1e-8) for f in fitness_values]

        # 找到当前最优
        current_best_idx = np.argmin(fitness_values)
        if fitness_values[current_best_idx] < best_score:
            best_score = fitness_values[current_best_idx]
            best_solution = np.copy(population[current_best_idx])

        # 萤火虫移动
        new_population = []
        for i in range(population_size):
            new_individual = np.copy(population[i])

            for j in range(population_size):
                if brightness[j] > brightness[i]:  # j比i更亮
                    # 计算距离
                    r = np.linalg.norm(population[i] - population[j])

                    # 更新位置
                    beta = beta0 * np.exp(-gamma * r**2)
                    new_individual += beta * (population[j] - population[i])
                    new_individual += alpha * (np.random.rand(n, 2) - 0.5) * 0.1

            # 应用活跃约束几何校正
            new_individual = active_mutation_lite(new_individual)
            new_individual = repair_points(new_individual)

            new_population.append(new_individual)

        population = new_population

        # 每25代进行结构诊断和重启
        if gen % 25 == 0 and gen > 0:
            # 对最差20%个体进行重启
            num_worst = population_size // 5
            worst_indices = np.argsort(fitness_values)[-num_worst:]

            for idx in worst_indices:
                # 按5:3:2比例选择重启源
                rand_val = np.random.rand()
                if rand_val < 0.5:  # 50%概率从当前最优扰动
                    base = np.copy(best_solution)
                    noise = np.random.normal(0, 0.02, base.shape)
                    new_ind = base + noise
                elif rand_val < 0.8:  # 30%概率从模板重启
                    template_idx = np.random.randint(0, len(top_candidates))
                    new_ind = np.copy(top_candidates[template_idx])
                    noise = np.random.normal(0, 0.015, new_ind.shape)
                    new_ind += noise
                else:  # 20%概率镜像重启
                    base = np.copy(best_solution)
                    new_ind = np.copy(base)
                    new_ind[:, 0] = 1.0 - new_ind[:, 0]  # 水平翻转
                    noise = np.random.normal(0, 0.01, new_ind.shape)
                    new_ind += noise

                new_ind = np.clip(new_ind, 0.01, 0.99)
                new_ind = repair_points(new_ind)
                population[idx] = new_ind

    # 选取前4个精英解进行CMA-ES精修
    final_fitness = [compute_combined_score(ind) for ind in population]
    elite_indices = np.argsort(final_fitness)[:4]
    elite_solutions = [population[i] for i in elite_indices]

    refined_solutions = []
    for sol in elite_solutions:
        # 计算sigma基于当前最优d_min
        d_min = np.min(pdist(sol))
        sigma = min(0.12, max(0.035, 0.45 * d_min))

        refined_sol = cma_es_optimize(sol, sigma, generations=80)
        refined_solutions.append(refined_sol)

    # 从精炼解中选择最优
    refined_scores = [compute_combined_score(sol) for sol in refined_solutions]
    best_refined_idx = np.argmin(refined_scores)
    best_solution = refined_solutions[best_refined_idx]

    # 对最佳解执行L-BFGS-B扰动重启
    for _ in range(3):
        perturbed = np.copy(best_solution)
        perturbed += np.random.normal(0, 0.01, perturbed.shape)
        perturbed = np.clip(perturbed, 0.01, 0.99)

        def obj_func(flat_points):
            reshaped_points = flat_points.reshape(-1, 2)
            reshaped_points = np.clip(reshaped_points, 0.01, 0.99)
            return compute_combined_score(reshaped_points)

        try:
            result = minimize(
                obj_func,
                perturbed.flatten(),
                method='L-BFGS-B',
                options={'maxiter': 50}
            )

            improved_solution = result.x.reshape(-1, 2)
            improved_solution = np.clip(improved_solution, 0.01, 0.99)

            if compute_combined_score(improved_solution) < compute_combined_score(best_solution):
                best_solution = improved_solution
        except:
            continue

    # 最终SLSQP优化
    def obj_func_slsqp(x):
        points = x.reshape(-1, 2)
        points = np.clip(points, 0.01, 0.99)
        return compute_combined_score(points)

    try:
        result = minimize(
            obj_func_slsqp,
            best_solution.flatten(),
            method='SLSQP',
            options={'maxiter': 100}
        )

        final_solution = result.x.reshape(-1, 2)
        final_solution = np.clip(final_solution, 0.01, 0.99)

        if compute_combined_score(final_solution) < compute_combined_score(best_solution):
            best_solution = final_solution
    except:
        pass  # 如果SLSQP失败，使用之前的最佳解

    # 最后的micro-tune
    current_best = np.copy(best_solution)
    no_improvement_count = 0
    max_no_improvement = 8

    for iteration in range(32):
        # 尝试不同的微调策略
        candidate = active_mutation_lite(current_best)
        candidate = force_refine(candidate, iterations=3)
        candidate = repair_points(candidate)

        if compute_combined_score(candidate) < compute_combined_score(current_best):
            current_best = candidate
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if no_improvement_count >= max_no_improvement:
            break

    # 确保最终解合法
    final_points = np.clip(current_best, 0.01, 0.99)

    # 最终验证
    if not is_valid_points(final_points):
        # 如果不合法，返回最初的最优解
        final_points = best_solution

    # 确保返回的是numpy数组
    points = np.array(final_points)

    return points