def solve_tsp(dist_matrix):
    # 算法描述：基于深度分析的最优算法改进版本
    # 改进重点: 1. 搜索策略优化方向 - 参数自适应和多样性保持; 2. 启发式优化方向 - 触发条件优化
    # 改进方法: 1. 引入基于城市分布熵的多样性度量和自适应逃逸策略; 2. 基于适应度差异的局部搜索触发条件
    # 预期效果: 提高搜索效率和解的质量，增强跳出局部最优能力，同时减少不必要的计算开销

    import random
    import numpy as np
    import math
    # The outer search is controlled by its iteration count.

    iteration_tracker = globals().get("_iteration_tracker")
    fast_path_length = globals().get("_fast_path_length")

    def tracked_iterations(iterations):
        return iteration_tracker.iterations(iterations) if iteration_tracker is not None else iterations

    # === 重要提醒：所有代码都必须在这个函数内部 ===
    # === 禁止在函数外定义任何辅助函数 ===

    ### 统一超参数配置(可以改进优化，以提高解的质量)
    MAX_ITERATIONS = 1000
    MAX_NO_IMPROVEMENT = 100
    POPULATION_SIZE = 100
    ELITE_POOL_SIZE = 10
    K_NEAR = min(20, len(dist_matrix) - 1)
    MIN_MUTATION_RATE = 0.01
    MAX_MUTATION_RATE = 0.9

    n = len(dist_matrix)
    symmetric_distances = all(
        dist_matrix[i][j] == dist_matrix[j][i]
        for i in range(n)
        for j in range(i + 1, n)
    )

    # === 必须初始化的核心变量 ===
    current_path = list(range(n))
    best_path = current_path[:]
    best_score = float('inf')

    # === 路径计算函数 ===
    def calculate_path_length(path):
        if fast_path_length is not None:
            return fast_path_length(path, dist_matrix)
        total = 0
        for i in range(n):
            city_a = path[i]
            city_b = path[(i + 1) % n]
            total += dist_matrix[city_a][city_b]
        return total

    # === 预处理：构建近邻表 ===
    neighbor_lists = []
    for i in range(n):
        distances = [(dist_matrix[i][j], j) for j in range(n) if i != j]
        distances.sort()
        neighbors = [city for _, city in distances[:K_NEAR]]
        neighbor_lists.append(set(neighbors))

    # === 初始化种群：多起点最近邻 + 随机扰动 ===
    def generate_initial_population():
        population = []

        # 多起点最近邻初始化
        start_points = random.sample(range(n), min(10, n))
        for start in start_points:
            path = [start]
            unvisited = set(range(n)) - {start}
            current_city = start
            while unvisited:
                nearest = min(unvisited, key=lambda city: dist_matrix[current_city][city])
                path.append(nearest)
                unvisited.remove(nearest)
                current_city = nearest
            population.append(path)

        # 添加随机个体补足种群大小
        while len(population) < POPULATION_SIZE:
            path = list(range(n))
            random.shuffle(path)
            population.append(path)

        return population

    # === 精英池管理 ===
    elite_pool = []

    def update_elite_pool(population, fitnesses):
        combined = list(zip(population, fitnesses))
        combined.sort(key=lambda x: x[1])
        elite_candidates = combined[:ELITE_POOL_SIZE * 2]
        elite_pool[:] = [ind for ind, _ in elite_candidates[:ELITE_POOL_SIZE]]

    # === 改进1: 基于城市分布熵的多样性保持机制 ===
    def calculate_entropy_diversity(population):
        if not population:
            return 1.0

        # 计算每个位置上各城市的分布频率
        position_freq = np.zeros((n, n))
        for individual in population:
            for pos in range(n):
                city = individual[pos]
                position_freq[pos][city] += 1

        # 归一化为概率
        position_freq /= len(population)

        # 计算熵
        entropy_sum = 0.0
        for pos in range(n):
            for city in range(n):
                p = position_freq[pos][city]
                if p > 0:
                    entropy_sum += -p * math.log(p)

        max_entropy = math.log(n) * n
        if max_entropy == 0:
            return 1.0

        diversity_ratio = entropy_sum / max_entropy
        return diversity_ratio

    # === 参数自适应优化 ===
    def adapt_parameters(progress, stagnation_factor, diversity_ratio):
        # PI-like反馈控制突变率
        alpha = 0.25
        beta = 0.35
        gamma = 0.45

        mutation_rate = 0.05 + alpha * (1 - progress) + beta * stagnation_factor - gamma * diversity_ratio
        mutation_rate = max(MIN_MUTATION_RATE, min(MAX_MUTATION_RATE, mutation_rate))

        # 局部搜索概率受进度和多样性影响
        local_search_prob = 0.1 + 0.5 * progress + 0.2 * (1 - diversity_ratio) + 0.2 * stagnation_factor
        local_search_prob = max(0.0, min(1.0, local_search_prob))

        return mutation_rate, local_search_prob

    # === 精英引导交叉 ===
    def enhanced_elite_crossover(parent1, parent2):
        if not elite_pool:
            return order_crossover(parent1, parent2)

        reference = random.choice(elite_pool)
        child = [-1] * n

        start, end = sorted(random.sample(range(n), 2))
        for i in range(start, end):
            child[i] = reference[i]

        pointer = 0
        for i in range(n):
            if child[i] == -1:
                while parent2[pointer] in child:
                    pointer += 1
                child[i] = parent2[pointer]
                pointer += 1

        return child

    # === 顺序交叉(OX1) ===
    def order_crossover(parent1, parent2):
        start, end = sorted(random.sample(range(n), 2))
        child = [-1] * n
        child[start:end] = parent1[start:end]

        pointer = end
        for city in parent2[end:] + parent2[:end]:
            if city not in child:
                child[pointer % n] = city
                pointer += 1

        return child

    # === 三阶段自适应变异 ===
    def adaptive_mutation(individual, mutation_rate):
        if random.random() > mutation_rate:
            return individual

        rand_val = random.random()
        mutated = individual[:]

        if rand_val < 0.4:
            i, j = random.sample(range(n), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        elif rand_val < 0.7:
            i, j = sorted(random.sample(range(n), 2))
            city = mutated.pop(j)
            mutated.insert(i, city)
        else:
            i, j = sorted(random.sample(range(n), 2))
            mutated[i:j + 1] = reversed(mutated[i:j + 1])

        return mutated

    # === 剪枝2-opt局部搜索 ===
    def pruned_two_opt(path, max_iterations=100):
        best_path = path[:]
        best_distance = calculate_path_length(best_path)
        path_distance = best_distance
        improved = True
        iteration = 0

        while improved and iteration < max_iterations:
            improved = False
            iteration += 1

            for i in range(n - 2):
                for j in range(i + 2, n):
                    if path[j] not in neighbor_lists[path[i]]:
                        continue

                    a, b = path[i], path[i + 1]
                    c, d = path[j], path[(j + 1) % n]

                    old_cost = dist_matrix[a][b] + dist_matrix[c][d]
                    new_cost = dist_matrix[a][c] + dist_matrix[b][d]

                    if new_cost < old_cost:
                        if symmetric_distances:
                            new_distance = path_distance - old_cost + new_cost
                            new_path = None
                        else:
                            new_path = path[:]
                            new_path[i + 1:j + 1] = reversed(new_path[i + 1:j + 1])
                            new_distance = calculate_path_length(new_path)
                        if new_distance < best_distance:
                            if new_path is None:
                                new_path = path[:]
                                new_path[i + 1:j + 1] = reversed(new_path[i + 1:j + 1])
                            best_path = new_path
                            best_distance = new_distance
                            improved = True

            path = best_path[:]
            path_distance = best_distance

        return best_path

    # === 选择操作(锦标赛选择) ===
    def tournament_selection(population, fitnesses, k=3):
        selected = []
        for _ in range(len(population)):
            candidates = random.sample(list(zip(population, fitnesses)), min(k, len(population)))
            winner = min(candidates, key=lambda x: x[1])
            selected.append(winner[0][:])
        return selected

    # === 改进2: 自适应逃逸策略 ===
    def adaptive_escape_strategy(population, fitnesses, diversity_ratio):
        num_to_perturb = max(5, int(POPULATION_SIZE * (1 - diversity_ratio)))
        indices_to_perturb = random.sample(range(POPULATION_SIZE), min(num_to_perturb, POPULATION_SIZE))

        for idx in indices_to_perturb:
            path = population[idx][:]
            # 根据多样性动态调整扰动强度
            perturbation_intensity = 1 if diversity_ratio < 0.3 else 2

            if perturbation_intensity == 1:
                # 轻度扰动：2-opt优化
                path = pruned_two_opt(path, max_iterations=20)
            else:
                # 重度扰动：路径片段反转
                start, end = sorted(random.sample(range(n), 2))
                path[start:end + 1] = reversed(path[start:end + 1])

            population[idx] = path
            fitnesses[idx] = calculate_path_length(path)

    # === 改进3: 基于适应度差异的局部搜索触发条件 ===
    def fitness_difference_based_local_search(individual, elite_reference, fitness_diff_threshold):
        # 计算个体与精英参考解的适应度差异
        individual_fitness = calculate_path_length(individual)
        elite_fitness = calculate_path_length(elite_reference)
        fitness_diff = abs(individual_fitness - elite_fitness) / max(elite_fitness, 1)

        # 适应度差异越大，越需要局部搜索来优化
        return fitness_diff > fitness_diff_threshold

    # === 主演化循环 ===
    population = generate_initial_population()
    fitnesses = [calculate_path_length(ind) for ind in population]

    min_idx = fitnesses.index(min(fitnesses))
    if fitnesses[min_idx] < best_score:
        best_score = fitnesses[min_idx]
        best_path = population[min_idx][:]

    update_elite_pool(population, fitnesses)

    no_improvement_count = 0

    for generation in tracked_iterations(range(MAX_ITERATIONS)):

        progress = generation / MAX_ITERATIONS
        stagnation_factor = min(1.0, no_improvement_count / MAX_NO_IMPROVEMENT)
        diversity_ratio = calculate_entropy_diversity(population)

        mutation_rate, base_local_search_prob = adapt_parameters(progress, stagnation_factor, diversity_ratio)

        selected = tournament_selection(population, fitnesses)

        new_population = []
        for i in range(0, len(selected), 2):
            parent1 = selected[i]
            parent2 = selected[(i + 1) % len(selected)]

            child1 = enhanced_elite_crossover(parent1, parent2)
            child2 = enhanced_elite_crossover(parent2, parent1)

            child1 = adaptive_mutation(child1, mutation_rate)
            child2 = adaptive_mutation(child2, mutation_rate)

            # 改进3: 基于适应度差异的局部搜索触发条件
            if elite_pool:
                elite_reference = elite_pool[0]  # 使用最佳精英作为参考
                fitness_diff_threshold = 0.1 * (1 - progress)  # 随着迭代进展降低阈值

                # 根据适应度差异调整局部搜索概率
                if fitness_difference_based_local_search(child1, elite_reference, fitness_diff_threshold):
                    local_search_prob = min(1.0, base_local_search_prob * 1.3)
                else:
                    local_search_prob = base_local_search_prob * 0.7

                if random.random() < local_search_prob:
                    child1 = pruned_two_opt(child1, max_iterations=50)

                if fitness_difference_based_local_search(child2, elite_reference, fitness_diff_threshold):
                    local_search_prob = min(1.0, base_local_search_prob * 1.3)
                else:
                    local_search_prob = base_local_search_prob * 0.7

                if random.random() < local_search_prob:
                    child2 = pruned_two_opt(child2, max_iterations=50)

            new_population.extend([child1, child2])

        combined = population + new_population
        combined_fitnesses = [calculate_path_length(ind) for ind in combined]
        sorted_combined = sorted(zip(combined, combined_fitnesses), key=lambda x: x[1])
        population = [ind for ind, _ in sorted_combined[:POPULATION_SIZE]]
        fitnesses = [fit for _, fit in sorted_combined[:POPULATION_SIZE]]

        min_idx = fitnesses.index(min(fitnesses))
        if fitnesses[min_idx] < best_score:
            best_score = fitnesses[min_idx]
            best_path = population[min_idx][:]
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        update_elite_pool(population, fitnesses)

        if no_improvement_count >= MAX_NO_IMPROVEMENT:
            # 改进2: 使用自适应逃逸策略
            adaptive_escape_strategy(population, fitnesses, diversity_ratio)
            no_improvement_count = 0

    final_path = pruned_two_opt(best_path, max_iterations=100)

    # 验证路径有效性
    assert len(final_path) == n, "路径长度错误"
    assert set(final_path) == set(range(n)), "路径包含无效城市"
    assert len(set(final_path)) == n, "路径包含重复城市"

    return final_path
