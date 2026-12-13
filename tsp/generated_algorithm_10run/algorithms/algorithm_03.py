def solve_tsp(dist_matrix):
    # 算法描述：当前最优算法的优化版本
    # 优化重点：1) 优化参数配置适应城市规模；2) 增强局部搜索效率；3) 改进精英池管理；4) 优化变异算子
    # 优化方法：1) 调整迭代次数和种群规模；2) 限制2-opt最大迭代次数；3) 改进精英池更新策略；4) 增强变异多样性

    import random
    # The outer search is controlled by its iteration count.

    iteration_tracker = globals().get("_iteration_tracker")
    fast_path_length = globals().get("_fast_path_length")

    def tracked_iterations(iterations):
        return iteration_tracker.iterations(iterations) if iteration_tracker is not None else iterations

    # === 重要提醒：所有代码都必须在这个函数内部,并且所有需要使用的函数必须提前定义 ===
    # === 禁止在函数外定义任何辅助函数 ===

    ### 统一超参数配置(针对城市规模优化)
    MAX_ITERATIONS = 1000
    MAX_NO_IMPROVEMENT = 80  # Controls escape adaptation; it does not stop the outer loop.
    POPULATION_SIZE = 150  # 适度增加种群规模以提高搜索能力
    ELITE_POOL_SIZE = 35  # 适度增加精英池容量以提高多样性
    K_NEAR = min(25, len(dist_matrix) - 1)  # 优化近邻数量
    MIN_MUTATION_RATE = 0.015  # 最小变异率
    MAX_MUTATION_RATE = 0.35  # 最大变异率
    LOCAL_SEARCH_MAX_ITERATIONS = 80  # 限制局部搜索迭代次数，不超过80次

    n = len(dist_matrix)
    symmetric_distances = all(
        dist_matrix[i][j] == dist_matrix[j][i]
        for i in range(n)
        for j in range(i + 1, n)
    )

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

    # === 必须初始化的核心变量 ===
    current_path = list(range(n))
    best_path = current_path[:]
    best_score = calculate_path_length(current_path)

    # === 改进1: 预处理构建高效近邻表 ===
    neighbor_lists = []
    for i in range(n):
        distances = [(dist_matrix[i][j], j) for j in range(n) if i != j]
        distances.sort()
        neighbors = [city for _, city in distances[:K_NEAR]]
        neighbor_lists.append(set(neighbors))

    # === 改进2: 增强初始种群生成策略 ===
    def generate_initial_population():
        population = []

        # 增加贪心构造个体的比例(约占种群40%)
        num_greedy = int(POPULATION_SIZE * 0.4)
        start_points = random.sample(range(n), min(num_greedy, n))
        for start in start_points:
            path = [start]
            unvisited = set(range(n)) - {start}
            current_city = start
            while unvisited:
                # 优先选择最近邻城市
                nearest = min(unvisited, key=lambda city: dist_matrix[current_city][city])
                path.append(nearest)
                unvisited.remove(nearest)
                current_city = nearest
            population.append(path)

        # 添加基于近邻信息的优化个体
        num_neighbor_opt = int(POPULATION_SIZE * 0.25)
        for _ in range(num_neighbor_opt):
            path = []
            current_city = random.randint(0, n - 1)
            path.append(current_city)
            unvisited = set(range(n)) - {current_city}

            while unvisited:
                # 从近邻列表中选择下一个城市
                candidates = [city for city in neighbor_lists[current_city] if city in unvisited]
                if candidates:
                    next_city = random.choice(candidates)
                else:
                    next_city = random.choice(list(unvisited))
                path.append(next_city)
                unvisited.remove(next_city)
                current_city = next_city

            population.append(path)

        # 添加插入优化个体
        num_insert_opt = int(POPULATION_SIZE * 0.16666666666666666)
        for _ in range(num_insert_opt):
            path = list(range(n))
            random.shuffle(path)
            # 简单的插入优化
            for _ in range(n // 4):
                i, j = random.sample(range(n), 2)
                if i > j:
                    i, j = j, i
                if j - i > 1:
                    segment = path[i:j + 1]
                    segment.reverse()
                    path[i:j + 1] = segment
            population.append(path)

        # 添加少量随机个体保持多样性
        while len(population) < POPULATION_SIZE:
            path = list(range(n))
            random.shuffle(path)
            population.append(path)

        return population

    # === 精英池管理(改进版) ===
    elite_pool = []

    def update_elite_pool(population, fitnesses):
        combined = list(zip(population, fitnesses))
        combined.sort(key=lambda x: x[1])
        elite_candidates = combined[:ELITE_POOL_SIZE * 2]

        # 选择差异性较大的个体进入精英池
        elite_pool.clear()
        elite_pool.append(elite_candidates[0][0][:])  # 添加最优个体

        for ind, fit in elite_candidates[1:]:
            # 计算与现有精英的平均差异度
            if len(elite_pool) >= ELITE_POOL_SIZE:
                break

            min_diff = float('inf')
            for elite in elite_pool:
                diff = sum(1 for k in range(n) if elite[k] != ind[k])
                min_diff = min(min_diff, diff)

            # 如果差异度足够大，则加入精英池
            if min_diff > n * 0.1 or len(elite_pool) < 5:  # 至少保留5个最优个体
                elite_pool.append(ind[:])

    # === 计算精英池多样性 ===
    def calculate_elite_diversity():
        if len(elite_pool) <= 1:
            return 1.0

        total_diff = 0
        count = 0
        for i in range(len(elite_pool)):
            for j in range(i + 1, len(elite_pool)):
                # 计算两个路径的差异度
                diff = sum(1 for k in range(n) if elite_pool[i][k] != elite_pool[j][k])
                total_diff += diff / n
                count += 1

        if count == 0:
            return 1.0
        avg_diff = total_diff / count
        return avg_diff

    # === 改进3: 增强参数自适应优化 ===
    def adapt_parameters(progress, stagnation_factor, elite_diversity):
        # 更精细的参数调整策略
        mutation_rate = MIN_MUTATION_RATE + (MAX_MUTATION_RATE - MIN_MUTATION_RATE) * (
                0.4 * (1 - progress) + 0.3 * stagnation_factor - 0.3 * elite_diversity
        )
        mutation_rate = max(MIN_MUTATION_RATE, min(MAX_MUTATION_RATE, mutation_rate))

        # 局部搜索概率受多个因素影响
        local_search_prob = 0.1 + 0.3 * progress + 0.3 * (1 - elite_diversity) + 0.2 * stagnation_factor
        local_search_prob = max(0.05, min(0.95, local_search_prob))

        # 动态调整局部搜索强度
        local_search_intensity = max(10, min(LOCAL_SEARCH_MAX_ITERATIONS,
                                             int(LOCAL_SEARCH_MAX_ITERATIONS * (0.3 + 0.7 * elite_diversity))))

        return mutation_rate, local_search_prob, local_search_intensity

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

    # === 改进4: 多样化变异算子 ===
    def enhanced_mutation(individual, mutation_rate):
        if random.random() > mutation_rate:
            return individual

        mutated = individual[:]
        rand_val = random.random()

        if rand_val < 0.3:  # 交换变异
            i, j = random.sample(range(n), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        elif rand_val < 0.55:  # 插入变异
            i, j = sorted(random.sample(range(n), 2))
            city = mutated.pop(j)
            mutated.insert(i, city)
        elif rand_val < 0.8:  # 反转变异
            i, j = sorted(random.sample(range(n), 2))
            mutated[i:j + 1] = reversed(mutated[i:j + 1])
        else:  # 部分打乱变异
            start, end = sorted(random.sample(range(n), 2))
            if end - start > 1:
                segment = mutated[start:end + 1]
                random.shuffle(segment)
                mutated[start:end + 1] = segment

        return mutated

    # === 改进5: 高效动态2-opt局部搜索(限制迭代次数) ===
    def dynamic_two_opt(path, max_iterations):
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
                    # 利用近邻信息进行剪枝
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
                            break  # 找到改进立即跳出，提高效率
                if improved:
                    break  # 找到改进立即跳出，提高效率

            path = best_path[:]
            path_distance = best_distance

        return best_path

    # === 动态锦标赛选择 ===
    def dynamic_tournament_selection(population, fitnesses, progress):
        # 锦标赛大小随进度动态调整
        k = max(2, int(2 + 2 * progress))
        selected = []
        for _ in range(len(population)):
            candidates = random.sample(list(zip(population, fitnesses)), min(k, len(population)))
            winner = min(candidates, key=lambda x: x[1])
            selected.append(winner[0][:])
        return selected

    # === 基于精英多样性的局部搜索触发 ===
    def elite_diversity_based_local_search(child, elite_diversity, local_search_prob, local_search_intensity):
        # 当精英池多样性较低时，更积极地应用局部搜索
        adjusted_prob = local_search_prob
        if elite_diversity < 0.2:  # 精英池过于相似
            adjusted_prob = min(0.95, local_search_prob * 1.6)
        elif elite_diversity > 0.65:  # 精英池多样性高
            adjusted_prob = local_search_prob * 0.6

        if random.random() < adjusted_prob:
            return dynamic_two_opt(child, max_iterations=local_search_intensity)
        return child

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
        elite_diversity = calculate_elite_diversity()

        mutation_rate, base_local_search_prob, local_search_intensity = adapt_parameters(progress, stagnation_factor,
                                                                                         elite_diversity)

        selected = dynamic_tournament_selection(population, fitnesses, progress)

        new_population = []
        for i in range(0, len(selected), 2):
            parent1 = selected[i]
            parent2 = selected[(i + 1) % len(selected)]

            child1 = order_crossover(parent1, parent2)
            child2 = order_crossover(parent2, parent1)

            child1 = enhanced_mutation(child1, mutation_rate)
            child2 = enhanced_mutation(child2, mutation_rate)

            # 应用基于精英多样性的局部搜索
            child1 = elite_diversity_based_local_search(child1, elite_diversity, base_local_search_prob,
                                                        local_search_intensity)
            child2 = elite_diversity_based_local_search(child2, elite_diversity, base_local_search_prob,
                                                        local_search_intensity)

            new_population.extend([child1, child2])

        # 精英保留策略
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

        # 改进6: 优化逃逸策略
        if no_improvement_count >= MAX_NO_IMPROVEMENT and elite_diversity < 0.15:
            # 对较差个体进行扰动而不是随机个体
            fitness_sorted_indices = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
            num_to_perturb = min(POPULATION_SIZE // 3, len(fitness_sorted_indices) // 2)
            indices_to_perturb = fitness_sorted_indices[:num_to_perturb]

            for idx in indices_to_perturb:
                path = population[idx][:]
                # 轻量级扰动：局部2-opt + 小段反转
                path = dynamic_two_opt(path, max_iterations=15)
                if random.random() < 0.5:  # 50%概率进行小段反转
                    start, end = sorted(random.sample(range(n), 2))
                    if end - start > 1 and end - start < n // 5:  # 限制反转长度
                        path[start:end + 1] = reversed(path[start:end + 1])
                population[idx] = path
                fitnesses[idx] = calculate_path_length(path)

            no_improvement_count = max(0, no_improvement_count - MAX_NO_IMPROVEMENT // 3)

    # === 最终路径验证 ===
    final_path = best_path

    # 验证路径有效性
    assert len(final_path) == n, "路径长度错误"
    assert set(final_path) == set(range(n)), "路径包含无效城市"
    assert len(set(final_path)) == n, "路径包含重复城市"

    return final_path
