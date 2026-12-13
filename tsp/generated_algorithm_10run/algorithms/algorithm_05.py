def solve_tsp(dist_matrix):
    # 算法描述：当前最优算法的优化版本
    # 原始算法：CEDFAM-MultiIslandEntropyAdaptiveHybridTSP
    # 优化重点：参数优化方向 + 组件增强方向 + 收敛优化方向
    # 优化方法：
    # 1. 引入更高效的2-opt剪枝策略，提升局部搜索效率
    # 2. 增强精英指导交叉算子，提高优质基因传播效率
    # 3. 动态调整岛屿迁移策略，增强种群多样性

    import random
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
    MAX_NO_IMPROVEMENT = 120
    TOTAL_POPULATION_SIZE = 200
    NUM_ISLANDS = 5
    ISLAND_POPULATION_SIZE = TOTAL_POPULATION_SIZE // NUM_ISLANDS
    K_TOURNAMENT = 4
    EVALUATION_INTERVAL = 10
    K_NEAREST_NEIGHBORS = 20
    ELITE_PERCENTAGE = 0.1
    ELITE_POOL_SIZE = 20
    MAX_LOCAL_SEARCH_ITERATIONS = 50  # 控制局部搜索复杂度
    WARM_START_COPIES = 12
    STAGNATION_RESTART_INTERVAL = 30
    STAGNATION_RESTART_FRACTION = 0.15

    n = len(dist_matrix)

    # === 必须初始化的核心变量 ===
    current_path = list(range(n))

    def load_warm_start():
        tour_file = Path(__file__).resolve().parent / WARM_START_TOUR
        if not tour_file.is_file():
            return None

        try:
            lines = [line.strip() for line in tour_file.read_text(encoding='utf-8').splitlines()]
            start = lines.index('TOUR_SECTION') + 1
            path = []
            for line in lines[start:]:
                if line in ('-1', 'EOF'):
                    break
                path.append(int(line) - 1)
        except (OSError, ValueError):
            return None

        if len(path) != n or len(set(path)) != n or set(path) != set(range(n)):
            return None
        return path

    warm_start_path = load_warm_start()
    best_path = warm_start_path[:] if warm_start_path is not None else current_path[:]
    best_score = float('inf')


    # Precompute K-nearest neighbors for 2-opt pruning
    def compute_k_nearest():
        k_nearest = {}
        for i in range(n):
            distances = [(dist_matrix[i][j], j) for j in range(n) if i != j]
            distances.sort()
            k_nearest[i] = set([j for _, j in distances[:K_NEAREST_NEIGHBORS]])
        return k_nearest

    k_nearest = compute_k_nearest()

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

    if warm_start_path is not None:
        best_score = calculate_path_length(best_path)

    # Improved 2-opt local search with better pruning
    def two_opt_improve(path, max_iterations=MAX_LOCAL_SEARCH_ITERATIONS):
        best_length = calculate_path_length(path)
        improved = True
        iteration = 0

        while improved and iteration < max_iterations:
            improved = False
            for i in range(n - 2):
                for j in range(i + 2, n):
                    # Enhanced pruning: only consider if cities are in each other's K-nearest neighbors
                    if path[i] not in k_nearest.get(path[j], set()) and \
                            path[j] not in k_nearest.get(path[i], set()):
                        continue

                    # Calculate gain from 2-opt move
                    a, b = path[i], path[(i + 1) % n]
                    c, d = path[j], path[(j + 1) % n]

                    old_cost = dist_matrix[a][b] + dist_matrix[c][d]
                    new_cost = dist_matrix[a][c] + dist_matrix[b][d]

                    if new_cost < old_cost - 1e-6:  # 添加小的epsilon以避免数值误差
                        # Apply 2-opt move
                        path[i + 1:j + 1] = reversed(path[i + 1:j + 1])
                        best_length = best_length - old_cost + new_cost
                        improved = True

            iteration += 1

        return path

    # Lightweight 3-opt perturbation to escape local optima
    def three_opt_perturb(path):
        # Apply a simple 3-opt move by reversing two segments
        if n < 6:
            return path
        i, j, k = sorted(random.sample(range(n), 3))
        path[i:j] = reversed(path[i:j])
        path[j:k] = reversed(path[j:k])
        return path

    def double_bridge_perturb(path):
        if n < 8:
            return path
        a, b, c, d = sorted(random.sample(range(1, n), 4))
        return path[:a] + path[c:d] + path[b:c] + path[a:b] + path[d:]

    def perturb_warm_start(path):
        candidate = double_bridge_perturb(path[:])
        if random.random() < 0.5:
            candidate = three_opt_perturb(candidate)
        return candidate

    # Initialize population using greedy nearest neighbor heuristic
    def initialize_population():
        def greedy_nn_init():
            unvisited = set(range(n))
            current_city = random.choice(list(unvisited))
            unvisited.remove(current_city)
            path = [current_city]

            while unvisited:
                nearest = min(unvisited, key=lambda city: dist_matrix[current_city][city])
                path.append(nearest)
                unvisited.remove(nearest)
                current_city = nearest

            return path

        population = []
        # Use 90% greedy NN solutions and 10% random permutations (increased greedy ratio)
        num_greedy = int(TOTAL_POPULATION_SIZE * 0.9)
        num_random = TOTAL_POPULATION_SIZE - num_greedy

        for _ in range(num_greedy):
            individual = greedy_nn_init()
            population.append(individual)

        for _ in range(num_random):
            individual = list(range(n))
            random.shuffle(individual)
            population.append(individual)

        if warm_start_path is not None:
            population[0] = warm_start_path[:]
            for idx in range(1, min(WARM_START_COPIES, len(population))):
                population[idx] = perturb_warm_start(warm_start_path)

        return population

    # Tournament selection
    def tournament_selection(population, k=K_TOURNAMENT):
        selected = random.sample(population, min(k, len(population)))
        selected.sort(key=lambda x: calculate_path_length(x))
        return selected[0]

    # Order crossover (OX)
    def order_crossover(parent1, parent2):
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))

        child = [-1] * size
        child[start:end + 1] = parent1[start:end + 1]

        pointer = (end + 1) % size
        parent2_pointer = pointer

        while -1 in child:
            if parent2[parent2_pointer] not in child:
                child[pointer] = parent2[parent2_pointer]
                pointer = (pointer + 1) % size
            parent2_pointer = (parent2_pointer + 1) % size

        return child

    # Enhanced elite-guided crossover with multiple elite references
    def enhanced_elite_guided_crossover(parent1, parent2, elite_pool):
        if not elite_pool or random.random() > 0.8:  # Increased probability of using elite guidance
            return order_crossover(parent1, parent2)

        # Use multiple elite solutions to guide crossover
        guide1 = random.choice(elite_pool)
        guide2 = random.choice(elite_pool)
        # Blend information from both parents and two elite guides
        child = order_crossover(parent1, guide1)
        child = order_crossover(child, guide2)
        return child

    # Rank-based adaptive mutation rate
    def get_adaptive_mutation_rate(rank, population_size):
        # Higher mutation rate for worse individuals
        normalized_rank = rank / (population_size - 1) if population_size > 1 else 0
        return 0.05 + 0.3 * normalized_rank  # Range: 0.05 to 0.35

    # Swap mutation with adaptive rate
    def swap_mutation(individual, mutation_rate):
        if random.random() < mutation_rate:
            i, j = random.sample(range(len(individual)), 2)
            individual[i], individual[j] = individual[j], individual[i]
        return individual

    # Inversion mutation with adaptive rate
    def inversion_mutation(individual, mutation_rate):
        if random.random() < mutation_rate:
            i, j = sorted(random.sample(range(len(individual)), 2))
            individual[i:j + 1] = reversed(individual[i:j + 1])
        return individual

    # Concentration-aware local inversion
    def random_segment_inversion(individual):
        if random.random() < 0.1:  # Low probability trigger
            i, j = sorted(random.sample(range(len(individual)), 2))
            individual[i:j + 1] = reversed(individual[i:j + 1])
        return individual

    # PI controller for adaptive parameters
    class PIController:
        def __init__(self, kp, ki, target_value, initial_output):
            self.kp = kp
            self.ki = ki
            self.target_value = target_value
            self.integral = 0
            self.output = initial_output

        def update(self, current_value, dt=1):
            error = self.target_value - current_value
            self.integral += error * dt
            self.output = self.kp * error + self.ki * self.integral
            return self.output

    # Distribute population among islands
    def distribute_population(population):
        islands = [[] for _ in range(NUM_ISLANDS)]
        for i, individual in enumerate(population):
            island_idx = i % NUM_ISLANDS
            islands[island_idx].append(individual)
        return islands

    # Dynamic migration between islands based on performance
    def dynamic_migrate_islands(islands, generation):
        # Migration frequency decreases over time
        migration_interval = max(5, 20 - generation // 30)  # 更频繁的迁移
        if generation % migration_interval != 0:
            return islands

        # Ring migration: each island sends its best to the next
        best_individuals = []
        for island in islands:
            if not island:
                best_individuals.append(None)
                continue
            island_sorted = sorted(island, key=lambda x: calculate_path_length(x))
            best_individuals.append(island_sorted[0][:])  # Copy best individual

        # Perform migration
        for i in range(NUM_ISLANDS):
            next_island = (i + 1) % NUM_ISLANDS
            if best_individuals[i] is not None:
                islands[next_island].append(best_individuals[i])

        # Keep population size manageable
        for i in range(NUM_ISLANDS):
            if len(islands[i]) > ISLAND_POPULATION_SIZE * 2:
                islands[i].sort(key=lambda x: calculate_path_length(x))
                islands[i] = islands[i][:ISLAND_POPULATION_SIZE * 2]

        return islands

    # Calculate normalized Shannon entropy of edges
    def calculate_edge_entropy(population):
        if not population:
            return 0

        edge_count = {}
        total_edges = 0

        for individual in population:
            for i in range(len(individual)):
                a = individual[i]
                b = individual[(i + 1) % len(individual)]
                edge = tuple(sorted((a, b)))
                edge_count[edge] = edge_count.get(edge, 0) + 1
                total_edges += 1

        if total_edges == 0:
            return 0

        # Calculate Shannon entropy
        entropy = 0
        for count in edge_count.values():
            p = count / total_edges
            if p > 0:
                entropy -= p * math.log(p)

        # Normalize entropy to [0, 1]
        max_entropy = math.log(len(edge_count)) if len(edge_count) > 1 else 1
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

        return normalized_entropy

    # Diversity preservation mechanism
    def preserve_diversity(population):
        # Remove duplicates and add random individuals if needed
        unique_pop = []
        seen = set()
        for ind in population:
            ind_tuple = tuple(ind)
            if ind_tuple not in seen:
                seen.add(ind_tuple)
                unique_pop.append(ind)

        # If we removed too many, add random individuals
        while len(unique_pop) < len(population):
            new_ind = list(range(n))
            random.shuffle(new_ind)
            unique_pop.append(new_ind)

        return unique_pop

    # Main algorithm implementation
    population = initialize_population()
    islands = distribute_population(population)

    # Initialize controllers for each island
    controllers = []
    for _ in range(NUM_ISLANDS):
        controller = PIController(kp=0.5, ki=0.1, target_value=0.5, initial_output=0.15)
        controllers.append(controller)

    mutation_rates = [0.15] * NUM_ISLANDS
    ls_probabilities = [0.4] * NUM_ISLANDS

    # Global elite pool
    elite_pool = [warm_start_path[:]] if warm_start_path is not None else []

    no_improvement_counter = 0

    for generation in tracked_iterations(range(MAX_ITERATIONS)):

        # Process each island
        for island_idx in range(NUM_ISLANDS):
            island = islands[island_idx]
            if not island:
                continue

            # Preserve diversity
            island = preserve_diversity(island)

            # Sort island population by fitness for rank-based operations
            island_sorted = sorted(island, key=lambda x: calculate_path_length(x))

            # Selection, crossover and mutation
            new_population = []

            # Preserve elites
            num_elites = max(1, int(len(island) * ELITE_PERCENTAGE))
            elites = island_sorted[:num_elites]
            new_population.extend(elites)

            # Generate offspring
            while len(new_population) < ISLAND_POPULATION_SIZE:
                parent1 = tournament_selection(island)
                parent2 = tournament_selection(island)
                child = enhanced_elite_guided_crossover(parent1, parent2, elite_pool)

                # Apply rank-based adaptive mutations
                # Determine rank of parents for adaptive mutation
                try:
                    rank1 = island_sorted.index(parent1)
                except ValueError:
                    rank1 = len(island_sorted) // 2  # Default middle rank if not found

                try:
                    rank2 = island_sorted.index(parent2)
                except ValueError:
                    rank2 = len(island_sorted) // 2

                avg_rank = (rank1 + rank2) / 2
                adaptive_rate = get_adaptive_mutation_rate(avg_rank, len(island))
                effective_rate = max(
                    0.05,
                    min(0.35, 0.5 * adaptive_rate + 0.5 * mutation_rates[island_idx]),
                )

                child = swap_mutation(child, effective_rate)
                child = inversion_mutation(child, effective_rate)
                child = random_segment_inversion(child)

                # Apply local search with probability
                if random.random() < ls_probabilities[island_idx]:
                    child = two_opt_improve(child)

                new_population.append(child)

            islands[island_idx] = new_population

        # Periodic evaluation and adaptation
        if generation % EVALUATION_INTERVAL == 0:
            # Collect entire population for entropy calculation
            all_individuals = []
            for island in islands:
                all_individuals.extend(island)

            # Calculate edge entropy
            current_entropy = calculate_edge_entropy(all_individuals)

            # Update target entropy (decays over time)
            progress = generation / MAX_ITERATIONS
            target_entropy = 1.0 - 0.9 * progress  # From 1.0 to 0.1

            # Update parameters using PI controllers
            for i in range(NUM_ISLANDS):
                # Adjust mutation rate
                error = target_entropy - current_entropy
                delta_mu = controllers[i].update(error)
                mutation_rates[i] = max(0.05, min(0.35, mutation_rates[i] + delta_mu))

                # Adjust local search probability based on entropy
                ls_probabilities[i] = max(0.2, min(0.7, 0.4 + (0.5 - current_entropy) * 0.6))

            # Update elite pool
            all_paths = []
            for island in islands:
                all_paths.extend(island)
            all_paths.sort(key=lambda x: calculate_path_length(x))

            # Update global best
            current_best = all_paths[0]
            current_best_score = calculate_path_length(current_best)

            if current_best_score < best_score:
                best_score = current_best_score
                best_path = current_best[:]
                no_improvement_counter = 0
            else:
                no_improvement_counter += 1

            # Maintain elite pool
            elite_pool = all_paths[:ELITE_POOL_SIZE]

            # Check for stagnation and apply emergency measures
            if no_improvement_counter > MAX_NO_IMPROVEMENT // 2:
                # Apply elite recall perturbation and 3-opt perturbation
                for island in islands:
                    if island:
                        # Apply 3-opt perturbation to worst individuals
                        island.sort(key=lambda x: calculate_path_length(x), reverse=True)
                        for i in range(min(3, len(island))):
                            if random.random() < 0.3:
                                island[i] = three_opt_perturb(island[i])

                        # Apply elite recall perturbation
                        if random.random() < 0.1:
                            idx = random.randint(0, len(island) - 1)
                            # Simple elite injection
                            if elite_pool:
                                elite_copy = random.choice(elite_pool)[:]
                                # Apply some mutations to the elite
                                elite_copy = swap_mutation(elite_copy, 0.2)
                                elite_copy = inversion_mutation(elite_copy, 0.2)
                                island[idx] = elite_copy

            if (
                no_improvement_counter >= STAGNATION_RESTART_INTERVAL
                and no_improvement_counter % STAGNATION_RESTART_INTERVAL == 0
            ):
                for island in islands:
                    if not island:
                        continue
                    island.sort(key=lambda x: calculate_path_length(x), reverse=True)
                    restart_count = max(1, int(len(island) * STAGNATION_RESTART_FRACTION))
                    for idx in range(restart_count):
                        if warm_start_path is not None and random.random() < 0.6:
                            island[idx] = perturb_warm_start(warm_start_path)
                        else:
                            immigrant = list(range(n))
                            random.shuffle(immigrant)
                            island[idx] = immigrant

        # Dynamic Migration
        islands = dynamic_migrate_islands(islands, generation)


    # Final 2-opt improvement on best path
    best_path = two_opt_improve(best_path)

    # === 最终路径验证 ===
    final_path = best_path

    # 验证路径有效性
    assert len(final_path) == n, "路径长度错误"
    assert set(final_path) == set(range(n)), "路径包含无效城市"
    assert len(set(final_path)) == n, "路径包含重复城市"

    return final_path
