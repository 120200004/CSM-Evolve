def solve_tsp(dist_matrix):
    import random
    import numpy as np
    # The outer search is controlled by its iteration count.

    iteration_tracker = globals().get("_iteration_tracker")
    fast_path_length = globals().get("_fast_path_length")

    MAX_ITERATIONS = 1000
    POPULATION_SIZE = 50
    ELITE_POOL_SIZE = 10

    n = len(dist_matrix)
    symmetric_distances = all(
        dist_matrix[i][j] == dist_matrix[j][i]
        for i in range(n)
        for j in range(i + 1, n)
    )
    convergence_history = []

    current_path = list(range(n))
    random.shuffle(current_path)
    best_path = current_path[:]
    best_score = float('inf')

    population = []
    for _ in range(POPULATION_SIZE):
        path = list(range(n))
        random.shuffle(path)
        population.append(path)

    elite_pool = []
    iteration = 0

    def calculate_path_length(path):
        if fast_path_length is not None:
            return fast_path_length(path, dist_matrix)
        total = 0
        for i in range(n):
            a = path[i]
            b = path[(i+1)%n]
            total += dist_matrix[a][b]
        return total

    def improved_two_opt(path):
        best = calculate_path_length(path)
        improved = True
        local_iter = 0
        max_local = 30
        while improved and local_iter < max_local:
            improved = False
            for i in range(1, n-2):
                for j in range(i+1, n):
                    if j-i == 1:
                        continue
                    old = dist_matrix[path[i-1]][path[i]] + dist_matrix[path[j-1]][path[j]]
                    new = dist_matrix[path[i-1]][path[j-1]] + dist_matrix[path[i]][path[j]]
                    if new < old:
                        if symmetric_distances:
                            new_len = best - old + new
                            new_p = None
                        else:
                            new_p = path[:]
                            new_p[i:j] = new_p[i:j][::-1]
                            new_len = calculate_path_length(new_p)
                        if new_len < best:
                            if new_p is None:
                                new_p = path[:]
                                new_p[i:j] = new_p[i:j][::-1]
                            path = new_p
                            best = new_len
                            improved = True
            local_iter += 1
        return path

    def crossover(p1, p2):
        s, e = sorted(random.sample(range(n), 2))
        child = [-1]*n
        child[s:e] = p1[s:e]
        ptr = e
        used = set(p1[s:e])
        for i in range(n):
            c = p2[(e+i)%n]
            if c not in used:
                child[ptr%n] = c
                ptr += 1
                used.add(c)
        return child

    def adaptive_mutate(path, div):
        if div < 0.3:
            t = random.choices([0,1,2], weights=[0.2,0.3,0.5])[0]
        elif div < 0.6:
            t = random.choices([0,1,2], weights=[0.3,0.4,0.3])[0]
        else:
            t = random.choices([0,1,2], weights=[0.5,0.3,0.2])[0]
        if t == 0:
            i,j = random.sample(range(n),2)
            path[i],path[j] = path[j],path[i]
        elif t ==1:
            i,j = sorted(random.sample(range(n),2))
            c = path.pop(j)
            path.insert(i,c)
        else:
            i,j = sorted(random.sample(range(n),2))
            if j-i>1:
                path[i:j] = path[i:j][::-1]
        return path

    def update_elite_pool(pop):
        nonlocal elite_pool
        scored = [(p, calculate_path_length(p)) for p in pop]
        scored.sort(key=lambda x:x[1])
        for p,s in scored[:5]:
            elite_pool.append( (p[:], s) )
        elite_pool.sort(key=lambda x:x[1])
        elite_pool = elite_pool[:ELITE_POOL_SIZE]

    def calc_div(pop):
        if len(pop)<2:
            return 1.0
        ent = 0
        for pos in range(n):
            cnt = {}
            for ind in pop:
                c = ind[pos]
                cnt[c] = cnt.get(c,0)+1
            e = 0
            for v in cnt.values():
                p = v/len(pop)
                e -= p*np.log(p)
            ent += e
        max_ent = np.log(len(pop))*n
        return ent/max_ent if max_ent>0 else 0

    while iteration < MAX_ITERATIONS:
        scored = [(p, calculate_path_length(p)) for p in population]
        scored.sort(key=lambda x:x[1])
        cur_best = scored[0][1]
        convergence_history.append(cur_best)

        if cur_best < best_score:
            best_score = cur_best
            best_path = scored[0][0][:]

        update_elite_pool(population)
        div = calc_div(population)

        mut = max(0.1, 0.8 - (iteration/MAX_ITERATIONS)*0.5 - div*0.3 )
        cross = min(0.9, 0.6 + (iteration/MAX_ITERATIONS)*0.3 + (1-div)*0.1 )
        ls = min(0.5, 0.1 + (iteration/MAX_ITERATIONS)*0.4 + (1-div)*0.2 )

        new_pop = []
        elite_cnt = max(2, POPULATION_SIZE//10)
        for i in range(elite_cnt):
            new_pop.append( scored[i][0][:] )

        def tour(k=3):
            sel = random.sample(scored, k)
            sel.sort(key=lambda x:x[1])
            return sel[0][0]

        while len(new_pop) < POPULATION_SIZE:
            p1 = tour()
            if elite_pool and random.random()<0.4:
                p2 = random.choice(elite_pool)[0]
            else:
                p2 = tour()

            if random.random() < cross:
                child = crossover(p1[:], p2[:])
            else:
                child = p1[:]

            if random.random() < mut:
                child = adaptive_mutate(child, div)
            if random.random() < ls:
                child = improved_two_opt(child)
            new_pop.append(child)

        population = new_pop
        iteration +=1
        if iteration_tracker is not None:
            iteration_tracker.completed = iteration

    best_path = improved_two_opt(best_path)
    final = best_path

    assert len(final)==n
    assert set(final)==set(range(n))
    return final, convergence_history
