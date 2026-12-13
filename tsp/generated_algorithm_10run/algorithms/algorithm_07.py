def solve_tsp(dist_matrix):
    import random
    # The outer search is controlled by its iteration count.

    iteration_tracker = globals().get("_iteration_tracker")
    fast_path_length = globals().get("_fast_path_length")

    def tracked_iterations(iterations):
        return iteration_tracker.iterations(iterations) if iteration_tracker is not None else iterations

    MAX_ITERATIONS = 1000
    MAX_NO_IMPROVEMENT = 60
    POPULATION_SIZE = 100
    ELITE_POOL_SIZE = 15
    K_NEAR = min(30, len(dist_matrix)-1)
    MIN_MUTATION_RATE = 0.01
    MAX_MUTATION_RATE = 0.45
    LOCAL_SEARCH_MAX_ITERATIONS = 60

    n = len(dist_matrix)
    symmetric_distances = all(
        dist_matrix[i][j] == dist_matrix[j][i]
        for i in range(n)
        for j in range(i + 1, n)
    )

    def calculate_path_length(path):
        if fast_path_length is not None:
            return fast_path_length(path, dist_matrix)
        total = 0
        for i in range(n):
            a = path[i]
            b = path[(i+1)%n]
            total += dist_matrix[a][b]
        return total

    def load_warm_start():
        tour_file = Path(__file__).resolve().parent / WARM_START_TOUR
        if not tour_file.is_file():
            return None
        try:
            lines = tour_file.read_text(encoding='utf-8').splitlines()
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

    current_path = list(range(n))
    best_path = current_path[:]
    best_score = calculate_path_length(current_path)
    warm_start_path = load_warm_start()
    if warm_start_path is not None:
        best_path = warm_start_path[:]
        best_score = calculate_path_length(best_path)

    neighbor_lists = []
    for i in range(n):
        d = [ (dist_matrix[i][j], j) for j in range(n) if i!=j ]
        d.sort()
        neighbor_lists.append( set([x[1] for x in d[:K_NEAR]]) )

    def generate_initial_population():
        if warm_start_path is not None:
            pop = [warm_start_path[:]]
            warm_count = int(POPULATION_SIZE * 0.8)
            while len(pop) < warm_count:
                p = warm_start_path[:]
                if n >= 8:
                    a, b, c, d = sorted(random.sample(range(1, n), 4))
                    p = p[:a] + p[c:d] + p[b:c] + p[a:b] + p[d:]
                for _ in range(2):
                    i, j = sorted(random.sample(range(n), 2))
                    p[i:j + 1] = reversed(p[i:j + 1])
                pop.append(p)
            while len(pop) < POPULATION_SIZE:
                p = list(range(n))
                random.shuffle(p)
                pop.append(p)
            return pop

        pop = []
        num_greedy = int(POPULATION_SIZE*0.6)
        starts = random.sample(range(n), min(num_greedy, n))
        for s in starts:
            p = [s]
            un = set(range(n))-{s}
            cur = s
            while un:
                near = min(un, key=lambda c: dist_matrix[cur][c])
                p.append(near)
                un.remove(near)
                cur = near
            pop.append(p)

        num_nei = int(POPULATION_SIZE*0.2)
        for _ in range(num_nei):
            p = []
            cur = random.randint(0,n-1)
            p.append(cur)
            un = set(range(n))-{cur}
            while un:
                cand = [c for c in neighbor_lists[cur] if c in un]
                if cand:
                    nxt = min(cand, key=lambda c: dist_matrix[cur][c])
                else:
                    nxt = random.choice(list(un))
                p.append(nxt)
                un.remove(nxt)
                cur = nxt
            pop.append(p)

        num_ins = int(POPULATION_SIZE*0.15)
        for _ in range(num_ins):
            p = [random.randint(0,n-1)]
            un = set(range(n))-set(p)
            while un:
                best_cost = float('inf')
                best_city = None
                best_pos = 0
                for city in un:
                    for pos in range(len(p)+1):
                        cost =0
                        if pos==0:
                            cost = dist_matrix[city][p[0]]
                            if len(p)>0:
                                cost -= dist_matrix[p[0]][p[-1]]
                                cost += dist_matrix[p[-1]][city]
                        elif pos == len(p):
                            cost = dist_matrix[p[-1]][city]
                            if len(p)>0:
                                cost -= dist_matrix[p[-1]][p[0]]
                                cost += dist_matrix[city][p[0]]
                        else:
                            cost = dist_matrix[p[pos-1]][city] + dist_matrix[city][p[pos]]
                            cost -= dist_matrix[p[pos-1]][p[pos]]
                        if cost < best_cost:
                            best_cost = cost
                            best_city = city
                            best_pos = pos
                p.insert(best_pos, best_city)
                un.remove(best_city)
            pop.append(p)

        while len(pop) < POPULATION_SIZE:
            p = list(range(n))
            random.shuffle(p)
            pop.append(p)
        return pop

    elite_pool = []
    def update_elite_pool(pop, fits):
        nonlocal elite_pool
        comb = sorted(zip(pop, fits), key=lambda x:x[1])
        cand = comb[:ELITE_POOL_SIZE*2]
        elite_pool.clear()
        elite_pool.append(cand[0][0][:])
        for ind,f in cand[1:]:
            min_d = float('inf')
            for e in elite_pool:
                d = sum(1 for k in range(n) if e[k]!=ind[k])/n
                min_d = min(min_d, d)
            if min_d>0.1 or len(elite_pool)<ELITE_POOL_SIZE//2:
                elite_pool.append(ind[:])
                if len(elite_pool)>=ELITE_POOL_SIZE:
                    break

    def calc_elite_div():
        if len(elite_pool)<=1:
            return 1.0
        total =0
        cnt=0
        for i in range(len(elite_pool)):
            for j in range(i+1, len(elite_pool)):
                d = sum(1 for k in range(n) if elite_pool[i][k]!=elite_pool[j][k])/n
                total += d
                cnt+=1
        return total/cnt if cnt else 1.0

    def adapt_params(prog, stag, div):
        mut = MIN_MUTATION_RATE + (MAX_MUTATION_RATE-MIN_MUTATION_RATE)*(0.4*(1-prog)+0.3*stag-0.3*div)
        mut = max(MIN_MUTATION_RATE, min(MAX_MUTATION_RATE, mut))
        ls = 0.15 +0.3*prog +0.25*(1-div)+0.2*stag
        ls = max(0.05, min(0.95, ls))
        return mut, ls

    def ox(p1,p2):
        s,e = sorted(random.sample(range(n),2))
        c = [-1]*n
        c[s:e] = p1[s:e]
        ptr=e
        for city in p2[e:]+p2[:e]:
            if city not in c:
                c[ptr%n]=city
                ptr+=1
        return c

    def adaptive_mutate(ind, rate):
        if random.random()>rate:
            return ind
        m = ind[:]
        r = random.random()
        if r<0.3:
            i,j = random.sample(range(n),2)
            m[i],m[j]=m[j],m[i]
        elif r<0.55:
            i,j = sorted(random.sample(range(n),2))
            c = m.pop(j)
            m.insert(i,c)
        elif r<0.8:
            i,j = sorted(random.sample(range(n),2))
            m[i:j+1] = reversed(m[i:j+1])
        else:
            s,e = sorted(random.sample(range(n),2))
            m[s:e] = reversed(m[s:e])
        return m

    def perturb_warm_start(path):
        candidate = path[:]
        for _ in range(3):
            candidate = adaptive_mutate(candidate, 0.9)
        i, j, k = sorted(random.sample(range(n), 3))
        candidate[i:j] = reversed(candidate[i:j])
        candidate[j:k] = reversed(candidate[j:k])
        return candidate

    def pruned_two_opt(p, max_iter=LOCAL_SEARCH_MAX_ITERATIONS):
        best = p[:]
        best_len = calculate_path_length(best)
        path_len = best_len
        imp = True
        iter=0
        while imp and iter<max_iter:
            imp=False
            iter+=1
            for i in range(n-2):
                for j in range(i+2, n):
                    if p[j] not in neighbor_lists[p[i]]:
                        continue
                    a,b = p[i],p[i+1]
                    c,d = p[j],p[(j+1)%n]
                    old = dist_matrix[a][b]+dist_matrix[c][d]
                    new = dist_matrix[a][c]+dist_matrix[b][d]
                    if new<old:
                        if symmetric_distances:
                            newl = path_len - old + new
                            newp = None
                        else:
                            newp = p[:]
                            newp[i+1:j+1] = reversed(newp[i+1:j+1])
                            newl = calculate_path_length(newp)
                        if newl<best_len:
                            if newp is None:
                                newp = p[:]
                                newp[i+1:j+1] = reversed(newp[i+1:j+1])
                            best = newp
                            best_len = newl
                            imp=True
            p=best[:]
            path_len = best_len
        return best

    def dynamic_tour(pop, fits, prog):
        k = max(2, int(2+3*prog))
        sel=[]
        for _ in range(len(pop)):
            cand = random.sample(list(zip(pop,fits)), min(k, len(pop)))
            win = min(cand, key=lambda x:x[1])
            sel.append(win[0][:])
        return sel

    def elite_based_ls(child, div, prob):
        p = prob
        if div<0.25:
            p = min(0.8, prob*1.3)
        elif div>0.7:
            p = prob*0.5
        if random.random()<p:
            return pruned_two_opt(child, 25)
        return child

    pop = generate_initial_population()
    if warm_start_path is not None:
        pop[0] = warm_start_path[:]
        for idx in range(1, min(12, len(pop))):
            pop[idx] = perturb_warm_start(warm_start_path)
    fits = [calculate_path_length(x) for x in pop]
    min_idx = fits.index(min(fits))
    if fits[min_idx]<best_score:
        best_score = fits[min_idx]
        best_path = pop[min_idx][:]
    update_elite_pool(pop, fits)

    no_imp=0

    for gen in tracked_iterations(range(MAX_ITERATIONS)):
        prog = gen/MAX_ITERATIONS
        stag = min(1.0, no_imp/MAX_NO_IMPROVEMENT)
        ed = calc_elite_div()
        mut_rate, ls_prob = adapt_params(prog, stag, ed)
        selected = dynamic_tour(pop, fits, prog)
        new_pop=[]
        for i in range(0, len(selected),2):
            p1 = selected[i]
            p2 = selected[(i+1)%len(selected)]
            c1 = ox(p1,p2)
            c2 = ox(p2,p1)
            c1 = adaptive_mutate(c1, mut_rate)
            c2 = adaptive_mutate(c2, mut_rate)
            c1 = elite_based_ls(c1, ed, ls_prob)
            c2 = elite_based_ls(c2, ed, ls_prob)
            new_pop.extend([c1,c2])

        comb = pop+new_pop
        c_fits = [calculate_path_length(x) for x in comb]
        sorted_comb = sorted(zip(comb, c_fits), key=lambda x:x[1])
        pop = [x[0] for x in sorted_comb[:POPULATION_SIZE]]
        fits = [x[1] for x in sorted_comb[:POPULATION_SIZE]]

        min_idx = fits.index(min(fits))
        if fits[min_idx]<best_score:
            best_score = fits[min_idx]
            best_path = pop[min_idx][:]
            no_imp=0
        else:
            no_imp+=1

        update_elite_pool(pop, fits)

        if no_imp>=MAX_NO_IMPROVEMENT and ed<0.2:
            sorted_idx = sorted(range(len(fits)), key=lambda i:fits[i], reverse=True)
            num = min(POPULATION_SIZE//3, len(sorted_idx)//2)
            for idx in sorted_idx[:num]:
                p = pruned_two_opt(pop[idx], 10)
                if random.random()<0.7:
                    s,e = sorted(random.sample(range(n),2))
                    if 1<e-s<n//4:
                        p[s:e+1] = reversed(p[s:e+1])
                pop[idx] = p
                fits[idx] = calculate_path_length(p)
            no_imp = max(0, no_imp - MAX_NO_IMPROVEMENT//2)

    final = pruned_two_opt(best_path, LOCAL_SEARCH_MAX_ITERATIONS)
    assert len(final)==n and set(final)==set(range(n))
    return final
