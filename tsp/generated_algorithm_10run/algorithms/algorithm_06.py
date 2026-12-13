def solve_tsp(dist_matrix):
    import random
    # The outer search is controlled by its iteration count.

    iteration_tracker = globals().get("_iteration_tracker")
    fast_path_length = globals().get("_fast_path_length")

    def tracked_iterations(iterations):
        return iteration_tracker.iterations(iterations) if iteration_tracker is not None else iterations

    n = len(dist_matrix)
    MAX_ITERATIONS = 1000
    K_NEAR = min(20, n - 1)
    N_STARTS = 12               # 多起点数量（远少于原 GA 开销）
    LS_MAX_PASSES = 200


    def path_length(p):
        if fast_path_length is not None:
            return fast_path_length(p, dist_matrix)
        return sum(dist_matrix[p[i]][p[(i + 1) % n]] for i in range(n))

    neighbor_lists = []
    for i in range(n):
        d = sorted(((dist_matrix[i][j], j) for j in range(n) if j != i))
        neighbor_lists.append([j for _, j in d[:K_NEAR]])

    # ---------- 初始解 ----------
    def nearest_neighbor(s):
        p = [s]
        un = set(range(n)) - {s}
        cur = s
        while un:
            cand = [c for c in neighbor_lists[cur] if c in un]
            nxt = min(cand, key=lambda c: dist_matrix[cur][c]) if cand \
                  else min(un, key=lambda c: dist_matrix[cur][c])
            p.append(nxt); un.remove(nxt); cur = nxt
        return p

    def random_insertion():
        p = [random.randrange(n)]
        un = set(range(n)) - set(p)
        while un:
            city = random.choice(tuple(un))
            best_pos, best_cost = 0, float('inf')
            for pos in range(len(p) + 1):
                a = p[pos - 1] if pos > 0 else p[-1]
                b = p[pos] if pos < len(p) else p[0]
                cost = dist_matrix[a][city] + dist_matrix[city][b] - dist_matrix[a][b]
                if cost < best_cost:
                    best_cost, best_pos = cost, pos
            p.insert(best_pos, city)
            un.remove(city)
        return p

    # ---------- 局部搜索：候选 2-opt + Or-opt（增量维护 pos）----------
    def local_search(p, max_passes=LS_MAX_PASSES):
        p = p[:]
        pos = [0] * n
        for i, c in enumerate(p):
            pos[c] = i
        improved = True
        passes = 0
        while improved and passes < max_passes:
            improved = False
            passes += 1
            # --- 2-opt ---
            for i in range(n - 1):
                a, b = p[i], p[(i + 1) % n]
                dab = dist_matrix[a][b]
                moved = False
                for c in neighbor_lists[a]:
                    j = pos[c]
                    if j <= i + 1 or j >= n:
                        continue
                    d = p[(j + 1) % n]
                    if dist_matrix[a][c] + dist_matrix[b][d] < dab + dist_matrix[c][d] - 1e-12:
                        p[i + 1:j + 1] = reversed(p[i + 1:j + 1])
                        for k in range(i + 1, j + 1):
                            pos[p[k]] = k
                        improved = moved = True
                        break
                if moved:
                    continue
                for d in neighbor_lists[b]:
                    j = pos[d] - 1
                    if j <= i + 1 or j >= n:
                        continue
                    c = p[j]
                    if dist_matrix[a][c] + dist_matrix[b][d] < dab + dist_matrix[c][d] - 1e-12:
                        p[i + 1:j + 1] = reversed(p[i + 1:j + 1])
                        for k in range(i + 1, j + 1):
                            pos[p[k]] = k
                        improved = True
                        break
            # --- Or-opt：搬移长度 1~3 的段，增量更新 pos ---
            i = 1
            while i < n:
                moved = False
                for seg_len in (1, 2, 3):
                    if i + seg_len >= n:
                        break
                    a = p[i - 1]
                    b = p[i + seg_len]
                    seg = p[i:i + seg_len]
                    gain_remove = dist_matrix[a][b] - \
                        (dist_matrix[a][seg[0]] + dist_matrix[seg[-1]][b])
                    for c in neighbor_lists[seg[0]]:
                        j = pos[c]
                        if i - 1 <= j <= i + seg_len:
                            continue
                        d = p[(j + 1) % n]
                        delta = gain_remove + dist_matrix[c][seg[0]] + \
                                dist_matrix[seg[-1]][d] - dist_matrix[c][d]
                        if delta < -1e-12:
                            rest = p[:i] + p[i + seg_len:]
                            ins = pos[c]
                            if ins > i:          # c 在段之后，删除段后前移
                                ins -= seg_len
                            ins += 1
                            p = rest[:ins] + seg + rest[ins:]
                            lo, hi = min(i, ins), max(i + seg_len, ins + seg_len)
                            for k in range(lo, min(hi, n)):
                                pos[p[k]] = k
                            improved = moved = True
                            break
                    if moved:
                        break
                if not moved:
                    i += 1
        return p

    # ---------- 扰动：双桥 + 随机段反转 ----------
    def perturb(p):
        idx = sorted(random.sample(range(1, n - 1), 3))
        a, b, c = idx
        q = p[:a] + p[b:c] + p[a:b] + p[c:]
        if random.random() < 0.5:
            s, e = sorted(random.sample(range(n), 2))
            q[s:e + 1] = reversed(q[s:e + 1])
        return q

    # ---------- 多起点构造 + 局部搜索 ----------
    best_path, best_score = None, float('inf')
    starts = random.sample(range(n), min(N_STARTS // 2, n))
    candidates = [nearest_neighbor(s) for s in starts]
    while len(candidates) < N_STARTS:
        candidates.append(random_insertion())
    for ind in candidates:
        ind = local_search(ind, 40)
        sc = path_length(ind)
        if sc < best_score:
            best_path, best_score = ind, sc

    # ---------- ILS 主阶段：阈值接受 ----------
    current = best_path[:]
    current_score = best_score
    no_imp = 0
    for iteration in tracked_iterations(range(MAX_ITERATIONS)):
        cand = perturb(current)
        cand = local_search(cand)
        cscore = path_length(cand)
        # 接受改进、持平，或轻微变差（阈值随无改进次数放宽）
        threshold = 1e-9 * best_score * (1 + no_imp // 10)
        if cscore < current_score + threshold:
            current, current_score = cand, cscore
        if cscore < best_score - 1e-12:
            best_path, best_score = cand[:], cscore
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 40:          # 长期无改进：从历史最优重启
                current = best_path[:]
                current_score = best_score
                current = perturb(current)
                current = local_search(current)
                current_score = path_length(current)
                no_imp = 0

    final = local_search(best_path)
    if path_length(final) < best_score:
        best_path = final
    assert len(best_path) == n and set(best_path) == set(range(n))
    return best_path
