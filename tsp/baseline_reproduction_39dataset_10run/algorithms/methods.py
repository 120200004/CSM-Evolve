from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit
def _length(tour: np.ndarray, d: np.ndarray) -> int:
    total = 0
    n = tour.size
    for i in range(n):
        total += d[tour[i], tour[(i + 1) % n]]
    return total


@njit
def _random_tour(n: int) -> np.ndarray:
    return np.random.permutation(n).astype(np.int64)


@njit
def _levy_step() -> float:
    u = np.random.normal(0.0, 0.6965745025576967)
    v = np.random.normal(0.0, 1.0)
    if abs(v) < 1e-12:
        v = 1e-12
    return u / (abs(v) ** (1.0 / 1.5))


@njit
def _random_two_opt(tour: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Apply best-improvement 2-opt until no improving edge pair remains."""
    n = tour.size
    out = tour.copy()
    if n < 4:
        return out
    while True:
        best_delta = 0
        best_left = -1
        best_right = -1
        for i in range(n - 2):
            a = out[i]
            b = out[i + 1]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = out[j]
                e = out[(j + 1) % n]
                delta = d[a, c] + d[b, e] - d[a, b] - d[c, e]
                if delta < best_delta:
                    best_delta = delta
                    best_left = i + 1
                    best_right = j
        if best_left < 0:
            return out
        while best_left < best_right:
            out[best_left], out[best_right] = out[best_right], out[best_left]
            best_left += 1
            best_right -= 1


@njit
def _assemble(a: np.ndarray, b: np.ndarray, c: np.ndarray, tail: np.ndarray,
              reverse_b: bool, reverse_c: bool, swap_bc: bool) -> np.ndarray:
    n = a.size + b.size + c.size + tail.size
    out = np.empty(n, dtype=np.int64)
    p = 0
    for x in a:
        out[p] = x
        p += 1
    if swap_bc:
        if reverse_c:
            for q in range(c.size - 1, -1, -1):
                out[p] = c[q]
                p += 1
        else:
            for q in range(c.size):
                out[p] = c[q]
                p += 1
        if reverse_b:
            for q in range(b.size - 1, -1, -1):
                out[p] = b[q]
                p += 1
        else:
            for q in range(b.size):
                out[p] = b[q]
                p += 1
    else:
        if reverse_b:
            for q in range(b.size - 1, -1, -1):
                out[p] = b[q]
                p += 1
        else:
            for q in range(b.size):
                out[p] = b[q]
                p += 1
        if reverse_c:
            for q in range(c.size - 1, -1, -1):
                out[p] = c[q]
                p += 1
        else:
            for q in range(c.size):
                out[p] = c[q]
                p += 1
    for x in tail:
        out[p] = x
        p += 1
    return out


@njit
def _random_three_opt(tour: np.ndarray, d: np.ndarray) -> np.ndarray:
    n = tour.size
    out = tour.copy()
    if n < 6:
        return out
    cuts = np.empty(3, dtype=np.int64)
    cuts[0] = np.random.randint(0, n - 2)
    cuts[1] = np.random.randint(cuts[0] + 1, n - 1)
    cuts[2] = np.random.randint(cuts[1] + 1, n)
    i, j, k = cuts[0], cuts[1], cuts[2]
    a = out[:i + 1]
    b = out[i + 1:j + 1]
    c = out[j + 1:k + 1]
    tail = out[k + 1:]
    best = out.copy()
    best_cost = _length(best, d)
    for pattern in range(1, 8):
        reverse_b = (pattern & 1) != 0
        reverse_c = (pattern & 2) != 0
        swap_bc = (pattern & 4) != 0
        candidate = _assemble(a, b, c, tail, reverse_b, reverse_c, swap_bc)
        cost = _length(candidate, d)
        if cost < best_cost:
            best = candidate
            best_cost = cost
    return best


@njit
def _full_three_opt(tour: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Repeat best-improvement 3-opt over all cut triples and reconnections."""
    n = tour.size
    out = tour.copy()
    if n < 6:
        return out

    while True:
        best_delta = 0
        best_i = -1
        best_j = -1
        best_k = -1
        best_pattern = -1
        for i in range(n - 2):
            a_end = out[i]
            b_start = out[i + 1]
            for j in range(i + 1, n - 1):
                b_end = out[j]
                c_start = out[j + 1]
                for k in range(j + 1, n):
                    c_end = out[k]
                    tail_start = out[(k + 1) % n]
                    old_boundary = (
                        d[a_end, b_start] + d[b_end, c_start]
                        + d[c_end, tail_start]
                    )
                    # Evaluate the same seven reconnections in the same order.
                    # Explicit endpoints avoid repeated bit tests in this hot loop.
                    delta = d[a_end, b_end] + d[b_start, c_start] + d[c_end, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 1
                    delta = d[a_end, b_start] + d[b_end, c_end] + d[c_start, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 2
                    delta = d[a_end, b_end] + d[b_start, c_end] + d[c_start, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 3
                    delta = d[a_end, c_start] + d[c_end, b_start] + d[b_end, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 4
                    delta = d[a_end, c_start] + d[c_end, b_end] + d[b_start, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 5
                    delta = d[a_end, c_end] + d[c_start, b_start] + d[b_end, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 6
                    delta = d[a_end, c_end] + d[c_start, b_end] + d[b_start, tail_start] - old_boundary
                    if delta < best_delta:
                        best_delta, best_i, best_j, best_k, best_pattern = delta, i, j, k, 7

        if best_i < 0:
            return out

        a = out[:best_i + 1]
        b = out[best_i + 1:best_j + 1]
        c = out[best_j + 1:best_k + 1]
        tail = out[best_k + 1:]
        pattern = best_pattern
        out = _assemble(
            a, b, c, tail,
            (pattern & 1) != 0,
            (pattern & 2) != 0,
            (pattern & 4) != 0,
        )


@njit
def _acoav_segment(tour: np.ndarray, d: np.ndarray, tau: np.ndarray,
                   alpha: float, beta: float, w1: float, w2: float) -> np.ndarray:
    n = tour.size
    r1 = np.random.randint(0, n)
    r2 = np.random.randint(0, n - 1)
    if r2 >= r1:
        r2 += 1
    interior_count = (r2 - r1 - 1) % n
    if interior_count < 2:
        return tour.copy()

    segment = np.empty(interior_count, dtype=np.int64)
    for q in range(interior_count):
        segment[q] = tour[(r1 + 1 + q) % n]
    chosen = np.empty(interior_count, dtype=np.int64)
    used = np.zeros(n, dtype=np.bool_)
    current = tour[r1]
    destination = tour[r2]
    for q in range(interior_count):
        minimum = 1e300
        for z in range(interior_count):
            city = segment[z]
            if not used[city]:
                raw = w1 * d[current, city] - w2 * d[city, destination]
                if raw < minimum:
                    minimum = raw
        best_city = -1
        best_score = -1e300
        for z in range(interior_count):
            city = segment[z]
            if used[city]:
                continue
            f = w1 * d[current, city] - w2 * d[city, destination] - minimum + 1.0
            visibility = 1.0 / f
            pheromone = tau[current, city]
            if pheromone <= 0.0:
                continue
            score = alpha * math.log(pheromone) + beta * math.log(visibility)
            if score > best_score:
                best_score = score
                best_city = city
        if best_city < 0:
            for z in range(interior_count):
                if not used[segment[z]]:
                    best_city = segment[z]
                    break
        chosen[q] = best_city
        used[best_city] = True
        current = best_city

    candidate = tour.copy()
    for q in range(interior_count):
        candidate[(r1 + 1 + q) % n] = chosen[q]
    if _length(candidate, d) < _length(tour, d):
        return candidate
    return tour.copy()


@njit
def _run_acoav(d: np.ndarray, seed: int, iterations: int) -> tuple[np.ndarray, int]:
    np.random.seed(seed)
    n = d.shape[0]
    alpha = 1.0
    beta = 4.0
    rho = 0.1
    w1 = 1.0
    w2 = 0.5
    population_size = n
    tau = np.ones((n, n), dtype=np.float64)
    ants = np.empty((population_size, n), dtype=np.int64)
    costs = np.empty(population_size, dtype=np.int64)
    best = _random_tour(n)
    best_cost = _length(best, d)
    for a in range(population_size):
        ants[a] = _random_tour(n)
        costs[a] = _length(ants[a], d)
        if costs[a] < best_cost:
            best = ants[a].copy()
            best_cost = costs[a]

    for _ in range(iterations):
        for a in range(population_size):
            candidate = _acoav_segment(ants[a], d, tau, alpha, beta, w1, w2)
            # Algorithm 1 updates pheromone after PSU and before 3-opt.
            partial_cost = _length(candidate, d)
            tau *= 1.0 - rho
            deposit = 1.0 / max(1, partial_cost)
            for p in range(n):
                i = candidate[p]
                j = candidate[(p + 1) % n]
                tau[i, j] += deposit
                tau[j, i] += deposit

            candidate = _random_three_opt(candidate, d)
            ants[a] = candidate
            costs[a] = _length(candidate, d)
            if costs[a] < best_cost:
                best = candidate.copy()
                best_cost = costs[a]
        maximum = np.max(tau)
        if maximum > 1e100:
            tau /= maximum
    return best, best_cost


@njit
def _run_idcsa(d: np.ndarray, seed: int, iterations: int) -> tuple[np.ndarray, int]:
    np.random.seed(seed)
    n = d.shape[0]
    nest_count = 20
    pa = 0.2
    pc = 0.6
    smart_count = int(math.floor(pc * nest_count + 0.5))
    abandon_count = max(1, int(math.floor(pa * nest_count + 0.5)))
    nests = np.empty((nest_count, n), dtype=np.int64)
    costs = np.empty(nest_count, dtype=np.int64)
    for i in range(nest_count):
        nests[i] = _random_tour(n)
        costs[i] = _length(nests[i], d)
    best_index = int(np.argmin(costs))
    best = nests[best_index].copy()
    best_cost = costs[best_index]

    for _ in range(iterations):
        best_index = int(np.argmin(costs))
        for attempt in range(nest_count):
            if attempt < smart_count:
                base = nests[best_index].copy()
            else:
                base = nests[np.random.randint(0, nest_count)].copy()
            step = _levy_step()
            if step < 0.5:
                candidate = _random_two_opt(base, d)
            else:
                candidate = _full_three_opt(base, d)
            candidate_cost = _length(candidate, d)
            j = np.random.randint(0, nest_count)
            if candidate_cost < costs[j]:
                nests[j] = candidate
                costs[j] = candidate_cost

        order = np.argsort(costs)
        for q in range(abandon_count):
            index = order[nest_count - 1 - q]
            nests[index] = _random_tour(n)
            costs[index] = _length(nests[index], d)
        best_index = int(np.argmin(costs))
        if costs[best_index] < best_cost:
            best = nests[best_index].copy()
            best_cost = costs[best_index]
    return best, best_cost


@njit
def _roulette_tour(d: np.ndarray, tau: np.ndarray, beta: float) -> np.ndarray:
    n = d.shape[0]
    start = np.random.randint(0, n)
    tour = np.empty(n, dtype=np.int64)
    seen = np.zeros(n, dtype=np.bool_)
    tour[0] = start
    seen[start] = True
    current = start
    for pos in range(1, n):
        zero_distance_total = 0.0
        for city in range(n):
            if not seen[city] and d[current, city] == 0:
                zero_distance_total += tau[current, city]
        if zero_distance_total > 0.0:
            draw = np.random.random() * zero_distance_total
            cumulative = 0.0
            chosen = -1
            for city in range(n):
                if not seen[city] and d[current, city] == 0:
                    cumulative += tau[current, city]
                    if cumulative >= draw:
                        chosen = city
                        break
            if chosen < 0:
                for city in range(n):
                    if not seen[city] and d[current, city] == 0:
                        chosen = city
                        break
            tour[pos] = chosen
            seen[chosen] = True
            current = chosen
            continue

        total = 0.0
        for city in range(n):
            if not seen[city]:
                total += tau[current, city] * ((1.0 / d[current, city]) ** beta)
        draw = np.random.random() * total
        chosen = -1
        cumulative = 0.0
        for city in range(n):
            if not seen[city]:
                cumulative += tau[current, city] * ((1.0 / d[current, city]) ** beta)
                if cumulative >= draw:
                    chosen = city
                    break
        if chosen < 0:
            for city in range(n):
                if not seen[city]:
                    chosen = city
                    break
        tour[pos] = chosen
        seen[chosen] = True
        current = chosen
    return tour


def _run_hsdaco(d: np.ndarray, seed: int, iterations: int) -> tuple[np.ndarray, int]:
    # The evaluated HSDACO configuration selects the 2-Opt-CC smoother.
    if __package__:
        from .hsdaco_cc import _optimize
    else:
        from hsdaco_cc import _optimize

    best, best_cost, _ = _optimize(
        np.asarray(d, dtype=np.int64), int(seed), int(iterations)
    )
    return best, best_cost


def run_acoav(distances: np.ndarray, seed: int, iterations: int = 1000) -> tuple[np.ndarray, int]:
    return _run_acoav(np.asarray(distances, dtype=np.int64), int(seed), int(iterations))


def run_idcsa(distances: np.ndarray, seed: int, iterations: int = 1000) -> tuple[np.ndarray, int]:
    return _run_idcsa(np.asarray(distances, dtype=np.int64), int(seed), int(iterations))


def run_hsdaco(distances: np.ndarray, seed: int, iterations: int = 1000) -> tuple[np.ndarray, int]:
    return _run_hsdaco(np.asarray(distances, dtype=np.int64), int(seed), int(iterations))
