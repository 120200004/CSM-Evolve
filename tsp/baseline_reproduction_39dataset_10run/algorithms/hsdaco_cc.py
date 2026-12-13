"""HSDACO with convex/concave 2-Opt smoothing for the shared baseline runner."""
from __future__ import annotations

import numpy as np
from numba import njit

if __package__:
    from .methods import _length, _roulette_tour
else:
    from methods import _length, _roulette_tour


@njit
def _two_opt(tour: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Full best-improvement 2-opt to a local minimum on symmetric weights."""
    out = tour.copy()
    n = out.size
    while True:
        best_delta = 0.0
        left = -1
        right = -1
        for i in range(n - 2):
            a, b = out[i], out[i + 1]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = out[j], out[(j + 1) % n]
                old = weights[a, b] + weights[c, d]
                new = weights[a, c] + weights[b, d]
                delta = new - old
                # Relative tolerance prevents roundoff-only cycles after powers.
                if delta < best_delta and delta < -1e-12 * max(old, new, 1e-300):
                    best_delta = delta
                    left, right = i + 1, j
        if left < 0:
            return out
        while left < right:
            out[left], out[right] = out[right], out[left]
            left += 1
            right -= 1


@njit
def _edges(tour: np.ndarray) -> np.ndarray:
    n = tour.size
    edges = np.zeros((n, n), dtype=np.bool_)
    for i in range(n):
        a, b = tour[i], tour[(i + 1) % n]
        edges[a, b] = True
        edges[b, a] = True
    return edges


@njit
def _nearest_best(d: np.ndarray) -> np.ndarray:
    n = d.shape[0]
    best = np.arange(n, dtype=np.int64)
    best_cost = _length(best, d)
    for start in range(n):
        seen = np.zeros(n, dtype=np.bool_)
        tour = np.empty(n, dtype=np.int64)
        city = start
        for pos in range(n):
            tour[pos] = city
            seen[city] = True
            if pos == n - 1:
                break
            nearest = -1
            shortest = 9223372036854775807
            for other in range(n):
                if not seen[other] and d[city, other] < shortest:
                    nearest, shortest = other, d[city, other]
            city = nearest
        cost = _length(tour, d)
        if cost < best_cost:
            best, best_cost = tour.copy(), cost
    return best


@njit
def _optimize(d: np.ndarray, seed: int, iterations: int) -> tuple[np.ndarray, int, np.ndarray]:
    np.random.seed(seed)
    n = d.shape[0]
    ants_count = n // 2
    rho, q, epsilon = 0.5, 1.0, 0.9
    # Literal Table 2: round(2/3) * Amax, not round(2*Amax/3).
    stagnation_limit = ants_count
    best = _nearest_best(d)
    best_cost = _length(best, d)
    # Scb is the best solution from the preceding iteration; Sgb is the
    # best solution over the whole run. Keep the two states distinct as in
    # Algorithms 1 and 3.
    current_best = best.copy()
    current_cost = best_cost
    # Eq. (4), corrected relative to the previous reduced implementation.
    tau_max = 1.0 / (rho * best_cost)
    tau_min = tau_max / (2.0 * ants_count)
    tau = np.full((n, n), tau_max, dtype=np.float64)
    betas = np.random.uniform(2.0, 8.0, ants_count)
    no_improvement = 0
    trace = np.empty(iterations, dtype=np.int64)
    for generation in range(iterations):
        ants = np.empty((ants_count, n), dtype=np.int64)
        raw_costs = np.empty(ants_count, dtype=np.int64)
        for ant in range(ants_count):
            ants[ant] = _roulette_tour(d, tau, betas[ant])
            raw_costs[ant] = _length(ants[ant], d)
        raw_best = ants[int(np.argmin(raw_costs))].copy()
        raw_best_cost = int(np.min(raw_costs))

        # Algorithm 2: rank constructed tours before the refinement stage.
        order = np.argsort(raw_costs)
        beta_best = betas[order[0]]
        betas[order[-1]] = beta_best
        # Eq. (7): s=mu/abs(nu**(1-gamma)). gamma=1/3 gives
        # a Mantegna stable index of 3/2; these choices are recorded explicitly.
        mu = np.random.normal(0.0, 0.6965745025576967)
        nu = np.random.normal(0.0, 1.0)
        step = mu / max(abs(nu), 1e-300) ** (2.0 / 3.0)
        betas[order[0]] = min(8.0, max(2.0, beta_best + step))

        # Eqs. (10)-(11), convex first, concave second, without normalization.
        # Linear schedule is an explicit choice, not a source-reported schedule.
        lam = 1.0 if iterations == 1 else 10.0 - 9.0 * generation / (iterations - 1)
        convex = d.astype(np.float64) ** lam
        concave = d.astype(np.float64) ** (1.0 / lam)
        better = raw_best.copy()
        better_cost = raw_best_cost
        for ant in range(ants_count):
            convex_tour = _two_opt(ants[ant], convex)
            concave_tour = _two_opt(convex_tour, concave)
            for phase in range(2):
                candidate = convex_tour if phase == 0 else concave_tour
                cost = _length(candidate, d)
                if cost < better_cost:
                    better, better_cost = candidate.copy(), cost

        # Scb is updated only when the newly refined candidate improves it.
        # diff_Info is the edge difference between consecutive Scb values.
        differential = None
        if better_cost < current_cost:
            differential = _edges(current_best) != _edges(better)
            current_best, current_cost = better, better_cost
            no_improvement = 0
        else:
            no_improvement += 1

        # Eq. (12) includes the ordinary current-best deposit and, when a
        # new Scb exists, the differential-edge deposit from Eq. (13).
        tau *= 1.0 - rho
        current_edges = _edges(current_best)
        if differential is not None:
            tau += differential * (q / best_cost)
        tau += current_edges * (q / current_cost)
        for i in range(n):
            for j in range(n):
                tau[i, j] = min(tau_max, max(tau_min, tau[i, j]))

        # Algorithm 3 uses the previous global best; Algorithm 1 updates it last.
        if no_improvement >= stagnation_limit:
            no_improvement = 0
            best_edges = _edges(best)
            union_count = 0
            different_count = 0
            for i in range(n):
                for j in range(i + 1, n):
                    if best_edges[i, j] or current_edges[i, j]:
                        union_count += 1
                    if best_edges[i, j] != current_edges[i, j]:
                        different_count += 1
            if different_count == 0:
                tau.fill(tau_max)
            elif different_count / union_count < 1.0 - epsilon:
                for i in range(n):
                    for j in range(n):
                        if best_edges[i, j]:
                            tau[i, j] = rho * (tau_max - tau[i, j])
                current_best, current_cost = best.copy(), best_cost
                betas = np.random.uniform(2.0, 8.0, ants_count)
        if current_cost < best_cost:
            best, best_cost = current_best.copy(), current_cost
            tau_max = 1.0 / (rho * best_cost)
            tau_min = tau_max / (2.0 * ants_count)
        trace[generation] = best_cost
    return best, best_cost, trace
