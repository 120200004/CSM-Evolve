import numpy as np


def _basis_is_valid(B):
    if not np.all(np.isfinite(B)):
        return False
    norms = np.linalg.norm(B, axis=0)
    return bool(np.all(norms >= 0.5) and np.all(norms <= 2.0))


def _ensure_valid_basis(B):
    if _basis_is_valid(B):
        return B

    d = B.shape[0]
    Q = np.zeros_like(B)

    for j in range(d):
        v = B[:, j].copy()
        for k in range(j):
            v = v - np.dot(Q[:, k], v) * Q[:, k]
        n = np.linalg.norm(v)
        if not np.isfinite(n) or n <= 1e-14:
            return np.eye(d)
        Q[:, j] = v / n

    if _basis_is_valid(Q):
        return Q
    return np.eye(d)


def optimize(problem, seed):
    d = int(problem.dimension)
    lower = np.array(problem.lower, dtype=float)
    upper = np.array(problem.upper, dtype=float)

    rng = np.random.default_rng(seed)
    x = np.clip(lower + (upper - lower) * rng.random(d), lower, upper)

    if problem.remaining <= 0:
        return x

    y = float(problem.evaluate(x))

    B = np.eye(d)
    range_arr = upper - lower
    range_max = float(np.max(range_arr))

    s = 0.1 * range_arr
    sign = np.ones(d)
    path = np.zeros(d)
    accepted = 0
    t = 0

    s_min = 1e-10 * range_arr
    s_max = 0.5 * range_arr

    growth = 1.5
    shrink = 0.5
    path_rate = 0.2
    rotation_interval = max(10, 2 * d)
    path_eps = 1e-10 * range_max
    movement_eps = 1e-12 * range_max

    while problem.remaining > 0:
        i = t % d
        direction = B[:, i]
        delta = sign[i] * s[i] * direction
        z = np.clip(x + delta, lower, upper)

        if not np.all(np.isfinite(z)) or np.linalg.norm(z - x) < movement_eps:
            s[i] = max(s[i] * shrink, s_min[i])
            sign[i] = -sign[i]
            t += 1
            continue

        if problem.remaining <= 0:
            break

        fz = float(problem.evaluate(z))

        if np.isfinite(fz) and fz < y:
            x_old = x.copy()
            x = z.copy()
            y = fz

            s[i] = min(s[i] * growth, s_max[i])
            path = (1.0 - path_rate) * path + path_rate * (x - x_old)
            accepted += 1

            if accepted >= rotation_interval:
                path_norm = float(np.linalg.norm(path))
                if path_norm > path_eps:
                    v = path / path_norm
                    u = B[:, 0].copy() - v
                    u_norm = float(np.linalg.norm(u))

                    if np.all(np.isfinite(u)) and u_norm > path_eps:
                        B = B - (2.0 / np.dot(u, u)) * np.outer(u, u @ B)
                        B = _ensure_valid_basis(B)

                path = np.zeros(d)
                accepted = 0
        else:
            s[i] = max(s[i] * shrink, s_min[i])
            sign[i] = -sign[i]

        t += 1

    return x