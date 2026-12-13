import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

def suggest(problem, observations, seed):
    rng = np.random.default_rng(int(seed) & 4294967295)
    pool = problem['candidate_pool']
    inputs = problem['search_space']['inputs']
    objectives = problem['objectives']
    total_evals = problem['protocol'].get('sequential_evaluations', 100)
    n_obs = len(observations)

    # Single-objective assumed; use first objective
    obj = objectives[0]
    obj_name = obj['name']
    direction = obj['direction']
    sign = 1.0 if direction == 'maximize' else -1.0
    input_names = list(inputs.keys())

    # Extract sum constraint if present
    sum_constraint = None
    for c in problem['search_space'].get('constraints', []):
        if c['type'] == 'sum_equal' and set(c['columns']) == set(input_names):
            sum_constraint = c
            break

    # Feature encoding: normalized continuous + derived composition features
    def encode(point):
        row = []
        for name, spec in inputs.items():
            if spec['type'] == 'categorical':
                levels = spec['allowed_values']
                row.extend([float(point[name] == level) for level in levels])
            else:
                lower, upper = float(spec['lower']), float(spec['upper'])
                row.append((float(point[name]) - lower) / max(upper - lower, 1e-12))
        # Derived features: total CNT fraction, ratio of first CNT to total, ratio of (MWCNT+DWCNT) to total
        cnt_names = [name for name in input_names if name != 'input_P3HT_content_percent']
        cnt = [float(point[name]) for name in cnt_names]
        total = sum(cnt)
        row.append(total / 100.0)
        row.append(cnt[0] / max(total, 0.01))
        row.append((cnt[2] + cnt[3]) / max(total, 0.01))
        return row

    # Project a point dictionary to satisfy sum constraint (if any) and bounds
    def project_to_sum(point):
        vec = np.array([point[name] for name in input_names], dtype=float)
        # Clip to bounds first
        for i, name in enumerate(input_names):
            spec = inputs[name]
            if spec['type'] == 'categorical':
                continue
            vec[i] = np.clip(vec[i], spec['lower'], spec['upper'])
        if sum_constraint is not None:
            rhs = sum_constraint['rhs']
            vec = vec + (rhs - np.sum(vec)) / len(input_names)
            for i, name in enumerate(input_names):
                spec = inputs[name]
                if spec['type'] == 'categorical':
                    continue
                vec[i] = np.clip(vec[i], spec['lower'], spec['upper'])
            diff = rhs - np.sum(vec)
            if abs(diff) > 1e-6:
                # Adjust the variable with largest range
                max_range_idx = -1
                max_range = -1.0
                for i, name in enumerate(input_names):
                    spec = inputs[name]
                    if spec['type'] == 'categorical':
                        continue
                    r = spec['upper'] - spec['lower']
                    if r > max_range:
                        max_range = r
                        max_range_idx = i
                if max_range_idx >= 0:
                    spec = inputs[input_names[max_range_idx]]
                    vec[max_range_idx] = np.clip(vec[max_range_idx] + diff, spec['lower'], spec['upper'])
        return {name: float(vec[i]) for i, name in enumerate(input_names)}

    # Check feasibility against bounds and sum constraint
    def is_feasible(point):
        for name, spec in inputs.items():
            val = point[name]
            if spec['type'] == 'categorical':
                if val not in spec['allowed_values']:
                    return False
            else:
                if val < spec['lower'] - 1e-6 or val > spec['upper'] + 1e-6:
                    return False
        if sum_constraint is not None:
            if abs(sum(point.values()) - sum_constraint['rhs']) > sum_constraint['tolerance']:
                return False
        return True

    # Encode pool
    C_pool = np.asarray([encode(p) for p in pool], dtype=float)

    # If no observations, return random pool point
    if n_obs == 0:
        return dict(pool[int(rng.integers(len(pool)))])

    # Encode observations and normalize objective
    X = np.asarray([encode(item['x']) for item in observations], dtype=float)
    y_raw = np.asarray([float(item['y'][obj_name]) * sign for item in observations], dtype=float)
    y_min = np.min(y_raw)
    y_max = np.max(y_raw)
    if y_max - y_min < 1e-12:
        y_norm = np.full_like(y_raw, 0.5)
    else:
        y_norm = (y_raw - y_min) / (y_max - y_min)

    n_dims = X.shape[1]

    # GP with ARD kernel: negative log likelihood optimization with multiple restarts
    def nll_ard(params):
        log_lengths = params[:n_dims]
        log_noise = params[n_dims]
        lengths = np.exp(log_lengths)
        noise = np.exp(log_noise) + 1e-6
        scaled_diff = (X[:, None, :] - X[None, :, :]) / lengths[None, None, :]
        K = np.exp(-0.5 * np.sum(scaled_diff**2, axis=2))
        K += noise * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return 0.5 * (np.dot(y_norm, alpha) + logdet + len(X) * math.log(2*math.pi))

    gp_ok = True
    length = None
    noise = None
    L = None
    alpha_gp = None
    best_nll = float('inf')
    best_params = None
    bounds = [(math.log(0.05), math.log(5.0))] * n_dims + [(math.log(1e-6), math.log(0.1))]
    n_restarts = 8
    for restart in range(n_restarts):
        if restart == 0:
            init_params = np.concatenate([np.full(n_dims, math.log(0.5)), [math.log(1e-3)]])
        else:
            init_params = np.concatenate([rng.uniform(math.log(0.05), math.log(5.0), size=n_dims), [rng.uniform(math.log(1e-6), math.log(0.1))]])
        try:
            res = minimize(nll_ard, init_params, method='L-BFGS-B', bounds=bounds)
            if res.success and res.fun < best_nll:
                best_nll = res.fun
                best_params = res.x
        except Exception:
            continue
    if best_params is not None:
        lengths = np.exp(best_params[:n_dims])
        noise = float(np.exp(best_params[n_dims])) + 1e-6
    else:
        lengths = np.full(n_dims, 0.5)
        noise = 1e-3
    try:
        scaled_diff = (X[:, None, :] - X[None, :, :]) / lengths[None, None, :]
        K = np.exp(-0.5 * np.sum(scaled_diff**2, axis=2))
        K += noise * np.eye(len(X))
        L = np.linalg.cholesky(K)
        alpha_gp = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))
        length = lengths
    except np.linalg.LinAlgError:
        gp_ok = False

    # Stagnation detection: count consecutive non-improvements from end
    stagnation = 0
    if n_obs >= 2:
        best_so_far = np.max(y_norm)
        for val in y_norm[::-1]:
            if val < best_so_far - 1e-6:
                stagnation += 1
            else:
                break

    # Local perturbation scale: adaptive based on GP length and improvement rate
    if gp_ok:
        med_len = float(np.median(length))
        perturb_scale = min(0.15, max(0.02, 0.5 * med_len))
    else:
        perturb_scale = 0.05
    if stagnation >= 5:
        perturb_scale = min(0.2, perturb_scale * 1.5)
    # Increase perturbation if recent improvement is small
    if n_obs >= 5:
        recent_improve = np.max(y_norm[-5:]) - np.max(y_norm[-10:]) if n_obs >= 10 else 0.0
        if recent_improve < 0.01:
            perturb_scale = min(0.2, perturb_scale * 1.2)

    # Generate local perturbations around top-3 best observed points
    top_k = min(3, n_obs)
    best_indices = np.argsort(y_norm)[-top_k:][::-1]
    local_points = []
    for best_idx in best_indices:
        best_point = observations[best_idx]['x']
        n_local = 16 if top_k == 1 else 12
        for _ in range(n_local):
            delta = rng.normal(0, perturb_scale, size=len(input_names))
            new_vec = np.array([best_point[name] for name in input_names], dtype=float) + delta
            for i, name in enumerate(input_names):
                spec = inputs[name]
                if spec['type'] == 'categorical':
                    continue
                new_vec[i] = np.clip(new_vec[i], spec['lower'], spec['upper'])
            if sum_constraint is not None:
                new_vec = new_vec + (sum_constraint['rhs'] - np.sum(new_vec)) / len(input_names)
                for i, name in enumerate(input_names):
                    spec = inputs[name]
                    if spec['type'] == 'categorical':
                        continue
                    new_vec[i] = np.clip(new_vec[i], spec['lower'], spec['upper'])
                diff = sum_constraint['rhs'] - np.sum(new_vec)
                if abs(diff) > 1e-6:
                    max_range_idx = -1
                    max_range = -1.0
                    for i, name in enumerate(input_names):
                        spec = inputs[name]
                        if spec['type'] == 'categorical':
                            continue
                        r = spec['upper'] - spec['lower']
                        if r > max_range:
                            max_range = r
                            max_range_idx = i
                    if max_range_idx >= 0:
                        spec = inputs[input_names[max_range_idx]]
                        new_vec[max_range_idx] = np.clip(new_vec[max_range_idx] + diff, spec['lower'], spec['upper'])
            point = {name: float(new_vec[i]) for i, name in enumerate(input_names)}
            if is_feasible(point):
                local_points.append(point)

    # Dirichlet fallback if insufficient local points
    if len(local_points) < 16:
        for _ in range(16 - len(local_points)):
            alpha_vec = np.ones(len(input_names))
            raw = rng.dirichlet(alpha_vec) * 100.0
            temp = {name: float(np.clip(raw[i], inputs[name]['lower'], inputs[name]['upper'])) for i, name in enumerate(input_names)}
            temp = project_to_sum(temp)
            if is_feasible(temp):
                local_points.append(temp)

    # Combine candidates: pool + local perturbations
    candidates = list(pool) + local_points
    C_all = np.asarray([encode(p) for p in candidates], dtype=float)

    # Compute GP posterior and acquisition scores
    if gp_ok:
        scaled_diff_cross = (C_all[:, None, :] - X[None, :, :]) / length[None, None, :]
        cross = np.exp(-0.5 * np.sum(scaled_diff_cross**2, axis=2))
        mean = cross @ alpha_gp
        solved = np.linalg.solve(L, cross.T)
        var = np.maximum(1e-12, 1.0 - np.sum(solved**2, axis=0))
        sigma = np.sqrt(var)

        # Expected Improvement (EI)
        best_observed = np.max(y_norm)
        improvement = mean - best_observed
        z = improvement / sigma
        cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
        pdf = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
        ei = improvement * cdf + sigma * pdf

        # UCB with adaptive beta
        beta = 2.0 - (n_obs / total_evals) * 1.0
        if stagnation >= 5:
            beta = min(2.5, beta * 1.2)
        ucb = mean + beta * sigma

        # Blend: softmax weighting between EI and UCB, adaptive based on progress
        progress = n_obs / total_evals
        # Use softmax with temperature decreasing over time
        temp = max(0.1, 1.0 - progress)
        logits = np.array([np.log(max(1e-6, (1.0 - progress) + 1e-6)), np.log(max(1e-6, progress + 1e-6))]) / temp
        logits -= np.max(logits)
        exp_logits = np.exp(logits)
        weights = exp_logits / np.sum(exp_logits)
        w_ei, w_ucb = weights
        acquisition = w_ei * ei + w_ucb * ucb

        # Novelty bonus (decaying, adaptive)
        D_obs = np.sqrt(np.maximum(0.0, np.sum((C_all[:, None, :] - X[None, :, :])**2, axis=2)))
        novelty = np.min(D_obs, axis=1)
        # Adaptive novelty weight: higher when improvement is low or early
        if n_obs >= 5 and n_obs < total_evals:
            recent_improve = np.max(y_norm[-5:]) - np.max(y_norm[:-5]) if n_obs >= 10 else 0.0
            novelty_weight = 0.2 * max(0.0, 1.0 - progress) * (1.0 if recent_improve < 0.01 else 0.5)
        else:
            novelty_weight = 0.2 * max(0.0, 1.0 - progress)
        combined = acquisition + novelty_weight * novelty
    else:
        # Fallback: novelty only
        D_obs = np.sqrt(np.maximum(0.0, np.sum((C_all[:, None, :] - X[None, :, :])**2, axis=2)))
        novelty = np.min(D_obs, axis=1)
        combined = novelty

    combined = np.nan_to_num(combined, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)

    # Select best feasible, non-duplicate candidate
    selected_idx = None
    order = np.argsort(-combined)
    for idx in order:
        cand = candidates[idx]
        if not is_feasible(cand):
            continue
        is_dup = False
        for obs in observations:
            if all(abs(cand[k] - obs['x'][k]) < 1e-9 for k in input_names):
                is_dup = True
                break
        if is_dup:
            continue
        selected_idx = idx
        break

    # Fallback if no candidate selected: most isolated pool point
    if selected_idx is None:
        pair_dist = np.sqrt(np.maximum(0.0, np.sum((C_pool[:, None, :] - C_pool[None, :, :])**2, axis=2) + np.eye(len(C_pool)) * 1e6))
        isolation = np.min(pair_dist, axis=1)
        non_dup_idx = []
        for i, cand in enumerate(pool):
            is_dup = False
            for obs in observations:
                if all(abs(cand[k] - obs['x'][k]) < 1e-9 for k in input_names):
                    is_dup = True
                    break
            if not is_dup:
                non_dup_idx.append(i)
        if non_dup_idx:
            selected_idx = non_dup_idx[int(np.argmax(isolation[non_dup_idx]))]
        else:
            selected_idx = int(rng.integers(len(pool)))
        return dict(pool[selected_idx])

    return dict(candidates[selected_idx])
