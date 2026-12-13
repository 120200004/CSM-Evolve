import numpy as np
import json
from copy import deepcopy
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import MinMaxScaler
import warnings


def suggest(problem, observations, seed):
    rng = np.random.default_rng(seed)
    input_names = list(problem['search_space']['inputs'].keys())
    bounds = np.array([[problem['search_space']['inputs'][name]['lower'],
                        problem['search_space']['inputs'][name]['upper']] for name in input_names])
    obj_name = problem['objectives'][0]['name']
    direction = problem['objectives'][0]['direction']
    sign = 1.0 if direction == 'maximize' else -1.0

    # Extract observations
    X_obs = []
    y_obs = []
    for obs in observations:
        x = np.array([obs['x'][name] for name in input_names], dtype=float)
        y = obs['y'][obj_name] * sign
        X_obs.append(x)
        y_obs.append(y)
    X_obs = np.array(X_obs) if X_obs else np.empty((0, len(input_names)))
    y_obs = np.array(y_obs) if y_obs else np.empty((0,))
    n_obs = len(observations)

    # Candidate pool
    pool = problem.get('candidate_pool', [])

    # Initialize state from observations
    if n_obs == 0:
        idx = rng.integers(0, len(pool)) if pool else 0
        return dict(pool[idx])

    # Best observed so far
    best_y = np.max(y_obs) if len(y_obs) > 0 else -np.inf
    # Estimate stagnation: last 10 observations without improvement
    stagnation_threshold = 10
    if len(y_obs) >= 2:
        recent = y_obs[-stagnation_threshold:]
        improvement = np.max(recent) - best_y
        stagnation = improvement < 1e-6 and len(recent) >= stagnation_threshold
    else:
        stagnation = False

    # Fit GP with MLE kernel
    try:
        kernel = C(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(len(input_names)), length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1e-1))
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=2, random_state=int(seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X_obs, y_obs)
    except Exception:
        # Fallback: distance-weighted average predictor
        def predictor(x):
            if len(X_obs) == 0:
                return 0.0, 0.1
            dists = np.linalg.norm(X_obs - x, axis=1)
            weights = 1.0 / (dists + 1e-9)
            weights /= weights.sum()
            mean = np.sum(weights * y_obs)
            std = 0.1
            return mean, std
    else:
        def predictor(x):
            x = x.reshape(1, -1)
            mean, std = gp.predict(x, return_std=True)
            return mean[0], std[0]

    # Normalize for novelty
    if len(X_obs) > 0:
        scaler = MinMaxScaler()
        scaler.fit(X_obs)
        X_norm = scaler.transform(X_obs)
    else:
        scaler = None
        X_norm = np.empty((0, len(input_names)))

    def novelty(x):
        if len(X_norm) == 0:
            return 1.0
        if scaler is not None:
            x_norm = scaler.transform(x.reshape(1, -1))[0]
        else:
            x_norm = x
        dists = np.linalg.norm(X_norm - x_norm, axis=1)
        return np.min(dists)

    def is_feasible(x):
        x = np.asarray(x, dtype=float)
        for i, name in enumerate(input_names):
            if x[i] < bounds[i,0] - 1e-12 or x[i] > bounds[i,1] + 1e-12:
                return False
        # Ratio constraints
        idx_agno3 = input_names.index('input_AgNO3_flow_uL_min')
        idx_aa = input_names.index('input_ascorbic_acid_flow_uL_min')
        idx_seed = input_names.index('input_seed_flow_uL_min')
        agno3 = x[idx_agno3]
        aa = x[idx_aa]
        seed = x[idx_seed]
        if agno3 / aa < 0.3 - 1e-12:
            return False
        if agno3 / aa + seed / agno3 < 2.0 - 1e-12:
            return False
        return True

    def repair(x):
        x = np.array(x, dtype=float)
        # Clip to bounds first
        x = np.clip(x, bounds[:,0], bounds[:,1])
        idx_agno3 = input_names.index('input_AgNO3_flow_uL_min')
        idx_aa = input_names.index('input_ascorbic_acid_flow_uL_min')
        idx_seed = input_names.index('input_seed_flow_uL_min')
        agno3 = x[idx_agno3]
        aa = x[idx_aa]
        seed = x[idx_seed]
        # Ensure AA > 0 and agno3/aa >= 0.3 -> aa <= agno3/0.3
        max_aa = agno3 / 0.3
        aa = min(aa, max_aa)
        # Ensure agno3/aa + seed/agno3 >= 2 -> seed >= agno3*(2 - agno3/aa)
        min_seed = agno3 * (2.0 - agno3 / aa)
        seed = max(seed, min_seed)
        x[idx_aa] = aa
        x[idx_seed] = seed
        # Clip again
        x = np.clip(x, bounds[:,0], bounds[:,1])
        return x

    # Generate candidate set
    candidates = []

    # 1. From pool (feasible already)
    for cand in pool:
        x = np.array([cand[name] for name in input_names], dtype=float)
        if is_feasible(x):
            candidates.append(x)

    # 2. Local mutation around top-3 elites
    if len(X_obs) > 0:
        top_indices = np.argsort(y_obs)[-3:]
        elites = X_obs[top_indices]
        # Adaptive scale: small if recent improvement else larger
        recent_improve = False
        if len(y_obs) >= 5:
            recent_best = np.max(y_obs[-5:])
            if recent_best > best_y - 1e-6:
                recent_improve = True
        scale = 0.05 if recent_improve else 0.15
        for elite in elites:
            for _ in range(10):
                perturb = rng.normal(0, scale, size=len(input_names))
                cand = elite + perturb
                cand = repair(cand)
                if is_feasible(cand):
                    candidates.append(cand)
            # Also larger jumps
            for _ in range(3):
                perturb = rng.normal(0, 0.3, size=len(input_names))
                cand = elite + perturb
                cand = repair(cand)
                if is_feasible(cand):
                    candidates.append(cand)

    # 3. If stagnation, add LHS global candidates
    if stagnation:
        # LHS over bounds
        n_lhs = 20
        lhs = rng.uniform(0, 1, size=(n_lhs, len(input_names)))
        # Simple LHS: shuffle each column
        for i in range(len(input_names)):
            lhs[:, i] = (np.argsort(rng.random(n_lhs)) + 0.5) / n_lhs
        lhs = lhs * (bounds[:,1] - bounds[:,0]) + bounds[:,0]
        for cand in lhs:
            cand = repair(cand)
            if is_feasible(cand):
                candidates.append(cand)

    # Deduplicate candidates
    if len(candidates) == 0:
        # fallback: random feasible point via rejection sampling
        for _ in range(10000):
            cand = rng.uniform(bounds[:,0], bounds[:,1])
            if is_feasible(cand):
                candidates.append(cand)
                break
    if len(candidates) == 0:
        # last resort: first pool point
        return dict(pool[0])

    # Remove already observed points (exact match)
    unobserved = []
    for cand in candidates:
        duplicate = False
        for obs_x in X_obs:
            if np.allclose(cand, obs_x, atol=1e-12):
                duplicate = True
                break
        if not duplicate:
            unobserved.append(cand)
    if len(unobserved) == 0:
        unobserved = candidates

    # Score candidates
    best_score = -np.inf
    best_cand = None
    novelty_weight = 0.01 * (1.0 - n_obs / 100.0)
    beta = 2.0
    for cand in unobserved:
        mean, std = predictor(cand)
        if not np.isfinite(mean) or not np.isfinite(std):
            continue
        nov = novelty(cand)
        score = mean + beta * std + novelty_weight * nov
        if score > best_score:
            best_score = score
            best_cand = cand

    if best_cand is None:
        # fallback to first unobserved
        best_cand = unobserved[0]

    best_cand = np.clip(best_cand, bounds[:,0], bounds[:,1])
    # Ensure feasibility after clipping (should be fine)
    if not is_feasible(best_cand):
        best_cand = repair(best_cand)
        if not is_feasible(best_cand):
            # fallback to pool
            return dict(pool[0])

    result = {name: float(value) for name, value in zip(input_names, best_cand)}
    return result