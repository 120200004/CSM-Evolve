import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor

def suggest(problem, observations, seed):
    rng = np.random.default_rng(seed)
    inputs_spec = problem['search_space']['inputs']
    input_names = list(inputs_spec.keys())
    obj = problem['objectives'][0]
    obj_name = obj['name']
    direction = obj['direction']
    pool = problem['candidate_pool']

    if len(observations) == 0:
        idx = int(rng.integers(0, len(pool)))
        return dict(pool[idx])

    # Encode observations
    X_list = []
    y_raw_list = []
    for obs in observations:
        x = [obs['x'][name] for name in input_names]
        y_raw = obs['y'][obj_name]
        X_list.append(x)
        y_raw_list.append(y_raw)
    X = np.array(X_list, dtype=float)
    y_raw = np.array(y_raw_list, dtype=float)

    # Utility transform
    if direction == 'minimize':
        utility = -y_raw
    else:
        utility = y_raw

    # Normalize utility to [0,1]
    util_min = np.min(utility)
    util_max = np.max(utility)
    if util_max - util_min > 1e-12:
        y_norm = (utility - util_min) / (util_max - util_min)
    else:
        y_norm = np.zeros_like(utility)

    # Normalize inputs to [0,1]
    X_norm = np.zeros_like(X)
    for i, name in enumerate(input_names):
        spec = inputs_spec[name]
        low = spec['lower']
        high = spec['upper']
        if high - low > 1e-12:
            X_norm[:, i] = (X[:, i] - low) / (high - low)
        else:
            X_norm[:, i] = 0.0

    # Compute smoothed improvement via EMA over successive best improvements
    improvements = []
    current_best = -np.inf
    for u in utility:
        if u > current_best:
            if current_best > -np.inf:
                improvements.append(u - current_best)
            current_best = u
    if len(improvements) == 0:
        smoothed_improvement = 0.0
    else:
        alpha = 0.3
        smoothed = improvements[0]
        for imp in improvements[1:]:
            smoothed = alpha * imp + (1 - alpha) * smoothed
        smoothed_improvement = smoothed

    # Adaptive exploration weight: higher when progress stalls
    beta_raw = 0.5 + 0.3 * (1.0 - smoothed_improvement / (smoothed_improvement + 0.01))
    beta = np.clip(beta_raw, 0.2, 0.8)

    # Prepare candidate pool in normalized space
    pool_X = np.array([[c[name] for name in input_names] for c in pool], dtype=float)
    pool_X_norm = np.zeros_like(pool_X)
    for i, name in enumerate(input_names):
        spec = inputs_spec[name]
        low = spec['lower']
        high = spec['upper']
        if high - low > 1e-12:
            pool_X_norm[:, i] = (pool_X[:, i] - low) / (high - low)
        else:
            pool_X_norm[:, i] = 0.0

    # Fit GP with optimized hyperparameters (Matern + WhiteKernel, restarts)
    gp = None
    rf = None
    try:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=seed, normalize_y=True)
        gp.fit(X_norm, y_norm)
        mean, std = gp.predict(pool_X_norm, return_std=True)
        if np.all(std < 1e-12):
            gp = None
    except Exception:
        gp = None

    # Fallback to RandomForest if GP fails or degenerate
    if gp is None:
        try:
            rf = RandomForestRegressor(n_estimators=150, random_state=seed, min_samples_leaf=1)
            rf.fit(X_norm, y_norm)
            preds = np.array([tree.predict(pool_X_norm) for tree in rf.estimators_])
            mean = np.mean(preds, axis=0)
            std = np.std(preds, axis=0)
            if np.all(std < 1e-12):
                std = np.full_like(std, 1e-6)
        except Exception:
            # Final fallback: max novelty
            novelties = np.min(np.linalg.norm(pool_X_norm[:, None, :] - X_norm[None, :, :], axis=2), axis=1)
            nov_max = np.max(novelties) if novelties.size > 0 else 1.0
            if nov_max > 1e-12:
                nov_norm = novelties / nov_max
            else:
                nov_norm = np.zeros_like(novelties)
            best_idx = int(np.argmax(nov_norm))
            return dict(pool[best_idx])

    # Compute novelty (normalized distance to nearest observed)
    novelties = np.min(np.linalg.norm(pool_X_norm[:, None, :] - X_norm[None, :, :], axis=2), axis=1)
    nov_max = np.max(novelties) if novelties.size > 0 else 1.0
    if nov_max > 1e-12:
        nov_norm = novelties / nov_max
    else:
        nov_norm = np.zeros_like(novelties)

    # Acquisition score: mean + beta*std + adaptive novelty weight
    # Increase novelty weight when progress is low (beta high) to escape local optima
    novelty_weight = 0.15 * beta  # slightly higher than original 0.1
    score = mean + beta * std + novelty_weight * nov_norm

    if np.all(np.isfinite(score)):
        best_idx = int(np.argmax(score))
    else:
        best_idx = int(np.argmax(nov_norm))

    return dict(pool[best_idx])
