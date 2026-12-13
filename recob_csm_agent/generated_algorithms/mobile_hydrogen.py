import numpy as np
from scipy.stats import norm, gaussian_kde, dirichlet
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import warnings


def suggest(problem, observations, seed):
    rng = np.random.default_rng(seed)
    inputs_spec = problem['search_space']['inputs']
    constraints = problem['search_space'].get('constraints', [])
    objective_name = problem['objectives'][0]['name']
    direction = problem['objectives'][0]['direction']
    candidate_pool = problem.get('candidate_pool', [])

    # Extract names and specs
    input_names = list(inputs_spec.keys())
    numeric_names = []
    categorical_names = []
    numeric_bounds = {}
    numeric_steps = {}
    for name, spec in inputs_spec.items():
        if spec['type'] == 'continuous':
            numeric_names.append(name)
            numeric_bounds[name] = (spec['lower'], spec['upper'])
            numeric_steps[name] = spec.get('step', None)
        elif spec['type'] == 'categorical':
            categorical_names.append(name)
        else:
            raise ValueError(f"Unsupported type {spec['type']}")

    # Objective direction sign: we minimize negative if maximize
    sign = 1.0 if direction == 'maximize' else -1.0

    # Build feature vectors from observations
    X = []
    y_vals = []
    for obs in observations:
        x = obs['x']
        y = obs['y'][objective_name]
        # Normalize numeric features to [0,1]
        feat = []
        for name in numeric_names:
            lo, hi = numeric_bounds[name]
            val = x[name]
            if hi > lo:
                feat.append((val - lo) / (hi - lo))
            else:
                feat.append(0.0)
        # One-hot encode categorical (none here)
        for name in categorical_names:
            allowed = inputs_spec[name]['allowed_values']
            onehot = [0.0]*len(allowed)
            idx = allowed.index(x[name])
            onehot[idx] = 1.0
            feat.extend(onehot)
        X.append(feat)
        y_vals.append(sign * y)  # minimize sign*y

    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y_vals, dtype=float)

    # Determine incumbent (best observed in minimization sense)
    if len(y_arr) > 0:
        best_idx = np.argmin(y_arr)
        incumbent = y_arr[best_idx]
        best_x = observations[best_idx]['x']
    else:
        # No observations? Should not happen; fallback to random pool
        return dict(candidate_pool[0])

    # Fit GP with fallback
    gp = None
    ridge = None
    use_gp = False
    use_ridge = False

    if len(X_arr) >= 2:
        # Standardize features for GP? Not necessary but helps
        # We'll use normalized features directly.
        try:
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(0.01, 10.0), nu=2.5)
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(X_arr, y_arr)
            use_gp = True
        except Exception:
            gp = None

        if gp is None:
            try:
                ridge = Ridge(alpha=1.0)
                ridge.fit(X_arr, y_arr)
                use_ridge = True
            except Exception:
                ridge = None

    # Build KDE of total liquid volume from top half observations
    # Identify top half by objective value
    if len(y_arr) > 0:
        # For maximize, higher y is better; we have y_vals = sign*y, so for maximize sign=1, y_vals = y, higher is better; for minimize sign=-1, y_vals = -y, lower is better.
        # We'll use original y values for ranking
        original_ys = np.array([obs['y'][objective_name] for obs in observations])
        if direction == 'maximize':
            threshold = np.median(original_ys)
            top_mask = original_ys >= threshold
        else:
            threshold = np.median(original_ys)
            top_mask = original_ys <= threshold

        top_indices = np.where(top_mask)[0]
        if len(top_indices) >= 3:
            total_volumes = []
            for idx in top_indices:
                x = observations[idx]['x']
                total = sum(x[name] for name in numeric_names if name != 'P10-MIX1_to_dispense' and name in inputs_spec)
                # Actually sum of nine non-water liquids; we can compute from spec
                # We'll compute sum of all numeric except P10 and water (water is derived, not in inputs? Actually water is in model_inputs but not in search_space? Check: search_space inputs includes P10 and nine liquids, not water. So sum of those nine.
                # But we need to exclude P10 and water. Let's compute explicitly.
                # We'll define a helper.
                total = sum(x[name] for name in numeric_names if name != 'P10-MIX1_to_dispense' and name != 'water_to_dispense')
                total_volumes.append(total)
            total_volumes = np.array(total_volumes)
            try:
                kde = gaussian_kde(total_volumes, bw_method=0.2)
            except Exception:
                kde = None
        else:
            kde = None
    else:
        kde = None

    # Generate candidate points
    generated = []
    num_gen = 20
    # Best composition for Dirichlet
    best_composition = {}
    best_total = 0.0
    for name in numeric_names:
        if name == 'P10-MIX1_to_dispense' or name == 'water_to_dispense':
            continue
        val = best_x[name]
        best_total += val
    if best_total > 0:
        for name in numeric_names:
            if name == 'P10-MIX1_to_dispense' or name == 'water_to_dispense':
                continue
            best_composition[name] = max(best_x[name] / best_total, 0.01)  # floor
    else:
        # fallback uniform
        n_liquids = len([n for n in numeric_names if n not in ['P10-MIX1_to_dispense', 'water_to_dispense']])
        for name in numeric_names:
            if name not in ['P10-MIX1_to_dispense', 'water_to_dispense']:
                best_composition[name] = 1.0 / n_liquids

    # Generate candidates
    for _ in range(num_gen):
        # Sample total volume
        if kde is not None:
            # sample from KDE, clip to [0.5, 5.0]
            total = float(kde.resample(1)[0, 0])
            total = np.clip(total, 0.5, 5.0)
        else:
            total = rng.uniform(0.5, 5.0)

        # Sample Dirichlet proportions
        alpha = np.array([best_composition[name] * 5.0 + 1.0 for name in numeric_names if name not in ['P10-MIX1_to_dispense', 'water_to_dispense']])
        props = dirichlet.rvs(alpha, size=1, random_state=rng)[0]

        # Assign volumes
        cand = {}
        # P10 first, sample from its grid
        p10_spec = inputs_spec['P10-MIX1_to_dispense']
        p10_lo, p10_hi = p10_spec['lower'], p10_spec['upper']
        p10_step = p10_spec.get('step')
        if p10_step:
            p10_choices = np.arange(p10_lo, p10_hi + 1e-9, p10_step)
            cand['P10-MIX1_to_dispense'] = float(rng.choice(p10_choices))
        else:
            cand['P10-MIX1_to_dispense'] = float(rng.uniform(p10_lo, p10_hi))

        # Assign liquids
        liquid_names = [n for n in numeric_names if n not in ['P10-MIX1_to_dispense', 'water_to_dispense']]
        # Ensure length matches
        for i, name in enumerate(liquid_names):
            spec = inputs_spec[name]
            lo, hi = spec['lower'], spec['upper']
            step = spec.get('step')
            val = props[i] * total
            # quantize to step
            if step and step > 0:
                val = np.round(val / step) * step
            # clip
            val = np.clip(val, lo, hi)
            cand[name] = float(val)

        # Adjust sum constraint: sum of liquid_names <= 5.0
        # If sum > 5.0, scale down proportionally and re-quantize
        sum_liquids = sum(cand[n] for n in liquid_names)
        if sum_liquids > 5.0 + 1e-9:
            scale = 5.0 / sum_liquids
            for name in liquid_names:
                val = cand[name] * scale
                step = inputs_spec[name].get('step')
                if step:
                    val = np.floor(val / step) * step
                val = np.clip(val, inputs_spec[name]['lower'], inputs_spec[name]['upper'])
                cand[name] = float(val)
            # recompute, if still >5, decrement largest by step
            sum_liquids = sum(cand[n] for n in liquid_names)
            while sum_liquids > 5.0 + 1e-9:
                # find largest that can be reduced
                max_name = None
                max_val = -1
                for name in liquid_names:
                    step = inputs_spec[name].get('step')
                    if step and cand[name] - step >= inputs_spec[name]['lower']:
                        if cand[name] > max_val:
                            max_val = cand[name]
                            max_name = name
                if max_name is None:
                    break
                step = inputs_spec[max_name]['step']
                cand[max_name] -= step
                cand[max_name] = round(cand[max_name], 10)
                sum_liquids = sum(cand[n] for n in liquid_names)

        # Also ensure lower bounds for L-Cysteine (0.25) if any
        # Already clipped.
        generated.append(cand)

    # Merge with candidate pool
    all_candidates = list(candidate_pool) + generated

    # Score candidates
    best_score = -np.inf
    best_cand = None

    # Prepare observation set for novelty
    obs_norm = X_arr if len(X_arr) > 0 else np.empty((0, len(numeric_names) + len(categorical_names)))

    for cand in all_candidates:
        # Check if already observed? We'll allow but novelty will penalize
        # Compute normalized feature
        feat = []
        for name in numeric_names:
            lo, hi = numeric_bounds[name]
            val = cand[name]
            if hi > lo:
                feat.append((val - lo) / (hi - lo))
            else:
                feat.append(0.0)
        for name in categorical_names:
            allowed = inputs_spec[name]['allowed_values']
            onehot = [0.0]*len(allowed)
            idx = allowed.index(cand[name])
            onehot[idx] = 1.0
            feat.extend(onehot)
        feat_arr = np.array([feat])

        # Predict
        if use_gp:
            mu, sigma = gp.predict(feat_arr, return_std=True)
            mu = mu[0]
            sigma = sigma[0]
            # EI with xi=0.01
            xi = 0.01
            diff = mu - incumbent - xi
            z = diff / sigma if sigma > 1e-12 else 0.0
            ei = diff * norm.cdf(z) + sigma * norm.pdf(z)
            score = ei
        elif use_ridge:
            mu = ridge.predict(feat_arr)[0]
            score = -mu  # we want to minimize mu (which is sign*y), so higher -mu is better? Actually we want low mu, so we can use -mu as score to maximize.
        else:
            # fallback: random score
            score = rng.random()

        # Novelty bonus
        if len(obs_norm) > 0:
            dists = np.linalg.norm(obs_norm - feat_arr, axis=1)
            min_dist = np.min(dists)
            score += 0.05 * min_dist

        if score > best_score:
            best_score = score
            best_cand = cand

    # If no best (should not happen), fallback to first candidate pool
    if best_cand is None:
        best_cand = dict(candidate_pool[0])

    # Ensure all keys present
    return {name: best_cand[name] for name in input_names}
