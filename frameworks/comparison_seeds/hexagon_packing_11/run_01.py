# EVOLVE-BLOCK-START
# Adapted for the n=11 initial library; source attachment 00c56d05-428c-42d3-87b3-85036eb85ee6
import numpy as np
from scipy.optimize import differential_evolution, minimize
import math
import itertools
import math as _math

def hexagon_vertices(center_x, center_y, side_length, angle_degrees):
    verts = []
    ar = _math.radians(angle_degrees)
    for i in range(6):
        a = ar + i * _math.pi / 3
        verts.append((center_x + side_length * _math.cos(a), center_y + side_length * _math.sin(a)))
    return verts

def _normalize_vec(v):
    m = _math.sqrt(v[0] ** 2 + v[1] ** 2)
    return (v[0] / m, v[1] / m) if m else (0.0, 0.0)

def _sat_polygons_intersect(verts1, verts2, tol=1e-06):

    def edge_normals(vs):
        ns = []
        for i in range(len(vs)):
            p1, p2 = (vs[i], vs[(i + 1) % len(vs)])
            ns.append(_normalize_vec((-(p2[1] - p1[1]), p2[0] - p1[0])))
        return ns

    def project(vs, ax):
        dots = [v[0] * ax[0] + v[1] * ax[1] for v in vs]
        return (min(dots), max(dots))
    for ax in edge_normals(verts1) + edge_normals(verts2):
        lo1, hi1 = project(verts1, ax)
        lo2, hi2 = project(verts2, ax)
        if hi1 < lo2 - tol or hi2 < lo1 - tol:
            return False
    return True

def hexagons_overlap(params1, params2, tol=1e-06):
    return _sat_polygons_intersect(hexagon_vertices(*params1), hexagon_vertices(*params2), tol)

def point_in_hexagon(point, hex_params, tol=1e-06):
    verts = hexagon_vertices(*hex_params)
    for i in range(6):
        p1, p2 = (verts[i], verts[(i + 1) % 6])
        ex, ey = (p2[0] - p1[0], p2[1] - p1[1])
        if ex * (point[1] - p1[1]) - ey * (point[0] - p1[0]) < -tol:
            return False
    return True

def all_contained(inner_params_list, outer_params, tol=1e-06):
    for params in inner_params_list:
        for v in hexagon_vertices(*params):
            if not point_in_hexagon(v, outer_params, tol):
                return False
    return True

def is_valid_packing(centers, side_lengths, outer_side, angles, tol=1e-06):
    n = len(centers)
    outer = (0.0, 0.0, outer_side, 0.0)
    inner = [(float(centers[i][0]), float(centers[i][1]), float(side_lengths[i]), float(angles[i])) for i in range(n)]
    if not all_contained(inner, outer, tol):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if hexagons_overlap(inner[i], inner[j], tol):
                return False
    return True

def compute_min_outer_side(centers, side_lengths, angles, margin=1e-06):
    max_required_side = 0.0
    sqrt3 = _math.sqrt(3)
    for i in range(len(centers)):
        cx, cy = (float(centers[i][0]), float(centers[i][1]))
        sl = float(side_lengths[i])
        ang = float(angles[i])
        verts = hexagon_vertices(cx, cy, sl, ang)
        for px, py in verts:
            for k in range(6):
                normal_angle = _math.pi / 6 + k * _math.pi / 3
                proj_dist = px * _math.cos(normal_angle) + py * _math.sin(normal_angle)
                if proj_dist > 0:
                    required_side = proj_dist * 2.0 / sqrt3
                    max_required_side = max(max_required_side, required_side)
    return max_required_side + margin

def run_packing():
    n = 11
    sqrt3 = math.sqrt(3.0)
    side_lengths = np.ones(n, dtype=float)

    def hex_count(radius):
        return 1 + 3 * radius * (radius + 1)

    def hex_distance(q, r):
        return (abs(q) + abs(r) + abs(q + r)) // 2

    def axial_to_cart(q, r, scale):
        x = 1.5 * q * scale
        y = sqrt3 * (r + 0.5 * q) * scale
        return (x, y)

    def build_candidate_coords(target_n):
        radius = 0
        while hex_count(radius) < target_n:
            radius += 1
        core_radius = max(0, radius - 1)
        all_coords = []
        for q in range(-radius, radius + 1):
            for r in range(-radius, radius + 1):
                d = hex_distance(q, r)
                if d <= radius:
                    all_coords.append((q, r, d))
        core = [(q, r) for q, r, d in all_coords if d <= core_radius]
        fringe = [(q, r) for q, r, d in all_coords if d == radius]
        return (core, fringe, radius)

    def coords_to_centers(coords, scale):
        return np.array([axial_to_cart(q, r, scale) for q, r in coords], dtype=float)

    def configuration_valid(centers, angles):
        outer_side = compute_min_outer_side(centers, side_lengths, angles)
        outer_hex = (0.0, 0.0, outer_side, 0.0)
        for i in range(len(centers)):
            params_i = (float(centers[i][0]), float(centers[i][1]), 1.0, float(angles[i]))
            verts_i = hexagon_vertices(*params_i)
            for v in verts_i:
                if not point_in_hexagon(v, outer_hex):
                    return (False, outer_side)
        for i in range(len(centers)):
            p1 = (float(centers[i][0]), float(centers[i][1]), 1.0, float(angles[i]))
            for j in range(i + 1, len(centers)):
                p2 = (float(centers[j][0]), float(centers[j][1]), 1.0, float(angles[j]))
                if hexagons_overlap(p1, p2):
                    return (False, outer_side)
        return (True, outer_side)

    def outer_side_of(centers, angles):
        return compute_min_outer_side(centers, side_lengths, angles)

    def try_reduce_global_scale(coords, angles, initial_high):
        low = 1.03
        high = max(initial_high, 1.0 + 0.0001)
        iter_count = 2 * n + 16
        for _ in range(iter_count):
            mid = 0.5 * (low + high)
            centers_mid = coords_to_centers(coords, mid)
            valid_mid, _ = configuration_valid(centers_mid, angles)
            if valid_mid:
                high = mid
            else:
                low = mid
        centers_best = coords_to_centers(coords, high)
        outer_best = outer_side_of(centers_best, angles)
        return (high, centers_best, outer_best)

    def local_search(centers, angles):
        best_centers = centers.copy()
        best_angles = angles.copy()
        best_valid, best_outer = configuration_valid(best_centers, best_angles)
        if not best_valid:
            return (best_centers, best_angles, best_outer)
        phase_steps = np.array([0.12 / sqrt3, 0.08 / sqrt3, 0.05 / sqrt3, 0.03 / sqrt3, 0.02 / sqrt3, 0.01 / sqrt3], dtype=float)
        rounds = max(2, n // 3)
        for base_step in phase_steps:
            improved = True
            while improved:
                improved = False
                norms = np.linalg.norm(best_centers, axis=1)
                order = np.argsort(-norms)
                for _ in range(rounds):
                    any_change = False
                    for idx in order:
                        p = best_centers[idx]
                        p_norm = float(np.linalg.norm(p))
                        if p_norm > 1e-12:
                            radial = -p / p_norm
                        else:
                            radial = np.array([1.0, 0.0], dtype=float)
                        tangent = np.array([-radial[1], radial[0]], dtype=float)
                        direction_candidates = [radial, 0.75 * radial + 0.25 * tangent, 0.75 * radial - 0.25 * tangent, 0.5 * radial + 0.5 * tangent, 0.5 * radial - 0.5 * tangent]
                        angle_candidates = [0.0, -2.0, 2.0]
                        current_point = best_centers[idx].copy()
                        current_angle = best_angles[idx]
                        for direction in direction_candidates:
                            d_norm = float(np.linalg.norm(direction))
                            if d_norm <= 1e-12:
                                continue
                            move_vec = base_step * direction / d_norm
                            trial_centers = best_centers.copy()
                            trial_centers[idx] = current_point + move_vec
                            for angle_delta in angle_candidates:
                                trial_angles = best_angles.copy()
                                trial_angles[idx] = current_angle + angle_delta
                                valid_trial, outer_trial = configuration_valid(trial_centers, trial_angles)
                                if valid_trial and outer_trial + 1e-10 < best_outer:
                                    best_centers = trial_centers
                                    best_angles = trial_angles
                                    best_outer = outer_trial
                                    improved = True
                                    any_change = True
                                    break
                            if any_change:
                                break
                    if not any_change:
                        break
        return (best_centers, best_angles, best_outer)
    core_coords, fringe_coords, _ = build_candidate_coords(n)
    need_from_fringe = n - len(core_coords)
    initial_scale = 1.03
    best_coords = None
    best_outer = None
    best_angles = np.zeros(n, dtype=float)
    for fringe_subset in itertools.combinations(fringe_coords, need_from_fringe):
        coords = list(core_coords) + list(fringe_subset)
        centers = coords_to_centers(coords, initial_scale)
        angles = np.zeros(n, dtype=float)
        valid_now, outer_side_now = configuration_valid(centers, angles)
        if valid_now:
            if best_outer is None or outer_side_now < best_outer:
                best_outer = outer_side_now
                best_coords = coords
                best_angles = angles.copy()
    if best_coords is None:
        coords = (list(core_coords) + list(fringe_coords))[:n]
        best_coords = coords
        best_angles = np.zeros(n, dtype=float)
        scale_fallback = 1.0 + 0.001
        centers = coords_to_centers(best_coords, scale_fallback)
        valid_flag, outer_tmp = configuration_valid(centers, best_angles)
        expand_count = 0
        while not valid_flag and expand_count < n:
            scale_fallback *= 1.01
            centers = coords_to_centers(best_coords, scale_fallback)
            valid_flag, outer_tmp = configuration_valid(centers, best_angles)
            expand_count += 1
        best_outer = outer_tmp
    _, centers_stage2, outer_stage2 = try_reduce_global_scale(best_coords, best_angles, initial_scale)
    centers_stage3, angles_stage3, outer_stage3 = centers_stage2, best_angles.copy(), outer_stage2
    centers = centers_stage3
    angles = angles_stage3
    outer_side = compute_min_outer_side(centers, side_lengths, angles)
    if not is_valid_packing(centers, side_lengths, outer_side, angles):
        repaired = False
        outer_try = max(outer_side, compute_min_outer_side(centers, side_lengths, angles))
        inflate_steps = max(n, 6)
        for _ in range(inflate_steps):
            if is_valid_packing(centers, side_lengths, outer_try, angles):
                outer_side = outer_try
                repaired = True
                break
            outer_try *= 1.0005
        if not repaired:
            centers_repair = centers.copy()
            scale_repair = 1.0
            repair_iters = 2 * n
            for _ in range(repair_iters):
                scale_repair *= 1.0005
                centers_repair = centers * scale_repair
                outer_try = compute_min_outer_side(centers_repair, side_lengths, angles)
                if is_valid_packing(centers_repair, side_lengths, outer_try, angles):
                    centers = centers_repair
                    outer_side = outer_try
                    repaired = True
                    break
        if not repaired:
            stable_scale = 1.0 + 0.001
            centers = coords_to_centers(best_coords, stable_scale)
            angles = np.zeros(n, dtype=float)
            outer_side = compute_min_outer_side(centers, side_lengths, angles)
            grow_iters = 2 * n
            for _ in range(grow_iters):
                if is_valid_packing(centers, side_lengths, outer_side, angles):
                    break
                stable_scale *= 1.002
                centers = coords_to_centers(best_coords, stable_scale)
                outer_side = compute_min_outer_side(centers, side_lengths, angles)
    if not np.isfinite(outer_side) or outer_side <= 0:
        outer_side = compute_min_outer_side(centers, side_lengths, angles)
    final_adjust_iters = 3 * n
    for _ in range(final_adjust_iters):
        if is_valid_packing(centers, side_lengths, outer_side, angles):
            break
        outer_side *= 1.001
    centers = np.asarray(centers, dtype=float)
    side_lengths = np.ones(n, dtype=float)
    angles = np.asarray(angles, dtype=float)
    outer_side = float(max(outer_side, compute_min_outer_side(centers, side_lengths, angles)))
    if not is_valid_packing(centers, side_lengths, outer_side, angles):
        extra_iters = 2 * n
        for _ in range(extra_iters):
            outer_side *= 1.001
            if is_valid_packing(centers, side_lengths, outer_side, angles):
                break
    return (centers, side_lengths, outer_side, angles)

def hexagon_packing_11():
    centers, side_lengths, outer_side, angles = run_packing()
    import numpy as np
    inner = np.column_stack((centers, angles)).astype(float)
    if inner.shape != (11, 3) or not np.allclose(side_lengths, 1.0):
        raise ValueError("Expected 11 unit hexagons")
    return inner, np.array([0.0, 0.0, 0.0]), float(outer_side)

# EVOLVE-BLOCK-END
