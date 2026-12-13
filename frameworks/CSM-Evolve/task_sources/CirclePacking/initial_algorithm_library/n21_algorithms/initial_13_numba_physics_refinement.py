# EVOLVE-BLOCK-START

import time
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from numba import njit

PERIMETER = 4.0
W_MIN = 0.5
W_MAX = 1.5
N_CIRCLES = 21
EPSILON = 1e-7
MIN_DIST_SQ_TOL = EPSILON ** 2
TRI_INDICES = np.triu_indices(N_CIRCLES, k=1)


def validate_packing(centers, radii, w, h):
    centers = np.array(centers)
    radii = np.array(radii)
    cx, cy = centers[:, 0], centers[:, 1]
    r = radii
    boundary_check = np.all((cx - r >= 0) & (cx + r <= w) & (cy - r >= 0) & (cy + r <= h))
    if not boundary_check:
        return False
    dist_sq = squareform(pdist(centers, 'sqeuclidean'))
    radii_sum_sq = (r[:, None] + r[None, :]) ** 2
    np.fill_diagonal(dist_sq, np.inf)
    return np.all(dist_sq >= radii_sum_sq - MIN_DIST_SQ_TOL)


@njit(fastmath=True)
def _simulation_step(positions, velocities, radii, W, H, K_REPULSION, K_WALL, DT, DAMPING):
    forces = np.zeros_like(positions)
    n_circles = positions.shape[0]
    half_W, half_H = W / 2.0, H / 2.0

    for i in range(n_circles):
        for j in range(i + 1, n_circles):
            d_vec_x = positions[i, 0] - positions[j, 0]
            d_vec_y = positions[i, 1] - positions[j, 1]
            d_ij_sq = d_vec_x ** 2 + d_vec_y ** 2
            radii_sum = radii[i] + radii[j]
            if d_ij_sq < radii_sum ** 2:
                dist = np.sqrt(d_ij_sq)
                if dist > MIN_DIST_SQ_TOL:
                    overlap = radii_sum - dist
                    force_magnitude = K_REPULSION * overlap
                    force_vec_x = (force_magnitude / dist) * d_vec_x
                    force_vec_y = (force_magnitude / dist) * d_vec_y
                    forces[i, 0] += force_vec_x
                    forces[i, 1] += force_vec_y
                    forces[j, 0] -= force_vec_x
                    forces[j, 1] -= force_vec_y
                else:
                    angle = np.random.uniform(0, 2 * np.pi)
                    force_x, force_y = K_REPULSION * radii_sum * np.cos(angle), K_REPULSION * radii_sum * np.sin(angle)
                    forces[i, 0] += force_x
                    forces[i, 1] += force_y
                    forces[j, 0] -= force_x
                    forces[j, 1] -= force_y

    for i in range(n_circles):
        r_i = radii[i]
        forces[i, 0] += K_WALL * max(0, (-half_W) - (positions[i, 0] - r_i))
        forces[i, 0] -= K_WALL * max(0, (positions[i, 0] + r_i) - half_W)
        forces[i, 1] += K_WALL * max(0, (-half_H) - (positions[i, 1] - r_i))
        forces[i, 1] -= K_WALL * max(0, (positions[i, 1] + r_i) - half_H)
    velocities += forces * DT
    velocities *= DAMPING
    positions += velocities * DT
    return positions, velocities


@njit(fastmath=True)
def _greedy_final_correction(positions, radii, W, H):
    n_circles = positions.shape[0]
    half_W, half_H = W / 2.0, H / 2.0
    for _ in range(1500):
        max_cc_overlap, max_cc_i, max_cc_j = 0.0, -1, -1
        for i in range(n_circles):
            for j in range(i + 1, n_circles):
                dist = np.sqrt(np.sum((positions[i] - positions[j]) ** 2))
                if dist > EPSILON:
                    overlap = (radii[i] + radii[j]) - dist
                    if overlap > max_cc_overlap:
                        max_cc_overlap, max_cc_i, max_cc_j = overlap, i, j
        max_wall_overlap, max_wall_i = 0.0, -1
        for i in range(n_circles):
            r_i = radii[i]
            pos_i = positions[i]
            current_max = max(pos_i[0] + r_i - half_W, -half_W - (pos_i[0] - r_i),
                              pos_i[1] + r_i - half_H, -half_H - (pos_i[1] - r_i))
            if current_max > max_wall_overlap:
                max_wall_overlap, max_wall_i = current_max, i
        if max_cc_overlap < EPSILON and max_wall_overlap < EPSILON:
            break
        if (max_cc_overlap / 2.0) > max_wall_overlap:
            if max_cc_i != -1:
                shrink_amount = (max_cc_overlap / 2.0) + EPSILON
                radii[max_cc_i] -= shrink_amount
                radii[max_cc_j] -= shrink_amount
        else:
            if max_wall_i != -1:
                radii[max_wall_i] -= (max_wall_overlap + EPSILON)
    return np.maximum(radii, 0)


def _objective_slsqp(params):
    return -np.sum(params[2 * N_CIRCLES: 3 * N_CIRCLES])


def _constraints_radii_slsqp(params):
    return params[2 * N_CIRCLES: 3 * N_CIRCLES] - EPSILON


def _constraints_containment_slsqp(params):
    pos = params[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
    radii, width = params[2 * N_CIRCLES: 3 * N_CIRCLES], params[3 * N_CIRCLES]
    height = PERIMETER / 2 - width
    c1 = width / 2 - pos[:, 0] - radii
    c2 = pos[:, 0] + width / 2 - radii
    c3 = height / 2 - pos[:, 1] - radii
    c4 = pos[:, 1] + height / 2 - radii
    return np.concatenate((c1, c2, c3, c4))


def _constraints_overlap_slsqp(params):
    pos = params[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
    radii = params[2 * N_CIRCLES: 3 * N_CIRCLES]
    dist_sq = squareform(pdist(pos, 'sqeuclidean'))
    radii_sum_sq = (radii[:, None] + radii[None, :]) ** 2
    return (dist_sq - radii_sum_sq)[TRI_INDICES]


def _run_single_trial(initial_W, seed, sim_steps, total_growth, slsqp_maxiter):
    np.random.seed(seed)
    n = N_CIRCLES
    W, H = initial_W, PERIMETER / 2.0 - initial_W
    K_REPULSION, K_WALL, DT, DAMPING = 1.0, 2.5, 0.01, 0.95
    growth_rate = total_growth / sim_steps if sim_steps > 0 else 0
    positions = (np.random.rand(n, 2) - 0.5) * np.array([W, H])
    velocities = np.zeros((n, 2))
    radii = np.full(n, 0.001)
    for _ in range(sim_steps):
        radii += growth_rate
        positions, velocities = _simulation_step(positions, velocities, radii, W, H, K_REPULSION, K_WALL, DT, DAMPING)
    for _ in range(sim_steps // 4):
        positions, velocities = _simulation_step(positions, velocities, radii, W, H, K_REPULSION, K_WALL, DT, DAMPING)
        if np.sum(velocities ** 2) < 1e-15:
            break
    initial_params = np.concatenate((positions.flatten(), radii, [W]))
    cons = [{'type': 'ineq', 'fun': _constraints_radii_slsqp},
            {'type': 'ineq', 'fun': _constraints_containment_slsqp},
            {'type': 'ineq', 'fun': _constraints_overlap_slsqp}]
    bounds = [(-1.0 + EPSILON, 1.0 - EPSILON)] * (2 * n) + [(EPSILON, 1.0)] * n + [(EPSILON, PERIMETER / 2 - EPSILON)]
    res = minimize(_objective_slsqp, initial_params, method='SLSQP', bounds=bounds, constraints=cons,
                   options={'maxiter': slsqp_maxiter, 'ftol': 1e-8, 'disp': False})
    p_final = res.x
    pos_centered = p_final[:2 * n].reshape(n, 2)
    radii_final = p_final[2 * n:3 * n]
    W_final = p_final[3 * n]
    H_final = PERIMETER / 2 - W_final
    radii_corrected = _greedy_final_correction(pos_centered, radii_final, W_final, H_final)
    pos_final = pos_centered + np.array([W_final / 2.0, H_final / 2.0])
    circles = np.hstack((pos_final, radii_corrected.reshape(n, 1)))
    return circles, np.sum(radii_corrected)


def construct_packing():
    best_circles = np.zeros((N_CIRCLES, 3))
    best_sum_radii = -1.0
    num_initial_W_points = 9
    W_samples = np.linspace(W_MIN, W_MAX, num_initial_W_points)
    trial_configs = []
    base_seed = 42
    for i, initial_W in enumerate(W_samples):
        trial_configs.append({'initial_W': initial_W, 'seed': base_seed + i})
        complement_W = PERIMETER / 2.0 - initial_W
        if EPSILON < complement_W < PERIMETER / 2.0 - EPSILON and abs(complement_W - initial_W) > 0.05:
            trial_configs.append({'initial_W': complement_W, 'seed': base_seed + i + num_initial_W_points})
    sim_steps_per_trial = 135000
    slsqp_maxiter_per_trial = 8500
    total_growth_factor = 0.128
    for config in trial_configs:
        circles, sum_radii = _run_single_trial(
            initial_W=config['initial_W'],
            seed=config['seed'],
            sim_steps=sim_steps_per_trial,
            total_growth=total_growth_factor,
            slsqp_maxiter=slsqp_maxiter_per_trial
        )
        if sum_radii > best_sum_radii:
            best_sum_radii = sum_radii
            best_circles = circles
    if best_sum_radii < 0.1:
        best_circles = np.zeros((N_CIRCLES, 3))
    centers = best_circles[:, :2].tolist()
    radii = best_circles[:, 2].tolist()
    min_x = min(c[0] - r for c, r in zip(centers, radii))
    max_x = max(c[0] + r for c, r in zip(centers, radii))
    w = max_x - min_x
    return centers, radii, np.sum(radii), w


def run_packing():
    centers, radii, sum_radii, w = construct_packing()
    centers = [[round(x, 12), round(y, 12)] for x, y in centers]
    radii = [round(r, 12) for r in radii]
    sum_radii = round(sum_radii, 12)
    w = round(w, 12)
    return centers, radii, sum_radii, w


# EVOLVE-BLOCK-END
