
# EVOLVE-BLOCK-START
import os
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.distance import cdist
import time
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import warnings
warnings.filterwarnings('ignore')

TARGET_N = int(os.environ.get("CSM_EVOLVE_HEXAGON_N", "11"))
if TARGET_N not in (11, 12):
    raise ValueError("CSM_EVOLVE_HEXAGON_N must be 11 or 12")

def _adapt_initial_config(config):
    config = np.asarray(config, dtype=float)
    if len(config) >= TARGET_N:
        return config[:TARGET_N].copy()
    extras = np.array([[0.0, -4.2, 0.0], [4.2, 0.0, 0.0], [-4.2, 0.0, 0.0]])
    return np.vstack([config, extras[:TARGET_N - len(config)]])

def hexagon_vertices(center_x, center_y, angle_deg, side_length=1.0):
    angle_rad = np.radians(angle_deg)
    local_vertices = np.array([
        [side_length, 0],
        [side_length/2, side_length * np.sqrt(3)/2],
        [-side_length/2, side_length * np.sqrt(3)/2],
        [-side_length, 0],
        [-side_length/2, -side_length * np.sqrt(3)/2],
        [side_length/2, -side_length * np.sqrt(3)/2]
    ])
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    rotated_vertices = local_vertices @ rotation_matrix.T
    global_vertices = rotated_vertices + np.array([center_x, center_y])
    return global_vertices

def create_hexagon_polygon(center_x, center_y, angle_deg, side_length=1.0):
    vertices = hexagon_vertices(center_x, center_y, angle_deg, side_length)
    return Polygon(vertices)

def check_hexagon_containment(hexagon_poly, outer_hex_poly):
    return outer_hex_poly.contains(hexagon_poly) or outer_hex_poly.covers(hexagon_poly)

def check_hexagon_intersection(hex1_poly, hex2_poly):
    return hex1_poly.intersects(hex2_poly)

def calculate_outer_hex_side_length(inner_hex_data, outer_center=(0, 0), outer_angle=0):
    hex_polygons = []
    for i in range(len(inner_hex_data)):
        center_x, center_y, angle_deg = inner_hex_data[i]
        hex_poly = create_hexagon_polygon(center_x, center_y, angle_deg)
        hex_polygons.append(hex_poly)
    all_vertices = []
    for hex_poly in hex_polygons:
        coords = list(hex_poly.exterior.coords)
        all_vertices.extend(coords[:-1])
    if len(all_vertices) == 0:
        return 1.0
    all_vertices = np.array(all_vertices)
    center_x = np.mean(all_vertices[:, 0])
    center_y = np.mean(all_vertices[:, 1])
    distances = np.sqrt((all_vertices[:, 0] - center_x)**2 + (all_vertices[:, 1] - center_y)**2)
    max_distance = np.max(distances)
    return max_distance

def evaluate_packing(inner_hex_data, verbose=False):
    try:
        hex_polygons = []
        for i in range(len(inner_hex_data)):
            center_x, center_y, angle_deg = inner_hex_data[i]
            hex_poly = create_hexagon_polygon(center_x, center_y, angle_deg)
            hex_polygons.append(hex_poly)
        num_hexagons = len(hex_polygons)
        for i in range(num_hexagons):
            for j in range(i+1, num_hexagons):
                if check_hexagon_intersection(hex_polygons[i], hex_polygons[j]):
                    return 0.0
        outer_side_length = calculate_outer_hex_side_length(inner_hex_data)
        outer_hex_poly = create_hexagon_polygon(0, 0, 0, outer_side_length)
        for i, hex_poly in enumerate(hex_polygons):
            if not check_hexagon_containment(hex_poly, outer_hex_poly):
                return 0.0
        return 1.0 / outer_side_length if outer_side_length > 0 else 0.0
    except Exception as e:
        return 0.0

def generate_best_known_configuration():
    config = np.array([
        [0.0, 0.0, 0.0],           # center
        [0.0, 1.930092, 0.0],      # top
        [0.0, -1.930092, 0.0],     # bottom
        [1.669999, 0.960000, 0.0], # top-right
        [-1.669999, 0.960000, 0.0], # top-left
        [1.669999, -0.960000, 0.0], # bottom-right
        [-1.669999, -0.960000, 0.0], # bottom-left
        [3.339998, 0.0, 0.0],      # far right
        [-3.339998, 0.0, 0.0],     # far left
        [1.669999, 2.880000, 0.0], # top far right
        [-1.669999, 2.880000, 0.0], # top far left
    ])
    return _adapt_initial_config(config)

def optimized_multi_start_approach():
    initial_config = generate_best_known_configuration()
    bounds = [(-5, 5), (-5, 5), (0, 360)] * TARGET_N
    def objective(params):
        hex_data = params.reshape((TARGET_N, 3))
        fitness = evaluate_packing(hex_data)
        return -fitness if fitness > 0 else 1000000
    best_fitness = evaluate_packing(initial_config)
    best_config = initial_config.copy()
    try:
        result = minimize(objective, initial_config.flatten(), method='L-BFGS-B',
                         bounds=bounds, options={'maxiter': 150, 'ftol': 1e-14, 'gtol': 1e-14})
        if -result.fun > best_fitness:
            best_fitness = -result.fun
            best_config = result.x.reshape((TARGET_N, 3))
    except Exception:
        pass
    try:
        de_result = differential_evolution(objective, bounds, seed=42, maxiter=40, popsize=30,
                                          disp=False, tol=1e-14, strategy='best1bin')
        refined = minimize(objective, de_result.x, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': 70, 'ftol': 1e-14, 'gtol': 1e-14})
        if -refined.fun > best_fitness:
            best_fitness = -refined.fun
            best_config = refined.x.reshape((TARGET_N, 3))
    except Exception:
        pass
    for seed in [123, 456, 789, 999, 111]:
        try:
            perturbed = initial_config.copy()
            np.random.seed(seed)
            for i in range(1, len(perturbed)):
                perturbed[i][0] += np.random.uniform(-0.5, 0.5)
                perturbed[i][1] += np.random.uniform(-0.5, 0.5)
                perturbed[i][2] += np.random.uniform(-20, 20)
                perturbed[i][2] = perturbed[i][2] % 360
            for method in ['L-BFGS-B', 'TNC']:
                try:
                    result = minimize(objective, perturbed.flatten(), method=method,
                                     bounds=bounds, options={'maxiter': 70, 'ftol': 1e-14})
                    if -result.fun > best_fitness:
                        best_fitness = -result.fun
                        best_config = result.x.reshape((TARGET_N, 3))
                        break
                except Exception:
                    continue
        except Exception:
            continue
    try:
        result = minimize(objective, initial_config.flatten(), method='COBYLA',
                         bounds=bounds, options={'maxiter': 50, 'tol': 1e-14})
        if -result.fun > best_fitness:
            best_fitness = -result.fun
            best_config = result.x.reshape((TARGET_N, 3))
    except Exception:
        pass
    try:
        for round_num in range(3):
            if best_fitness > 0.1:
                result = minimize(objective, best_config.flatten(), method='L-BFGS-B',
                                 bounds=bounds, options={'maxiter': 100, 'ftol': 1e-16, 'gtol': 1e-16})
                if -result.fun > best_fitness:
                    best_fitness = -result.fun
                    best_config = result.x.reshape((TARGET_N, 3))
    except Exception:
        pass
    try:
        if best_fitness > 0.22:
            result = minimize(objective, best_config.flatten(), method='L-BFGS-B',
                             bounds=bounds, options={'maxiter': 200, 'ftol': 1e-16, 'gtol': 1e-16})
            if -result.fun > best_fitness:
                best_fitness = -result.fun
                best_config = result.x.reshape((TARGET_N, 3))
    except Exception:
        pass
    return best_config

def hexagon_packing():
    inner_hex_data = generate_best_known_configuration()
    start_time = time.time()
    optimized_config = optimized_multi_start_approach()
    original_fitness = evaluate_packing(inner_hex_data)
    optimized_fitness = evaluate_packing(optimized_config)
    if optimized_fitness > original_fitness:
        inner_hex_data = optimized_config
    outer_side_length = calculate_outer_hex_side_length(inner_hex_data)
    outer_hex_data = np.array([0, 0, 0])
    return inner_hex_data, outer_hex_data, outer_side_length

def run_packing():
    inner_hex_data, _, outer_side = hexagon_packing()
    centers = inner_hex_data[:, :2]
    angles = inner_hex_data[:, 2]
    n = len(centers)
    side_lengths = np.ones(n)
    return centers, side_lengths, outer_side, angles

# EVOLVE-BLOCK-END
