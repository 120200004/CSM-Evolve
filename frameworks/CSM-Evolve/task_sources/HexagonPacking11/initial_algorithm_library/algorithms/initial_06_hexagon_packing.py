
# EVOLVE-BLOCK-START
import os
import numpy as np
import math
import random
from shapely.geometry import Polygon, Point
from itertools import combinations

TARGET_N = int(os.environ.get("CSM_EVOLVE_HEXAGON_N", "11"))
if TARGET_N not in (11, 12):
    raise ValueError("CSM_EVOLVE_HEXAGON_N must be 11 or 12")

def _adapt_initial_config(config):
    config = np.asarray(config, dtype=float)
    if len(config) >= TARGET_N:
        return config[:TARGET_N].copy()
    extras = np.array([[0.0, -4.2, 0.0], [4.2, 0.0, 0.0], [-4.2, 0.0, 0.0]])
    return np.vstack([config, extras[:TARGET_N - len(config)]])

# Constants
UNIT_HEX_RADIUS = 1.0

def get_hexagon_vertices(center, radius=1, rotation=0):
    angles = np.linspace(0, 2 * np.pi, 7) + np.radians(rotation)
    points = np.column_stack([center[0] + radius * np.cos(angles),
                              center[1] + radius * np.sin(angles)])
    return points[:-1]

def check_containment(hexagon_vertices, outer_hex_center, outer_hex_radius):
    outer_hex_points = get_hexagon_vertices(outer_hex_center, outer_hex_radius, 0)
    outer_polygon = Polygon(outer_hex_points)
    for vertex in hexagon_vertices:
        point = Point(vertex[0], vertex[1])
        if not outer_polygon.contains(point):
            return False
    return True

def check_overlap(hex1_vertices, hex2_vertices):
    try:
        poly1 = Polygon(hex1_vertices)
        poly2 = Polygon(hex2_vertices)
        epsilon = 1e-10
        return poly1.buffer(epsilon).intersects(poly2.buffer(epsilon))
    except:
        centers1 = np.mean(hex1_vertices, axis=0)
        centers2 = np.mean(hex2_vertices, axis=0)
        distance = np.linalg.norm(centers1 - centers2)
        return distance < 2.0

def calculate_outer_hex_side_length(inner_hex_data, outer_hex_center=(0, 0)):
    max_distance = 0
    for i in range(len(inner_hex_data)):
        center = (inner_hex_data[i, 0], inner_hex_data[i, 1])
        rotation = inner_hex_data[i, 2]
        hex_vertices = get_hexagon_vertices(center, 1, rotation)
        distances = np.sqrt(np.sum((hex_vertices - center) ** 2, axis=1))
        max_dist_from_center = np.max(distances)
        center_distance = np.sqrt(np.sum((np.array(center) - np.array(outer_hex_center)) ** 2))
        total_distance = center_distance + max_dist_from_center
        max_distance = max(max_distance, total_distance)
    return max_distance

def is_valid_configuration(inner_hex_data, outer_hex_center=(0, 0), outer_hex_radius=10):
    for i in range(len(inner_hex_data)):
        center = (inner_hex_data[i, 0], inner_hex_data[i, 1])
        rotation = inner_hex_data[i, 2]
        hex_vertices = get_hexagon_vertices(center, 1, rotation)
        if not check_containment(hex_vertices, outer_hex_center, outer_hex_radius):
            return False
    for i in range(len(inner_hex_data)):
        for j in range(i + 1, len(inner_hex_data)):
            center1 = (inner_hex_data[i, 0], inner_hex_data[i, 1])
            rotation1 = inner_hex_data[i, 2]
            center2 = (inner_hex_data[j, 0], inner_hex_data[j, 1])
            rotation2 = inner_hex_data[j, 2]
            hex1_vertices = get_hexagon_vertices(center1, 1, rotation1)
            hex2_vertices = get_hexagon_vertices(center2, 1, rotation2)
            if check_overlap(hex1_vertices, hex2_vertices):
                return False
    return True

def generate_multiple_initial_patterns():
    patterns = []
    sqrt3 = math.sqrt(3)
    pattern1 = np.array([
        [0, 0, 0], [0, 1.9, 0], [sqrt3*0.95, -0.95, 0], [-sqrt3*0.95, -0.95, 0],
        [0, -1.9, 0], [sqrt3*0.95, 0.95, 0], [-sqrt3*0.95, 0.95, 0],
        [sqrt3*1.9, 0, 0], [-sqrt3*1.9, 0, 0],
        [sqrt3*0.95, 2.85, 0], [-sqrt3*0.95, 2.85, 0]
    ])
    patterns.append(_adapt_initial_config(pattern1))
    pattern2 = np.array([
        [0, 0, 0], [0, 1.85, 0], [sqrt3*0.925, -0.925, 0], [-sqrt3*0.925, -0.925, 0],
        [0, -1.85, 0], [sqrt3*0.925, 0.925, 0], [-sqrt3*0.925, 0.925, 0],
        [sqrt3*1.85, 0, 0], [-sqrt3*1.85, 0, 0],
        [sqrt3*0.925, 2.775, 0], [-sqrt3*0.925, 2.775, 0]
    ])
    patterns.append(_adapt_initial_config(pattern2))
    pattern3 = np.array([
        [0, 0, 0], [0, 1.9, 0], [sqrt3*0.95, -0.95, 0], [-sqrt3*0.95, -0.95, 0],
        [0, -1.9, 0], [sqrt3*0.95, 0.95, 0], [-sqrt3*0.95, 0.95, 0],
        [sqrt3*1.9, 0, 0], [-sqrt3*1.9, 0, 0],
        [sqrt3*0.95, 2.85, 0], [-sqrt3*0.95, 2.85, 0]
    ])
    patterns.append(_adapt_initial_config(pattern3))
    pattern4 = np.array([
        [0, 0, 0], [0, 1.92, 0], [sqrt3*0.96, -0.96, 0], [-sqrt3*0.96, -0.96, 0],
        [0, -1.92, 0], [sqrt3*0.96, 0.96, 0], [-sqrt3*0.96, 0.96, 0],
        [sqrt3*1.92, 0, 0], [-sqrt3*1.92, 0, 0],
        [sqrt3*0.96, 2.88, 0], [-sqrt3*0.96, 2.88, 0]
    ])
    patterns.append(_adapt_initial_config(pattern4))
    pattern5 = np.array([
        [0, 0, 0], [0, 1.88, 0], [sqrt3*0.94, -0.94, 0], [-sqrt3*0.94, -0.94, 0],
        [0, -1.88, 0], [sqrt3*0.94, 0.94, 0], [-sqrt3*0.94, 0.94, 0],
        [sqrt3*1.88, 0, 0], [-sqrt3*1.88, 0, 0],
        [sqrt3*0.94, 2.82, 0], [-sqrt3*0.94, 2.82, 0]
    ])
    patterns.append(_adapt_initial_config(pattern5))
    return patterns

def hexagon_packing():
    patterns = generate_multiple_initial_patterns()
    best_result = None
    best_score = float('-inf')
    best_outer_radius = float('inf')
    for i, pattern in enumerate(patterns):
        outer_radius = calculate_outer_hex_side_length(pattern)
        if is_valid_configuration(pattern, (0, 0), outer_radius):
            score = -1.0 / outer_radius
            if score > best_score:
                best_score = score
                best_outer_radius = outer_radius
                best_result = pattern.copy()
    if best_result is None:
        sqrt3 = math.sqrt(3)
        fallback_pattern = np.array([
            [0, 0, 0], [0, 1.8, 0], [sqrt3*0.9, -0.9, 0], [-sqrt3*0.9, -0.9, 0],
            [0, -1.8, 0], [sqrt3*0.9, 0.9, 0], [-sqrt3*0.9, 0.9, 0],
            [sqrt3*1.8, 0, 0], [-sqrt3*1.8, 0, 0],
            [sqrt3*0.9, 2.7, 0], [-sqrt3*0.9, 2.7, 0]
        ])
        best_result = _adapt_initial_config(fallback_pattern)
        outer_radius = calculate_outer_hex_side_length(best_result)
        best_score = -1.0 / outer_radius
        best_outer_radius = outer_radius
    refined_pattern = best_result.copy()
    best_score = -1.0 / best_outer_radius
    for stage in range(1):
        for iter_num in range(10):
            hex_idx = random.randint(1, 10)
            old_pattern = refined_pattern.copy()
            perturbation_type = random.choice(['small_pos', 'medium_pos', 'large_pos', 'rotation'])
            if perturbation_type == 'small_pos':
                refined_pattern[hex_idx, 0] += random.uniform(-0.03, 0.03)
                refined_pattern[hex_idx, 1] += random.uniform(-0.03, 0.03)
            elif perturbation_type == 'medium_pos':
                refined_pattern[hex_idx, 0] += random.uniform(-0.08, 0.08)
                refined_pattern[hex_idx, 1] += random.uniform(-0.08, 0.08)
            elif perturbation_type == 'large_pos':
                refined_pattern[hex_idx, 0] += random.uniform(-0.15, 0.15)
                refined_pattern[hex_idx, 1] += random.uniform(-0.15, 0.15)
            else:
                refined_pattern[hex_idx, 2] += random.uniform(-5, 5)
                refined_pattern[hex_idx, 2] = refined_pattern[hex_idx, 2] % 360
            outer_radius = calculate_outer_hex_side_length(refined_pattern)
            if is_valid_configuration(refined_pattern, (0, 0), outer_radius):
                new_score = -1.0 / outer_radius
                if new_score > best_score:
                    best_score = new_score
                    best_outer_radius = outer_radius
                else:
                    refined_pattern = old_pattern
            else:
                refined_pattern = old_pattern
    final_outer_radius = calculate_outer_hex_side_length(refined_pattern)
    if not is_valid_configuration(refined_pattern, (0, 0), final_outer_radius):
        pass
    outer_hex_data = np.array([0, 0, 0])
    return refined_pattern, outer_hex_data, final_outer_radius

def run_packing():
    inner_hex_data, _, outer_side = hexagon_packing()
    centers = inner_hex_data[:, :2]
    angles = inner_hex_data[:, 2]
    n = len(centers)
    side_lengths = np.ones(n)
    return centers, side_lengths, outer_side, angles

# EVOLVE-BLOCK-END
