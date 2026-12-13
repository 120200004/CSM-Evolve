# Adapted multistart geometry search for n=11 from attachment e29a4f22-4aca-4cdb-a31b-aaca04ff33ac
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
    root3 = math.sqrt(3.0)
    core = [(q, r) for q in range(-1, 2) for r in range(-1, 2) if max(abs(q), abs(r), abs(q + r)) <= 1]
    ring = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if max(abs(q), abs(r), abs(q + r)) == 2]
    ring.sort(key=lambda qr: math.atan2(root3 * (qr[1] + qr[0] / 2), 1.5 * qr[0]))
    patterns = []
    for start in range(12):
        patterns.append([ring[(start + k) % 12] for k in range(4)])
        patterns.append([ring[(start + k * 3) % 12] for k in range(4)])
    sides = np.ones(n)
    best = None
    best_outer = float('inf')
    for pattern in patterns:
        base = np.asarray([(1.5 * q, root3 * (r + q / 2)) for q, r in core + pattern], dtype=float) * 1.03
        base -= base.mean(axis=0)
        for degrees in (0.0, 30.0):
            a = math.radians(degrees)
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            centers = base @ rot.T
            angles = np.full(n, degrees)
            outer = compute_min_outer_side(centers, sides, angles) + 1e-07
            if outer < best_outer and is_valid_packing(centers, sides, outer, angles):
                best = (centers, angles)
                best_outer = outer
    if best is None:
        raise RuntimeError('No valid rotated lattice layout found')
    return (best[0], sides, best_outer, best[1])
