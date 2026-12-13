# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
import random
import math
from scipy.spatial import cKDTree


def validate_packing(centers, radii):
    """Check whether the circle layout satisfies the constraints."""
    n = len(centers)
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]

        # Check boundary constraints.
        if cx - r < 0 or cx + r > 1 or cy - r < 0 or cy + r > 1:
            return False

        # Check for overlaps between circles.
        for j in range(i + 1, n):
            cx2, cy2 = centers[j]
            r2 = radii[j]

            dist_sq = (cx - cx2)**2 + (cy - cy2)**2
            min_dist = r + r2

            if dist_sq < min_dist**2:
                return False
    return True


def boundary_enhanced_hexagonal_initialization(n_circles=21):
    """Initialize centers with boundary points and random interior points."""
    centers = []

    # Place four points along each side of the boundary.
    boundary_points = 16
    internal_points = n_circles - boundary_points

    # Top and bottom sides.
    for i in range(4):
        x = (i + 1) / 5.0
        centers.append([x, 0.02])  # Top side.
        centers.append([x, 0.98])  # Bottom side.

    # Left and right sides, excluding the corners.
    for i in range(3):
        y = (i + 1) / 4.0
        centers.append([0.02, y])  # Left side.
        centers.append([0.98, y])  # Right side.

    # Interior hexagonal-grid points.
    hex_centers = []
    rows = 3
    cols = 2
    dx = 0.3
    dy = 0.3

    start_x = 0.25
    start_y = 0.25

    for row in range(rows):
        for col in range(cols):
            x = start_x + col * dx
            y = start_y + row * dy
            if len(hex_centers) < internal_points:
                hex_centers.append([x, y])

    # Add random interior points until the requested number is reached.
    while len(centers) < n_circles:
        x = np.random.uniform(0.1, 0.9)
        y = np.random.uniform(0.1, 0.9)
        centers.append([x, y])

    centers = centers[:n_circles]
    return np.array(centers)


def voronoi_based_radius_estimation(centers):
    """Estimate radii using distances to neighboring centers and boundaries."""
    n = len(centers)
    radii = np.zeros(n)

    for i in range(n):
        cx, cy = centers[i]

        # Compute distances to the other circle centers.
        min_dist_to_other = float('inf')
        for j in range(n):
            if i != j:
                dist = math.sqrt((cx - centers[j][0])**2 + (cy - centers[j][1])**2)
                min_dist_to_other = min(min_dist_to_other, dist)

        # Compute the distance to the container boundary.
        dist_to_boundary = min(cx, 1 - cx, cy, 1 - cy)

        # Use the smaller limiting distance, scaled by a safety factor.
        radius = min(min_dist_to_other / 2, dist_to_boundary) * 0.95
        radii[i] = max(radius, 0.01)  # Keep the radius positive.

    return radii


def particle_swarm_optimization(centers, radii, iterations=10):
    """Run particle-swarm optimization as a warm-up stage."""
    n_particles = 10
    n_dims = len(centers) * 2  # Each center has an x- and a y-coordinate.

    # Initialize the particle swarm.
    particles = []
    velocities = []

    for _ in range(n_particles):
        pos = centers.flatten() + np.random.normal(0, 0.02, n_dims)
        vel = np.random.uniform(-0.01, 0.01, n_dims)
        particles.append(pos.copy())
        velocities.append(vel)

    p_best_positions = [p.copy() for p in particles]
    p_best_scores = [evaluate_packing(p.reshape(-1, 2), radii) for p in particles]

    g_best_idx = np.argmax(p_best_scores)
    g_best_position = p_best_positions[g_best_idx].copy()
    g_best_score = p_best_scores[g_best_idx]

    w, c1, c2 = 0.7, 1.5, 1.5  # Inertia weight and learning factors.

    for _ in range(iterations):
        for i in range(n_particles):
            r1, r2 = np.random.random(2)

            # Update the particle velocity.
            velocities[i] = (w * velocities[i] +
                           c1 * r1 * (p_best_positions[i] - particles[i]) +
                           c2 * r2 * (g_best_position - particles[i]))

            # Update positions.
            particles[i] += velocities[i]

            # Boundary handling.
            particles[i] = np.clip(particles[i], 0, 1)

            # Evaluate new positions.
            new_score = evaluate_packing(particles[i].reshape(-1, 2), radii)

            if new_score > p_best_scores[i]:
                p_best_positions[i] = particles[i].copy()
                p_best_scores[i] = new_score

                if new_score > g_best_score:
                    g_best_position = particles[i].copy()
                    g_best_score = new_score

    return g_best_position.reshape(-1, 2)


def evaluate_packing(centers, radii):
    """Evaluate the objective value of the current layout."""
    total_radius = np.sum(radii)

    # Accumulate penalties for constraint violations.
    penalty = 0
    n = len(centers)

    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]

        # Boundary-constraint penalty.
        if cx - r < 0:
            penalty += 100 * (r - cx)**2
        elif cx + r > 1:
            penalty += 100 * (cx + r - 1)**2

        if cy - r < 0:
            penalty += 100 * (r - cy)**2
        elif cy + r > 1:
            penalty += 100 * (cy + r - 1)**2

        # Penalize overlap between circles.
        for j in range(i + 1, n):
            cx2, cy2 = centers[j]
            r2 = radii[j]

            dist = math.sqrt((cx - cx2)**2 + (cy - cy2)**2)
            min_dist = r + r2

            if dist < min_dist:
                penalty += 100 * (min_dist - dist)**2

    return total_radius - penalty


def slsqp_optimization(centers, radii, ftol=1e-6, max_iter=1500):
    """Optimize the layout using SLSQP."""
    n = len(centers)

    def objective(params):
        centers_flat = params[:2*n].reshape(-1, 2)
        radii_new = params[2*n:]

        # Maximize the sum of the radii.
        return -np.sum(radii_new)

    def constraint_boundary(params):
        centers_flat = params[:2*n].reshape(-1, 2)
        radii_new = params[2*n:]

        constraints = []
        for i in range(n):
            cx, cy = centers_flat[i]
            r = radii_new[i]

            # Boundary constraints.
            constraints.append(cx - r)      # cx >= r
            constraints.append(1 - cx - r)  # cx <= 1 - r
            constraints.append(cy - r)      # cy >= r
            constraints.append(1 - cy - r)  # cy <= 1 - r

        return np.array(constraints)

    def constraint_overlap(params):
        centers_flat = params[:2*n].reshape(-1, 2)
        radii_new = params[2*n:]

        constraints = []
        for i in range(n):
            for j in range(i + 1, n):
                cx1, cy1 = centers_flat[i]
                cx2, cy2 = centers_flat[j]
                r1 = radii_new[i]
                r2 = radii_new[j]

                dist_sq = (cx1 - cx2)**2 + (cy1 - cy2)**2
                min_dist_sq = (r1 + r2)**2

                # Enforce non-overlap between the circles.
                constraints.append(dist_sq - min_dist_sq)

        return np.array(constraints)

    # Prepare the initial parameter vector.
    initial_params = np.concatenate([centers.flatten(), radii])

    # Configure the constraints.
    cons = [
        {'type': 'ineq', 'fun': constraint_boundary},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    # Configure variable bounds.
    bounds = [(0, 1)] * (2 * n) + [(0.001, 0.5)] * n

    # Run the optimization.
    result = minimize(
        objective,
        initial_params,
        method='SLSQP',
        bounds=bounds,
        constraints=cons,
        options={'ftol': ftol, 'maxiter': max_iter}
    )

    if result.success:
        optimized_centers = result.x[:2*n].reshape(-1, 2)
        optimized_radii = result.x[2*n:]
        return optimized_centers, optimized_radii
    else:
        return centers, radii


def post_process_projection(centers, radii, rounds=5):
    """Repair the layout by projecting it toward the feasible region."""
    centers = centers.copy()
    radii = radii.copy()

    for _ in range(rounds):
        # Keep each center inside the container.
        for i in range(len(centers)):
            cx, cy = centers[i]
            r = radii[i]

            # Adjust the center to satisfy the boundary constraints.
            centers[i][0] = max(r, min(1 - r, cx))
            centers[i][1] = max(r, min(1 - r, cy))

        # Use a KD-tree to accelerate neighborhood queries.
        tree = cKDTree(centers)
        max_radius = max(radii) if len(radii) > 0 else 0.1

        # Detect and repair overlaps.
        for i in range(len(centers)):
            cx, cy = centers[i]
            r = radii[i]

            # Find neighboring circles that may overlap.
            neighbors = tree.query_ball_point([cx, cy], 2 * max_radius)

            for j in neighbors:
                if i != j:
                    cx2, cy2 = centers[j]
                    r2 = radii[j]

                    dist = math.sqrt((cx - cx2)**2 + (cy - cy2)**2)
                    min_dist = r + r2

                    if dist < min_dist and dist > 0:
                        # Adjust the radii to remove the overlap.
                        overlap = min_dist - dist
                        adjustment = overlap / 2

                        radii[i] = max(0.001, r - adjustment)
                        radii[j] = max(0.001, r2 - adjustment)

                        # The center can also be moved slightly.
                        move_x = (cx2 - cx) * adjustment / dist
                        move_y = (cy2 - cy) * adjustment / dist

                        centers[i][0] -= move_x / 2
                        centers[i][1] -= move_y / 2
                        centers[j][0] += move_x / 2
                        centers[j][1] += move_y / 2

    return centers, radii


def construct_packing():
    """Construct a circle-packing layout."""
    n_circles = 21
    best_total_radius = 0
    best_centers = None
    best_radii = None

    # Parameters for adaptive restarts.
    max_restarts = 24
    restart_count = 0
    improvement_threshold = 1e-6
    consecutive_no_improvement = 0
    decay_factor = 0.95
    perturbation_scale = 0.05

    while restart_count < max_restarts and consecutive_no_improvement < 5:
        # Step 1: Initialize a boundary-enhanced hexagonal grid.
        centers = boundary_enhanced_hexagonal_initialization(n_circles)

        # Add a restart perturbation.
        if restart_count > 0:
            perturbation = perturbation_scale * (decay_factor ** restart_count)
            centers += np.random.uniform(-perturbation, perturbation, centers.shape)
            centers = np.clip(centers, 0.01, 0.99)

        # Step 2: Estimate radii from neighboring centers and boundaries.
        radii = voronoi_based_radius_estimation(centers)

        # Step 3: Warm up with particle-swarm optimization.
        centers = particle_swarm_optimization(centers, radii, iterations=8)
        radii = voronoi_based_radius_estimation(centers)

        # Step 4: Run the first SLSQP optimization stage.
        centers, radii = slsqp_optimization(centers, radii, ftol=1e-6, max_iter=1500)

        # Step 5: Run the second SLSQP stage with tighter accuracy.
        centers, radii = slsqp_optimization(centers, radii, ftol=1e-9, max_iter=1800)

        # Step 6: Repair the layout using projection post-processing.
        centers, radii = post_process_projection(centers, radii, rounds=5)

        # Validate the result.
        if validate_packing(centers, radii):
            current_total_radius = np.sum(radii)

            if current_total_radius > best_total_radius:
                best_total_radius = current_total_radius
                best_centers = centers.copy()
                best_radii = radii.copy()
                consecutive_no_improvement = 0
            else:
                consecutive_no_improvement += 1
        else:
            consecutive_no_improvement += 1

        restart_count += 1

    # Final validation.
    if best_centers is not None and best_radii is not None:
        if not validate_packing(best_centers, best_radii):
            # Attempt a final repair if the layout still violates constraints.
            best_centers, best_radii = post_process_projection(best_centers, best_radii, rounds=10)

    final_sum_radii = np.sum(best_radii) if best_radii is not None else 0
    return best_centers, best_radii, final_sum_radii


def run_packing():
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii, 1.0

def circle_packing21() -> np.ndarray:
    centers, radii, *_ = run_packing()
    circles = np.column_stack((np.asarray(centers, dtype=float),
                               np.asarray(radii, dtype=float)))
    if circles.shape != (21, 3) or not np.isfinite(circles).all():
        raise ValueError("Expected 21 finite circles with x, y, radius")
    return circles

# EVOLVE-BLOCK-END
