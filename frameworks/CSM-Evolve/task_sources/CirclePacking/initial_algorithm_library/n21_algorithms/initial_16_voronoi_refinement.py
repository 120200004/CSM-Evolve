import numpy as np
from scipy.optimize import minimize
import random
import math

def validate_packing(centers, radii):
    """Check whether the circles satisfy the constraints."""
    n = len(centers)
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        # Check boundary constraints.
        if cx - r < 0 or cx + r > 1 or cy - r < 0 or cy + r > 1:
            return False
        # Check overlap constraints.
        for j in range(i + 1, n):
            cx2, cy2 = centers[j]
            r2 = radii[j]
            dist = math.sqrt((cx - cx2)**2 + (cy - cy2)**2)
            if dist < r + r2:
                return False
    return True

def compute_voronoi_based_adjustment(centers, radii):
    """Adjust radii and positions using center and boundary distances."""
    n = len(centers)
    new_centers = []
    for i in range(n):
        cx, cy = centers[i]
        # Compute the distance to the container boundary.
        dist_to_boundary = min(cx, 1-cx, cy, 1-cy)
        # Compute the minimum distance to another circle center.
        min_dist_to_others = float('inf')
        for j in range(n):
            if i != j:
                cx2, cy2 = centers[j]
                dist = math.sqrt((cx - cx2)**2 + (cy - cy2)**2)
                min_dist_to_others = min(min_dist_to_others, dist - radii[j])

        # Adjust the radius using the distance estimates.
        adjustment_factor = min(dist_to_boundary, min_dist_to_others) / 2
        if adjustment_factor > 0.01:
            # Apply a small position adjustment.
            new_cx = max(radii[i], min(1 - radii[i], cx + random.uniform(-adjustment_factor, adjustment_factor)))
            new_cy = max(radii[i], min(1 - radii[i], cy + random.uniform(-adjustment_factor, adjustment_factor)))
            new_centers.append([new_cx, new_cy])
        else:
            new_centers.append([cx, cy])

    return new_centers

def hexagonal_grid_initialization(n_circles=21):
    """Initialize the layout using a hexagonal grid."""
    centers = []
    radii = []

    # Place 4-6 circles near the boundary first.
    boundary_count = min(6, n_circles // 4)
    for i in range(boundary_count):
        angle = 2 * math.pi * i / boundary_count
        if i % 4 == 0:  # Top or bottom boundary.
            x = random.uniform(0.1, 0.9)
            y = 0.05 if i < boundary_count // 2 else 0.95
        else:  # Left or right boundary.
            x = 0.05 if i < boundary_count // 2 else 0.95
            y = random.uniform(0.1, 0.9)
        centers.append([x, y])
        radii.append(random.uniform(0.04, 0.08))

    # Place the remaining circles on an interior hexagonal grid.
    remaining_circles = n_circles - len(centers)
    if remaining_circles > 0:
        # Compute the hexagonal-grid spacing.
        avg_radius = 0.08
        spacing = 2 * avg_radius * math.sqrt(3) / 2

        rows = int(math.sqrt(remaining_circles * spacing / 0.5))
        cols = int(remaining_circles / rows) + 1

        start_x = 0.1
        start_y = 0.1
        count = 0

        for row in range(rows):
            for col in range(cols):
                if count >= remaining_circles:
                    break
                x = start_x + col * spacing
                y = start_y + row * spacing * math.sqrt(3) / 2
                if row % 2 == 1:
                    x += spacing / 2  # Offset alternate rows.

                if 0.1 < x < 0.9 and 0.1 < y < 0.9:
                    centers.append([x, y])
                    radii.append(random.uniform(0.03, 0.07))
                    count += 1
            if count >= remaining_circles:
                break

    # Adjust the result to the requested number of circles.
    while len(centers) < n_circles:
        x = random.uniform(0.1, 0.9)
        y = random.uniform(0.1, 0.9)
        centers.append([x, y])
        radii.append(random.uniform(0.03, 0.07))

    centers = centers[:n_circles]
    radii = radii[:n_circles]

    return centers, radii

def pareto_front_selection(solutions, objectives):
    """Return the solutions that maximize the supplied scalar objective."""
    n = len(solutions)
    is_dominated = [False] * n

    for i in range(n):
        for j in range(n):
            if i != j:
                # Mark solution i as dominated when solution j has a higher score.
                if objectives[j] >= objectives[i] and any(obj_j > obj_i for obj_j, obj_i in zip([objectives[j]], [objectives[i]])):
                    is_dominated[i] = True
                    break

    # Return the highest-scoring solutions.
    non_dominated_solutions = []
    non_dominated_objectives = []
    for i in range(n):
        if not is_dominated[i]:
            non_dominated_solutions.append(solutions[i])
            non_dominated_objectives.append(objectives[i])

    return non_dominated_solutions, non_dominated_objectives

def optimize_single_solution(centers, radii):
    """Optimize one candidate layout."""
    n = len(centers)
    # Flatten center coordinates and radii into one vector.
    x0 = []
    for i in range(n):
        x0.extend(centers[i])
        x0.append(radii[i])

    def objective(x):
        total_radius = 0
        for i in range(n):
            total_radius -= x[3*i + 2]  # Minimize the negative radius sum.
        return total_radius

    def constraint_boundary(x):
        constraints = []
        for i in range(n):
            cx = x[3*i]
            cy = x[3*i + 1]
            r = x[3*i + 2]
            # Boundary constraints.
            constraints.append(cx - r)  # cx >= r
            constraints.append(1 - cx - r)  # cx + r <= 1
            constraints.append(cy - r)  # cy >= r
            constraints.append(1 - cy - r)  # cy + r <= 1
        return constraints

    def constraint_overlap(x):
        constraints = []
        for i in range(n):
            for j in range(i + 1, n):
                cx1, cy1 = x[3*i], x[3*i + 1]
                r1 = x[3*i + 2]
                cx2, cy2 = x[3*j], x[3*j + 1]
                r2 = x[3*j + 2]
                dist = math.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                constraints.append(dist - (r1 + r2))  # dist >= r1 + r2
        return constraints

    # Combine the constraints.
    def combined_constraints(x):
        return constraint_boundary(x) + constraint_overlap(x)

    # Set the constraints.
    cons = {'type': 'ineq', 'fun': combined_constraints}

    # Set the variable bounds.
    bounds = []
    for i in range(n):
        bounds.extend([(0, 1), (0, 1), (0.01, 0.2)])  # x, y, r

    # Run the optimization.
    result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 500})

    if result.success:
        optimized_x = result.x
        new_centers = []
        new_radii = []
        for i in range(n):
            new_centers.append([optimized_x[3*i], optimized_x[3*i + 1]])
            new_radii.append(optimized_x[3*i + 2])
        return new_centers, new_radii, -result.fun
    else:
        # Return the original candidate if optimization fails.
        total_radius = sum(radii)
        return centers, radii, total_radius

def adaptive_symmetry_breaking(centers, radii):
    """Perturb centers when their centroid is close to the container center."""
    n = len(centers)
    # Check whether the center of mass is near the container center.
    center_of_mass_x = sum(c[0] for c in centers) / n
    center_of_mass_y = sum(c[1] for c in centers) / n

    # Add perturbations when the centroid passes the implemented proximity test.
    if abs(center_of_mass_x - 0.5) < 0.05 and abs(center_of_mass_y - 0.5) < 0.05:
        # Perturb selected circles.
        for i in range(0, n, 3):  # Perturb every third circle.
            centers[i][0] += random.uniform(-0.02, 0.02)
            centers[i][1] += random.uniform(-0.02, 0.02)
            # Keep the perturbed circle within the boundaries.
            centers[i][0] = max(radii[i], min(1 - radii[i], centers[i][0]))
            centers[i][1] = max(radii[i], min(1 - radii[i], centers[i][1]))

    return centers

def construct_packing():
    """Construct a packing using the configured initialization and search stages."""
    n_circles = 21
    max_attempts = 7
    best_solution = None
    best_score = 0

    # Maintain the set of Pareto-front solutions.
    pareto_solutions = []
    pareto_scores = []

    for attempt in range(max_attempts):
        # Initialize with the boundary-prioritized hexagonal layout.
        centers, radii = hexagonal_grid_initialization(n_circles)

        # Apply the distance-based radius and position adjustment.
        centers = compute_voronoi_based_adjustment(centers, radii)

        # Apply the symmetry-breaking perturbation.
        centers = adaptive_symmetry_breaking(centers, radii)

        # Optimize the current candidate.
        opt_centers, opt_radii, score = optimize_single_solution(centers, radii)

        # Add the candidate to the Pareto set.
        pareto_solutions.append((opt_centers, opt_radii))
        pareto_scores.append(score)

        # Update the best solution if the current candidate improves it.
        if score > best_score:
            best_score = score
            best_solution = (opt_centers, opt_radii)

    # Select the final candidate from the Pareto front.
    if pareto_solutions:
        pareto_front_sols, pareto_front_scores = pareto_front_selection(pareto_solutions, pareto_scores)
        if pareto_front_scores:
            max_idx = np.argmax(pareto_front_scores)
            best_solution = pareto_front_sols[max_idx]
            best_score = pareto_front_scores[max_idx]

    # Check whether the selected solution satisfies the constraints.
    if best_solution:
        centers, radii = best_solution
        # Run final validation and refinement.
        if not validate_packing(centers, radii):
            # Attempt a refinement if the constraints are not satisfied.
            for i in range(len(centers)):
                cx, cy = centers[i]
                r = radii[i]
                # Keep values within the bounds.
                centers[i][0] = max(r, min(1 - r, cx))
                centers[i][1] = max(r, min(1 - r, cy))

        # Compute the final radius sum.
        final_sum_radii = sum(radii)
        return centers, radii, final_sum_radii

    # Return a basic layout if all attempts fail.
    centers, radii = hexagonal_grid_initialization(n_circles)
    final_sum_radii = sum(radii)
    return centers, radii, final_sum_radii

def run_packing():
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii, 1.0
