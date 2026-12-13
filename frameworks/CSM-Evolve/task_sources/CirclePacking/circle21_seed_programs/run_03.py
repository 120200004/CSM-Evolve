# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize
import random
import math

def validate_packing(centers, radii):
    """Check whether the circles satisfy the packing constraints."""
    n = len(centers)

    # Check boundary constraints.
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]
        if cx - r < 0 or cx + r > 1 or cy - r < 0 or cy + r > 1:
            return False

    # Check for overlaps between circles.
    for i in range(n):
        for j in range(i + 1, n):
            dist_sq = (centers[i][0] - centers[j][0])**2 + (centers[i][1] - centers[j][1])**2
            min_dist_sq = (radii[i] + radii[j])**2
            if dist_sq < min_dist_sq:
                return False

    return True

def geometric_projection(centers, radii):
    """Repair constraint violations using geometric projection."""
    n = len(centers)
    centers = np.array(centers)
    radii = np.array(radii)

    # Repair boundary violations.
    for i in range(n):
        cx, cy = centers[i]
        r = radii[i]

        # Keep each center within the container.
        centers[i][0] = max(r, min(1 - r, cx))
        centers[i][1] = max(r, min(1 - r, cy))

    # Repair overlaps iteratively.
    for _ in range(30):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i][0] - centers[j][0]
                dy = centers[i][1] - centers[j][1]
                dist = math.sqrt(dx*dx + dy*dy)

                min_dist = radii[i] + radii[j]
                if dist < min_dist and dist > 0:
                    # Separate the two circles.
                    overlap = min_dist - dist
                    move_x = (dx / dist) * (overlap / 2)
                    move_y = (dy / dist) * (overlap / 2)

                    centers[i][0] += move_x
                    centers[i][1] += move_y
                    centers[j][0] -= move_x
                    centers[j][1] -= move_y

                    # Recheck the boundary constraints.
                    centers[i][0] = max(radii[i], min(1 - radii[i], centers[i][0]))
                    centers[i][1] = max(radii[i], min(1 - radii[i], centers[i][1]))
                    centers[j][0] = max(radii[j], min(1 - radii[j], centers[j][0]))
                    centers[j][1] = max(radii[j], min(1 - radii[j], centers[j][1]))

                    moved = True

        if not moved:
            break

    return centers.tolist(), radii.tolist()

def hexagonal_grid_initialization(n_circles):
    """Initialize the layout on a hexagonal grid."""
    n = int(math.sqrt(n_circles))
    if n * n < n_circles:
        n += 1

    # Compute the hexagonal-grid spacing.
    spacing = 1.0 / max(n, 1)
    radius = spacing * 0.4  # Initial radius.

    centers = []
    radii = []

    row = 0
    count = 0
    while count < n_circles:
        y = spacing/2 + row * spacing * math.sqrt(3)/2
        if row % 2 == 0:
            start_x = spacing/2
        else:
            start_x = spacing
        x = start_x

        while x <= 1.0 - spacing/2 and count < n_circles:
            centers.append([x, y])
            radii.append(radius)
            x += spacing
            count += 1
        row += 1

    # Add circles if the grid does not provide enough positions.
    while len(centers) < n_circles:
        # Add circles at random positions.
        centers.append([random.random(), random.random()])
        radii.append(spacing * 0.2)

    return centers[:n_circles], radii[:n_circles]

def simulated_annealing_optimize(centers, radii, max_iter=2000):
    """Optimize the layout using simulated annealing."""
    n = len(centers)
    centers = [list(c) for c in centers]
    radii = list(radii)

    current_centers = [list(c) for c in centers]
    current_radii = list(radii)

    # Evaluate the initial layout.
    current_sum = sum(current_radii)

    # Set the annealing parameters.
    T = 0.05  # Initial temperature.
    T_min = 0.001  # Final temperature.
    alpha = 0.995  # Cooling factor.

    for iteration in range(max_iter):
        # Randomly choose a circle to perturb.
        idx = random.randint(0, n - 1)

        # Create a candidate layout.
        new_centers = [list(c) for c in current_centers]
        new_radii = list(current_radii)

        # Perturb the circle center at random.
        perturbation = T * random.uniform(-1, 1)
        new_centers[idx][0] = max(new_radii[idx],
                                 min(1 - new_radii[idx],
                                     current_centers[idx][0] + perturbation))

        perturbation = T * random.uniform(-1, 1)
        new_centers[idx][1] = max(new_radii[idx],
                                 min(1 - new_radii[idx],
                                     current_centers[idx][1] + perturbation))

        # Randomly attempt to increase the radius.
        if random.random() < 0.3:  # Attempt a radius increase with probability 0.3.
            new_radii[idx] = min(0.25, current_radii[idx] + T * 0.1)

        # Repair constraint violations.
        fixed_centers, fixed_radii = geometric_projection(new_centers, new_radii)

        # Compute the objective value of the candidate.
        new_sum = sum(fixed_radii)

        # Apply the acceptance criterion.
        delta = new_sum - current_sum
        if delta > 0 or random.random() < math.exp(delta / T):
            current_centers = fixed_centers
            current_radii = fixed_radii
            current_sum = new_sum

        # Reduce the temperature.
        T *= alpha
        if T < T_min:
            break

    return current_centers, current_radii

def slsqp_optimize(centers, radii):
    """Optimize the layout using SLSQP."""
    n = len(centers)

    # Build the optimization vector: [x1, y1, r1, x2, y2, r2, ...].
    x0 = []
    for i in range(n):
        x0.extend([centers[i][0], centers[i][1], radii[i]])

    def objective(x):
        # Maximize the sum of radii by minimizing its negative.
        return -sum(x[2::3])  # Every third element is a radius.

    def constraint_boundary_lower_x(x):
        # Enforce center_x - radius >= 0.
        result = []
        for i in range(n):
            result.append(x[3*i] - x[3*i+2])  # x_i - r_i >= 0
        return np.array(result)

    def constraint_boundary_upper_x(x):
        # Enforce 1 - (center_x + radius) >= 0.
        result = []
        for i in range(n):
            result.append(1 - (x[3*i] + x[3*i+2]))  # 1 - (x_i + r_i) >= 0
        return np.array(result)

    def constraint_boundary_lower_y(x):
        # Enforce center_y - radius >= 0.
        result = []
        for i in range(n):
            result.append(x[3*i+1] - x[3*i+2])  # y_i - r_i >= 0
        return np.array(result)

    def constraint_boundary_upper_y(x):
        # Enforce 1 - (center_y + radius) >= 0.
        result = []
        for i in range(n):
            result.append(1 - (x[3*i+1] + x[3*i+2]))  # 1 - (y_i + r_i) >= 0
        return np.array(result)

    def constraint_no_overlap(x):
        # Enforce non-overlap between circles.
        result = []
        for i in range(n):
            for j in range(i + 1, n):
                xi, yi, ri = x[3*i], x[3*i+1], x[3*i+2]
                xj, yj, rj = x[3*j], x[3*j+1], x[3*j+2]

                dist_sq = (xi - xj)**2 + (yi - yj)**2
                min_dist_sq = (ri + rj)**2

                # dist^2 >= (ri + rj)^2 => dist^2 - (ri + rj)^2 >= 0
                result.append(dist_sq - min_dist_sq)
        return np.array(result)

    # Define constraints.
    constraints = [
        {'type': 'ineq', 'fun': constraint_boundary_lower_x},
        {'type': 'ineq', 'fun': constraint_boundary_upper_x},
        {'type': 'ineq', 'fun': constraint_boundary_lower_y},
        {'type': 'ineq', 'fun': constraint_boundary_upper_y},
        {'type': 'ineq', 'fun': constraint_no_overlap}
    ]

    # Variable bounds.
    bounds = [(0, 1) if i % 3 != 2 else (0.001, 0.25) for i in range(3*n)]

    # Run the optimization.
    result = minimize(objective, x0, method='SLSQP',
                      constraints=constraints, bounds=bounds,
                      options={'maxiter': 2000, 'ftol': 1e-9})

    if result.success:
        x_opt = result.x
        opt_centers = [[x_opt[3*i], x_opt[3*i+1]] for i in range(n)]
        opt_radii = [x_opt[3*i+2] for i in range(n)]
        return opt_centers, opt_radii
    else:
        # Return the original layout if optimization fails.
        return centers, radii

def construct_packing():
    """Construct a circle-packing layout."""
    n_circles = 21
    max_attempts = 24
    no_improvement_threshold = 10

    best_centers = None
    best_radii = None
    best_sum = -float('inf')
    no_improvement_count = 0

    for attempt in range(max_attempts):
        # Initialize the layout on a hexagonal grid.
        centers, radii = hexagonal_grid_initialization(n_circles)

        # Repair initial constraint violations by geometric projection.
        centers, radii = geometric_projection(centers, radii)

        # Optimize with simulated annealing.
        sa_centers, sa_radii = simulated_annealing_optimize(centers, radii, max_iter=1400)

        # Optimize with SLSQP.
        opt_centers, opt_radii = slsqp_optimize(sa_centers, sa_radii)

        # Apply final projection repair.
        final_centers, final_radii = geometric_projection(opt_centers, opt_radii)

        # Compute the objective value.
        current_sum = sum(final_radii)

        # Update the best solution.
        if current_sum > best_sum:
            best_sum = current_sum
            best_centers = final_centers[:]
            best_radii = final_radii[:]
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Check whether early termination applies.
        if no_improvement_count >= no_improvement_threshold:
            break

    return best_centers, best_radii, best_sum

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
