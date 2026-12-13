def solve_tsp(dist_matrix):
    """
    Tabu search for the TSP.
    """
    import random
    import math

    n = len(dist_matrix)
    if n <= 1:
        return list(range(n))

    def calculate_distance(path):
        """Compute the tour length."""
        total = 0.0
        for i in range(n):
            total += dist_matrix[path[i]][path[(i + 1) % n]]
        return total

    def validate_path(path):
        """Check whether the tour is a valid permutation."""
        if len(path) != n:
            return False
        if len(set(path)) != n:
            return False
        if min(path) != 0 or max(path) != n - 1:
            return False
        return True

    # Tabu search parameters
    tabu_tenure = min(20, n * 2)  # Tabu-list tenure
    max_iterations = min(500, n * 50)
    max_no_improve = min(100, n * 10)

    # Neighborhood operators
    NEIGHBORHOOD_TYPES = ['2-opt', 'swap', 'insert']

    class TabuList:
        def __init__(self, tenure):
            self.tenure = tenure
            self.list = []

        def add(self, move):
            """Add a tabu move."""
            self.list.append(move)
            if len(self.list) > self.tenure:
                self.list.pop(0)

        def is_tabu(self, move):
            """Check whether a move is tabu."""
            return move in self.list

        def clear(self):
            """Clear the tabu list."""
            self.list.clear()

    def generate_2opt_move(path, i, j):
        """Create a 2-opt move."""
        if i > j:
            i, j = j, i
        return ('2-opt', i, j)

    def generate_swap_move(path, i, j):
        """Create a swap move."""
        return ('swap', i, j)

    def generate_insert_move(path, i, j):
        """Create an insertion move."""
        return ('insert', i, j)

    def apply_move(path, move):
        """Apply a move."""
        move_type, i, j = move

        if move_type == '2-opt':
            if j - i < 2:
                return path.copy()
            new_path = path.copy()
            new_path[i:j + 1] = reversed(new_path[i:j + 1])
            return new_path

        elif move_type == 'swap':
            new_path = path.copy()
            new_path[i], new_path[j] = new_path[j], new_path[i]
            return new_path

        elif move_type == 'insert':
            new_path = path.copy()
            city = new_path.pop(i)
            if j < i:
                new_path.insert(j, city)
            else:
                new_path.insert(j - 1 if j > i else j, city)
            return new_path

        return path.copy()

    # Initialize the current solution
    current_solution = list(range(n))
    random.shuffle(current_solution)
    current_cost = calculate_distance(current_solution)

    best_solution = current_solution.copy()
    best_cost = current_cost

    # Initialize the tabu list
    tabu_list = TabuList(tabu_tenure)

    # Initialize iteration counters
    iteration = 0
    no_improve_count = 0

    while iteration < max_iterations and no_improve_count < max_no_improve:
        # Generate candidate solutions
        candidates = []
        candidate_moves = []

        # Generate neighborhood solutions
        neighborhood_size = min(50, n * 5)

        for _ in range(neighborhood_size):
            # Randomly choose a neighborhood operator
            move_type = random.choice(NEIGHBORHOOD_TYPES)

            if move_type == '2-opt':
                i, j = sorted(random.sample(range(1, n - 1), 2))
                move = generate_2opt_move(current_solution, i, j)

            elif move_type == 'swap':
                i, j = random.sample(range(n), 2)
                move = generate_swap_move(current_solution, i, j)

            else:  # insert
                i = random.randint(0, n - 1)
                j = random.randint(0, n - 1)
                while j == i:
                    j = random.randint(0, n - 1)
                move = generate_insert_move(current_solution, i, j)

            # Generate a new solution
            new_solution = apply_move(current_solution, move)

            if validate_path(new_solution):
                new_cost = calculate_distance(new_solution)
                candidates.append((new_cost, new_solution, move))
                candidate_moves.append(move)

        if not candidates:
            iteration += 1
            continue

        # Select the best candidate
        candidates.sort(key=lambda x: x[0])

        selected = None
        for cost, solution, move in candidates:
            # Aspiration criterion: accept a tabu move that improves the best-known solution
            if cost < best_cost:
                selected = (cost, solution, move)
                break

            # Check whether the move is tabu
            if not tabu_list.is_tabu(move):
                selected = (cost, solution, move)
                break

        # If all candidates are tabu, choose the best candidate
        if selected is None:
            selected = candidates[0]

        new_cost, new_solution, selected_move = selected

        # Update the current solution
        current_solution = new_solution
        current_cost = new_cost

        # Add the selected move to the tabu list
        tabu_list.add(selected_move)

        # Update the best solution
        if new_cost < best_cost:
            best_solution = new_solution.copy()
            best_cost = new_cost
            no_improve_count = 0
        else:
            no_improve_count += 1

        # Adapt the tabu-list tenure
        if iteration % 20 == 0 and iteration > 0:
            if no_improve_count > max_no_improve // 2:
                # Clear the tabu list after an extended period without improvement
                tabu_list.clear()
            elif random.random() < 0.1:
                # Randomly adjust the tabu-list tenure
                tabu_list.tenure = min(max(5, tabu_list.tenure + random.randint(-2, 2)), n * 3)

        iteration += 1

    # Validate the final tour
    if not validate_path(best_solution):
        best_solution = list(range(n))
        random.shuffle(best_solution)

    return best_solution
