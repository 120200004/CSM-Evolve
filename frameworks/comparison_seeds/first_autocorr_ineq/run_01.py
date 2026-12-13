# EVOLVE-BLOCK-START
import math
import random
from typing import List

import numpy as np
from scipy.optimize import linprog
from scipy.signal import fftconvolve


def compute_autocorrelation_constant(sequence: List[float]) -> float:
    if len(sequence) == 0:
        return 0.0
    sum_a = sum(sequence)
    if sum_a < 0.01:
        return 0.0
    conv_result = fftconvolve(np.array(sequence), np.array(sequence), mode="full")
    max_conv = np.max(conv_result)
    n = len(sequence)
    c1 = 2 * n * max_conv / (sum_a ** 2)
    return 1.0 / c1 if c1 > 0 else 0.0


def solve_convolution_lp(f_sequence, rhs):
    n = len(f_sequence)
    c = -np.ones(n)
    a_ub = []
    b_ub = []
    for k in range(2 * n - 1):
        row = np.zeros(n)
        for i in range(n):
            j = k - i
            if 0 <= j < n:
                row[j] = f_sequence[i]
        a_ub.append(row)
        b_ub.append(rhs)
    a_ub = np.vstack([a_ub, -np.eye(n)])
    b_ub = np.hstack([b_ub, np.zeros(n)])
    try:
        result = linprog(c, A_ub=a_ub, b_ub=b_ub, method="highs",
                         options={"disp": False, "presolve": True, "maxiter": 10000})
    except Exception:
        try:
            result = linprog(c, A_ub=a_ub, b_ub=b_ub, method="simplex",
                             options={"disp": False, "maxiter": 10000})
        except Exception:
            return None
    return result.x if result.success else None


def get_good_direction_to_move_into(sequence):
    n = len(sequence)
    if n == 0:
        return None
    sum_sequence = np.sum(sequence)
    if sum_sequence < 0.01:
        return None
    normalized_sequence = [x * np.sqrt(2 * n) / sum_sequence for x in sequence]
    conv_result = np.convolve(normalized_sequence, normalized_sequence)
    rhs = np.max(conv_result)
    g_fun = solve_convolution_lp(normalized_sequence, rhs)
    if g_fun is None:
        return None
    sum_g = np.sum(g_fun)
    if sum_g < 0.01:
        return None
    normalized_g_fun = [x * np.sqrt(2 * n) / sum_g for x in g_fun]
    t = 0.04
    return [(1 - t) * x + t * y for x, y in zip(sequence, normalized_g_fun)]


def generate_optimized_pattern(n: int) -> List[float]:
    sequence = []
    for i in range(n):
        if i < n // 4:
            value = 1000 * (0.95 + 0.05 * math.sin(10 * math.pi * i / (n / 4)))
        elif i < n // 2:
            t = (i - n // 4) / (n // 4)
            base = math.exp(-1.8 * t)
            oscillation = 0.1 * math.sin(12 * math.pi * t) + 0.05 * math.cos(14 * math.pi * t)
            value = 1000 * (base + 0.15 * oscillation)
        elif i < 3 * n // 4:
            t = (i - n // 2) / (n // 4)
            base = math.exp(-2.5 * t)
            oscillation = 0.08 * math.sin(8 * math.pi * t) + 0.03 * math.cos(10 * math.pi * t)
            value = 1000 * (base + 0.1 * oscillation)
        else:
            t = (i - 3 * n // 4) / (n // 4)
            value = 1000 * math.exp(-3.5 * t) * (0.1 + 0.05 * math.sin(4 * math.pi * t))
        sequence.append(max(0, value))
    smoothed_sequence = sequence.copy()
    for i in range(1, n - 1):
        smoothed_sequence[i] = 0.2 * sequence[i - 1] + 0.6 * sequence[i] + 0.2 * sequence[i + 1]
    total = sum(smoothed_sequence)
    if total > 0:
        smoothed_sequence = [x * 1000 / total for x in smoothed_sequence]
    return smoothed_sequence


def iterative_improvement_search(max_iterations: int = 1200) -> List[float]:
    n = 200
    best_sequence = generate_optimized_pattern(n)
    best_score = compute_autocorrelation_constant(best_sequence)
    for iteration in range(max_iterations):
        improved = get_good_direction_to_move_into(best_sequence)
        if improved is not None:
            score = compute_autocorrelation_constant(improved)
            if score > best_score:
                best_sequence, best_score = improved, score
        if iteration % 200 == 0 and iteration > 0:
            for pattern in (generate_optimized_pattern(n), [1000 * math.exp(-0.02 * i) for i in range(n)]):
                score = compute_autocorrelation_constant(pattern)
                if score > best_score:
                    best_sequence, best_score = pattern, score
                    break
    return best_sequence


def search_for_best_sequence() -> List[float]:
    random.seed(42)
    np.random.seed(42)
    return iterative_improvement_search(1200)
# EVOLVE-BLOCK-END
