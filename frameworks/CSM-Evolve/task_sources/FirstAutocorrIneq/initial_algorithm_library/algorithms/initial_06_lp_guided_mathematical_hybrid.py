# 算法名称: LP-Guided Mathematical Hybrid
# EVOLVE-BLOCK-START

import numpy as np
import random
import math
from scipy.signal import fftconvolve
from scipy.optimize import linprog
from typing import List, Tuple

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def compute_autocorrelation_constant(sequence: List[float]) -> Tuple[float, float]:
    if not sequence:
        return float('inf'), 0.0
    n = len(sequence)
    total_sum = sum(sequence)
    if total_sum < 1e-10:
        return float('inf'), 0.0
    arr = np.array(sequence)
    autoconv = fftconvolve(arr, arr, mode='full')
    max_conv = np.max(autoconv)
    c1 = (2 * n * max_conv) / (total_sum ** 2)
    return c1, 1.0 / c1 if c1 > 0 else 0.0

def solve_convolution_lp(f_sequence: List[float], rhs: float):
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
    a_ub_nonneg = -np.eye(n)
    b_ub_nonneg = np.zeros(n)
    a_ub = np.vstack([a_ub, a_ub_nonneg])
    b_ub = np.hstack([b_ub, b_ub_nonneg])
    for method in ['highs', 'interior-point', 'simplex']:
        try:
            result = linprog(c, A_ub=a_ub, b_ub=b_ub, method=method,
                             options={'disp': False, 'presolve': True, 'maxiter': 1000, 'tol': 1e-8})
            if result.success and np.all(result.x >= -1e-6) and np.sum(result.x) > 1e-6:
                return result.x
        except Exception:
            continue
    return None

def get_good_direction_to_move_into(sequence: List[float]):
    n = len(sequence)
    if n == 0:
        return None
    sum_seq = np.sum(sequence)
    if sum_seq < 0.01:
        return None
    norm_seq = [x * np.sqrt(2 * n) / sum_seq for x in sequence]
    conv = np.convolve(norm_seq, norm_seq)
    rhs = np.max(conv)
    g = solve_convolution_lp(norm_seq, rhs)
    if g is None:
        return None
    sum_g = np.sum(g)
    if sum_g < 0.01:
        return None
    norm_g = [x * np.sqrt(2 * n) / sum_g for x in g]
    t = 0.05
    new_seq = [(1 - t) * x + t * y for x, y in zip(sequence, norm_g)]
    new_seq = [max(0.0, x) for x in new_seq]
    return new_seq

def generate_highly_optimized_pattern(n: int) -> List[float]:
    seq = []
    for i in range(n):
        if i < n // 3:
            val = 1000 * (0.9 + 0.1 * math.sin(12 * math.pi * i / (n/3)))
        elif i < 2 * n // 3:
            t = (i - n//3) / (n//3)
            base = math.exp(-1.8 * t)
            osc = 0.15 * math.sin(10 * math.pi * t) + 0.1 * math.cos(12 * math.pi * t)
            if abs(i - n//2) < n//10:
                osc += 0.2 * math.sin(20 * math.pi * (i - n//2) / (n//10))
            val = 1000 * (base + 0.2 * osc)
        else:
            t = (i - 2*n//3) / (n//3)
            val = 1000 * math.exp(-2.5 * t) * (0.15 + 0.1 * math.sin(6 * math.pi * t))
        seq.append(max(0.0, val))
    total = sum(seq)
    if total > 0:
        seq = [x * 1000 / total for x in seq]
    smoothed = seq[:]
    for i in range(1, len(seq)-1):
        smoothed[i] = 0.25 * seq[i-1] + 0.5 * seq[i] + 0.25 * seq[i+1]
    total_s = sum(smoothed)
    if total_s > 0:
        smoothed = [x * 1000 / total_s for x in smoothed]
    return smoothed

def advanced_local_search(initial: List[float], max_iter: int = 2000) -> List[float]:
    current = initial[:]
    current_score = compute_autocorrelation_constant(current)[1]
    last_improvement = 0
    for it in range(max_iter):
        neighbor = current[:]
        op = random.choice(['small', 'moderate', 'scale', 'noise'])
        if op == 'small':
            for _ in range(min(8, len(neighbor)//4)):
                idx = random.randint(0, len(neighbor)-1)
                neighbor[idx] = max(0.0, neighbor[idx] + random.gauss(0, 15))
        elif op == 'moderate':
            for _ in range(min(4, len(neighbor)//6)):
                idx = random.randint(0, len(neighbor)-1)
                neighbor[idx] = max(0.0, neighbor[idx] + random.gauss(0, 50))
        elif op == 'scale':
            s = random.uniform(0.95, 1.05)
            neighbor = [max(0.0, x * s) for x in neighbor]
        else:
            for i in range(len(neighbor)):
                neighbor[i] = max(0.0, neighbor[i] + random.gauss(0, 20))
        score = compute_autocorrelation_constant(neighbor)[1]
        if score > current_score:
            current = neighbor
            current_score = score
            last_improvement = it
        if it - last_improvement > 200:
            break
    return current

def multi_strategy_search() -> List[float]:
    n = 250
    seq = generate_highly_optimized_pattern(n)
    best_seq = seq[:]
    best_inv = compute_autocorrelation_constant(best_seq)[1]
    for _ in range(1000):
        improved = get_good_direction_to_move_into(best_seq)
        if improved:
            inv = compute_autocorrelation_constant(improved)[1]
            if inv > best_inv:
                best_seq = improved
                best_inv = inv
    best_seq = advanced_local_search(best_seq, 1500)
    return best_seq

def search_for_best_sequence() -> List[float]:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    result = multi_strategy_search()
    if sum(result) < 0.01:
        result[0] = 1.0
    return result

# EVOLVE-BLOCK-END
