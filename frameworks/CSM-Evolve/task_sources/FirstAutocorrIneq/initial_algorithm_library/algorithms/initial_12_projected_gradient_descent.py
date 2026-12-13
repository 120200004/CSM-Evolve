from typing import List, Tuple

import numpy as np
from scipy.signal import fftconvolve


def compute_autocorrelation_constant(sequence: List[float]) -> Tuple[float, float]:
    if not sequence:
        return float("inf"), 0.0
    n = len(sequence)
    total_sum = sum(sequence)
    if total_sum < 1e-10:
        return float("inf"), 0.0
    autoconv = fftconvolve(np.array(sequence), np.array(sequence), mode="full")
    c1 = 2 * n * np.max(autoconv) / (total_sum ** 2)
    return c1, 1.0 / c1 if c1 > 0 else 0.0


def compute_gradient(seq: List[float]) -> List[float]:
    n = len(seq)
    seq_arr = np.array(seq)
    sum_a = np.sum(seq_arr)
    if sum_a < 1e-10:
        return [0.0] * n
    autoconv = fftconvolve(seq_arr, seq_arr, mode="full")
    max_conv = np.max(autoconv)
    max_idx = np.argmax(autoconv)
    indices = max_idx - np.arange(n)
    grad_conv = np.zeros(n)
    valid = (indices >= 0) & (indices < n)
    grad_conv[valid] = 2 * seq_arr[indices[valid]]
    grad = (2 * n / sum_a ** 2) * grad_conv - 4 * n * max_conv / sum_a ** 3
    return (-grad).tolist()


def project(seq: List[float]) -> List[float]:
    seq = [max(0, x) for x in seq]
    total = sum(seq)
    return [x * 1000 / total for x in seq] if total > 0 else seq


def generate_initial(n: int) -> List[float]:
    return [1000.0 / n] * n


def search_for_best_sequence() -> List[float]:
    n = 100
    current = generate_initial(n)
    current_inv = compute_autocorrelation_constant(current)[1]
    learning_rate = 0.01
    for iteration in range(500):
        grad = compute_gradient(current)
        candidate = project((np.asarray(current) + learning_rate * np.asarray(grad)).tolist())
        inv = compute_autocorrelation_constant(candidate)[1]
        if inv > current_inv:
            current = candidate
            current_inv = inv
        else:
            learning_rate *= 0.95
        if iteration % 50 == 0:
            learning_rate = max(0.0001, learning_rate)
    if sum(current) < 0.01:
        current[0] = 1.0
    return current
