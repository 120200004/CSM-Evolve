# 算法名称: Dynamic Convex Spectral Evolution
# EVOLVE-BLOCK-START

import numpy as np
import random
import math
from scipy.signal import fftconvolve
from scipy.optimize import minimize, linprog
from typing import List

def compute_c1(sequence):
    if len(sequence) < 1:
        return 1e6
    seq_arr = np.array(sequence, dtype=np.float64)
    n = len(seq_arr)
    b = fftconvolve(seq_arr, seq_arr, mode='full')
    max_b = np.max(b)
    sum_a = np.sum(seq_arr)
    if sum_a < 1e-10:
        return 1e6
    c1 = 2.0 * n * max_b / (sum_a * sum_a)
    return float(c1)

def compute_inv_c1(sequence):
    c1 = compute_c1(sequence)
    return 1.0 / c1 if c1 > 0 else 0.0

def is_valid_sequence(sequence):
    if not isinstance(sequence, list):
        return False
    if len(sequence) == 0:
        return False
    for x in sequence:
        if not isinstance(x, (int, float)) or np.isnan(x) or np.isinf(x) or x < 0:
            return False
    return True

class DynamicConvexSpectralEvolution:
    def __init__(self, max_evals=10000, target_c1=1.5031):
        self.max_evals = max_evals
        self.target_c1 = target_c1
        self.eval_count = 0

    def exponential_oscillatory_init(self, n, lambda_param=0.1, num_freqs=3):
        sequence = []
        for i in range(n):
            base_val = math.exp(-lambda_param * i)
            oscillation = 1.0
            for j in range(num_freqs):
                omega = 0.1 + 0.5 * j
                phi = random.uniform(0, 2 * math.pi)
                oscillation += 0.1 * math.sin(omega * i + phi)
            val = base_val * oscillation
            sequence.append(max(val, 0.01))
        return sequence

    def solve_local_convex_relaxation(self, sequence, peak_idx):
        n = len(sequence)
        seq_array = np.array(sequence, dtype=np.float64)
        A_eq = np.ones((1, n))
        b_eq = [np.sum(seq_array)]
        c_obj = np.zeros(n)
        for i in range(n):
            if peak_idx - i >= 0 and peak_idx - i < n:
                c_obj[i] = -seq_array[peak_idx - i]
        bounds = [(0.01, None) for _ in range(n)]
        try:
            res = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
            if res.success:
                return res.x.tolist()
        except:
            pass
        return sequence

    def dynamic_dimension_mutation(self, sequence, prob=0.05):
        new_seq = sequence[:]
        if random.random() < prob:
            action = random.choice(['insert', 'delete'])
            if action == 'insert' and len(new_seq) > 1:
                idx = random.randint(0, len(new_seq))
                val = random.uniform(0.01, max(new_seq) if new_seq else 0.1)
                new_seq.insert(idx, val)
            elif action == 'delete' and len(new_seq) > 2:
                idx = random.randint(0, len(new_seq)-1)
                del new_seq[idx]
        return new_seq

    def adaptive_step_size(self, n):
        return 0.1 / math.sqrt(n)

    def sliding_window_improvement_rate(self, history, window_size=10):
        if len(history) < 2:
            return 0.0
        recent = history[-min(window_size, len(history)):]
        if len(recent) < 2:
            return 0.0
        improvement = abs(recent[-1] - recent[0]) / max(abs(recent[0]), 1e-8)
        return improvement

    def find_peak_index(self, sequence):
        seq_arr = np.array(sequence, dtype=np.float64)
        conv = fftconvolve(seq_arr, seq_arr, mode='full')
        return int(np.argmax(conv))

    def optimize_with_lbfgsb(self, sequence):
        def objective(x):
            self.eval_count += 1
            return -compute_inv_c1(x.tolist())
        bounds = [(0.01, None) for _ in sequence]
        result = minimize(objective,
                         np.array(sequence),
                         method='L-BFGS-B',
                         bounds=bounds,
                         options={'maxfun': min(1000, self.max_evals - self.eval_count)})
        if result.success:
            polished_seq = result.x.tolist()
            if is_valid_sequence(polished_seq):
                return polished_seq
        return sequence

    def run_optimization(self):
        best_sequence = None
        best_inv_c1 = -float('inf')
        history = []
        peak_stability_counter = 0
        prev_peak_idx = -1

        n = random.randint(10, 50)
        current_sequence = self.exponential_oscillatory_init(n)

        while self.eval_count < self.max_evals:
            inv_c1 = compute_inv_c1(current_sequence)
            history.append(inv_c1)

            if inv_c1 > best_inv_c1:
                best_inv_c1 = inv_c1
                best_sequence = current_sequence[:]

            if len(history) > 20:
                recent_improvement = self.sliding_window_improvement_rate(history, 20)
                if recent_improvement < 1e-5 and len(history) > 50:
                    polished = self.optimize_with_lbfgsb(best_sequence)
                    if compute_inv_c1(polished) > best_inv_c1 and is_valid_sequence(polished):
                        best_sequence = polished
                        best_inv_c1 = compute_inv_c1(polished)
                    break

            peak_idx = self.find_peak_index(current_sequence)
            if peak_idx == prev_peak_idx:
                peak_stability_counter += 1
            else:
                peak_stability_counter = 0
                prev_peak_idx = peak_idx

            mutated_seq = self.dynamic_dimension_mutation(current_sequence)

            lp_weight = 0.1 if peak_stability_counter > 5 else 0.3
            if random.random() < lp_weight:
                lp_seq = self.solve_local_convex_relaxation(mutated_seq, peak_idx)
            else:
                lp_seq = mutated_seq[:]

            step_size = self.adaptive_step_size(len(lp_seq))
            perturbed_seq = []
            for val in lp_seq:
                perturbation = random.gauss(0, step_size)
                new_val = max(val + perturbation, 0.01)
                perturbed_seq.append(new_val)

            if is_valid_sequence(perturbed_seq):
                new_inv_c1 = compute_inv_c1(perturbed_seq)
                self.eval_count += 1

                if new_inv_c1 > inv_c1 or random.random() < 0.1:
                    current_sequence = perturbed_seq

        return best_sequence if best_sequence and is_valid_sequence(best_sequence) else current_sequence

def search_for_best_sequence() -> List[float]:
    optimizer = DynamicConvexSpectralEvolution(max_evals=10000, target_c1=1.5031)
    result = optimizer.run_optimization()
    if not is_valid_sequence(result):
        result = [1.0, 1.0, 1.0]
    if sum(result) < 0.01:
        result = [x + 0.01 for x in result]
    return result

# EVOLVE-BLOCK-END
