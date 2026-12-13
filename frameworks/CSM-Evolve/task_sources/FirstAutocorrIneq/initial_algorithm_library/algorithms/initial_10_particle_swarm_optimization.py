import random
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


class Particle:
    def __init__(self, n: int):
        self.position = [random.uniform(0, 1000) for _ in range(n)]
        total = sum(self.position)
        if total > 0:
            self.position = [x * 1000 / total for x in self.position]
        self.velocity = [random.uniform(-100, 100) for _ in range(n)]
        self.best_position = self.position[:]
        self.best_inv = compute_autocorrelation_constant(self.position)[1]


def search_for_best_sequence() -> List[float]:
    random.seed(42)
    np.random.seed(42)
    n = 100
    particles = [Particle(n) for _ in range(30)]
    w, c1, c2 = 0.7, 1.5, 1.5
    global_best_position = None
    global_best_inv = 0.0
    for particle in particles:
        if particle.best_inv > global_best_inv:
            global_best_inv = particle.best_inv
            global_best_position = particle.position[:]
    for _ in range(300):
        for particle in particles:
            for d in range(n):
                r1, r2 = random.random(), random.random()
                particle.velocity[d] = (w * particle.velocity[d]
                                        + c1 * r1 * (particle.best_position[d] - particle.position[d])
                                        + c2 * r2 * (global_best_position[d] - particle.position[d]))
                particle.position[d] = max(0, min(1000, particle.position[d] + particle.velocity[d]))
            total = sum(particle.position)
            if total > 0:
                particle.position = [x * 1000 / total for x in particle.position]
            inv = compute_autocorrelation_constant(particle.position)[1]
            if inv > particle.best_inv:
                particle.best_inv = inv
                particle.best_position = particle.position[:]
                if inv > global_best_inv:
                    global_best_inv = inv
                    global_best_position = particle.position[:]
        w *= 0.99
    if global_best_position is None:
        global_best_position = [1000.0] * n
    if sum(global_best_position) < 0.01:
        global_best_position[0] = 1.0
    return global_best_position
