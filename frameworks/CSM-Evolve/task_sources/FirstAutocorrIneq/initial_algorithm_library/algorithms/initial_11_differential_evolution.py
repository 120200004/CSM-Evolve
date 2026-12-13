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


def generate_initial_population(pop_size: int, n: int) -> List[List[float]]:
    population = []
    phi = (1 + np.sqrt(5)) / 2
    for i in range(pop_size):
        if i == 0:
            seq = [1000.0 * (phi ** j) / (phi ** 18) for j in range(n)]
        else:
            seq = [random.uniform(0, 1000) for _ in range(n)]
        total = sum(seq)
        if total > 0:
            seq = [x * 1000 / total for x in seq]
        population.append(seq)
    return population


def mutate_de(population: List[List[float]], idx: int, F: float) -> List[float]:
    candidates = [i for i in range(len(population)) if i != idx]
    r1, r2, r3 = random.sample(candidates, 3)
    mutant = [population[r1][j] + F * (population[r2][j] - population[r3][j])
              for j in range(len(population[0]))]
    mutant = [max(0, min(1000, x)) for x in mutant]
    total = sum(mutant)
    return [x * 1000 / total for x in mutant] if total > 0 else mutant


def crossover(mutant: List[float], target: List[float], CR: float) -> List[float]:
    trial = [mutant[j] if random.random() < CR else target[j] for j in range(len(target))]
    total = sum(trial)
    return [x * 1000 / total for x in trial] if total > 0 else trial


def search_for_best_sequence() -> List[float]:
    random.seed(42)
    np.random.seed(42)
    n, pop_size, F, CR, max_generations = 100, 50, 0.8, 0.9, 200
    population = generate_initial_population(pop_size, n)
    fitness = [compute_autocorrelation_constant(ind)[1] for ind in population]
    best_idx = int(np.argmax(fitness))
    best_seq, best_inv = population[best_idx][:], fitness[best_idx]
    for _ in range(max_generations):
        for i in range(pop_size):
            mutant = mutate_de(population, i, F)
            trial = crossover(mutant, population[i], CR)
            trial_inv = compute_autocorrelation_constant(trial)[1]
            if trial_inv > fitness[i]:
                population[i], fitness[i] = trial, trial_inv
                if trial_inv > best_inv:
                    best_seq, best_inv = trial[:], trial_inv
        F = max(0.4, F * 0.98)
    if sum(best_seq) < 0.01:
        best_seq[0] = 1.0
    return best_seq
