import random
import numpy as np
from scipy.signal import fftconvolve


def _score(x):
    x = np.asarray(x, dtype=float)
    return 2 * len(x) * fftconvolve(x, x).max() / max(x.sum() ** 2, 1e-12)


def search_for_best_sequence():
    random.seed(414)
    np.random.seed(414)
    n, size = 100, 24
    pop = []
    for i in range(size):
        x = np.random.gamma(1.4 if i % 2 else 2.2, 1.0, n)
        x *= 1000 / x.sum()
        pop.append(x)
    scores = np.array([_score(x) for x in pop])
    for generation in range(90):
        order = np.argsort(scores)
        elites = [pop[i].copy() for i in order[:6]]
        children = elites[:]
        sigma = 0.06 * (1 - generation / 110) + 0.008
        while len(children) < size:
            a, b = random.sample(elites, 2)
            mix = random.random()
            child = np.maximum(0.0, mix * a + (1 - mix) * b)
            child *= np.exp(np.random.normal(0, sigma, n))
            child *= 1000 / child.sum()
            children.append(child)
        pop = children
        scores = np.array([_score(x) for x in pop])
    return pop[int(np.argmin(scores))].tolist()
