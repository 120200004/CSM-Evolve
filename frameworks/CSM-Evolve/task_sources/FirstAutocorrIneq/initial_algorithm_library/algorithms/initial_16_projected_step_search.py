import numpy as np
from scipy.signal import fftconvolve


def _score(x):
    total = float(np.sum(x))
    return 1e6 if total <= 1e-12 else 2 * len(x) * float(np.max(fftconvolve(x, x))) / total**2


def search_for_best_sequence():
    n = 100
    x = np.full(n, 10.0)
    step = 0.12
    for _ in range(300):
        conv = fftconvolve(x, x)
        peak = int(np.argmax(conv))
        gradient = np.zeros(n)
        for i in range(n):
            j = peak - i
            if 0 <= j < n:
                gradient[i] = 4 * n * x[j] / x.sum()**2
        trial = np.maximum(0.0, x - step * gradient * 1000)
        if trial.sum() <= 1e-12:
            step *= 0.5
            continue
        trial *= 1000 / trial.sum()
        if _score(trial) < _score(x):
            x, step = trial, min(step * 1.02, 0.3)
        else:
            step *= 0.7
    return x.tolist()
