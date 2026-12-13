"""SecondAutocorrIneq evaluator: original zero-boundary C2 integral."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.signal import fftconvolve

BENCHMARK_C2 = 0.962


def verify_c2_solution(f_values):
    if not isinstance(f_values, (list, np.ndarray)):
        raise ValueError("construct_function must return a list or numpy.ndarray")
    x = np.asarray(f_values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite one-dimensional sequence")
    if np.any(x < -1e-6):
        raise ValueError("Function must be nonnegative")
    x = np.maximum(x, 0.0)
    g = fftconvolve(x, x, mode="full")
    norm_1 = float(np.abs(g).sum() / (g.size + 1))
    norm_inf = float(np.abs(g).max())
    denominator = norm_1 * norm_inf
    if denominator < 1e-12:
        raise ValueError("Norm product too close to zero")
    integral = (g[0]**2 + g[-1]**2 +
                np.sum(g[:-1]**2 + g[:-1]*g[1:] + g[1:]**2)) / (3.0 * (g.size + 1))
    c2 = float(integral / denominator)
    return {"c2": c2, "validity": float(np.isfinite(c2) and c2 > 0),
            "sequence": x.tolist()}


def compute_c2_from_sequence(sequence):
    return verify_c2_solution(sequence)["c2"]


def evaluate(program_path):
    started = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), str(Path(program_path).resolve())],
            capture_output=True, text=True, timeout=600, encoding="utf-8",
            errors="replace", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        payload = json.loads(result.stdout.strip().splitlines()[-1]) if result.stdout.strip() else {}
        if result.returncode or not payload.get("validity"):
            raise ValueError(payload.get("error_detail") or result.stderr[-1000:] or "Invalid candidate")
        payload["eval_time"] = time.time() - started
        payload["benchmark_ratio"] = payload["c2"] / BENCHMARK_C2
        return payload
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"c2": 0.0, "validity": 0.0, "sequence": None,
                "eval_time": time.time() - started, "error_type": type(exc).__name__,
                "error_detail": str(exc)}


if __name__ == "__main__":
    try:
        path = Path(sys.argv[1])
        spec = importlib.util.spec_from_file_location("candidate", path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)
        print(json.dumps(verify_c2_solution(program.construct_function())))
    except Exception as exc:
        print(json.dumps({"validity": 0.0, "error_detail": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
