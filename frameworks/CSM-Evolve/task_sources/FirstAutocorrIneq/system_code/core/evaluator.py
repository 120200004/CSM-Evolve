"""Evaluator for First Autocorrelation Inequality problem.
Minimize C₁ = 2n * max(b) / (sum(a))², where b = a * a (autoconvolution).
Benchmark: C₁ < 1.50313  (i.e., 1/C₁ > 0.6653)
"""

import json
from typing import List

import numpy as np
import time
import os
import subprocess
import tempfile
import sys
import traceback

from algorithm_library.algorithm_library import logger

BENCHMARK_C1 = 1.50313  # current best known upper bound

def evaluate(program_path: str):
    """
    Evaluate a program that implements search_for_best_sequence() returning a list of floats.
    Returns a dict with:
        - c1: the autocorrelation constant C₁ (minimize this)
        - inv_c1: 1/C₁ (maximize this)
        - benchmark_ratio: BENCHMARK_C1 / C₁ (>1 means beating benchmark)
        - validity: 1.0 if C₁ is finite and reasonable, else 0.0
        - eval_time: evaluation time in seconds
    """
    start_time = time.time()

    runner_code = f"""
import sys
import json
import numpy as np
import traceback

sys.path.insert(0, {os.path.dirname(program_path)!r})

def evaluate_sequence(sequence):
    # basic validation
    if not isinstance(sequence, list):
        raise ValueError("Sequence must be a list")
    if len(sequence) == 0:
        raise ValueError("Empty sequence")
    for x in sequence:
        if not isinstance(x, (int, float)) or np.isnan(x) or np.isinf(x):
            raise ValueError("Invalid value in sequence")
    # clip to [0, 1000] for safety
    seq = [max(0.0, min(1000.0, float(x))) for x in sequence]
    seq_arr = np.array(seq, dtype=np.float64)
    n = len(seq_arr)
    # use FFT for fast convolution
    from scipy.signal import fftconvolve
    b = fftconvolve(seq_arr, seq_arr, mode="full")
    max_b = float(np.max(b))
    sum_a = float(np.sum(seq_arr))
    if sum_a < 0.01:
        raise ValueError(f"Sum too small: {{sum_a}}")
    c1 = 2.0 * n * max_b / (sum_a * sum_a)
    return c1

try:
    spec = __import__('importlib.util').util.spec_from_file_location("program", {program_path!r})
    program = __import__('importlib.util').util.module_from_spec(spec)
    spec.loader.exec_module(program)

    sequence = program.search_for_best_sequence()
    c1 = evaluate_sequence(sequence)
    inv_c1 = 1.0 / c1
    benchmark_ratio = {BENCHMARK_C1} / c1
    validity = 1.0 if c1 < 1e6 else 0.0

    print(json.dumps({{
        'c1': c1,
        'inv_c1': inv_c1,
        'benchmark_ratio': benchmark_ratio,
        'validity': validity,
        'sequence_length': len(sequence),
        'sequence': [max(0.0, min(1000.0, float(x))) for x in sequence]
    }}))
except Exception as e:
    print(f"ERROR: {{traceback.format_exc()}}", file=sys.stderr)
    sys.exit(1)
"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8',
                                     dir=os.path.dirname(os.path.abspath(program_path))) as f:
        f.write(runner_code)
        runner_path = f.name

    try:
        completed = subprocess.run(
            [sys.executable, '-B', runner_path],
            capture_output=True,
            text=True,
            timeout=600,
            encoding='utf-8',
            errors='ignore'
        )

        if completed.returncode != 0 or completed.stderr.startswith("ERROR:"):
            logger.warning("Subprocess execution failed: %s",
                           completed.stderr[:500].encode("ascii", "backslashreplace").decode("ascii"))
            return {
                "c1": 1e6,
                "inv_c1": 0.0,
                "benchmark_ratio": 0.0,
                "validity": 0.0,
                "eval_time": time.time() - start_time,
                "error_type": "execution_error",
                "error_detail": completed.stderr[:500] if completed.stderr else "Unknown error",
            }

        output = completed.stdout.strip()
        if not output:
            print("Subprocess output is empty")
            return {
                "c1": 1e6,
                "inv_c1": 0.0,
                "benchmark_ratio": 0.0,
                "validity": 0.0,
                "eval_time": time.time() - start_time,
                "error_type": "empty_output"
            }

        try:
            result = json.loads(output)
        except json.JSONDecodeError as e:
            logger.warning("JSON parsing failed: %s; raw output: %s", e,
                           output[:500].encode("ascii", "backslashreplace").decode("ascii"))
            return {
                "c1": 1e6,
                "inv_c1": 0.0,
                "benchmark_ratio": 0.0,
                "validity": 0.0,
                "eval_time": time.time() - start_time,
                "error_type": "json_parse_error",
                "error_detail": str(e)
            }

        eval_time = time.time() - start_time
        result['eval_time'] = eval_time
        print(f"Evaluation complete: C1={result['c1']:.10f}, 1/C1={result['inv_c1']:.10f}, ratio={result['benchmark_ratio']:.4f}, time={eval_time:.2f}s")
        return result

    except subprocess.TimeoutExpired:
        print("Subprocess timeout (>600 seconds)")
        return {
            "c1": 1e6,
            "inv_c1": 0.0,
            "benchmark_ratio": 0.0,
            "validity": 0.0,
            "eval_time": time.time() - start_time,
            "error_type": "timeout",
        }
    except Exception as e:
        logger.warning("Evaluation exception: %s",
                       traceback.format_exc().encode("ascii", "backslashreplace").decode("ascii"))
        return {
            "c1": 1e6,
            "inv_c1": 0.0,
            "benchmark_ratio": 0.0,
            "validity": 0.0,
            "eval_time": time.time() - start_time,
            "error_type": "exception",
            "error_detail": str(e),
        }
    finally:
        if os.path.exists(runner_path):
            os.unlink(runner_path)


def compute_c1_from_sequence(sequence: List[float]) -> float:
        """
        Compute C1 directly from a sequence without executing the full algorithm.
        """
        if not sequence:
            return float('inf')

        try:
            import numpy as np
            from scipy.signal import fftconvolve

            n = len(sequence)
            total_sum = sum(sequence)
            if total_sum < 1e-10:
                return float('inf')

            arr = np.array(sequence, dtype=np.float64)
            autoconv = fftconvolve(arr, arr, mode='full')
            max_conv = np.max(autoconv)
            c1 = (2 * n * max_conv) / (total_sum ** 2)
            return float(c1)
        except Exception as e:
            logger.error(f"Failed to compute C1 from the sequence: {e}")
            return float('inf')
