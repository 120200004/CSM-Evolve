"""Evaluator for MinimizeMaxMinDist problem: place 14 points in [0,1]^3,
minimize (d_max / d_min)^2.
"""

import json
import numpy as np
import time
import os
import subprocess
import tempfile
import sys
import traceback
import contextlib
import io
import math

NUM_POINTS = 14
DIMENSION = 3
# Benchmark: combined_score = 4.165849767
# min_max_ratio = 1 / sqrt(combined_score) ≈ 0.4898
BENCHMARK_RATIO = 1.0 / math.sqrt(4.165849767)

def evaluate(program_path: str):
    """
    Evaluate a point distribution program (single run).
    The program must implement run_packing() returning a numpy array of shape (14, 3).
    Returns a dict with combined_score = (d_max / d_min)^2; lower is better.
    """
    start_time = time.time()

    runner_code = f"""
import sys
import json
import numpy as np
import math
import traceback
import contextlib
import io
from scipy.spatial.distance import pdist

sys.path.insert(0, {os.path.dirname(program_path)!r})

def is_valid_points(points):
    if not isinstance(points, np.ndarray):
        return False
    if points.shape != ({NUM_POINTS}, {DIMENSION}):
        return False
    if np.any(np.isinf(points)) or np.any(np.isnan(points)):
        return False
    if np.any(points < 0) or np.any(points > 1):
        return False
    return True

try:
    spec = __import__('importlib.util').util.spec_from_file_location("program", {program_path!r})
    program = __import__('importlib.util').util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(program)
        result = program.run_packing()
    if isinstance(result, tuple) and len(result) >= 1:
        points = result[0]
    else:
        points = result

    if not is_valid_points(points):
        print("ERROR: points invalid (shape or range)", file=sys.stderr)
        sys.exit(1)

    distances = pdist(points)
    d_min = float(np.min(distances))
    d_max = float(np.max(distances))

    if d_min == 0:
        min_max_ratio = 0.0
        combined_score = 1e6
    else:
        min_max_ratio = d_min / d_max
        combined_score = (d_max / d_min) ** 2

    print(json.dumps({{
        'points': points.tolist(),
        'min_max_ratio': min_max_ratio,
        'combined_score': combined_score,
        'benchmark_ratio': min_max_ratio / {BENCHMARK_RATIO}
    }}))
except Exception as e:
    print(f"ERROR: {{traceback.format_exc()}}", file=sys.stderr)
    sys.exit(1)
"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', dir=os.path.dirname(os.path.abspath(program_path)),
                                     delete=False, encoding='utf-8') as f:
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
            print(f"Subprocess execution failed:\n{completed.stderr}")
            return {
                "min_max_ratio": 0.0,
                "combined_score": 1e6,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "error_type": "execution_error",
                "error_detail": completed.stderr[:500] if completed.stderr else "Unknown error",
            }

        output = completed.stdout.strip()
        if not output:
            print("Subprocess output is empty")
            return {
                "min_max_ratio": 0.0,
                "combined_score": 1e6,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "error_type": "empty_output"
            }

        try:
            result = json.loads(output)
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}\nRaw output: {output[:500]}")
            return {
                "min_max_ratio": 0.0,
                "combined_score": 1e6,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "error_type": "json_parse_error",
                "error_detail": str(e)
            }

        min_max_ratio = result['min_max_ratio']
        combined_score = result['combined_score']
        validity = 1.0 if combined_score < 1e5 else 0.0
        eval_time = time.time() - start_time

        print(f"Evaluation complete: min_max_ratio={min_max_ratio:.10f}, combined_score={combined_score:.10f}, time={eval_time:.2f}s")

        return {
            "min_max_ratio": float(min_max_ratio),
            "combined_score": float(combined_score),
            "validity": float(validity),
            "points": np.asarray(result['points'], dtype=float),
            "eval_time": float(eval_time),
        }

    except subprocess.TimeoutExpired:
        print("Subprocess timeout (>600 seconds)")
        return {
            "min_max_ratio": 0.0,
            "combined_score": 1e6,
            "validity": 0.0,
            "eval_time": float(time.time() - start_time),
            "error_type": "timeout",
        }
    except Exception as e:
        print(f"Evaluation exception: {traceback.format_exc()}")
        return {
            "min_max_ratio": 0.0,
            "combined_score": 1e6,
            "validity": 0.0,
            "eval_time": float(time.time() - start_time),
            "error_type": "exception",
            "error_detail": str(e),
        }
    finally:
        if os.path.exists(runner_path):
            os.unlink(runner_path)
