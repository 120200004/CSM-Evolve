"""Evaluator for 21 circles in a perimeter-4 rectangle."""

import importlib.util
import json

import numpy as np
import time
import os
import signal
import subprocess
import traceback
import sys
import pickle


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    """Handle timeout signal"""
    raise TimeoutError("Function execution timed out")


def validate_packing(centers, radii, w=1.0, h=1.0):
    """
    Validate that circles don't overlap and are inside the rectangle (w x h)

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        radii: np.array of shape (n) with radius of each circle
        w: width of rectangle (default 1.0 for backward compatibility)
        h: height of rectangle (default 1.0 for backward compatibility)

    Returns:
        True if valid, False otherwise
    """
    n = centers.shape[0]

    # Check for NaN values
    if np.isnan(centers).any():
        print("NaN values detected in circle centers")
        return False

    if np.isnan(radii).any():
        print("NaN values detected in circle radii")
        return False

    negative = np.flatnonzero(radii < 0)
    if negative.size:
        print(f"Circle {negative[0]} has negative radius {radii[negative[0]]}")
        return False

    outside = ((centers[:, 0] - radii < -1e-6) |
               (centers[:, 0] + radii > w + 1e-6) |
               (centers[:, 1] - radii < -1e-6) |
               (centers[:, 1] + radii > h + 1e-6))
    if np.any(outside):
        i = int(np.flatnonzero(outside)[0])
        x, y = centers[i]
        print(f"Circle {i} at ({x:.10f}, {y:.10f}) with radius {radii[i]:.10f} is outside the rectangle (w={w:.10f}, h={h:.10f})")
        return False

    i, j = np.triu_indices(n, 1)
    distances = np.linalg.norm(centers[i] - centers[j], axis=1)
    overlaps = distances < radii[i] + radii[j] - 1e-6
    if np.any(overlaps):
        k = int(np.flatnonzero(overlaps)[0])
        print(f"Circles {i[k]} and {j[k]} overlap: dist={distances[k]:.10f}, r1+r2={radii[i[k]]+radii[j[k]]:.10f}")
        return False

    return True


def evaluate(program_path, num_circles=None, container_type=None):
    """Evaluate one 21-circle rectangle-packing run."""
    if num_circles is None:
        num_circles = int(os.environ.get("CSM_EVOLVE_CIRCLE_N", "21"))
    if num_circles != 21:
        raise ValueError("This evaluator requires 21 circles.")
    if container_type is None:
        container_type = "rectangle"
    if container_type != "rectangle":
        raise ValueError("This evaluator requires a perimeter-4 rectangle.")

    target_value = 2.3658321334167627
    start_time = time.time()
    runner_code = f"""import sys
import json
import traceback

sys.path.insert(0, {os.path.dirname(program_path)!r})
try:
    spec = __import__('importlib.util').util.spec_from_file_location("program", {program_path!r})
    program = __import__('importlib.util').util.module_from_spec(spec)
    spec.loader.exec_module(program)
    result = program.run_packing()
    if len(result) != 4:
        raise ValueError("Expected (centers, radii, sum_radii, width).")
    centers, radii, _, width = result
    height = 2.0 - float(width)
    if hasattr(centers, 'tolist'):
        centers = centers.tolist()
    if hasattr(radii, 'tolist'):
        radii = radii.tolist()
    print(json.dumps({{'centers': centers, 'radii': radii, 'width': width, 'height': height}}))
except Exception:
    print(f"ERROR: {{traceback.format_exc()}}", file=sys.stderr)
    sys.exit(1)
"""
    try:
        completed = subprocess.run(
            [sys.executable, '-B', '-c', runner_code], capture_output=True, text=True,
            timeout=600, encoding='utf-8', errors='ignore'
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr or "Candidate evaluation failed.")
        result = json.loads(completed.stdout.strip())
        centers = np.asarray(result['centers'], dtype=float)
        radii = np.asarray(result['radii'], dtype=float)
        width = float(result['width'])
        height = float(result['height'])
        shape_valid = centers.shape == (num_circles, 2) and radii.shape == (num_circles,)
        finite = np.isfinite(centers).all() and np.isfinite(radii).all() and np.isfinite([width, height]).all()
        valid = bool(shape_valid and finite and validate_packing(centers, radii, width, height))
        final_sum = float(np.sum(radii)) if valid else 0.0
        target_ratio = final_sum / target_value if valid and target_value else None
        validity = 1.0 if valid else 1e-10
        eval_time = time.time() - start_time
        print(f"Evaluation complete: valid={valid}, sum_radii={final_sum:.10f}, n={num_circles}, container={container_type}, time={eval_time:.2f}s")
        return {
            "sum_radii": final_sum,
            "target_ratio": target_ratio,
            "validity": validity,
            "eval_time": float(eval_time),
            "combined_score": final_sum,
            "w": width,
            "h": height,
            "error": "" if valid else "Circle boundaries or pairwise non-overlap constraints failed",
        }
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return {
            "sum_radii": 0.0,
            "target_ratio": None,
            "validity": 0.0,
            "eval_time": float(time.time() - start_time),
            "combined_score": 0.0,
            "w": 1.0,
            "h": 1.0,
            "error": ("Evaluation exceeded 600 seconds" if isinstance(e, subprocess.TimeoutExpired)
                      else f"{type(e).__name__}: {e}"[:500]),
        }
