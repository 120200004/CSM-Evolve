"""Evaluator for the n=11 and n=12 regular-hexagon packing instances."""

import json
import numpy as np
import time
import os
import subprocess
import tempfile
import traceback
import sys
import math

class TimeoutError(Exception):
    pass

# ========== Geometry functions (must match evaluate.py). ==========
def hexagon_vertices(center_x, center_y, side_length, angle_degrees):
    """Shared hexagon-vertex generator used consistently for plotting and validation."""
    vertices = []
    angle_radians = math.radians(angle_degrees)
    for i in range(6):
        angle_rad = angle_radians + i * math.pi / 3
        x = center_x + side_length * math.cos(angle_rad)
        y = center_y + side_length * math.sin(angle_rad)
        vertices.append((x, y))
    return vertices

def validate_packing(centers, side_lengths, outer_side, n, angles, tol=1e-6):
    """Validate that all hexagons lie inside the outer hexagon and do not overlap."""
    if centers.shape[0] != n:
        return False
    directions = np.arange(6) * (np.pi / 3)
    rotations = np.deg2rad(angles)[:, None] + directions
    vertices = centers[:, None, :] + side_lengths[:, None, None] * np.stack(
        (np.cos(rotations), np.sin(rotations)), axis=-1
    )
    outer = np.asarray(hexagon_vertices(0.0, 0.0, outer_side, 0.0))
    edges = np.roll(outer, -1, axis=0) - outer
    offsets = vertices[:, :, None, :] - outer[None, None, :, :]
    cross = edges[None, None, :, 0] * offsets[..., 1] - edges[None, None, :, 1] * offsets[..., 0]
    if np.any(cross < -tol):
        return False

    edges = np.roll(vertices, -1, axis=1) - vertices
    normals = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths != 0)
    for i in range(n):
        for j in range(i+1, n):
            axes = np.concatenate((normals[i], normals[j]), axis=0)
            first = vertices[i] @ axes.T
            second = vertices[j] @ axes.T
            separated = ((first.max(axis=0) < second.min(axis=0) - tol) |
                         (second.max(axis=0) < first.min(axis=0) - tol))
            if not np.any(separated):
                return False
    return True


def _is_valid_number(value):
    """Check whether a value is valid (not inf, nan, or None)."""
    if value is None:
        return False
    try:
        f = float(value)
        return not (math.isinf(f) or math.isnan(f))
    except (ValueError, TypeError):
        return False


def _sanitize_array(arr, default_value=0.0):
    """Replace invalid array values (inf or nan)."""
    result = np.array(arr, dtype=float)
    result = np.where(np.isinf(result), default_value, result)
    result = np.where(np.isnan(result), default_value, result)
    return result


def _compute_min_outer_side(centers, side_lengths, angles, margin=1e-6):
    """Compute the minimum outer-hexagon side length enclosing all inner-hexagon vertices."""
    rotations = np.deg2rad(angles)[:, None] + np.arange(6) * (np.pi / 3)
    vertices = centers[:, None, :] + side_lengths[:, None, None] * np.stack(
        (np.cos(rotations), np.sin(rotations)), axis=-1
    )
    normal_angles = np.pi / 6 + np.arange(6) * (np.pi / 3)
    normals = np.stack((np.cos(normal_angles), np.sin(normal_angles)), axis=-1)
    return float(max(0.0, np.max(vertices @ normals.T)) * 2.0 / math.sqrt(3) + margin)


# ========== Evaluation function ==========
def evaluate(program_path, num_units=None):
    """
    Evaluate a hexagon packing program (single run).
    The program must implement run_packing() returning (centers, side_lengths, outer_side, angles)
    Returns a dict with combined_score = outer_side (minimize).
    """
    if num_units is None:
        num_units = 11
    if num_units != 11:
        raise ValueError("This evaluator requires 11 unit hexagons.")
    target_value = 3.93009
    start_time = time.time()

    runner_code = f"""
import sys
import json
import numpy as np
import math
import traceback

sys.path.insert(0, {os.path.dirname(program_path)!r})

def is_valid_number(value):
    if value is None:
        return False
    try:
        f = float(value)
        return not (math.isinf(f) or math.isnan(f))
    except:
        return False

try:
    spec = __import__('importlib.util').util.spec_from_file_location("program", {program_path!r})
    program = __import__('importlib.util').util.module_from_spec(spec)
    spec.loader.exec_module(program)

    centers, side_lengths, outer_side, angles = program.run_packing()

    if not is_valid_number(outer_side):
        print("ERROR: outer_side is invalid (inf or nan)", file=sys.stderr)
        sys.exit(1)

    centers_np = np.array(centers)
    if np.any(np.isinf(centers_np)) or np.any(np.isnan(centers_np)):
        print("ERROR: centers contains invalid values (inf or nan)", file=sys.stderr)
        sys.exit(1)

    angles_np = np.array(angles)
    if np.any(np.isinf(angles_np)) or np.any(np.isnan(angles_np)):
        print("ERROR: angles contains invalid values (inf or nan)", file=sys.stderr)
        sys.exit(1)

    if hasattr(centers, 'tolist'):
        centers = centers.tolist()
    if hasattr(side_lengths, 'tolist'):
        side_lengths = side_lengths.tolist()
    if hasattr(angles, 'tolist'):
        angles = angles.tolist()

    print(json.dumps({{
        'centers': centers,
        'side_lengths': side_lengths,
        'outer_side': float(outer_side),
        'angles': angles
    }}))
except Exception as e:
    print(f"ERROR: {{traceback.format_exc()}}", file=sys.stderr)
    sys.exit(1)
"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(runner_code)
        runner_path = f.name

    try:
        completed = subprocess.run(
            [sys.executable, runner_path],
            capture_output=True,
            text=True,
            timeout=600,
            encoding='utf-8',
            errors='ignore',
            env={**os.environ, 'CSM_EVOLVE_HEXAGON_N': str(num_units)},
        )

        if completed.returncode != 0 or completed.stderr.startswith("ERROR:"):
            print(f"Subprocess execution failed:\n{completed.stderr}")
            return {
                "outer_side": float('inf'),
                "target_ratio": 0.0,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "combined_score": float('inf'),
                "error_type": "execution_error",
                "error_detail": completed.stderr[:500] if completed.stderr else "Unknown error",
                "traceback": completed.stderr
            }

        output = completed.stdout.strip()
        if not output:
            print("Subprocess output is empty")
            return {
                "outer_side": float('inf'),
                "target_ratio": 0.0,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "combined_score": float('inf'),
                "error_type": "empty_output"
            }

        try:
            result = json.loads(output)
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}\nRaw output: {output[:500]}")
            return {
                "outer_side": float('inf'),
                "target_ratio": 0.0,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "combined_score": float('inf'),
                "error_type": "json_parse_error",
                "error_detail": str(e)
            }

        centers = np.array(result['centers'])
        side_lengths = np.array(result['side_lengths'])
        outer_side = result['outer_side']
        angles = np.array(result.get('angles', [0.0] * len(centers)))
        n = num_units

        if (centers.shape != (n, 2) or side_lengths.shape != (n,) or angles.shape != (n,)):
            raise ValueError(f"Expected {n} centers, side lengths, and angles for this instance.")

        if not _is_valid_number(outer_side):
            print(f"Invalid outer_side value: {outer_side}")
            try:
                outer_side = _compute_min_outer_side(centers, side_lengths, angles)
                print(f"Computed fallback outer_side: {outer_side}")
            except Exception as compute_err:
                print(f"Fallback computation failed: {compute_err}")
                return {
                    "outer_side": float('inf'),
                    "target_ratio": 0.0,
                    "validity": 0.0,
                    "eval_time": float(time.time() - start_time),
                    "combined_score": float('inf'),
                    "error_type": "invalid_outer_side"
                }

        if np.any(np.isinf(centers)) or np.any(np.isnan(centers)):
            print("Centers contain invalid values")
            return {
                "outer_side": float('inf'),
                "target_ratio": 0.0,
                "validity": 0.0,
                "eval_time": float(time.time() - start_time),
                "combined_score": float('inf'),
                "error_type": "invalid_centers"
            }

        if np.any(np.isinf(angles)) or np.any(np.isnan(angles)):
            print("Angles contain invalid values, replacing with zeros")
            angles = _sanitize_array(angles, 0.0)

        valid = validate_packing(centers, side_lengths, outer_side, n, angles)

        if not valid:
            print(f"Initial validation failed with outer_side={outer_side:.10f}, attempting adjustments...")
            adjusted_outer_side = outer_side
            for expansion in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]:
                test_side = outer_side + expansion
                if validate_packing(centers, side_lengths, test_side, n, angles):
                    adjusted_outer_side = test_side
                    valid = True
                    print(f"Validation passed with adjusted outer_side={adjusted_outer_side:.10f}")
                    break

            if valid:
                outer_side = adjusted_outer_side
            else:
                computed_side = _compute_min_outer_side(centers, side_lengths, angles, margin=0.01)
                if validate_packing(centers, side_lengths, computed_side, n, angles):
                    outer_side = computed_side
                    valid = True
                    print(f"Validation passed with computed outer_side={computed_side:.10f}")

        final_outer_side = outer_side if valid else float('inf')
        target_ratio = target_value / final_outer_side if valid and final_outer_side > 0 else 0.0
        validity = 1.0 if valid else 1e-10
        combined_score = final_outer_side
        eval_time = time.time() - start_time

        print(
            f"Evaluation complete: valid={valid}, outer_side={final_outer_side:.10f}, target={target_value}, ratio={target_ratio:.10f}, time={eval_time:.2f}s")

        return {
            "outer_side": float(final_outer_side),
            "target_ratio": float(target_ratio),
            "validity": float(validity),
            "eval_time": float(eval_time),
            "combined_score": float(combined_score),
        }

    except subprocess.TimeoutExpired:
        print(f"Subprocess timeout (>600 seconds)")
        return {
            "outer_side": float('inf'),
            "target_ratio": 0.0,
            "validity": 0.0,
            "eval_time": float(time.time() - start_time),
            "combined_score": float('inf'),
            "error_type": "timeout",
            "traceback": "Subprocess timeout"
        }
    except Exception as e:
        print(f"Evaluation exception: {traceback.format_exc()}")
        return {
            "outer_side": float('inf'),
            "target_ratio": 0.0,
            "validity": 0.0,
            "eval_time": float(time.time() - start_time),
            "combined_score": float('inf'),
            "error_type": "exception",
            "error_detail": str(e),
            "traceback": traceback.format_exc()
        }
    finally:
        if os.path.exists(runner_path):
            os.unlink(runner_path)
