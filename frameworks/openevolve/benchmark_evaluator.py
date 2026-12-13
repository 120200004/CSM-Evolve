"""Use the same task evaluator as the CodeEvolve benchmark input."""

import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TASKS = {
    "circle_packing_rect_21": "packing_problems/circle_packing_rect",
    "circle_packing_square_26": "packing_problems/circle_packing_square/26",
    "circle_packing_square_32": "packing_problems/circle_packing_square/32",
    "hexagon_packing_11": "packing_problems/hexagon_packing/11",
    "hexagon_packing_12": "packing_problems/hexagon_packing/12",
    "minimizing_max_min_dist_14_3": "minimizing_max_min_dist/3",
    "minimizing_max_min_dist_16_2": "minimizing_max_min_dist/2",
    "first_autocorr_ineq": "autocorrelation_problems/first_autocorr_ineq",
    "second_autocorr_ineq": "autocorrelation_problems/second_autocorr_ineq",
}


def evaluate(program_path: str) -> dict:
    task = os.environ["COMPARISON_TASK"]
    point_task = task in ("minimizing_max_min_dist_14_3", "minimizing_max_min_dist_16_2")
    hex_task = task in ("hexagon_packing_11", "hexagon_packing_12")
    first_autocorr = task == "first_autocorr_ineq"
    second_autocorr = task == "second_autocorr_ineq"
    objective_name = "c2" if second_autocorr else "c1" if first_autocorr else "original_score" if point_task else "outer_hexagon_side_length" if hex_task else "radii_sum"
    evaluator = (
        Path(__file__).resolve().parent.parent
        / "science-codeevolve" / "problems" / "alphaevolve_math_problems"
        / TASKS[task] / "input" / "evaluate.py"
    )
    output = Path(os.environ["COMPARISON_OUTPUT"])
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    attempts = []
    objective_scores = []
    errors = []
    for _ in range(1 if os.environ.get("COMPARISON_INIT_ONLY") == "1" else 3):
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            result = Path(tmp) / "result.json"
            try:
                subprocess.run(
                    [sys.executable, str(evaluator), program_path, str(result)],
                    check=True, timeout=600, cwd=evaluator.parent.parent,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "TMP": tmp, "TEMP": tmp, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                metrics = json.loads(result.read_text(encoding="utf-8"))
                score = float(metrics["benchmark_ratio"])
                if not math.isfinite(score):
                    raise ValueError("non-finite benchmark_ratio")
                if point_task and float(metrics["min_max_ratio"]) <= 0:
                    raise ValueError("non-positive squared distance ratio")
                if hex_task and float(metrics["inv_outer_hex_side_length"]) <= 0:
                    raise ValueError("non-positive inverse hexagon side length")
                if second_autocorr:
                    c2 = float(metrics["c2"])
                    if (not math.isfinite(c2) or c2 <= 0 or
                            not math.isclose(score, c2 / 0.962, rel_tol=1e-9)):
                        raise ValueError("invalid SecondAutocorrIneq objective")
                if first_autocorr:
                    inv_c1 = float(metrics["inv_c1"])
                    if (not math.isfinite(inv_c1) or inv_c1 <= 0 or
                            not math.isclose(score, 1.5031 * inv_c1, rel_tol=1e-9)):
                        raise ValueError("invalid FirstAutocorrIneq objective")
                scores.append(score)
                attempts.append(score)
                objective_scores.append(
                    c2 if second_autocorr else 1.0 / inv_c1 if first_autocorr else
                    1.0 / float(metrics["min_max_ratio"])
                    if point_task else
                    1.0 / float(metrics["inv_outer_hex_side_length"])
                    if hex_task else metrics.get(objective_name, score))
            except Exception as exc:
                errors.append(str(exc))
                attempts.append(None)
                objective_scores.append(None)
    with (output / "candidate_evaluations.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"code_sha256": hashlib.sha256(Path(program_path).read_bytes()).hexdigest(),
                              "scores": attempts, "best": max(scores) if scores else None,
                              "mean": sum(scores) / len(scores) if scores else None,
                              "objective_name": objective_name,
                              "objective_scores": objective_scores,
                              "objective_best": (min if point_task or hex_task or first_autocorr else max)(
                                  (x for x in objective_scores if x is not None), default=None),
                              "objective_mean": (sum(x for x in objective_scores if x is not None) /
                                                 sum(x is not None for x in objective_scores)) if any(x is not None for x in objective_scores) else None}) + "\n")
    if scores:
        best = max(scores)
        result_metrics = {"benchmark_ratio": best, "combined_score": best}
        if second_autocorr:
            result_metrics["c2"] = max(x for x in objective_scores if x is not None)
        if first_autocorr:
            result_metrics["c1"] = min(x for x in objective_scores if x is not None)
            result_metrics["inv_c1"] = 1.0 / result_metrics["c1"]
        return result_metrics
    return {"benchmark_ratio": 0.0, "combined_score": 0.0,
            "error": "; ".join(errors)}
