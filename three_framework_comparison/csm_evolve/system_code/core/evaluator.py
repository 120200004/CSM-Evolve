import ast
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from utils.tsp_utils import build_solver_script, compute_total_distance, validate_path

logger = logging.getLogger(__name__)


class TSPEvaluator:
    def __init__(self, dist_matrix: np.ndarray, performance_metrics: Dict = None, timeout_seconds: int = 600, seeds=None, temp_root=None):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.solver_timeout_seconds = int(timeout_seconds)
        self.seeds = list(seeds if seeds is not None else range(20261001, 20261006))
        self.temp_root = Path(temp_root) if temp_root is not None else Path(__file__).resolve().parents[3] / "tmp"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        if self.solver_timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self.default_path = list(range(self.n_cities))
        self.default_score = compute_total_distance(self.default_path, dist_matrix)
        self.best_path_history = []
        self.performance_metrics = performance_metrics or {
            "code_quality_score": {"syntax": 0.3, "efficiency": 0.4, "innovation": 0.3},
            "convergence_tracking": {"generation_interval": 5, "improvement_threshold": 0.001},
            "diversity_monitoring": {"min_population_diversity": 0.2, "max_similarity": 0.6},
        }

        if self.n_cities == 0:
            raise ValueError("distance matrix cannot be empty")
        if not isinstance(dist_matrix, np.ndarray) or dist_matrix.ndim != 2:
            raise ValueError("distance matrix must be a 2D numpy array")
        if dist_matrix.shape[0] != dist_matrix.shape[1]:
            raise ValueError("distance matrix must be square")

    def _check_code_syntax(self, code: str) -> Tuple[bool, str]:
        """Check candidate syntax without silently rewriting generated code."""
        try:
            compile(code, "<string>", "exec")
            return True, ""
        except SyntaxError as exc:
            error_msg = f"syntax error: {exc.msg} (line {exc.lineno})"
            lines = code.splitlines()
            if exc.lineno and exc.lineno <= len(lines):
                error_line = lines[exc.lineno - 1]
                error_msg += f", source: {error_line.strip()}"

            logger.info(error_msg)
            return False, error_msg

    def _check_solver_function(self, code: str, require_budget: bool = False) -> Tuple[bool, str]:
        """Accept legacy library solvers and budget-aware generated solvers."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"syntax error: {exc.msg}"
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve_tsp"]
        if len(functions) != 1:
            return False, "expected one top-level solve_tsp function"
        args = functions[0].args
        names = [arg.arg for arg in args.args]
        if names not in (["dist_matrix"], ["dist_matrix", "iterations"]):
            return False, "solve_tsp must accept dist_matrix and optionally iterations"
        if require_budget and names != ["dist_matrix", "iterations"]:
            return False, "generated solve_tsp must accept the iterations budget"
        if not any(isinstance(node, ast.Return) for node in ast.walk(functions[0])):
            return False, "solve_tsp is missing a return statement"
        return True, ""

    def _check_code_safety(self, code: str) -> Tuple[bool, str]:
        """Reject only operations that can escape or bypass normal evaluation."""
        if not isinstance(code, str) or not code.strip():
            return False, "empty or invalid code"

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"invalid Python syntax: {exc.msg}"

        blocked_modules = {
            "builtins", "ftplib", "glob", "http", "importlib", "marshal", "os",
            "pathlib", "pickle", "requests", "shutil", "socket", "subprocess", "sys", "urllib",
        }
        blocked_calls = {"__import__", "eval", "exec", "input", "open"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".", 1)[0] for alias in node.names]
                blocked = next((module for module in modules if module in blocked_modules), None)
                if blocked:
                    return False, f"unsafe module import is not allowed: {blocked}"
            elif isinstance(node, ast.ImportFrom):
                module = (node.module or "").split(".", 1)[0]
                if module in blocked_modules:
                    return False, f"unsafe module import is not allowed: {module}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in blocked_calls:
                    return False, f"unsafe call is not allowed: {node.func.id}"

        return True, ""

    def _compute_code_quality_score(
        self, code: str, mean_score: float, runs_scores: List[float]
    ) -> float:
        weights = self.performance_metrics["code_quality_score"]

        syntax_score = 0.0
        try:
            if "def solve_tsp" in code and "return" in code:
                syntax_score += 0.5
            if any(marker in code for marker in ["#", '"""', "'''"]):
                syntax_score += 0.3
            lines = code.splitlines()
            if 5 < len(lines) < 200:
                syntax_score += 0.2
        except Exception:
            syntax_score = 0.1

        efficiency_score = 0.0
        try:
            if len(runs_scores) > 1:
                score_std = np.std(runs_scores)
                stability = 1.0 / (1.0 + score_std)
            else:
                stability = 0.5

            relative_performance = self.default_score / mean_score if mean_score > 0 else 1.0
            efficiency_score = 0.6 * min(1.0, relative_performance) + 0.4 * min(1.0, stability)
        except Exception:
            efficiency_score = 0.1

        innovation_score = 0.0
        try:
            code_lower = code.lower()
            complex_patterns = ["hybrid", "adaptive", "crossover", "mutation", "pheromone", "particle"]
            complexity_count = sum(1 for pattern in complex_patterns if pattern in code_lower)
            innovation_score = min(1.0, complexity_count / 3.0)
        except Exception:
            innovation_score = 0.1

        return (
            weights["syntax"] * syntax_score
            + weights["efficiency"] * efficiency_score
            + weights["innovation"] * innovation_score
        )

    def evaluate(self, tsp_solver_code: str, num_runs: int = 10) -> Tuple[float, float, str, List[float], List[int], float]:
        result = self._evaluate_internal(tsp_solver_code, num_runs)
        log_dir = os.environ.get("COMPARISON_LOG_DIR")
        if log_dir:
            destination = Path(log_dir) / "candidate_evaluations"
            destination.mkdir(parents=True, exist_ok=True)
            scores = list(result[3])
            records = [
                {"seed": seed, "status": "ok" if index < len(scores) and np.isfinite(scores[index]) else "error",
                 "tour_length": float(scores[index]) if index < len(scores) and np.isfinite(scores[index]) else None,
                 "error": self.last_run_errors[index] if index < len(self.last_run_errors) else "not evaluated",
                 "worker_output": self.last_run_outputs[index] if index < len(self.last_run_outputs) else None}
                for index, seed in enumerate(self.seeds)
            ]
            payload = {"source_sha256": hashlib.sha256(str(tsp_solver_code).encode()).hexdigest(),
                       "candidate_code": tsp_solver_code, "records": records, "error": result[2]}
            (destination / f"{time.time_ns()}_{uuid.uuid4().hex}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def _evaluate_internal(self, tsp_solver_code: str, num_runs: int = 10) -> Tuple[float, float, str, List[float], List[int], float]:
        """Evaluate a TSP solver strictly; failures return inf and no fallback path."""
        self.last_run_errors = []
        self.last_run_outputs = []
        if not isinstance(tsp_solver_code, str):
            return float("inf"), float("inf"), "code must be a string", [float("inf")] * num_runs, [], 0.0
        if num_runs != len(self.seeds):
            raise ValueError("num_runs must match the fixed evaluation seed count")

        func_valid, func_err = self._check_solver_function(tsp_solver_code)
        if not func_valid:
            return float("inf"), float("inf"), func_err, [float("inf")] * num_runs, [], 0.0

        syntax_valid, syntax_err = self._check_code_syntax(tsp_solver_code)
        if not syntax_valid:
            return float("inf"), float("inf"), syntax_err, [float("inf")] * num_runs, [], 0.0

        safety_valid, safety_err = self._check_code_safety(tsp_solver_code)
        if not safety_valid:
            return float("inf"), float("inf"), safety_err, [float("inf")] * num_runs, [], 0.0

        best_score = float("inf")
        last_error = ""
        runs_scores: List[float] = []
        best_path = None
        solver_script = build_solver_script(tsp_solver_code)

        with tempfile.TemporaryDirectory(prefix="csm_evolve_eval_", dir=self.temp_root) as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            solver_path = temp_dir / "tmp_solver.py"
            solver_path.write_text(solver_script, encoding="utf-8")
            np.save(temp_dir / "tmp_dist.npy", self.dist_matrix)

            for run_index, seed in enumerate(self.seeds):
                last_error = ""
                completed = None
                try:
                    try:
                        completed = subprocess.run(
                            [sys.executable, solver_path.name],
                            cwd=temp_dir,
                            env={**os.environ, "CSM_EVAL_SEED": str(seed),
                                 "PYTHONPATH": str(Path(__file__).resolve().parents[3])
                                 + os.pathsep + os.environ.get("PYTHONPATH", "")},
                            capture_output=True,
                            text=True,
                            timeout=self.solver_timeout_seconds,
                            encoding="utf-8",
                            errors="ignore",
                        )
                    except subprocess.TimeoutExpired:
                        last_error = f"solver timeout after {self.solver_timeout_seconds}s"
                        runs_scores.append(float("inf"))
                        break

                    if completed.returncode != 0:
                        error_output = completed.stderr[:500] if completed.stderr else completed.stdout[:500]
                        last_error = f"solver process failed (exit {completed.returncode}): {error_output}"
                        runs_scores.append(float("inf"))
                        break

                    raw_output = completed.stdout.strip()
                    if raw_output.startswith("EXECUTION_ERROR:"):
                        last_error = f"solver execution error: {raw_output.replace('EXECUTION_ERROR:', '').strip()}"
                        runs_scores.append(float("inf"))
                        break

                    try:
                        payload = json.loads(raw_output)
                        path = payload["tour"]
                    except json.JSONDecodeError as exc:
                        last_error = f"result parsing failed: invalid JSON - {exc} | raw_output={raw_output[:500]}"
                        runs_scores.append(float("inf"))
                        break

                    path_valid, path_err, _ = validate_path(path, self.n_cities)
                    if not path_valid:
                        last_error = f"invalid path: {path_err}"
                        runs_scores.append(float("inf"))
                        break

                    score = compute_total_distance(path, self.dist_matrix)
                    runs_scores.append(score)
                    if score < best_score:
                        best_score = score
                        best_path = path.copy()

                except Exception as exc:
                    last_error = f"evaluation exception: {type(exc).__name__} - {str(exc)}"
                    runs_scores.append(float("inf"))
                finally:
                    self.last_run_errors.append(last_error)
                    self.last_run_outputs.append({"stdout": completed.stdout if completed else None,
                                                  "stderr": completed.stderr if completed else None})
                if last_error:
                    break

        valid_scores = [score for score in runs_scores if score != float("inf")]
        if len(valid_scores) != num_runs:
            failures = [f"seed {seed}: {error}" for seed, error in zip(self.seeds, self.last_run_errors) if error]
            return float("inf"), float("inf"), "at least one run failed: " + " | ".join(failures), runs_scores, [], 0.0

        mean_score = np.mean(valid_scores)
        best_score = min(valid_scores)
        if best_path is None:
            return float("inf"), float("inf"), "no valid path was produced", [float("inf")] * num_runs, [], 0.0

        quality_score = self._compute_code_quality_score(tsp_solver_code, mean_score, valid_scores)
        self.best_path_history.append(best_path)
        return float(best_score), float(mean_score), "", runs_scores, best_path, quality_score
