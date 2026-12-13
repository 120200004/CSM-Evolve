from __future__ import annotations

import builtins
import math
import multiprocessing as mp
import queue
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from csm_evolve.benchmark import CEC2022Objective, GLOBAL_OPTIMA, cec2022_checkpoints
from csm_evolve.code_validation import validate_candidate_code


class BudgetedProblem:
    """Black-box objective wrapper that enforces an exact FE ceiling."""

    __slots__ = (
        "dimension", "lower", "upper", "max_evals", "nfe", "best_x", "best_y",
        "_checkpoint_schedule", "_next_checkpoint_index", "trace", "_target_reached",
        "_target_error_tolerance", "_BudgetedProblem__objective",
        "_BudgetedProblem__global_optimum",
    )

    def __init__(
        self,
        objective: CEC2022Objective,
        max_evals: int,
        global_optimum: float | None = None,
        error_tolerance: float = 1e-8,
    ):
        self.__objective = objective
        self.__global_optimum = float(
            objective.global_optimum if global_optimum is None else global_optimum
        )
        self._target_error_tolerance = float(error_tolerance)
        self._target_reached = False
        self.dimension = objective.dimension
        self.lower = np.full(self.dimension, objective.lower_bound, dtype=float)
        self.upper = np.full(self.dimension, objective.upper_bound, dtype=float)
        self.lower.flags.writeable = False
        self.upper.flags.writeable = False
        self.max_evals = int(max_evals)
        self.nfe = 0
        self.best_x: np.ndarray | None = None
        self.best_y = math.inf
        self._checkpoint_schedule = cec2022_checkpoints(self.max_evals)
        self._next_checkpoint_index = 0
        self.trace: list[tuple[int, float | None]] = [(0, None)]

    @property
    def remaining(self) -> int:
        if self._target_reached:
            return 0
        return max(0, self.max_evals - self.nfe)

    def evaluate(self, points: np.ndarray | list[float]) -> float | np.ndarray:
        values = np.asarray(points, dtype=float)
        scalar_input = values.ndim == 1
        if scalar_input:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != self.dimension:
            raise ValueError(f"Expected an individual or a row-wise batch with D={self.dimension}.")
        if values.shape[0] == 0:
            return np.empty(0, dtype=float)

        accepted = min(values.shape[0], self.remaining)
        results = np.full(values.shape[0], np.inf, dtype=float)
        if accepted:
            queried = values[:accepted]
            for index, point in enumerate(queried):
                score = float(self.__objective.evaluate_batch(point.reshape(1, -1))[0])
                results[index] = score
                self.nfe += 1
                if np.isfinite(score) and score < self.best_y:
                    self.best_y = float(score)
                    self.best_x = point.copy()
                best_error = self.best_y - self.__global_optimum
                if (
                    np.isfinite(best_error)
                    and 0.0 <= best_error < self._target_error_tolerance
                ):
                    self._target_reached = True
                while (
                    self._next_checkpoint_index < len(self._checkpoint_schedule)
                    and self.nfe >= self._checkpoint_schedule[self._next_checkpoint_index]
                ):
                    checkpoint = self._checkpoint_schedule[self._next_checkpoint_index]
                    error = (
                        float(self.best_y - self.__global_optimum)
                        if np.isfinite(self.best_y) else None
                    )
                    self.trace.append((checkpoint, error))
                    self._next_checkpoint_index += 1
                if self._target_reached:
                    # The official report still contains every checkpoint. Once
                    # the target is reached, later checkpoints are recorded at
                    # the tolerance value while FEterm remains the actual stop
                    # count stored in RunResult.nfe.
                    while self._next_checkpoint_index < len(self._checkpoint_schedule):
                        checkpoint = self._checkpoint_schedule[self._next_checkpoint_index]
                        if checkpoint > self.nfe:
                            self.trace.append((checkpoint, self._target_error_tolerance))
                        self._next_checkpoint_index += 1
                    break
        return float(results[0]) if scalar_input else results


@dataclass
class RunResult:
    seed: int
    best: float | None
    nfe: int
    elapsed_seconds: float
    status: str
    error: str = ""
    trace: list[tuple[int, float | None]] | None = None
    objective_error: float | None = None


@dataclass
class EvaluationSummary:
    best: float | None
    mean: float | None
    std: float | None
    median: float | None
    valid_runs: int
    requested_runs: int
    fe_budget: int
    run_results: list[RunResult]
    worst: float | None = None
    best_error: float | None = None
    worst_error: float | None = None
    mean_error: float | None = None
    std_error: float | None = None
    median_error: float | None = None
    mean_fe_term: float | None = None
    std_fe_term: float | None = None
    median_fe_term: float | None = None
    failed_run_statuses: dict[str, int] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best": self.best,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "worst": self.worst,
            "valid_runs": self.valid_runs,
            "requested_runs": self.requested_runs,
            "fe_budget": self.fe_budget,
            "best_error": self.best_error,
            "worst_error": self.worst_error,
            "mean_error": self.mean_error,
            "std_error": self.std_error,
            "median_error": self.median_error,
            "mean_fe_term": self.mean_fe_term,
            "std_fe_term": self.std_fe_term,
            "median_fe_term": self.median_fe_term,
            "run_results": [asdict(item) for item in self.run_results],
        }


def cec2022_terminal_error(run: RunResult, error_tolerance: float = 1e-8) -> float | None:
    """Return the terminal error recorded under the CEC2022 protocol.

    A run that reaches the target is reported at the protocol threshold,
    while a run that reaches the FE ceiling keeps its measured terminal error.
    The unrounded objective error remains available on ``RunResult`` for
    diagnostics, but it is not the official terminal value.
    """
    if run.status == "target_reached":
        return float(error_tolerance)
    if run.objective_error is None or not np.isfinite(run.objective_error):
        return None
    return float(run.objective_error)


def _sample_std(values: np.ndarray) -> float | None:
    """Return a stable sample standard deviation for a non-empty vector."""
    if not values.size:
        return None
    if values.size == 1 or np.all(values == values[0]):
        return 0.0
    return float(np.std(values, ddof=1))


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".", 1)[0] not in {"numpy", "math", "random"}:
        raise ImportError(f"candidate import is not allowed: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _candidate_worker(
    code: str,
    seed: int,
    fe_budget: int,
    function_id: int,
    global_optimum: float,
    error_tolerance: float,
    output_queue,
) -> None:
    started = time.perf_counter()
    problem: BudgetedProblem | None = None
    try:
        np.random.seed(seed % (2**32))
        random.seed(seed)
        problem = BudgetedProblem(
            CEC2022Objective(function_id), fe_budget, global_optimum=global_optimum,
            error_tolerance=error_tolerance,
        )
        safe_builtins = {
            "__import__": _restricted_import,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "Exception": Exception,
            "filter": filter,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "next": next,
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "slice": slice,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "type": type,
            "ValueError": ValueError,
            "zip": zip,
        }
        namespace = {"__builtins__": safe_builtins, "__name__": "candidate", "np": np, "numpy": np}
        exec(compile(code, "<candidate>", "exec"), namespace, namespace)
        namespace["optimize"](problem, seed)
        best = float(problem.best_y) if np.isfinite(problem.best_y) else None
        objective_error = best - global_optimum if best is not None else None
        invalid_below_optimum = (
            objective_error is not None and objective_error < -error_tolerance
        )
        output_queue.put({
            "best": best,
            "objective_error": objective_error,
            "nfe": problem.nfe,
            "elapsed_seconds": time.perf_counter() - started,
            "status": (
                "below_known_optimum" if invalid_below_optimum
                else "target_reached" if problem._target_reached
                else "ok" if problem.nfe > 0
                else "no_evaluations"
            ),
            "error": (
                f"objective is {abs(objective_error):.12g} below the configured global optimum"
                if invalid_below_optimum else ""
            ),
            "trace": problem.trace,
        })
    except BaseException as exc:
        best = float(problem.best_y) if problem is not None and np.isfinite(problem.best_y) else None
        output_queue.put({
            "best": best,
            "objective_error": best - global_optimum if best is not None else None,
            "nfe": problem.nfe if problem is not None else 0,
            "elapsed_seconds": time.perf_counter() - started,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "trace": problem.trace if problem is not None else [],
        })


class EvaluationService:
    def __init__(
        self,
        run_timeout_seconds: int = 600,
        global_optimum: float | None = None,
        error_tolerance: float = 1e-8,
        function_id: int = 1,
    ):
        self.run_timeout_seconds = int(run_timeout_seconds)
        if function_id not in GLOBAL_OPTIMA:
            raise ValueError("function_id must be in 1..12")
        self.function_id = int(function_id)
        self.global_optimum = float(
            GLOBAL_OPTIMA[self.function_id] if global_optimum is None else global_optimum
        )
        self.error_tolerance = float(error_tolerance)
        if self.run_timeout_seconds < 1:
            raise ValueError("run_timeout_seconds must be positive")
        if not math.isfinite(self.global_optimum) or not math.isfinite(self.error_tolerance) or self.error_tolerance < 0:
            raise ValueError("global optimum and error tolerance must be finite; tolerance cannot be negative")

    def evaluate(
        self,
        code: str,
        *,
        seeds: list[int],
        fe_budget: int,
        keep_traces: bool = False,
        run_timeout_seconds: int | None = None,
    ) -> EvaluationSummary:
        timeout = self.run_timeout_seconds if run_timeout_seconds is None else int(run_timeout_seconds)
        if timeout < 1:
            raise ValueError("run_timeout_seconds must be positive")
        valid, reason = validate_candidate_code(code)
        if not valid:
            failed = [RunResult(seed, None, 0, 0.0, "invalid_code", reason) for seed in seeds]
            return self._summarize(failed, fe_budget, error_tolerance=self.error_tolerance)

        results: list[RunResult] = []
        context = mp.get_context("spawn")
        for seed in seeds:
            output_queue = context.Queue(maxsize=1)
            process = context.Process(
                target=_candidate_worker,
                args=(
                    code, int(seed), int(fe_budget), self.function_id,
                    self.global_optimum, self.error_tolerance, output_queue,
                ),
            )
            started = time.perf_counter()
            process.start()
            try:
                process.join(timeout)
                if process.is_alive():
                    process.terminate()
                    process.join()
                    result = RunResult(seed, None, 0, time.perf_counter() - started, "timeout", "run time limit exceeded")
                else:
                    try:
                        payload = output_queue.get(timeout=2)
                        result = RunResult(
                            seed=seed,
                            best=payload.get("best"),
                            nfe=int(payload.get("nfe", 0)),
                            elapsed_seconds=float(payload.get("elapsed_seconds", time.perf_counter() - started)),
                            status=str(payload.get("status", "worker_error")),
                            error=str(payload.get("error", "")),
                            trace=payload.get("trace") if keep_traces else None,
                            objective_error=payload.get("objective_error"),
                        )
                    except queue.Empty:
                        result = RunResult(seed, None, 0, time.perf_counter() - started, "worker_error", f"worker exited with code {process.exitcode}")
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join()
                output_queue.close()
                output_queue.join_thread()
            results.append(result)
        return self._summarize(results, fe_budget, error_tolerance=self.error_tolerance)

    def evaluate_until_valid_runs(
        self,
        code: str,
        *,
        seeds: list[int],
        target_runs: int,
        fe_budget: int,
        keep_traces: bool = False,
        run_timeout_seconds: int | None = None,
    ) -> EvaluationSummary:
        """Return the requested number of valid runs, discarding failed attempts."""
        target = int(target_runs)
        if target < 1:
            raise ValueError("target_runs must be positive")
        base_seeds = [int(seed) for seed in seeds[:target]]
        if len(base_seeds) < target:
            raise ValueError("the base seed list must contain at least target_runs seeds")

        def is_valid(run: RunResult) -> bool:
            return (
                run.status in {"ok", "target_reached"}
                and run.best is not None
                and np.isfinite(run.best)
                and run.objective_error is not None
                and np.isfinite(run.objective_error)
            )

        valid_results: list[RunResult] = []
        failed_run_statuses: dict[str, int] = {}
        used_seeds = set(base_seeds)
        pending_seeds = list(base_seeds)
        attempted = 0
        max_attempts = target * 3
        next_seed = max(used_seeds, default=0) + 1

        while len(valid_results) < target and attempted < max_attempts:
            missing = target - len(valid_results)
            if pending_seeds:
                batch = pending_seeds[:missing]
                pending_seeds = pending_seeds[len(batch):]
            else:
                batch = []
                while len(batch) < missing and attempted + len(batch) < max_attempts:
                    if next_seed not in used_seeds:
                        batch.append(next_seed)
                        used_seeds.add(next_seed)
                    next_seed += 1

            if not batch:
                break
            summary = self.evaluate(
                code,
                seeds=batch,
                fe_budget=fe_budget,
                keep_traces=keep_traces,
                run_timeout_seconds=run_timeout_seconds,
            )
            attempted += len(batch)
            for run in summary.run_results:
                if is_valid(run):
                    valid_results.append(run)
                else:
                    failed_run_statuses[run.status] = failed_run_statuses.get(run.status, 0) + 1

        result = self._summarize(
            valid_results[:target], fe_budget,
            requested_runs=target,
            error_tolerance=self.error_tolerance,
        )
        result.failed_run_statuses = failed_run_statuses
        return result

    @staticmethod
    def _summarize(
        results: list[RunResult],
        fe_budget: int,
        *,
        requested_runs: int | None = None,
        error_tolerance: float = 1e-8,
    ) -> EvaluationSummary:
        valid_results = [
            item for item in results
            if item.status in {"ok", "target_reached"}
            and item.best is not None and np.isfinite(item.best)
            and item.objective_error is not None and np.isfinite(item.objective_error)
        ]
        values = np.asarray([item.best for item in valid_results], dtype=float)
        errors = np.asarray(
            [cec2022_terminal_error(item, error_tolerance) for item in valid_results],
            dtype=float,
        )
        fe_terms = np.asarray([item.nfe for item in valid_results], dtype=float)
        return EvaluationSummary(
            best=float(np.min(values)) if values.size else None,
            mean=float(np.mean(values)) if values.size else None,
            std=_sample_std(values),
            median=float(np.median(values)) if values.size else None,
            valid_runs=int(values.size),
            requested_runs=len(results) if requested_runs is None else int(requested_runs),
            fe_budget=int(fe_budget),
            run_results=results,
            worst=float(np.max(values)) if values.size else None,
            best_error=float(np.min(errors)) if errors.size else None,
            worst_error=float(np.max(errors)) if errors.size else None,
            mean_error=float(np.mean(errors)) if errors.size else None,
            std_error=_sample_std(errors),
            median_error=float(np.median(errors)) if errors.size else None,
            mean_fe_term=float(np.mean(fe_terms)) if fe_terms.size else None,
            std_fe_term=_sample_std(fe_terms),
            median_fe_term=float(np.median(fe_terms)) if fe_terms.size else None,
        )
