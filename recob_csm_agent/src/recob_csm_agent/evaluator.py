from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from types import ModuleType
from typing import Any

from .assets import CONFIG, OUTPUT_ROOT, ROOT
from .benchmark import BenchmarkError, RecobBenchmark
from .optimizer import validate_candidate_source
from .sampling import build_candidate_pool, candidate_key


class EvaluationError(RuntimeError):
    pass


class EvaluationTimeout(EvaluationError):
    pass


class EvaluationInfrastructureError(RuntimeError):
    """Benchmark/model/worker failure, not evidence of a candidate defect."""
    pass


def optimizer_seed(
    task_id: str,
    trial_id: str,
    algorithm_id: str,
    *,
    screening: bool = False,
) -> int:
    if screening:
        payload = f"recob-csm-screen-v2|{task_id}|{trial_id}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    payload = f"chembench-evaluation-stream-v1|{task_id}|{trial_id}|{algorithm_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _worker_environment() -> dict[str, str]:
    env = os.environ.copy()
    cache = OUTPUT_ROOT / ".cache"
    temp = cache / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    for key, path in {
        "TMP": temp,
        "TEMP": temp,
        "TMPDIR": temp,
        "HOME": cache / "home",
        "USERPROFILE": cache / "home",
        "APPDATA": cache / "appdata",
        "LOCALAPPDATA": cache / "localappdata",
        "XDG_CACHE_HOME": cache / "xdg",
        "MPLCONFIGDIR": cache / "mpl",
        "TORCH_HOME": cache / "torch",
        "NUMBA_CACHE_DIR": cache / "numba",
    }.items():
        env[key] = str(path)
    env["AG_AUTOMM_CACHE_DIR"] = str(cache / "autogluon")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop(CONFIG["llm"]["api_key_env"], None)
    source = str(ROOT / "src")
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_trial(
    *,
    task_id: str,
    candidate_source: str,
    trial_id: str,
    initial_x: list[dict[str, Any]],
    initial_y: list[dict[str, float]],
    sequential_evaluations: int,
    timeout_seconds: int,
    seed: int,
) -> dict[str, Any]:
    valid, reason = validate_candidate_source(candidate_source)
    if not valid:
        raise EvaluationError(f"Candidate source is invalid: {reason}")
    if len(initial_x) != len(initial_y) or len(initial_x) != 10:
        raise EvaluationInfrastructureError("A RECOB trial must start with exactly ten paired observations.")
    payload = {
        "task_id": task_id,
        "candidate_source": candidate_source,
        "trial_id": trial_id,
        "initial_x": initial_x,
        "initial_y": initial_y,
        "sequential_evaluations": int(sequential_evaluations),
        "seed": int(seed),
    }
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "recob_csm_agent.worker"],
            input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=int(timeout_seconds),
            cwd=ROOT,
            env=_worker_environment(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EvaluationTimeout(f"Trial {trial_id} exceeded {timeout_seconds} seconds and was terminated.") from exc
    except OSError as exc:
        raise EvaluationInfrastructureError(f"Trial {trial_id} worker could not start: {type(exc).__name__}.") from exc
    if result.returncode != 0:
        try:
            error = json.loads(result.stdout)
            message = str(error.get("error", "worker exited unexpectedly"))
        except (json.JSONDecodeError, AttributeError):
            raise EvaluationInfrastructureError(f"Trial {trial_id} worker exited without a structured error.")
        error_class = EvaluationError if error.get("error_kind") == "candidate" else EvaluationInfrastructureError
        raise error_class(f"Trial {trial_id} failed: {message[:400]}")
    try:
        record = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise EvaluationInfrastructureError(f"Trial {trial_id} worker returned invalid output.") from exc
    if not isinstance(record, dict):
        raise EvaluationInfrastructureError(f"Trial {trial_id} worker returned a non-object result.")
    record["parent_elapsed_seconds"] = time.perf_counter() - started
    return record


def run_trial_local(payload: dict[str, Any]) -> dict[str, Any]:
    benchmark = RecobBenchmark(payload["task_id"], include_baselines=False, assets_ready=True)
    valid, reason = validate_candidate_source(payload["candidate_source"])
    if not valid:
        raise EvaluationError(f"Candidate source is invalid: {reason}")
    module = ModuleType("candidate")
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    try:
        exec(compile(payload["candidate_source"], "<candidate>", "exec"), namespace, namespace)
    except (Exception, SystemExit) as exc:
        raise EvaluationError(f"Candidate loading failed: {type(exc).__name__}: {exc}") from exc
    suggest = namespace.get("suggest")
    if not callable(suggest):
        raise EvaluationError("Candidate did not define suggest(problem, observations, seed).")

    problem = benchmark.problem_payload()
    observations = [
        {"x": dict(x), "y": dict(y)} for x, y in zip(payload["initial_x"], payload["initial_y"], strict=True)
    ]
    history = [
        {
            "evaluation_index": index + 1,
            "phase": "initial",
            "x": dict(x),
            "y": dict(y),
            "suggestion_seconds": 0.0,
            "evaluation_seconds": 0.0,
            "fallback": False,
        }
        for index, (x, y) in enumerate(zip(payload["initial_x"], payload["initial_y"], strict=True))
    ]
    seen = {candidate_key(row["x"], benchmark.input_names) for row in observations}
    started = time.perf_counter()
    for step in range(int(payload["sequential_evaluations"])):
        suggestion_started = time.perf_counter()
        step_problem = dict(problem)
        step_problem["candidate_pool"] = build_candidate_pool(
            benchmark.task,
            observations,
            benchmark.objectives,
            seed=int(payload["seed"]) + step * 1_000_003,
            count=32,
            search_space=benchmark.space,
        )
        try:
            raw = suggest(copy.deepcopy(step_problem), copy.deepcopy(observations),
                          (int(payload["seed"]) + step * 1_000_003) & 0xFFFFFFFF)
        except (Exception, SystemExit) as exc:
            raise EvaluationError(f"Candidate suggestion failed at step {step + 1}: {type(exc).__name__}: {exc}") from exc
        if not isinstance(raw, dict) or set(raw) != set(benchmark.input_names):
            raise EvaluationError("suggest must return exactly the task input fields as a dictionary.")
        try:
            selected = {name: value.item() if hasattr(value, "item") else value for name, value in raw.items()}
            feasible = benchmark.feasible(selected)
            key = candidate_key(selected, benchmark.input_names)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EvaluationError(f"Candidate returned invalid input values at step {step + 1}: {exc}") from exc
        except BenchmarkError as exc:
            if not isinstance(exc.__cause__, (TypeError, ValueError, OverflowError)):
                raise
            raise EvaluationError(f"Candidate input validation failed at step {step + 1}: {exc}") from exc
        if not feasible:
            raise EvaluationError(f"Candidate returned an infeasible point at step {step + 1}.")
        if key in seen:
            raise EvaluationError(f"Candidate repeated an observed point at step {step + 1}.")
        suggestion_seconds = time.perf_counter() - suggestion_started
        evaluation_started = time.perf_counter()
        values = benchmark.evaluate(selected)
        evaluation_seconds = time.perf_counter() - evaluation_started
        seen.add(key)
        observations.append({"x": selected, "y": values})
        history.append({
            "evaluation_index": len(history) + 1,
            "phase": "optimization",
            "x": selected,
            "y": values,
            "suggestion_seconds": suggestion_seconds,
            "evaluation_seconds": evaluation_seconds,
            "fallback": False,
        })
    return {
        "task_id": benchmark.task_id,
        "trial_id": payload["trial_id"],
        "source_sha256": hashlib.sha256(payload["candidate_source"].encode("utf-8")).hexdigest(),
        "seed": int(payload["seed"]),
        "status": "complete",
        "evaluations": len(history),
        "sequential_evaluations": int(payload["sequential_evaluations"]),
        "duplicate_rejections": 0,
        "fallbacks": 0,
        "wall_time_seconds": time.perf_counter() - started,
        "history": history,
    }
