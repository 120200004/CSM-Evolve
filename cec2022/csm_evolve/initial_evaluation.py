from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from csm_evolve.paths import OUTPUT_ROOT
from typing import Any

from csm_evolve.code_validation import validate_candidate_code
from csm_evolve.evaluation import EvaluationService


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INITIAL_LIBRARY = PROJECT_ROOT / "algorithm_library" / "initial"


def evaluate_initial_library(
    config: dict[str, Any],
    function_ids: list[int] | None = None,
    resume_dir: str | Path | None = None,
) -> Path:
    framework = config["framework"]
    runs = int(framework["candidate_runs"])
    fe_budget = int(framework["candidate_fe_budget"])
    if runs < 1 or fe_budget < 1:
        raise ValueError("Initial-library screening requires positive runs and FE budget.")

    names = list(config["initial_algorithm_names"])
    if resume_dir is not None:
        root = Path(resume_dir).resolve()
        manifest_path = root / "initial_evaluation_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Initial-library screening manifest not found: {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            return root
        if manifest.get("status") != "running":
            raise ValueError(f"Cannot resume initial-library screening with status {manifest.get('status')!r}.")
        selected_ids = [int(fid) for fid in manifest.get("function_ids", [])]
        if function_ids is not None:
            requested_ids = list(dict.fromkeys(int(fid) for fid in function_ids))
            if set(requested_ids) != set(selected_ids):
                raise ValueError("Resume function IDs do not match the screening manifest.")
    else:
        selected_ids = [1] if function_ids is None else list(dict.fromkeys(int(fid) for fid in function_ids))
        if not selected_ids or any(fid not in range(1, 13) for fid in selected_ids):
            raise ValueError("Initial-library screening requires valid CEC2022 function IDs in 1..12.")
    selected_problems = [
        item for item in config["problems"] if int(item["function_id"]) in selected_ids
    ]
    metadata = json.loads((INITIAL_LIBRARY / "algorithm_sources.json").read_text(encoding="utf-8"))
    if resume_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        root = OUTPUT_ROOT / f"initial_library_screening_{stamp}"
        root.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "running",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "suite": "CEC2022",
            "dimension": 10,
            "function_ids": [item["function_id"] for item in selected_problems],
            "completed_function_ids": [],
            "initial_algorithm_names": names,
            "protocol": {
                "runs_per_algorithm": runs,
                "fe_budget_per_run": fe_budget,
                "seed_start": int(framework["seed_start"]),
                "seeds": [int(framework["seed_start"]) + index for index in range(runs)],
                "seed_policy": "start from the configured deterministic seeds and replace failed attempts with fresh deterministic seeds until the valid-run target is reached; screening-only",
                "per_run_timeout_seconds": int(framework["run_timeout_seconds"]),
                "primary_score": "mean CEC-recorded terminal error; equal terminal errors are interpreted with FEterm",
                "variability": "sample standard deviation of CEC-recorded terminal errors (ddof=1)",
                "cec_standard_fe_budget": 200000,
                "runs_are_final_comparison_runs": False,
                "search_started": False,
            },
        }
        _write_json(root / "initial_evaluation_manifest.json", manifest)

    for problem_config in selected_problems:
        function_id = int(problem_config["function_id"])
        function_name = str(problem_config["function_name"])
        function_dir = root / f"F{function_id:02d}_{function_name.replace(' ', '_')}"
        records_dir = function_dir / "per_algorithm"
        records_dir.mkdir(parents=True, exist_ok=True)
        seeds = [int(framework["seed_start"]) + index for index in range(runs)]
        evaluator = EvaluationService(
            run_timeout_seconds=int(framework["run_timeout_seconds"]),
            global_optimum=float(problem_config["global_optimum"]),
            error_tolerance=float(problem_config["error_tolerance"]),
            function_id=function_id,
        )
        summaries = []
        raw_runs = []
        traces = []
        logger.info("Initial-library screening | F%s | %s", function_id, function_name)

        for index, name in enumerate(names, start=1):
            source_path = INITIAL_LIBRARY / f"{name}.py"
            code = source_path.read_text(encoding="utf-8")
            valid, reason = validate_candidate_code(code)
            if not valid:
                raise ValueError(f"Invalid initial algorithm {name}: {reason}")
            source_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
            algorithm_dir = records_dir / name
            algorithm_dir.mkdir(exist_ok=True)
            evaluation_path = algorithm_dir / "evaluation.json"
            payload = None
            if evaluation_path.is_file():
                try:
                    cached = json.loads(evaluation_path.read_text(encoding="utf-8"))
                    cached_evaluation = cached.get("evaluation", {})
                    if (
                        cached.get("algorithm") == name
                        and cached.get("source_sha256") == source_hash
                        and cached_evaluation.get("valid_runs") == runs
                        and cached_evaluation.get("requested_runs") == runs
                        and len(cached_evaluation.get("run_results", [])) == runs
                    ):
                        payload = cached
                        logger.info("Reusing completed initial evaluation | F%s | %s", function_id, name)
                except (OSError, json.JSONDecodeError, TypeError):
                    payload = None

            if payload is None:
                summary = evaluator.evaluate_until_valid_runs(
                    code,
                    seeds=seeds,
                    target_runs=runs,
                    fe_budget=fe_budget,
                    keep_traces=True,
                    run_timeout_seconds=int(framework["run_timeout_seconds"]),
                )
                if summary.valid_runs != runs:
                    shutil.rmtree(root, ignore_errors=True)
                    raise RuntimeError(
                        f"Initial algorithm {name} did not complete the required valid-run sample."
                    )
                actual_seeds = [run.seed for run in summary.run_results]
                payload = {
                    "function": problem_config,
                    "algorithm": name,
                    "algorithm_source_metadata": metadata.get(name, {}),
                    "source_path_in_project": str(source_path.relative_to(PROJECT_ROOT)),
                    "source_sha256": source_hash,
                    "protocol": {
                        "runs": runs,
                        "seeds": actual_seeds,
                        "fe_budget_per_run": fe_budget,
                        "timeout_seconds_per_run": int(framework["run_timeout_seconds"]),
                        "score": "mean CEC-recorded terminal error",
                        "tie_break": "mean FEterm",
                    },
                    "evaluation": summary.to_dict(),
                }
                _write_json(evaluation_path, payload)

            evaluation = payload["evaluation"]
            summaries.append({
                "function_id": function_id,
                "function_name": function_name,
                "algorithm": name,
                "source_sha256": source_hash,
                "best": evaluation["best"],
                "worst": evaluation["worst"],
                "best_error": evaluation["best_error"],
                "worst_error": evaluation["worst_error"],
                "mean": evaluation["mean"],
                "mean_error": evaluation["mean_error"],
                "std": evaluation["std"],
                "std_error": evaluation["std_error"],
                "median": evaluation["median"],
                "median_error": evaluation["median_error"],
                "mean_fe_term": evaluation["mean_fe_term"],
                "std_fe_term": evaluation["std_fe_term"],
                "median_fe_term": evaluation["median_fe_term"],
                "valid_runs": evaluation["valid_runs"],
                "requested_runs": evaluation["requested_runs"],
                "fe_budget_per_run": evaluation["fe_budget"],
            })
            for run in evaluation["run_results"]:
                raw_runs.append({
                    "function_id": function_id,
                    "function_name": function_name,
                    "algorithm": name,
                    "source_sha256": source_hash,
                    "seed": run["seed"],
                    "best": run["best"],
                    "error": run["objective_error"],
                    "cec_terminal_error": (
                        float(problem_config["error_tolerance"])
                        if run["status"] == "target_reached"
                        else run["objective_error"]
                    ),
                    "nfe": run["nfe"],
                    "elapsed_seconds": run["elapsed_seconds"],
                    "status": run["status"],
                    "failure_reason": run["error"],
                })
                for nfe, best_error in run.get("trace") or []:
                    traces.append({
                        "function_id": function_id,
                        "algorithm": name,
                        "seed": run["seed"],
                        "nfe": nfe,
                        "best_error_so_far": best_error,
                    })
            logger.info(
                "Screened %s/%s | F%s | %s | mean_error=%s | std_error=%s | valid=%s/%s",
                index, len(names), function_id, name,
                evaluation["mean_error"], evaluation["std_error"],
                evaluation["valid_runs"], evaluation["requested_runs"],
            )

        _write_csv(function_dir / "summary.csv", summaries)
        _write_csv(function_dir / "raw_runs.csv", raw_runs)
        _write_csv(function_dir / "convergence.csv", traces)
        manifest["completed_function_ids"].append(function_id)
        _write_json(root / "initial_evaluation_manifest.json", manifest)

    manifest["status"] = "complete"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(root / "initial_evaluation_manifest.json", manifest)
    return root


def _write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
