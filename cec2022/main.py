from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from csm_evolve.paths import OUTPUT_ROOT

import numpy as np

from csm_evolve.benchmark import CEC2022Objective, DIMENSION
from csm_evolve.code_validation import validate_candidate_code
from csm_evolve.config import DEFAULT_CONFIG_PATH, load_config, validate_config
from csm_evolve.evaluation import BudgetedProblem
from csm_evolve.framework import CSMEvolve
from csm_evolve.initial_evaluation import evaluate_initial_library


def _check_system(config: dict) -> int:
    source_dir = Path(__file__).resolve().parent / "algorithm_library" / "initial"
    missing = []
    invalid = []
    for name in config["initial_algorithm_names"]:
        source_path = source_dir / f"{name}.py"
        if not source_path.is_file():
            missing.append(name)
            continue
        valid, reason = validate_candidate_code(source_path.read_text(encoding="utf-8"))
        if not valid:
            invalid.append({"name": name, "reason": reason})

    function_checks = []
    if not missing and not invalid:
        for problem_config in config["problems"]:
            objective = CEC2022Objective(problem_config["function_id"])
            optimum_value = objective.evaluate(objective.shift[:DIMENSION])
            optimum_ok = np.isclose(
                optimum_value, objective.global_optimum, rtol=1e-12, atol=1e-8
            )
            algorithm_failures = []
            for name in config["initial_algorithm_names"]:
                code = (source_dir / f"{name}.py").read_text(encoding="utf-8")
                namespace = {"__name__": name}
                exec(compile(code, f"<{name}>", "exec"), namespace, namespace)
                problem = BudgetedProblem(objective, 96)
                namespace["optimize"](problem, 901 + problem_config["function_id"])
                if problem.nfe <= 0 or problem.nfe > 96 or not np.isfinite(problem.best_y):
                    algorithm_failures.append(name)
            function_checks.append({
                "function_id": problem_config["function_id"],
                "function_name": problem_config["function_name"],
                "objective_at_known_optimum": float(optimum_value),
                "known_optimum_check": bool(optimum_ok),
                "initial_algorithm_contract_failures": algorithm_failures,
            })

    passed = (
        not missing
        and not invalid
        and len(function_checks) == 12
        and all(item["known_optimum_check"] and not item["initial_algorithm_contract_failures"] for item in function_checks)
    )
    print(json.dumps({
        "check": "passed" if passed else "failed",
        "suite": "CEC2022",
        "dimension": DIMENSION,
        "function_count": len(function_checks),
        "initial_algorithm_count": len(config["initial_algorithm_names"]),
        "missing_initial_algorithms": missing,
        "invalid_initial_algorithms": invalid,
        "function_checks": function_checks,
        "run_configuration_ready": not validate_config(config, require_run_settings=True),
    }, indent=2, ensure_ascii=False))
    return 0 if passed else 1


def _configure_run_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = (run_dir / "run.log").resolve()
    root_logger = logging.getLogger()
    if any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == log_path
        for handler in root_logger.handlers
    ):
        return
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root_logger.addHandler(handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CSM-Evolve on one CEC2022 function at a time, D=10.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="experiment JSON configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the benchmark and run short initial-algorithm evaluations without calling an LLM")
    mode.add_argument("--evaluate-initial", action="store_true", help="evaluate the 15 initial algorithms on the selected function; use --all-functions for F1-F12")
    mode.add_argument("--resume-initial-evaluation", metavar="DIR", help="resume an incomplete initial-library screening directory")
    mode.add_argument("--generate-profiles", action="store_true", help="generate the isolated initial-library profiles and stop before CSM generation 1")
    parser.add_argument("--function-id", type=int, choices=range(1, 13), help="CEC function to run; defaults to F1")
    parser.add_argument("--all-functions", action="store_true", help="with --evaluate-initial, screen the initial library on F1-F12")
    parser.add_argument("--initial-evaluation-dir", help="completed 10-run initial-evaluation directory used to initialize a new CSM run")
    parser.add_argument("--run-dir", help="explicit result directory for a new CSM run")
    parser.add_argument("--max-generations", type=int, help="maximum additional generations in this invocation; omitted means run through the configured total")
    parser.add_argument("--resume", metavar="RUN_DIR", help="resume from the latest complete-generation checkpoint in this run directory")
    parser.add_argument("--final-evaluation", action="store_true", help="run the separate 30-run final comparison for a completed 30-generation run")
    args = parser.parse_args()

    if args.all_functions and not args.evaluate_initial:
        parser.error("--all-functions is only valid with --evaluate-initial")
    if args.all_functions and args.function_id is not None:
        parser.error("Use either --all-functions or --function-id, not both")
    if args.final_evaluation and not args.resume:
        parser.error("--final-evaluation requires --resume RUN_DIR")
    if args.final_evaluation and args.max_generations is not None:
        parser.error("--final-evaluation cannot be combined with --max-generations")
    if args.resume and args.run_dir:
        parser.error("Use --resume or --run-dir, not both")
    if args.resume and args.initial_evaluation_dir:
        parser.error("A resumed run uses its existing checkpoint; do not pass --initial-evaluation-dir")
    if args.max_generations is not None and args.max_generations < 1:
        parser.error("--max-generations must be positive")
    if args.initial_evaluation_dir and (args.evaluate_initial or args.resume or args.resume_initial_evaluation):
        parser.error("--initial-evaluation-dir is only valid for a new CSM run or profile generation")
    if args.generate_profiles and (args.resume or args.final_evaluation or args.max_generations is not None):
        parser.error("--generate-profiles cannot be combined with resume, final evaluation, or generation limits")
    if args.generate_profiles and not args.initial_evaluation_dir:
        parser.error("--generate-profiles requires --initial-evaluation-dir")
    if args.run_dir and (args.check or args.evaluate_initial or args.resume_initial_evaluation):
        parser.error("--run-dir is only valid for a new CSM run or profile generation")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    errors = validate_config(
        config,
        require_run_settings=not (args.check or args.evaluate_initial),
        require_api_key=not (args.check or args.evaluate_initial or args.resume_initial_evaluation or args.final_evaluation),
    )
    if args.evaluate_initial or args.resume_initial_evaluation:
        if int(config.get("framework", {}).get("candidate_fe_budget", 0)) < 1:
            errors.append("Set framework.candidate_fe_budget before screening the initial library.")
        if int(config.get("framework", {}).get("candidate_runs", 0)) < 1:
            errors.append("Set framework.candidate_runs before screening the initial library.")
    if errors:
        for error in errors:
            print(f"CONFIGURATION REQUIRED: {error}", file=sys.stderr)
        return 2

    if args.check:
        return _check_system(config)

    if args.evaluate_initial:
        function_ids = list(range(1, 13)) if args.all_functions else [args.function_id or 1]
        result = evaluate_initial_library(config, function_ids=function_ids)
        print(f"Initial-library screening completed without starting CSM search: {result}")
        return 0

    if args.resume_initial_evaluation:
        result = evaluate_initial_library(config, resume_dir=args.resume_initial_evaluation)
        print(f"Initial-library screening resumed and completed without starting CSM search: {result}")
        return 0

    if args.generate_profiles and not args.run_dir:
        parser.error("--generate-profiles requires an explicit --run-dir")

    if args.resume:
        run_dir = Path(args.resume).resolve()
        run_manifest_path = run_dir / "run_manifest.json"
        if not run_manifest_path.is_file():
            parser.error(f"Run manifest not found in resume directory: {run_dir}")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        saved_config = run_manifest.get("config", {})
        saved_problem = saved_config.get("problem", {})
        saved_function_id = int(saved_problem.get("function_id", 0))
        saved_initial_evaluation_dir = run_manifest.get("initial_evaluation_dir")
        if args.function_id is not None and args.function_id != saved_function_id:
            parser.error("--function-id does not match the function stored in the resumed run")
        selected_function_id = saved_function_id
    else:
        selected_function_id = args.function_id or 1
        saved_initial_evaluation_dir = None
    problems = [
        item for item in config["problems"]
        if item["function_id"] == selected_function_id
    ]
    if not problems:
        parser.error(f"Function F{selected_function_id} is not configured.")

    problem = problems[0]
    run_config = copy.deepcopy(config)
    run_config["problem"] = copy.deepcopy(problem)
    if args.resume:
        function_dir = run_dir
    else:
        function_dir = (
            Path(args.run_dir).resolve() if args.run_dir else
            OUTPUT_ROOT /
            f"cec2022_f{problem['function_id']}_csm_30gen"
        )
        if function_dir.exists() and any(function_dir.iterdir()):
            parser.error(f"New run directory is not empty: {function_dir}")
    _configure_run_logging(function_dir)
    logger = logging.getLogger(__name__)
    logger.info(
        "%s CEC2022 F%s | %s | D=%s",
        "Resuming" if args.resume else "Starting",
        problem["function_id"], problem["function_name"], problem["dimension"],
    )
    evolver = CSMEvolve(
        run_config,
        function_dir,
        initial_evaluation_dir=args.initial_evaluation_dir or saved_initial_evaluation_dir,
        resume=bool(args.resume),
    )
    result = (
        evolver.generate_initial_profiles()
        if args.generate_profiles
        else evolver.run(
            max_generations=args.max_generations,
            final_evaluation=args.final_evaluation,
        )
    )
    print(f"CSM run state saved: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
