import logging
import json
import os
import shutil
import time
from pathlib import Path
from protocol import FINAL_SEEDS, INSTANCES, score_candidate, summarize_records

from config.tsp_config import get_tsp_config
from framwork.csm_evolve import CSMEvolve
from utils.tsp_utils import (
    build_distance_matrix,
    create_profile_generation_client,
    initialize_algorithm_library,
    parse_tsplib_file,
    setup_logging,
    validate_phase_configs,
)


def _prepare_run_library(config):
    initial_library = Path(config["initial_algorithm_library_path"])
    run_root = Path(config["save_dir"]).resolve() / "search_run"
    library_path = run_root / "algorithm_library_workspace"
    if library_path.exists():
        config["_resume_from_existing_run"] = True
    else:
        run_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            initial_library,
            library_path,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    config["save_dir"] = str(run_root)
    config["algorithm_library_path"] = str(library_path)
    return run_root


def _log_phase_config_summary(logger, phase_configs):
    logger.info("LLM stage configuration ready | phases=%s", len(phase_configs))
    for phase_name in phase_configs:
        logger.info("LLM stage ready | phase=%s", phase_name)


def main():
    """Run the CSM-Evolve TSP workflow."""
    start_time = time.time()
    logger = logging.getLogger(__name__)

    config = get_tsp_config()
    repository_root = Path(__file__).resolve().parent
    if not os.environ.get("TAIGW_API_KEY"):
        raise RuntimeError(
            "Set TAIGW_API_KEY before running CSM-Evolve."
        )
    _prepare_run_library(config)
    os.environ["COMPARISON_LOG_DIR"] = config["save_dir"]
    log_file = setup_logging(config["save_dir"], config["log_level"])

    logger.info("=" * 80)
    logger.info("CSM-Evolve TSP workflow started")
    logger.info("log_file=%s", log_file)
    logger.info("save_dir=%s", os.path.abspath(config["save_dir"]))
    logger.info(
        "run_config | tsp_file=%s | generations=%s | max_retries=%s",
        config.get("tsp_file"),
        config.get("generations"),
        config.get("max_retries"),
    )

    if not validate_phase_configs(config):
        raise ValueError("Stage configuration validation failed")

    _log_phase_config_summary(logger, config["phase_configs"])

    tsp_file_name = config.get("tsp_file", "tsp225.tsp")
    tsp_file_path = (repository_root / tsp_file_name).resolve()
    if not os.path.exists(tsp_file_path):
        raise FileNotFoundError(f"TSP instance file not found: {tsp_file_path}")

    cities, tsp_metadata = parse_tsplib_file(tsp_file_path)
    dist_matrix = build_distance_matrix(
        cities,
        edge_weight_type=tsp_metadata.get("EDGE_WEIGHT_TYPE", "EUC_2D"),
    )
    logger.info(
        "TSP instance loaded | file=%s | cities=%d | edge_weight_type=%s | matrix_shape=%s",
        tsp_file_name,
        len(cities),
        tsp_metadata.get("EDGE_WEIGHT_TYPE", "UNKNOWN"),
        dist_matrix.shape,
    )

    profile_llm_client = create_profile_generation_client(config)
    logger.info("Profile LLM client initialized")

    algorithm_library, library_manager = initialize_algorithm_library(
        profile_llm_client, dist_matrix, config
    )
    library_status = library_manager.get_library_status()
    logger.info(
        "Algorithm library ready | algorithms=%s | best=%s | best_score=%.4f",
        library_status.get("total_algorithms", 0),
        library_status.get("best_algorithm", "None"),
        library_status.get("best_score", float("inf")),
    )

    csm_evolve = CSMEvolve(
        dist_matrix=dist_matrix,
        cities=cities,
        algorithm_library=algorithm_library,
        library_manager=library_manager,
        save_dir=config["save_dir"],
        config=config,
        user_mutation_guide=config.get("user_guided_mutation", {}),
    )

    init_time = time.time() - start_time
    logger.info("Initialization complete | seconds=%.2f", init_time)

    if os.environ.get("CSM_EVOLVE_INIT_ONLY") == "1":
        if csm_evolve._restore_resume_state() is None:
            csm_evolve._initial_evaluation()
        logger.info("Initialization-only run complete; no search generation started")
        return csm_evolve.generation_stats[0].best_score

    generations = config.get("generations", 1)
    evaluation_runs = config["evaluation_runs"]
    max_retries = config.get("max_retries", 2)
    logger.info(
        "Evolution started | generations=%s | max_retries=%s",
        generations,
        max_retries,
    )

    evolution_start = time.time()
    final_best_score = csm_evolve.run(
        generations=generations,
        num_runs=evaluation_runs,
        max_retries=max_retries,
    )
    evolution_time = time.time() - evolution_start
    total_time = time.time() - start_time

    final_status = library_manager.get_library_status()
    logger.info(
        "Evolution complete | final_score=%.4f | best_algorithm=%s | algorithms=%s",
        final_best_score,
        final_status.get("best_algorithm", "None"),
        final_status.get("total_algorithms", 0),
    )
    logger.info(
        "Timing | initialization=%.2fs | evolution=%.2fs | total=%.2fs",
        init_time,
        evolution_time,
        total_time,
    )
    logger.info("Results directory: %s", os.path.abspath(config["save_dir"]))
    best_code = csm_evolve.current_code
    if not best_code or "def solve_tsp" not in best_code:
        raise RuntimeError("No valid selected algorithm is available for final evaluation")
    best_path = Path(config["save_dir"]) / "best_candidate.py"
    best_path.write_text(best_code, encoding="utf-8")
    if os.environ.get("COMPARISON_SEARCH_ONLY") == "1":
        return final_best_score
    for instance in INSTANCES:
        final_records = score_candidate(best_path, instance, framework="csm", final=True)
        (best_path.parent / f"final_{instance}_evaluation.json").write_text(
            json.dumps(final_records, ensure_ascii=False, indent=2), encoding="utf-8")
        final_summary = summarize_records(final_records, len(FINAL_SEEDS))
        (best_path.parent / f"final_{instance}_summary.json").write_text(
            json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Final independent evaluation | instance=%s | %s", instance, final_summary)
    logger.info("=" * 80)
    return final_best_score


if __name__ == "__main__":
    main()
