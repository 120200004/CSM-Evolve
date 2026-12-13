import logging
import time
import os
import shutil
import json
import random
import base64
import pickle
from datetime import datetime
from pathlib import Path
import numpy as np

from config.circle_config import get_circle_config
from utils.circle_utils import (
    setup_logging, setup_phase_configs_if_missing,
    create_code_generation_client, create_profile_generation_client,
    initialize_algorithm_library
)


def prepare_run_config(config):
    output_root = Path(config["save_dir"])
    if not output_root.is_absolute():
        output_root = Path(__file__).resolve().parents[1] / output_root
    output_root = output_root.resolve()
    run_number = os.environ.get("CSM_EVOLVE_RUN")
    if run_number and run_number not in {"1", "2", "3"}:
        raise ValueError("CSM_EVOLVE_RUN must be 1, 2, or 3")
    if run_number and os.environ.get("CSM_EVOLVE_RUN_DIR"):
        raise ValueError("Set CSM_EVOLVE_RUN or CSM_EVOLVE_RUN_DIR, not both")
    run_dir = (Path(os.environ["CSM_EVOLVE_RUN_DIR"]).resolve()
               if os.environ.get("CSM_EVOLVE_RUN_DIR") else
               output_root / f"n{config['num_circles']}" / f"run_{int(run_number):02d}"
               if run_number else output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not run_dir.is_relative_to(output_root):
        raise ValueError("CSM_EVOLVE_RUN_DIR must be inside the circle results directory")
    if run_dir.exists():
        checkpoints = sorted(run_dir.glob("checkpoint_*/state.json"))
        if not checkpoints:
            live_library = run_dir / "algorithm_library"
            if not (live_library / "algorithms").is_dir():
                raise ValueError(f"Existing run has no complete checkpoint or initial library: {run_dir}")
            config["save_dir"] = str(run_dir)
            config["library_path"] = str(live_library)
            return config
        snapshot_library = checkpoints[-1].parent / "algorithm_library"
        if not snapshot_library.is_dir():
            raise ValueError(f"Checkpoint library is missing: {snapshot_library}")
        live_library = run_dir / "algorithm_library"
        if live_library.exists():
            snapshot_files = {p.relative_to(snapshot_library): p for p in snapshot_library.rglob("*") if p.is_file()}
            live_files = {p.relative_to(live_library): p for p in live_library.rglob("*")
                          if p.is_file() and "debug_profiles" not in p.relative_to(live_library).parts}
            if snapshot_files.keys() != live_files.keys() or any(
                p.read_bytes() != live_files[name].read_bytes() for name, p in snapshot_files.items()
            ):
                raise ValueError(f"Live library differs from checkpoint: {live_library}")
        else:
            shutil.copytree(snapshot_library, live_library)
        config["save_dir"] = str(run_dir)
        config["library_path"] = str(live_library)
        config["resume_state_path"] = str(checkpoints[-1])
        return config
    if run_number in {"2", "3"}:
        first_checkpoint = output_root / f"n{config['num_circles']}" / "run_01" / "checkpoint_000"
        if not (first_checkpoint / "state.json").is_file():
            raise ValueError("Run 1 must finish initialization before runs 2 and 3")
        run_dir.mkdir(parents=True)
        shutil.copytree(first_checkpoint, run_dir / "checkpoint_000")
        shutil.copytree(first_checkpoint / "algorithm_library", run_dir / "algorithm_library")
        state_path = run_dir / "checkpoint_000" / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        seed = 4200 + int(run_number)
        state["random_state"] = base64.b64encode(pickle.dumps(
            (random.Random(seed).getstate(), np.random.RandomState(seed).get_state())
        )).decode("ascii")
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        config["save_dir"] = str(run_dir)
        config["library_path"] = str(run_dir / "algorithm_library")
        config["resume_state_path"] = str(run_dir / "checkpoint_000" / "state.json")
        return config
    source_library = Path(__file__).resolve().parents[1] / "initial_algorithm_library"
    task_library = source_library / "n26_algorithms"
    if not task_library.is_dir():
        raise FileNotFoundError(task_library)
    manifest = json.loads((source_library / "algorithm_sources.json").read_text(encoding="utf-8"))
    task_key = "algorithms"
    sources = manifest[task_key]["algorithms"]
    if len(sources) != manifest[task_key]["algorithm_count"] or any(
            not (task_library / Path(name).name).is_file() for name in sources):
        raise ValueError(f"Incomplete initial algorithm library for {task_key}")
    run_dir.mkdir(parents=True, exist_ok=False)
    library_path = run_dir / "algorithm_library"
    target_algorithms = library_path / "algorithms"
    target_algorithms.mkdir(parents=True)
    for name in sources:
        shutil.copy2(task_library / Path(name).name, target_algorithms / Path(name).name)
    for source in (library_path / "algorithms").glob("*.py"):
        code = source.read_text(encoding="utf-8")
        code = code.replace("def run_packing():", "def _run_square_packing():", 1)
        wrapper = f'''\n\nimport numpy as np

def run_packing():
    packing = _run_square_packing()
    if len(packing) != 3:
        raise ValueError("Square packing must return three values")
    centers, radii = packing[:2]
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = {config["num_circles"]}
    if centers.shape != (n, 2) or radii.shape != (n,) or not np.isfinite(centers).all() or not np.isfinite(radii).all():
        raise ValueError("Invalid circle-packing output shape or values")
    return centers, radii, float(radii.sum())
'''
        if "# EVOLVE-BLOCK-END" in code:
            code = code.replace("# EVOLVE-BLOCK-END", wrapper + "\n# EVOLVE-BLOCK-END", 1)
        else:
            code += wrapper
        source.write_text(code, encoding="utf-8")
    config["save_dir"] = str(run_dir)
    config["library_path"] = str(run_dir / "algorithm_library")
    return config


def main():
    """Main entry point for the CSM-Evolve circle-packing solver."""
    start_time = time.time()
    logger = logging.getLogger(__name__)

    # Load the task configuration.
    logger.info("=" * 80)
    logger.info("CSM-Evolve circle-packing solver started")
    logger.info("=" * 80)

    config = get_circle_config()
    config["generations"] = int(os.environ.get("CSM_EVOLVE_GENERATIONS", config["generations"]))
    init_only = os.environ.get("CSM_EVOLVE_INIT_ONLY") == "1"
    config = prepare_run_config(config)
    run_number = os.environ.get("CSM_EVOLVE_RUN")
    if run_number:
        random.seed(4200 + int(run_number))
        np.random.seed(4200 + int(run_number))
        if init_only and run_number in {"2", "3"}:
            state_path = Path(config["save_dir"]) / "checkpoint_000" / "state.json"
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                state["random_state"] = base64.b64encode(
                    pickle.dumps((random.getstate(), np.random.get_state()))
                ).decode("ascii")
                state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    complete_generation = 0 if init_only else config["generations"]
    complete = Path(config["save_dir"]) / f"checkpoint_{complete_generation:03d}" / "state.json"
    if complete.is_file():
        state = json.loads(complete.read_text(encoding="utf-8"))
        return max(item["best_score"] for item in state["generation_stats"])

    # Initialize logging.
    log_file = setup_logging(config["save_dir"], config["log_level"])
    logger.info(f"Logging initialized")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Log level: {config['log_level']}")

    # Report the task configuration.
    logger.info("\nSolver configuration:")
    important_configs = [
        "region_size", "num_circles", "container_type",
        "generations", "num_runs", "max_retries", "save_dir"
    ]
    for key in important_configs:
        if key in config:
            logger.info(f"{key}: {config[key]}")

    # Configure the three-stage LLM system.
    logger.info("\nConfiguring the three-stage LLM system...")
    config = setup_phase_configs_if_missing(config)

    # Report the three-stage LLM configuration.
    logger.info("Three-stage LLM configuration:")
    phase_configs = config["phase_configs"]
    for phase_name, phase_config in phase_configs.items():
        logger.info(f"[{phase_name}]")
        logger.info(f"  Maximum tokens: {phase_config.get('llm_max_tokens', 0)}")
        logger.info(f"  Temperature: {phase_config.get('llm_temperature', 0.0):.2f}")

    # Report user-guided mutation settings.
    user_mutation_config = config.get("user_guided_mutation", {})
    if user_mutation_config.get("enabled", False):
        logger.info("\nUser-guided mutation:")
        logger.info("Enabled")
        focus_areas = user_mutation_config.get('innovation_focus_areas', [])
        if focus_areas:
            logger.info(f"Innovation focus ({len(focus_areas)} items):")
            for i, area in enumerate(focus_areas[:5], 1):
                logger.info(f" {i}. {area}")
        performance_targets = user_mutation_config.get('performance_targets', {})
        if performance_targets:
            logger.info("Performance targets:")
            for target, value in performance_targets.items():
                logger.info(f" - {target}: {value}")
        specific_ideas = user_mutation_config.get('specific_ideas', [])
        if specific_ideas:
            logger.info(f"Specific ideas ({len(specific_ideas)} items)")
            for i, idea in enumerate(specific_ideas[:3], 1):
                logger.info(f" {i}. {idea}")
    else:
        logger.info("\nUser-guided mutation: disabled")

    # Initialize the LLM clients.
    logger.info("\nInitializing LLM clients...")
    try:
        code_llm_client = create_code_generation_client(config)
        profile_llm_client = create_profile_generation_client(config)
        code_llm_client.log_dir = str(Path(config["save_dir"]) / "llm_logs")
        profile_llm_client.log_dir = code_llm_client.log_dir
        logger.info("LLM clients initialized")
    except Exception as e:
        logger.error(f"LLM client initialization failed: {e}")
        raise

    # Initialize the algorithm library and manager.
    logger.info("\nInitializing the algorithm library and profiles...")
    try:
        algorithm_library, library_manager = initialize_algorithm_library(
            code_llm_client, profile_llm_client,
            config["num_circles"], config
        )
        logger.info("Algorithm library initialized")
        library_status = library_manager.get_library_status()
        logger.info(f"Algorithm-library status: {library_status['total_algorithms']} algorithms")
        if library_status['best_algorithm'] != "None":
            logger.info(f"Current best algorithm: {library_status['best_algorithm']} (score: {library_status['best_score']:.10f})")
    except Exception as e:
        logger.error(f"Algorithm-library initialization failed: {e}")
        raise

    # Initialize the program database.
    logger.info("\nInitializing the program database...")
    try:
        from core.program_db import ProgramDatabase
        map_elites_bins_config = config.get("map_elites_bins")
        island_specialization_config = config.get("island_specialization", {})
        if not isinstance(map_elites_bins_config, dict):
            map_elites_bins_config = None
        # The score comparator prefers larger values.
        program_db = ProgramDatabase(
            map_elites_bins=map_elites_bins_config,
            score_compare_func=lambda new, old: new > old,
            feature_extractor=None,
            feature_key_generator=None,
            island_specialization=island_specialization_config,
            migration_strategy="adaptive_multi_criteria_enhanced",
        )
        logger.info("Program database initialized")
    except Exception as e:
        logger.error(f"Program-database initialization failed: {e}")
        raise

    # Create the CSM-Evolve framework instance.
    logger.info("\nCreating the CSM-Evolve framework instance...")
    try:
        from framwork.csm_evolve import CSMEvolve
        user_mutation_guide = config.get("user_guided_mutation", {})
        csm_evolve = CSMEvolve(
            region_size=config["region_size"],
            circle_radius=config["circle_radius"],
            num_circles=config["num_circles"],
            container_type=config["container_type"],
            llm_client=code_llm_client,
            program_db=program_db,
            algorithm_library=algorithm_library,
            library_manager=library_manager,
            save_dir=config["save_dir"],
            config=config,
            user_mutation_guide=user_mutation_guide
        )
        logger.info("CSM-Evolve framework created")
    except Exception as e:
        logger.error(f"CSM-Evolve framework creation failed: {e}")
        raise

    init_time = time.time() - start_time
    logger.info(f"\nAll components initialized in {init_time:.2f}s")

    # Run the evolution process.
    logger.info("\n" + "=" * 80)
    logger.info("Starting the CSM-Evolve evolution process")
    logger.info("=" * 80)

    generations = 0 if init_only else config.get("generations", 30)
    num_runs = config.get("evaluation_runs", 10)
    max_retries = config.get("max_retries", 1)

    logger.info(f"Evolution settings:")
    logger.info(f"Framework iterations: {generations}")
    logger.info(f"Evaluations per candidate algorithm: {num_runs}")
    logger.info(f"Maximum retries per iteration: {max_retries}")
    logger.info(f"Output directory: {os.path.abspath(config['save_dir'])}")
    logger.info(f"Three-stage optimization: enabled")

    evolution_start_time = time.time()
    try:
        final_best_score = csm_evolve.run(
            generations=generations,
            num_runs=num_runs,
            max_retries=max_retries
        )
        evolution_time = time.time() - evolution_start_time
        logger.info(f"Evolution process completed in {evolution_time:.2f}s")
    except Exception as e:
        logger.error(f"Evolution process failed: {e}")
        raise

    total_time = time.time() - start_time

    # Report final results.
    logger.info("\n" + "=" * 80)
    logger.info("Final result summary")
    logger.info("=" * 80)
    logger.info(f"Result:")
    if final_best_score != 0.0:
        logger.info(f"Best objective value (sum of radii): {final_best_score:.10f}")
    else:
        logger.info("Solver failed")
    logger.info(f"Timing:")
    logger.info(f"Total runtime: {total_time:.2f}s")
    logger.info(f"Initialization time: {init_time:.2f}s")
    logger.info(f"Evolution time: {evolution_time:.2f}s")

    # Report the final algorithm-library status.
    try:
        final_library_status = library_manager.get_library_status()
        logger.info(f"Final algorithm-library status:")
        logger.info(f"Algorithm count: {final_library_status['total_algorithms']}")
        logger.info(f"Valid performance records: {final_library_status['valid_performance_records']}")
        logger.info(f"Profile coverage: {final_library_status['coverage_rate']:.1%}")
        if final_library_status['best_algorithm'] != "None":
            logger.info(f"Best algorithm: {final_library_status['best_algorithm']}")
            logger.info(f"Best score: {final_library_status['best_score']:.10f}")
    except Exception as e:
        logger.warning(f"Could not retrieve final algorithm-library status: {e}")

    logger.info("\n" + "=" * 80)
    if final_best_score != 0.0:
        logger.info(f"Circle-packing task completed; best objective value: {final_best_score:.10f}")
    else:
        logger.info("Circle-packing task failed")
    logger.info("=" * 80)

    return final_best_score


if __name__ == "__main__":
    main()
