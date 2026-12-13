# Main entry point for the n=14, d=3 point-distribution task.
import logging
import time
import os
import shutil
import random
import pickle
from datetime import datetime
from pathlib import Path
import numpy as np

from config.point_config import get_point_config
from utils.point_utils import (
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
               output_root / f"run_{int(run_number):02d}"
               if run_number else output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not run_dir.is_relative_to(output_root):
        raise ValueError("CSM_EVOLVE_RUN_DIR must stay inside this task's results directory")
    if run_dir.exists():
        checkpoints = sorted(run_dir.glob("checkpoint_*/state.pkl"))
        live_library = run_dir / "algorithm_library"
        if checkpoints:
            snapshot = checkpoints[-1].parent / "algorithm_library"
            if not snapshot.is_dir():
                raise ValueError(f"Checkpoint library is missing: {snapshot}")
            if live_library.exists():
                shutil.rmtree(live_library)
            shutil.copytree(snapshot, live_library)
            config["resume_state_path"] = str(checkpoints[-1])
        elif not (live_library / "algorithms").is_dir():
            raise ValueError(f"Existing run has no complete checkpoint or initial library: {run_dir}")
        config["save_dir"] = str(run_dir)
        config["library_path"] = str(live_library)
        return config
    if run_number in {"2", "3"}:
        first_checkpoint = output_root / "run_01" / "checkpoint_000"
        if not (first_checkpoint / "state.pkl").is_file():
            raise ValueError("Run 1 must finish initialization before runs 2 and 3")
        run_dir.mkdir(parents=True)
        shutil.copytree(first_checkpoint, run_dir / "checkpoint_000")
        shutil.copytree(first_checkpoint / "algorithm_library", run_dir / "algorithm_library")
        seed = 4200 + int(run_number)
        state_path = run_dir / "checkpoint_000" / "state.pkl"
        state = pickle.loads(state_path.read_bytes())
        if state.get("generation") != 0:
            raise ValueError("Copied checkpoint is not Generation 0")
        rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)
        state["random_state"] = (rng.getstate(), np_rng.get_state())
        pending = state_path.with_suffix(".pkl.tmp")
        pending.write_bytes(pickle.dumps(state))
        pending.replace(state_path)
        config["save_dir"] = str(run_dir)
        config["library_path"] = str(run_dir / "algorithm_library")
        config["resume_state_path"] = str(run_dir / "checkpoint_000" / "state.pkl")
        return config
    run_dir.mkdir(parents=True, exist_ok=False)
    source_library = Path(__file__).resolve().parents[1] / "initial_algorithm_library"
    if not (source_library / "algorithms").is_dir():
        raise FileNotFoundError(source_library / "algorithms")
    shutil.copytree(source_library, run_dir / "algorithm_library")
    config["save_dir"] = str(run_dir)
    config["library_path"] = str(run_dir / "algorithm_library")
    return config


def main():
    """Main entry point for the CSM-Evolve point-distribution solver."""
    start_time = time.time()
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("CSM-Evolve point-distribution solver started")
    logger.info("Problem: place 14 points in the unit cube [0,1]×[0,1]×[0,1] and minimize (d_max/d_min)^2")
    logger.info("=" * 80)

    config = get_point_config()
    config["generations"] = int(os.environ.get("CSM_EVOLVE_GENERATIONS", config["generations"]))
    if os.environ.get("CSM_EVOLVE_INIT_ONLY") == "1":
        config["generations"] = 0
    config = prepare_run_config(config)
    run_number = os.environ.get("CSM_EVOLVE_RUN")
    if run_number:
        random.seed(4200 + int(run_number))
        np.random.seed(4200 + int(run_number))
    log_file = setup_logging(config["save_dir"], config["log_level"])
    logger.info(f"Logging initialized")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Log level: {config['log_level']}")
    if (Path(config["save_dir"]) / f"checkpoint_{config['generations']:03d}" / "state.pkl").is_file():
        logger.info("Requested run state is already complete; preserving its checkpoint and library.")
        return

    logger.info("\nSolver configuration:")
    important_configs = [
        "num_points", "dimension", "target_value", "generations", "num_runs", "max_retries", "save_dir"
    ]
    for key in important_configs:
        if key in config:
            logger.info(f"{key}: {config[key]}")

    logger.info("\nConfiguring the three-stage LLM system...")
    config = setup_phase_configs_if_missing(config)

    logger.info("Three-stage LLM configuration:")
    phase_configs = config["phase_configs"]
    for phase_name, phase_config in phase_configs.items():
        logger.info(f"[{phase_name}]")
        logger.info(f"  Maximum tokens: {phase_config.get('llm_max_tokens', 0)}")
        logger.info(f"  Temperature: {phase_config.get('llm_temperature', 0.0):.2f}")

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

    logger.info("\nInitializing the algorithm library and profiles...")
    try:
        algorithm_library, library_manager = initialize_algorithm_library(
            code_llm_client, profile_llm_client,
            num_points=config.get("num_points", 14),
            config=config
        )
        logger.info("Algorithm library initialized")
        library_status = library_manager.get_library_status()
        logger.info(f"Algorithm-library status: {library_status['total_algorithms']} algorithms")
        if library_status['best_algorithm'] != "None":
            logger.info(f"Current best algorithm: {library_status['best_algorithm']} (score: {library_status['best_score']:.10f})")
    except Exception as e:
        logger.error(f"Algorithm-library initialization failed: {e}")
        raise

    logger.info("\nInitializing the program database...")
    try:
        from core.program_db import ProgramDatabase
        map_elites_bins_config = config.get("map_elites_bins")
        island_specialization_config = config.get("island_specialization", {})
        if not isinstance(map_elites_bins_config, dict):
            map_elites_bins_config = None
        program_db = ProgramDatabase(
            map_elites_bins=map_elites_bins_config,
            score_compare_func=lambda new, old: new < old,
            feature_extractor=None,
            feature_key_generator=None,
            island_specialization=island_specialization_config,
            migration_strategy="adaptive_multi_criteria_enhanced",
        )
        logger.info("Program database initialized")
    except Exception as e:
        logger.error(f"Program-database initialization failed: {e}")
        raise

    logger.info("\nCreating the CSM-Evolve framework instance...")
    try:
        from framwork.csm_evolve import CSMEvolve
        csm_evolve = CSMEvolve(
            num_units=config.get("num_points", 14),
            llm_client=code_llm_client,
            program_db=program_db,
            algorithm_library=algorithm_library,
            library_manager=library_manager,
            save_dir=config["save_dir"],
            config=config
        )
        logger.info("CSM-Evolve framework created")
    except Exception as e:
        logger.error(f"CSM-Evolve framework creation failed: {e}")
        raise

    logger.info("\nInitializing the prompt sampler...")
    try:
        from core.prompt_sampler import PromptSampler
        prompt_sampler = PromptSampler(
            program_db=program_db,
            algorithm_library=algorithm_library,
            num_units=config.get("num_points", 14),
            library_manager=library_manager,
            llm_client=code_llm_client
        )
        logger.info("Prompt sampler initialized")
    except Exception as e:
        logger.error(f"Prompt-sampler initialization failed: {e}")
        raise

    logger.info("\nConnecting component references...")
    try:
        prompt_sampler.set_csm_evolve_reference(csm_evolve)
        csm_evolve.prompt_sampler = prompt_sampler
        logger.info("Connected PromptSampler to CSM-Evolve")
        csm_evolve._setup_component_references()
        logger.info("Component references connected")
    except Exception as e:
        logger.error(f"Component-reference setup failed: {e}")
        raise

    init_time = time.time() - start_time
    logger.info(f"\nAll components initialized in {init_time:.2f}s")

    logger.info("\n" + "=" * 80)
    logger.info("Starting the CSM-Evolve evolution process")
    logger.info("=" * 80)

    generations = config.get("generations", 30)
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
        final_best_score = float('inf')
        evolution_time = time.time() - evolution_start_time

    total_time = time.time() - start_time

    logger.info("\n" + "=" * 80)
    logger.info("Final result summary")
    logger.info("=" * 80)
    logger.info(f"Result:")
    if final_best_score != float('inf'):
        logger.info(f"Best objective value (combined score): {final_best_score:.10f}")
        # Compute the corresponding min/max distance ratio.
        if final_best_score > 0:
            min_max_ratio = 1.0 / (final_best_score ** 0.5)
            logger.info(f"Corresponding min/max distance ratio: {min_max_ratio:.10f}")
    else:
        logger.info("Solver failed")
    logger.info(f"Timing:")
    logger.info(f"Total runtime: {total_time:.2f}s")
    logger.info(f"Initialization time: {init_time:.2f}s")
    logger.info(f"Evolution time: {evolution_time:.2f}s")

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
    if final_best_score != float('inf'):
        logger.info(f"Point-distribution task completed; best objective value: {final_best_score:.10f}")
    else:
        logger.info("Point-distribution task failed")
    logger.info("=" * 80)

    return final_best_score


if __name__ == "__main__":
    main()
