# Main entry point for the Second Autocorrelation Inequality task.
import logging
import time
import os
import shutil
import random
import pickle
from datetime import datetime
from pathlib import Path
import numpy as np

from config.c2_config import get_c2_config
from framwork.csm_evolve import CSMEvolve
from utils.c2_utils import (
    setup_logging, validate_phase_configs, create_code_generation_client, create_profile_generation_client,
    initialize_algorithm_library
)


def prepare_run_config(config):
    output_root = Path(config['save_dir'])
    if not output_root.is_absolute():
        output_root = Path(__file__).resolve().parents[1] / output_root
    output_root = output_root.resolve()
    run_number = os.environ.get('CSM_EVOLVE_RUN')
    if run_number and run_number not in {'1', '2', '3'}:
        raise ValueError('CSM_EVOLVE_RUN must be 1, 2, or 3')
    if run_number and os.environ.get('CSM_EVOLVE_RUN_DIR'):
        raise ValueError('Set CSM_EVOLVE_RUN or CSM_EVOLVE_RUN_DIR, not both')
    run_dir = Path(os.environ['CSM_EVOLVE_RUN_DIR']).resolve() if os.environ.get('CSM_EVOLVE_RUN_DIR') else output_root / f'run_{int(run_number):02d}' if run_number else output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if not run_dir.is_relative_to(output_root):
        raise ValueError("CSM_EVOLVE_RUN_DIR must stay inside this task's results directory")
    if run_dir.exists():
        checkpoints = sorted(run_dir.glob('checkpoint_*/state.pkl'))
        live_library = run_dir / 'algorithm_library'
        if checkpoints:
            snapshot = checkpoints[-1].parent / 'algorithm_library'
            if not snapshot.is_dir():
                raise ValueError(f'Checkpoint library is missing: {snapshot}')
            if live_library.exists():
                shutil.rmtree(live_library)
            shutil.copytree(snapshot, live_library)
            config['resume_state_path'] = str(checkpoints[-1])
        elif not (live_library / 'algorithms').is_dir():
            raise ValueError(f'Existing run has no complete checkpoint or initial library: {run_dir}')
        config['save_dir'] = str(run_dir)
        config['library_path'] = str(live_library)
        return config
    if run_number in {'2', '3'}:
        first_checkpoint = output_root / 'run_01' / 'checkpoint_000'
        state_path = first_checkpoint / 'state.pkl'
        if not state_path.is_file():
            raise ValueError('Run 1 must finish initialization before runs 2 and 3')
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copytree(first_checkpoint, run_dir / 'checkpoint_000')
        shutil.copytree(first_checkpoint / 'algorithm_library', run_dir / 'algorithm_library')
        copied_state = run_dir / 'checkpoint_000' / 'state.pkl'
        state = pickle.loads(copied_state.read_bytes())
        seed = 4200 + int(run_number)
        state['random_state'] = (random.Random(seed).getstate(), np.random.RandomState(seed).get_state())
        copied_state.write_bytes(pickle.dumps(state))
        config['save_dir'] = str(run_dir)
        config['library_path'] = str(run_dir / 'algorithm_library')
        config['resume_state_path'] = str(copied_state)
        return config
    run_dir.mkdir(parents=True, exist_ok=False)
    source_library = Path(__file__).resolve().parents[1] / 'initial_algorithm_library'
    if not (source_library / 'algorithms').is_dir():
        raise FileNotFoundError(source_library / 'algorithms')
    shutil.copytree(source_library, run_dir / 'algorithm_library')
    config['save_dir'] = str(run_dir)
    config['library_path'] = str(run_dir / 'algorithm_library')
    return config


def main():
    """Main entry point for the CSM-Evolve Second Autocorrelation Inequality solver."""
    start_time = time.time()
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("CSM-Evolve Second Autocorrelation Inequality solver started")
    logger.info("Problem: maximize C2 using the sequence returned by construct_function")
    logger.info("Known lower bound C₂ = 0.962")
    logger.info("=" * 80)

    config = get_c2_config()
    init_only = os.environ.get("CSM_EVOLVE_INIT_ONLY") == "1"
    config["generations"] = 0 if init_only else int(os.environ.get("CSM_EVOLVE_GENERATIONS", config["generations"]))
    config = prepare_run_config(config)
    run_number = os.environ.get("CSM_EVOLVE_RUN")
    if run_number:
        random.seed(4200 + int(run_number))
        np.random.seed(4200 + int(run_number))
    if (Path(config["save_dir"]) / f"checkpoint_{config['generations']:03d}" / "state.pkl").is_file():
        return

    log_file = setup_logging(config["save_dir"], config["log_level"])
    logger.info(f"Logging initialized")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Log level: {config['log_level']}")

    logger.info("\nSolver configuration:")
    important_configs = [
        "target_value", "generations", "evaluation_runs", "max_retries", "save_dir"
    ]
    for key in important_configs:
        if key in config:
            logger.info(f"{key}: {config[key]}")

    logger.info("\nConfiguring the three-stage LLM system...")
    if not validate_phase_configs(config):
        raise ValueError("Incomplete phase configuration; refusing to replace the configured model or API.")

    logger.info("Three-stage LLM configuration:")
    phase_configs = config["phase_configs"]
    for phase_name, phase_config in phase_configs.items():
        logger.info(f"[{phase_name}]")
        logger.info(f"  Maximum tokens: {phase_config.get('llm_max_tokens', 0)}")
        logger.info(f"  Temperature: {phase_config.get('llm_temperature', 0.0):.2f}")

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
    else:
        logger.info("\nUser-guided mutation: disabled")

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
            config=config
        )
        logger.info("Algorithm library initialized")
        library_status = library_manager.get_library_status()
        logger.info(f"Algorithm-library status: {library_status['total_algorithms']} algorithms")
        if library_status['best_algorithm'] != "None":
            logger.info(f"Current best algorithm: {library_status['best_algorithm']} (C₂ = {library_status['best_score']:.6f})")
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
            score_compare_func=lambda new, old: new > old,  # Larger C2 values are better.
            island_specialization=island_specialization_config
        )
        logger.info("Program database initialized")
    except Exception as e:
        logger.error(f"Program-database initialization failed: {e}")
        raise

    logger.info("\nCreating the CSM-Evolve framework instance...")
    try:
        user_mutation_guide = config.get("user_guided_mutation", {})
        csm_evolve = CSMEvolve(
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
        raise

    total_time = time.time() - start_time

    logger.info("\n" + "=" * 80)
    logger.info("Final result summary")
    logger.info("=" * 80)
    logger.info(f"Result:")
    if final_best_score > 0:
        logger.info(f"Best C2 value: {final_best_score:.6f}")
        if final_best_score > 0.962:
            logger.info(f"The known benchmark value 0.962 was exceeded.")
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
            logger.info(f"Best C2 value: {final_library_status['best_score']:.6f}")
    except Exception as e:
        logger.warning(f"Could not retrieve final algorithm-library status: {e}")

    logger.info("\n" + "=" * 80)
    if final_best_score > 0:
        logger.info(f"Second Autocorrelation Inequality task completed; final C2 = {final_best_score:.6f}")
    else:
        logger.info("Second Autocorrelation Inequality Solver failed")
    logger.info("=" * 80)

    return final_best_score


if __name__ == "__main__":
    main()
