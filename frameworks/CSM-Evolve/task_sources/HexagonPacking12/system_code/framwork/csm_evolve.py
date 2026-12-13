# CSM-Evolve framework for hexagon packing (minimize the outer side length).
import logging
import math
import os
import re
import textwrap
import time
import subprocess
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import checkpoint_state
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config.hexagon_config import get_hexagon_config
from core.code_applier import CodeApplier
from core.evaluator import evaluate as evaluate_program
from core.llm_client import LLMClient
from core.program_db import ProgramDatabase
from core.prompt_sampler import PromptSampler, _GEOMETRY_HELPER_CODE

logger = logging.getLogger(__name__)

TEMP_CODE_FILE = "temp_code.py"
TEMP_RUNNER_FILE = "temp_runner.py"

# Initial code template with {n} as a placeholder for the number of hexagons
INITIAL_HEXAGON_CODE_TEMPLATE = (
    '# EVOLVE-BLOCK-START\n'
    '"""Initial greedy-placement algorithm."""\n'
    'import numpy as np\nimport random\nimport math\n\n'
    + _GEOMETRY_HELPER_CODE
    + '\n\ndef run_packing():\n'
    '    n = {n}\n'
    '    # Simple hexagonal-grid initialization\n'
    '    sqrt3 = math.sqrt(3)\n'
    '    spacing = 2.05  # Slightly greater than twice the side length to avoid overlap\n'
    '    centers_list = []\n'
    '    angles_list = []\n'
    '    # Generate hexagonal-grid points\n'
    '    max_rings = int(math.ceil(math.sqrt(n))) + 2\n'
    '    candidates = [(0.0, 0.0)]\n'
    '    for ring in range(1, max_rings):\n'
    '        for side in range(6):\n'
    '            for pos in range(ring):\n'
    '                angle = math.pi / 3 * side + math.pi / 3\n'
    '                cx = ring * spacing * math.cos(math.pi / 3 * side)\n'
    '                cy = ring * spacing * math.sin(math.pi / 3 * side)\n'
    '                dx = pos * spacing * math.cos(angle)\n'
    '                dy = pos * spacing * math.sin(angle)\n'
    '                candidates.append((cx + dx, cy + dy))\n'
    '    # Sort by distance from the origin and take the nearest n points\n'
    '    candidates.sort(key=lambda p: p[0]**2 + p[1]**2)\n'
    '    for i in range(min(n, len(candidates))):\n'
    '        centers_list.append(candidates[i])\n'
    '        angles_list.append(0.0)\n'
    '    while len(centers_list) < n:\n'
    '        centers_list.append((random.uniform(-3, 3), random.uniform(-3, 3)))\n'
    '        angles_list.append(0.0)\n'
    '    centers = np.array(centers_list[:n])\n'
    '    side_lengths = np.ones(n)\n'
    '    angles = np.array(angles_list[:n])\n'
    '    outer_side = compute_min_outer_side(centers, side_lengths, angles)\n'
    '    if not is_valid_packing(centers, side_lengths, outer_side, angles):\n'
    '        for expansion in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:\n'
    '            test_side = outer_side + expansion\n'
    '            if is_valid_packing(centers, side_lengths, test_side, angles):\n'
    '                outer_side = test_side\n'
    '                break\n'
    '    return centers, side_lengths, outer_side, angles\n'
    '# EVOLVE-BLOCK-END\n'
)

@dataclass
class GenerationStats:
    generation: int
    best_score: float
    mean_score: float
    std_score: float
    success_count: int
    total_runs: int
    success_rate: float
    code_length: int
    error_msg: str
    run_scores: List[float]
    quality_score: float
    timestamp: str


class CSMEvolve:
    def __init__(self,
                 num_units: int,
                 llm_client: LLMClient,
                 program_db: ProgramDatabase,
                 algorithm_library,
                 library_manager=None,
                 save_dir: str = "hexagon_results",
                 config=None):
        self.num_units = num_units
        self.llm_client = llm_client
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.library_manager = library_manager
        self.save_dir = save_dir
        self.config = config or get_hexagon_config()
        if self.library_manager:
            self.library_manager.config = self.config
        self.prompt_sampler = PromptSampler(program_db, algorithm_library, num_units,
                                            library_manager, llm_client)
        self.code_applier = CodeApplier()
        self._setup_component_references()
        self.current_code = self._initialize_current_code()
        self.phase_clients = {}
        self.generation_stats: List[GenerationStats] = []
        self.best_positions_history: List[List[Tuple[float, float]]] = []
        self.best_codes_history: List[str] = []
        self._last_phase0_data: Optional[Dict] = None
        self._current_generation = 0
        self._consecutive_no_improvement = 0
        os.makedirs(save_dir, exist_ok=True)
        llm_log_config = self.config.get("llm_logging", {})
        if llm_log_config.get("enabled", True):
            llm_log_dir = llm_log_config.get("log_dir", "llm_logs")
            full_llm_log_dir = os.path.join(save_dir, llm_log_dir)
            os.makedirs(full_llm_log_dir, exist_ok=True)
            logger.info(f"LLM log directory: {os.path.abspath(full_llm_log_dir)}")
        logger.info(f"CSM-Evolve initialization completed; results are saved to: {os.path.abspath(save_dir)}")

    def _setup_component_references(self):
        if hasattr(self, '_components_initialized') and self._components_initialized:
            return
        try:
            if hasattr(self.prompt_sampler, 'set_csm_evolve_reference'):
                self.prompt_sampler.set_csm_evolve_reference(self)
            if hasattr(self.prompt_sampler, 'llm_client'):
                self.prompt_sampler.llm_client = self.llm_client
            if self.library_manager and hasattr(self.prompt_sampler, 'library_manager'):
                self.prompt_sampler.library_manager = self.library_manager
            self._components_initialized = True
            logger.info("Component references configured")
        except Exception as e:
            logger.error(f"Failed to configure component references: {e}")
            self._components_initialized = True

    def _evaluate_code(self, code: str, num_runs: int = 10) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        """Return (best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_outer_side)."""
        logger.info(f"Evaluating code ({num_runs} runs)...")
        start_time = time.time()
        run_scores = []
        run_outer_sides = []
        best_score = float('inf')
        best_outer_side = float('inf')
        error_msg = ""

        for run in range(num_runs):
            try:
                # Perform the final check before writing the file.
                final_code = code
                if 'compute_min_outer_side' not in final_code:
                    final_code = self.code_applier._ensure_geometry_helpers(final_code)
                if not self._quick_syntax_check(final_code):
                    logger.error(f"Code syntax check failed on run {run}; skipping this run")
                    run_scores.append(float('inf'))
                    run_outer_sides.append(float('inf'))
                    continue

                with open(TEMP_CODE_FILE, 'w', encoding='utf-8') as f:
                    f.write(final_code)

                try:
                    result_dict = evaluate_program(TEMP_CODE_FILE, num_units=self.num_units)
                finally:
                    if os.path.exists(TEMP_CODE_FILE):
                        os.unlink(TEMP_CODE_FILE)

                score = result_dict.get("combined_score", float('inf'))
                outer_side = result_dict.get("outer_side", float('inf'))
                validity = result_dict.get("validity", 0.0)

                run_scores.append(score)
                run_outer_sides.append(outer_side)

                if validity >= 0.5 and score < best_score:
                    best_score = score
                    best_outer_side = outer_side
            except Exception as e:
                logger.error(f"Evaluation error (run{run} attempt): {e}")
                run_scores.append(float('inf'))
                run_outer_sides.append(float('inf'))

        valid_scores = [s for s in run_scores if s != float('inf')]
        if not valid_scores:
            return float('inf'), float('inf'), f"All {num_runs} runs failed", [float('inf')] * num_runs, [], 0.0, float(
                'inf')

        mean_score = np.mean(valid_scores)
        best_score = min(valid_scores)
        quality_score = len(valid_scores) / num_runs
        evaluation_time = time.time() - start_time

        best_positions = []
        if best_score != float('inf'):
            positions = self._get_positions_from_code(code)
            if positions:
                best_positions = positions

        logger.info(
            f"Evaluation complete - best score: {best_score:.10f}, mean score: {mean_score:.10f},"
                f"success rate: {quality_score:.2%}, elapsed time: {evaluation_time:.2f}s, outer side length: {best_outer_side:.10f}")

        return best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_outer_side

    def _initialize_current_code(self) -> str:
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                if library_status["total_algorithms"] > 0:
                    best_algorithm_name = library_status["best_algorithm"]
                    if best_algorithm_name and best_algorithm_name != "None":
                        best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
                        if best_code and 'run_packing' in best_code:
                            best_score = library_status["best_score"]
                            logger.info(f"Loaded the best algorithm from the library: {best_algorithm_name} (Score: {best_score:.10f})")
                            return best_code
            except Exception as e:
                logger.warning(f"Failed to load the best algorithm from the library: {e}")
        initial_code = INITIAL_HEXAGON_CODE_TEMPLATE.format(n=self.num_units)
        logger.info("Using the dynamically generated default initial code")
        return initial_code

    def _record_generation_stats(self, gen: int, best_score: float, mean_score: float, run_scores: List[float],
                                 error_msg: str, quality_score: float = 0.0) -> None:
        valid_scores = [s for s in run_scores if s != float('inf')]
        stats = GenerationStats(
            generation=gen,
            best_score=best_score,
            mean_score=mean_score,
            std_score=np.std(valid_scores) if len(valid_scores) > 1 else 0.0,
            success_count=len(valid_scores),
            total_runs=len(run_scores),
            success_rate=len(valid_scores) / len(run_scores) if run_scores else 0.0,
            code_length=len(self.current_code.splitlines()),
            error_msg=error_msg,
            run_scores=run_scores,
            quality_score=quality_score,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        self.generation_stats.append(stats)
        self.best_positions_history.append([])
        if gen == 0 or (len(self.generation_stats) == 1) or (
                best_score < self.generation_stats[-2].best_score if len(self.generation_stats) > 1 else True):
            self.best_codes_history.append(self.current_code)
            logger.info(f"🟢 Recorded new best code: generation {gen},, Score={best_score:.10f}")
        else:
            self.best_codes_history.append(
                self.best_codes_history[-1] if self.best_codes_history else self.current_code)
        logger.info(
            f"Generation {gen} statistics: best score={best_score:.10f}, success rate={stats.success_rate:.1%}, code length={stats.code_length} lines")

    def _save_generation_results(self, gen: int, current_best: float):
        logger.info(f"💾 Preparing to save results for generation {gen}: Score={current_best:.10f}")
        save_code = self.current_code
        self._save_generation_best_code(gen, save_code, current_best)

    def _save_generation_best_code(self, gen: int, code: str, best_score: float) -> None:
        logger.info(f"Saving the best result for generation {gen}: Score={best_score:.10f}")
        gen_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(gen_dir, exist_ok=True)
        code_file = os.path.join(gen_dir, f"best_code_gen_{gen:03d}_score{best_score:.10f}.py")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(f"# Hexagon-packing solver - best result for generation {gen}(Score:{best_score:.10f})\n")
            f.write(f"# Generated at:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n")
            f.write(code)
        logger.info(f"✅ Best code for generation {gen} saved:{code_file}")

        result = self._get_packing_result_from_code(code)
        if result:
            centers, side_lengths, outer_side = result
            self._plot_single_positions(gen_dir, gen, centers, side_lengths, best_score, outer_side)
        else:
            logger.warning(f"No valid positions were available for generation {gen}; skipping the plot")

    def _is_valid_score(self, score: float) -> bool:
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 10)

    def _get_phase_client(self, phase_name: str, generation: int = None, attempt: int = 0) -> LLMClient:
        phase_mapping = {
            "0_diagnosis": "phase0_diagnosis",
            "1_selection": "phase1_selection",
            "2_generation": "phase2_generation"
        }
        normalized_phase = phase_mapping.get(phase_name, phase_name)
        current_gen = generation if generation is not None else self._current_generation
        cache_key = f"{normalized_phase}_gen{current_gen}"
        if cache_key in self.phase_clients:
            client = self.phase_clients[cache_key]
            client.generation = current_gen
            client.phase = normalized_phase
            client.attempt = attempt
            return client
        try:
            phase_configs = self.config.get("phase_configs", {})
            phase_config = phase_configs.get(normalized_phase, {})
            main_config = self.config
            log_config = self.config.get("llm_logging", {})
            log_enabled = log_config.get("enabled", True)
            log_dir = log_config.get("log_dir", "llm_logs")
            full_log_dir = os.path.join(self.save_dir, log_dir)
            if log_enabled:
                os.makedirs(full_log_dir, exist_ok=True)
            phase_client = LLMClient(
                base_url=phase_config.get("llm_base_url",
                                          main_config.get("llm_base_url", "")),
                model=phase_config.get("llm_model", main_config.get("llm_model", "")),
                api_key=phase_config.get("llm_api_key", main_config.get("llm_api_key", "")),
                max_tokens=phase_config.get("llm_max_tokens", main_config.get("llm_max_tokens", 4096)),
                temperature=phase_config.get("llm_temperature", main_config.get("llm_temperature", 0.3)),
                top_p=phase_config.get("llm_top_p", main_config.get("llm_top_p", 0.8)),
                stream=phase_config.get("llm_stream", False),
                timeout=phase_config.get("llm_timeout", 300),
                frequency_penalty=phase_config.get("llm_frequency_penalty", 0.0),
                presence_penalty=phase_config.get("llm_presence_penalty", 0.0),
                top_k=phase_config.get("llm_top_k", 50),
                repetition_penalty=phase_config.get("llm_repetition_penalty", 1.0),
                typical_p=phase_config.get("llm_typical_p", 1.0),
                do_sample=phase_config.get("llm_do_sample", True),
                encoder_repetition_penalty=phase_config.get("llm_encoder_repetition_penalty", 1.0),
                length_penalty=phase_config.get("llm_length_penalty", 1.0),
                client_type=normalized_phase,
                early_stopping=phase_config.get("llm_early_stopping"),
                num_beams=phase_config.get("llm_num_beams"),
                no_repeat_ngram_size=phase_config.get("llm_no_repeat_ngram_size"),
                diversity_penalty=phase_config.get("llm_diversity_penalty"),
                bad_words_ids=phase_config.get("llm_bad_words_ids"),
                reasoning_effort=phase_config.get("llm_reasoning_effort"),
                enable_thinking=phase_config.get("llm_enable_thinking")
            )
            phase_client.generation = current_gen
            phase_client.phase = normalized_phase
            phase_client.attempt = attempt
            phase_client.log_enabled = log_enabled
            phase_client.log_dir = full_log_dir
            self.phase_clients[cache_key] = phase_client
            logger.info(f"Created a dedicated {normalized_phase} client ( {current_gen})")
            return phase_client
        except Exception as e:
            logger.error(f"Failed to create a dedicated {normalized_phase} client: {e}")
            return self.llm_client

    def _validate_and_evaluate_algorithm(self, algorithm_name: str, code: str, num_runs: int = None) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        """Return (best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_outer_side)."""
        if num_runs is None:
            num_runs = self.config.get("evaluation_runs", 10)
        if not code or not code.strip():
            logger.warning(f"Algorithm evaluation [{algorithm_name}]: code is empty")
            return float('inf'), float('inf'), "Code is empty", [float('inf')] * num_runs, [], 0.0, float('inf')
        if 'run_packing' not in code:
            logger.warning(f"Algorithm evaluation [{algorithm_name}]: missing run_packing function")
            return float('inf'), float('inf'), "Missing  run_packing  function", [float('inf')] * num_runs, [], 0.0, float('inf')

        # Perform a syntax precheck.
        if not self._quick_syntax_check(code):
            logger.warning(f"❌ Algorithm [{algorithm_name}] failed the syntax check; skipping evaluation")
            return float('inf'), float('inf'), "Syntax error", [float('inf')] * num_runs, [], 0.0, float('inf')

        try:
            logger.info(f"Evaluating algorithm [{algorithm_name}]...")
            best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_outer_side = self._evaluate_code(
                code, num_runs=num_runs
            )
            if not self._is_valid_score(best_score):
                logger.warning(f"Algorithm evaluation [{algorithm_name}] returned an invalid score: {best_score}")
                return float('inf'), float('inf'), "Invalid evaluation result", [float('inf')] * num_runs, [], 0.0, float('inf')
            valid_scores = [s for s in run_scores if s != float('inf')]
            success_rate = len(valid_scores) / len(run_scores) if run_scores else 0
            logger.info(
                f"Algorithm evaluation [{algorithm_name}] completed: score={best_score:.10f}, success rate={success_rate:.1%}, outer side length={best_outer_side:.10f}")

            # Update only the PromptSampler's algorithm scorer, not the library manager.
            if hasattr(self.prompt_sampler, 'algorithm_scorer'):
                current_score = self.prompt_sampler.algorithm_scorer.performance_records.get(algorithm_name,
                                                                                             float('inf'))
                if best_score < current_score:
                    self.prompt_sampler.algorithm_scorer.performance_records[algorithm_name] = best_score

            return best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_outer_side
        except Exception as e:
            logger.error(f"Algorithm evaluation [{algorithm_name}] validation error: {e}")
            return float('inf'), float('inf'), f"Evaluation error: {str(e)}", [float('inf')] * num_runs, [], 0.0, float('inf')

    def _update_performance_records_after_evaluation(self, algorithm_name: str, best_score: float):
        try:
            if not self._is_valid_score(best_score):
                return
            is_real_algorithm = False
            try:
                if self.algorithm_library:
                    algo_names = self.algorithm_library.get_algorithm_names()
                    algo_names_str = {str(name).strip() for name in algo_names if name}
                    is_real_algorithm = algorithm_name in algo_names_str
            except Exception:
                is_real_algorithm = False
            if (self.prompt_sampler.algorithm_scorer and
                    hasattr(self.prompt_sampler.algorithm_scorer, 'performance_records')):
                current_score = self.prompt_sampler.algorithm_scorer.performance_records.get(algorithm_name, float('inf'))
                if best_score < current_score:
                    self.prompt_sampler.algorithm_scorer.performance_records[algorithm_name] = best_score
            if (is_real_algorithm and self.library_manager and
                    hasattr(self.library_manager, 'performance_records')):
                current_score = self.library_manager.performance_records.get(algorithm_name, float('inf'))
                if best_score < current_score:
                    self.library_manager.performance_records[algorithm_name] = best_score
        except Exception as e:
            logger.warning(f"Failed to update performance records for {algorithm_name}: {e}")

    def _get_real_current_best(self, fallback_best: float) -> float:
        try:
            if self.library_manager:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                if self._is_valid_score(library_best):
                    return library_best
            if self.generation_stats:
                historical_best = min(stat.best_score for stat in self.generation_stats)
                if self._is_valid_score(historical_best):
                    return historical_best
            return fallback_best if self._is_valid_score(fallback_best) else float('inf')
        except Exception as e:
            logger.warning(f"Failed to retrieve the current best score: {e}, using the fallback score: {fallback_best:.10f}")
            return fallback_best

    def _process_crossover_line_enhanced(self, crossover_code: str, algorithm_info: Dict, num_runs: int,
                                         current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'crossover_algorithm')
        logger.info(f"🔄 [Crossover-line processing] Processing algorithm: {algorithm_name}")
        if not crossover_code.strip():
            logger.warning("⚠️ Crossover-improvement code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        crossover_best, crossover_mean, crossover_error, crossover_runs, crossover_positions, crossover_quality, crossover_outer_side = self._validate_and_evaluate_algorithm(
            algorithm_name, crossover_code, num_runs=num_runs
        )
        if (crossover_best == float('inf') or not self._is_valid_score(crossover_best)):
            logger.warning(f"❌ Crossover-code execution failed; regeneration is required: {algorithm_name} - {crossover_error}")
            self._restore_original_state(original_state)
            return False, True, float('inf')

        new_crossover_code = crossover_code
        # improvement rate = (old - new) / old
        performance_improvement = (current_best - crossover_best) / current_best if current_best != float('inf') else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("crossover_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold
        should_save_to_library = self._check_library_save_condition(crossover_best)

        if should_adopt_for_performance:
            self.current_code = new_crossover_code
            self._record_generation_stats(
                self._current_generation,
                crossover_best,
                crossover_mean,
                crossover_runs,
                crossover_error,
                crossover_quality
            )
            self.program_db.add(self.current_code, crossover_best, crossover_mean)
            logger.info(f"🎉 [Crossover-line accepted] {algorithm_name} - Performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                crossover_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ [Crossover-line rejected] did not meet the improvement threshold: {performance_improvement:.10%} < {performance_threshold:.10%}")

        if should_save_to_library and self.library_manager:
            try:
                save_code = new_crossover_code if should_adopt_for_performance else crossover_code
                success = self.library_manager.process_crossover_algorithm(
                    algorithm_name, save_code, crossover_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Crossover algorithm '{algorithm_name}' added to the algorithm library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the crossover algorithm to the library: {e}")

        return should_adopt_for_performance, False, crossover_best

    def _process_innovation_line_enhanced(self, mutation_code: str, algorithm_info: Dict, num_runs: int,
                                          current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'mutation_algorithm')
        logger.info(f"🧬 [Mutation-line processing] Processing algorithm: {algorithm_name}")
        if not mutation_code.strip():
            logger.warning("⚠️ Modified-algorithm code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        mutation_best, mutation_mean, mutation_error, mutation_runs, mutation_positions, mutation_quality, mutation_outer_side = self._validate_and_evaluate_algorithm(
            algorithm_name, mutation_code, num_runs=num_runs
        )
        if (mutation_best == float('inf') or not self._is_valid_score(mutation_best)):
            logger.warning(f"❌ Modified-algorithm execution failed; regeneration is required: {algorithm_name} - {mutation_error}")
            self._restore_original_state(original_state)
            return False, True, float('inf')
        new_mutation_code = mutation_code
        performance_improvement = (current_best - mutation_best) / current_best if current_best != float('inf') else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("innovation_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold
        should_save_to_library = self._check_library_save_condition(mutation_best, "innovation")
        if should_adopt_for_performance:
            self.current_code = new_mutation_code
            self._record_generation_stats(
                self._current_generation,
                mutation_best,
                mutation_mean,
                mutation_runs,
                mutation_error,
                mutation_quality
            )
            self.program_db.add(self.current_code, mutation_best, mutation_mean)
            logger.info(f"🎉 Mutation line accepted: {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                mutation_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ Mutation line rejected: improvement {performance_improvement:.10%} did not meet threshold {performance_threshold:.10%}")
        if should_save_to_library and self.library_manager:
            try:
                save_code = self.current_code if should_adopt_for_performance else mutation_code
                success = self.library_manager.process_innovative_algorithm(
                    algorithm_name, save_code, mutation_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Modified algorithm '{algorithm_name}' added to the algorithm library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the modified algorithm to the library: {e}")
        return should_adopt_for_performance, False, mutation_best

    def _process_greedy_line_enhanced(self, greedy_code: str, algorithm_info: Dict, num_runs: int,
                                      current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'greedy_algorithm')
        logger.info(f"🎯 [Greedy-line processing] Processing algorithm: {algorithm_name}")
        if not greedy_code.strip():
            logger.warning("⚠️ Greedy-improvement code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        greedy_best, greedy_mean, greedy_error, greedy_runs, greedy_positions, greedy_quality, greedy_outer_side = self._validate_and_evaluate_algorithm(
            algorithm_name, greedy_code, num_runs=num_runs
        )
        if (greedy_best == float('inf') or not self._is_valid_score(greedy_best)):
            logger.warning(f"❌ Greedy-line code execution failed; regeneration is required: {algorithm_name} - {greedy_error}")
            self._restore_original_state(original_state)
            return False, True, float('inf')
        new_greedy_code = greedy_code
        if not new_greedy_code or 'run_packing' not in new_greedy_code:
            logger.error("❌ Greedy-line code is invalid; retaining the existing code")
            self._restore_original_state(original_state)
            return False, False, greedy_best

        # Compute the performance improvement rate (lower is better).
        performance_improvement = (current_best - greedy_best) / current_best if current_best != float('inf') else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("greedy_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold

        # Get the current best score in the library for the insertion check.
        library_best = float('inf')
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                logger.info(f"Greedy-line save check: current score={greedy_best:.10f}, best in library={library_best:.10f}")
            except Exception as e:
                logger.warning(f"Failed to retrieve library status: {e}")
                library_best = float('inf')

        # Insert only if the score is strictly better than the current library best (lower is better).
        should_save_to_library = greedy_best < library_best

        if should_adopt_for_performance:
            self.current_code = new_greedy_code
            self._record_generation_stats(
                self._current_generation,
                greedy_best,
                greedy_mean,
                greedy_runs,
                greedy_error,
                greedy_quality
            )
            self.program_db.add(self.current_code, greedy_best, greedy_mean)
            logger.info(f"🎉 [Greedy-line accepted] {algorithm_name} - Performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                greedy_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ [Greedy-line rejected] did not meet the improvement threshold: {performance_improvement:.10%} < {performance_threshold:.10%}")

        # Add the algorithm whenever it is better than the current library best, whether or not it was adopted.
        if should_save_to_library and self.library_manager:
            try:
                save_code = new_greedy_code if should_adopt_for_performance else greedy_code
                success = self.library_manager.process_greedy_algorithm(
                    algorithm_name, save_code, greedy_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Greedy-improved algorithm '{algorithm_name}' added to the algorithm library and replaced the best algorithm")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the greedy algorithm to the library: {e}")

        return should_adopt_for_performance, False, greedy_best

    def _save_current_state(self):
        return {
            'current_code': self.current_code,
            'stats_length': len(self.generation_stats),
            'codes_length': len(self.best_codes_history),
            'positions_length': len(self.best_positions_history)
        }

    def _restore_original_state(self, original_state):
        self.current_code = original_state['current_code']
        while len(self.generation_stats) > original_state['stats_length']:
            self.generation_stats.pop()
        while len(self.best_codes_history) > original_state['codes_length']:
            self.best_codes_history.pop()
        while len(self.best_positions_history) > original_state['positions_length']:
            self.best_positions_history.pop()

    def _check_library_save_condition(self, performance_score: float,
                                      line_type: str = "crossover") -> bool:
        if not self.library_manager:
            return False
        try:
            library_status = self.library_manager.get_library_status()
            max_size = self.library_manager.config.get("max_library_size", 30)
            current_count = library_status["total_algorithms"]

            if line_type == "greedy":
                best_score = library_status.get("best_score", float('inf'))
                if performance_score < best_score:
                    logger.info(f"Greedy lineSave condition met: better than the current best algorithm ({performance_score:.10f} < {best_score:.10f})")
                    return True
                else:
                    logger.info(
                        f"Greedy-line save condition not met: not better than the current best algorithm ({performance_score:.10f} >= {best_score:.10f})")
                    return False

            elif line_type == "innovation":
                if current_count < max_size:
                    logger.info(f"Modified-line save condition met: the library is not full ({current_count}/{max_size}); saving directly")
                    return True
                else:
                    worst_score = library_status.get("worst_score", -float('inf'))
                    if performance_score < worst_score:
                        logger.info(f"Modified-line save condition met: better than the worst algorithm ({performance_score:.10f} < {worst_score:.10f})")
                        return True
                    else:
                        logger.info(
                            f"Modified-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False

            else:  # Crossover or another line.
                if current_count < max_size:
                    worst_score = library_status.get("worst_score", -float('inf'))
                    if performance_score < worst_score:
                        logger.info(f"Crossover lineSave condition met: better than the worst algorithm ({performance_score:.10f} < {worst_score:.10f})")
                        return True
                    else:
                        logger.info(
                            f"Crossover-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False
                else:
                    worst_score = library_status.get("worst_score", -float('inf'))
                    if performance_score < worst_score:
                        logger.info(f"Crossover lineSave condition met: better than the worst algorithm ({performance_score:.10f} < {worst_score:.10f})")
                        return True
                    else:
                        logger.info(
                            f"Crossover-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False
        except Exception as e:
            logger.warning(f"Failed to check algorithm-library status: {e}")
            return False

    def _execute_phase2_generation(self, num_runs: int,
                                   current_best: float,
                                   phase1_selection: Dict[str, Any],
                                   phase0_diagnosis: Dict[str, Any]) -> bool:
        logger.info("💻 [Phase 2 - code generation] Starting focused generation for the three lines")
        line_name_mapping = {'crossover': 'crossover', 'mutation': 'mutation', 'greedy': 'greedy'}
        max_code_retries = 2
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Phase 2 uses the current best score: {real_current_best:.10f}")
        line_states = {
            'crossover': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': float('inf')
            },
            'mutation': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': float('inf')
            },
            'greedy': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': float('inf')
            }
        }
        actual_improvement = False
        best_score_in_phase = real_current_best

        for line_name in ['crossover', 'mutation', 'greedy']:
            strategy_key = {'crossover': 'crossover_strategy', 'mutation': 'mutation_strategy'}.get(line_name)
            if strategy_key and not phase1_selection.get(strategy_key):
                logger.warning(f"Skipping the {line_name} path because its strategy is unavailable")
                line_states[line_name]['skipped'] = True
                continue
            if not line_states[line_name]['need_retry']:
                continue
            logger.info(f"🎯 Starting focused generation for {line_name}-line code...")
            retry_feedback = ""
            for code_attempt in range(max_code_retries):
                line_states[line_name]['retry_count'] = code_attempt + 1
                line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
                try:
                    phase_client = self._get_phase_client("2_generation",
                                                          generation=self._current_generation,
                                                          attempt=code_attempt)
                    target_line = line_name_mapping[line_name]
                    phase2_prompt = self.prompt_sampler.phase2_code_generation(
                        phase1_strategy=phase1_selection,
                        target_line=target_line,
                        phase0_diagnosis=phase0_diagnosis
                    )
                    if not phase2_prompt or not isinstance(phase2_prompt, str):
                        logger.error(f"❌ {line_name}line-prompt generation failed")
                        retry_feedback = "The code-generation prompt could not be built."
                        continue
                    if retry_feedback:
                        phase2_prompt += ("\n\nThe previous attempt for this algorithm line failed: " +
                                          retry_feedback +
                                          "\nGenerate corrected code following the strategy and return contract.\n")
                    logger.info(f"👨‍💻 Calling the LLM to generate {line_name}-line code (Attempt {code_attempt + 1}/{max_code_retries})...")
                    start_time = time.time()
                    llm_response = phase_client.generate_code(phase2_prompt, stream=False)
                    generation_time = time.time() - start_time
                    if not llm_response:
                        logger.warning(f"⚠️ {line_name}line response is empty")
                        retry_feedback = "The response was empty."
                        continue
                    logger.info(f"✅ {line_name}line LLM generation completed,elapsed time: {generation_time:.2f}s")
                    formatted_response = self._validate_and_fix_phase2_format(llm_response, target_line)

                    # ========== Build a fallback algorithm name (not logged) ==========
                    fallback_name = None
                    if line_name == 'crossover':
                        fallback_name = phase1_selection.get('crossover_strategy', {}).get('strategy_name',
                                                                                           'crossover_algorithm')
                    elif line_name == 'mutation':
                        fallback_name = phase1_selection.get('mutation_strategy', {}).get('innovation_name',
                                                                                          'mutation_algorithm')
                    elif line_name == 'greedy':
                        if self.library_manager:
                            try:
                                library_status = self.library_manager.get_library_status()
                                best_algo = library_status.get('best_algorithm', 'greedy_algorithm')
                                if best_algo != 'None':
                                    fallback_name = f"improved_{best_algo}"
                                else:
                                    fallback_name = 'greedy_improved'
                            except Exception:
                                fallback_name = 'greedy_improved'
                        else:
                            fallback_name = 'greedy_improved'

                    crossover_code, mutation_code, greedy_code, algorithms_info = self._extract_phase2_algorithms(
                        formatted_response, line_name, fallback_name=fallback_name
                    )
                    # ==============================================

                    if line_name == 'crossover':
                        line_states[line_name]['code'] = crossover_code
                        line_states[line_name]['info'] = algorithms_info.get('crossover', {})
                    elif line_name == 'mutation':
                        line_states[line_name]['code'] = mutation_code
                        line_states[line_name]['info'] = algorithms_info.get('mutation', {})
                    elif line_name == 'greedy':
                        line_states[line_name]['code'] = greedy_code
                        line_states[line_name]['info'] = algorithms_info.get('greedy', {})
                    line_states[line_name]['has_code'] = bool(
                        line_states[line_name]['code'] and line_states[line_name]['code'].strip())
                    if not line_states[line_name]['has_code']:
                        logger.warning(f"⚠️ No valid code for the {line_name} line; retrying")
                        retry_feedback = "No complete algorithm code could be extracted."
                        continue
                    code_validation = self._validate_code_structure(line_states[line_name]['code'])
                    if not code_validation['valid']:
                        logger.warning(f"⚠️ The {line_name}-line code failed structural validation: {code_validation['reason']}")
                        retry_feedback = str(code_validation['reason'])[:1000]
                        continue
                    logger.info(f"✅ The {line_name}-line code passed validation")
                    current_line_best = best_score_in_phase
                    if line_name == 'crossover':
                        success, need_retry, line_best_score = self._process_crossover_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )
                    elif line_name == 'mutation':
                        success, need_retry, line_best_score = self._process_innovation_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )
                    elif line_name == 'greedy':
                        success, need_retry, line_best_score = self._process_greedy_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )
                    line_states[line_name]['success'] = success
                    line_states[line_name]['need_retry'] = need_retry and (
                            line_states[line_name]['retry_count'] < max_code_retries)
                    line_states[line_name]['best_score'] = line_best_score
                    if need_retry:
                        retry_feedback = "Candidate execution or scoring failed; correct the generated code and task return contract."
                    if success and self._is_valid_score(line_best_score) and line_best_score < best_score_in_phase:
                        improvement = (
                                                  best_score_in_phase - line_best_score) / best_score_in_phase if best_score_in_phase != float(
                            'inf') else 0
                        best_score_in_phase = line_best_score
                        actual_improvement = True
                        logger.info(
                            f"🎉 The {line_name} line improved the score; updated best score: {best_score_in_phase:.10f} (improvement rate: {improvement:.10%})")
                    if not line_states[line_name]['need_retry']:
                        break
                except Exception as e:
                    logger.error(f"💥 Generation failed for the {line_name} line (Attempt {code_attempt + 1}): {e}")
                    retry_feedback = f"{type(e).__name__}: {e}"[:500]
                    line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
        logger.info("📋 [Phase 2 focused-generation report by line]")
        for line_name in ['crossover', 'mutation', 'greedy']:
            state = line_states[line_name]
            status = "✅ Success" if state['success'] else "❌ Failure"
            retry_status = f"Retries: {state['retry_count']} attempt"
            final_status = "Retry required" if state['need_retry'] else "Completed"
            score_info = f"Score: {state['best_score']:.10f}" if self._is_valid_score(state['best_score']) else "Score: Invalid"
            actual_improve_flag = " 🎉" if (state['success'] and self._is_valid_score(state['best_score']) and
                                           state['best_score'] < real_current_best) else ""
            logger.info(f"  {line_name} line: {status}{actual_improve_flag}, {score_info}, {retry_status}, {final_status}")
        logger.info(
            f"Phase 2 summary: crossover improvement={line_states['crossover']['success']}, mutation improvement={line_states['mutation']['success']}, greedy improvement={line_states['greedy']['success']}, any improvement={actual_improvement}")
        if actual_improvement:
            self._synchronize_global_state()
        return actual_improvement

    def _validate_code_structure(self, code: str) -> Dict[str, Any]:
        validation_result = {
            'valid': False,
            'reason': '',
            'has_run_packing': False,
            'has_imports': False,
            'has_return': False
        }
        if not code or not code.strip():
            validation_result['reason'] = 'Code is empty'
            return validation_result
        try:
            if 'run_packing' in code:
                validation_result['has_run_packing'] = True
            else:
                validation_result['reason'] = 'Missing  run_packing  function'
                return validation_result
            if any(keyword in code for keyword in ['import ', 'from ']):
                validation_result['has_imports'] = True
            if 'return ' in code:
                validation_result['has_return'] = True
            else:
                validation_result['reason'] = 'Missing a return statement'
                return validation_result
            if len(code) < 100:
                validation_result['reason'] = 'Code is too short and may be incomplete'
                return validation_result
            validation_result['valid'] = True
            return validation_result
        except Exception as e:
            validation_result['reason'] = f'Validation error: {str(e)}'
            return validation_result

    def _validate_and_fix_phase2_format(self, llm_response: str, target_line: str = None) -> str:
        if not llm_response:
            return llm_response
        # Check only whether EVOLVE block markers are present.
        has_start = re.search(r'#\s*EVOLVE-BLOCK-START', llm_response, re.IGNORECASE) is not None
        has_end = re.search(r'#\s*EVOLVE-BLOCK-END', llm_response, re.IGNORECASE) is not None
        if has_start and has_end:
            # The format is valid; return without attempting repair.
            return llm_response

        # Otherwise, add a title and EVOLVE block markers.
        logger.warning(f"⚠️ Phase 2 response is missing EVOLVE block markers; attempting repair (target line: {target_line})")
        line_header_info = {
            "crossover": ("Crossover-line algorithm", "Crossover algorithm", "Automatically recovered crossover candidate"),
            "mutation": ("Mutation-line algorithm", "Mutation algorithm", "Automatically recovered mutation candidate"),
            "greedy": ("Greedy-line algorithm", "Greedy algorithm", "Automatically recovered greedy candidate")
        }
        header_info = line_header_info.get(target_line, ("Algorithm", "Recovered algorithm", "Recovered from the response"))
        fixed_response = f"=== {header_info[0]} ===\n"
        fixed_response += f"Algorithm name: {header_info[1]}\n"
        fixed_response += f"Algorithm description: {header_info[2]}\n\n"
        fixed_response += "# EVOLVE-BLOCK-START\n"
        # Extract an existing code block.
        code_blocks = re.findall(r'```python\s*(.*?)\s*```', llm_response, re.DOTALL)
        if code_blocks:
            fixed_response += code_blocks[0].strip() + "\n"
        else:
            # If no code block is present, try to extract run_packing.
            run_packing_match = re.search(r'(def run_packing\(.*?\):.*?return.*?)(?=\n\s*def|\n\s*$|\Z)', llm_response,
                                          re.DOTALL)
            if run_packing_match:
                fixed_response += run_packing_match.group(1).strip() + "\n"
            else:
                    fixed_response += llm_response.strip() + "\n"
        fixed_response += "# EVOLVE-BLOCK-END"
        logger.info(f"✅ Format repair completed for the {target_line} line")
        return fixed_response

    def _extract_phase2_algorithms(self, llm_response: str, target_line: str = None, fallback_name: str = None) -> \
    Tuple[str, str, str, Dict]:
        logger.info(f"🔍 [Phase 2 code extraction] Parsing response; target line: {target_line}")
        crossover_code = ""
        mutation_code = ""
        greedy_code = ""
        algorithms_info = {
            'crossover': {'name': 'crossover_algorithm', 'description': ''},
            'mutation': {'name': 'mutation_algorithm', 'description': ''},
            'greedy': {'name': 'greedy_algorithm', 'description': ''}
        }
        if not llm_response or not llm_response.strip():
            logger.warning("❌ LLM response is empty")
            return "", "", "", algorithms_info

        # Extract code from the EVOLVE block.
        evolve_pattern = r'#\s*EVOLVE-BLOCK-START\s*(.*?)\s*#\s*EVOLVE-BLOCK-END'
        evolve_matches = re.findall(evolve_pattern, llm_response, re.DOTALL | re.IGNORECASE)
        if not evolve_matches:
            logger.warning("❌ No EVOLVE-BLOCK code block was found")
            return "", "", "", algorithms_info

        code_content = evolve_matches[0].strip()

        # Assign the code according to the target line.
        if target_line == "crossover":
            crossover_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Crossover-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['crossover']['name'] = name
            algorithms_info['crossover']['description'] = desc
            logger.info(f"✅ Crossover-line code extracted successfully,Algorithm name: {name}")
        elif target_line == "mutation":
            mutation_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Mutation-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['mutation']['name'] = name
            algorithms_info['mutation']['description'] = desc
            logger.info(f"✅ Mutation-line code extracted successfully,Algorithm name: {name}")
        elif target_line == "greedy":
            greedy_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Greedy-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['greedy']['name'] = name
            algorithms_info['greedy']['description'] = desc
            logger.info(f"✅ Greedy-line code extracted successfully,Algorithm name: {name}")
        else:
            logger.warning(f"Unknown target line: {target_line}")

        # Clean the code and ensure required imports and helpers are present.
        if crossover_code:
            crossover_code = self._clean_and_validate_code(crossover_code, "Crossover line")
        if mutation_code:
            mutation_code = self._clean_and_validate_code(mutation_code, "Mutation line")
        if greedy_code:
            greedy_code = self._clean_and_validate_code(greedy_code, "Greedy line")

        logger.info(f"📋 Phase 2 extraction completed; target line={target_line}")
        return crossover_code, mutation_code, greedy_code, algorithms_info


    def _extract_algorithm_info(self, response: str, line_type: str) -> Tuple[str, str]:
        try:
            pattern = rf'===\s*{re.escape(line_type)} algorithm\s*===\s*\n\s*#?\s*Algorithm name:\s*(.+?)\s*\n\s*#?\s*Algorithm description:\s*(.+?)(?=\s*#\s*EVOLVE-BLOCK|\s*```|\Z)'
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                desc = match.group(2).strip()
                # Remove any remaining comment markers.
                name = re.sub(r'^[#= ]+', '', name)
                name = re.sub(r'[#= ]+$', '', name)
                return name, desc
            # Fallback: return a default name containing the line type.
            return f"{line_type}_algorithm", f"{line_type} algorithm"
        except Exception as e:
            logger.warning(f"Failed to extract algorithm information: {e}")
            return f"{line_type}_algorithm", f"{line_type} algorithm"

    def _extract_code_backup(self, response: str) -> str:
        try:
            return_pattern = r'.*?def run_packing\(.*?\).*?return.*'
            return_match = re.search(return_pattern, response, re.DOTALL)
            if return_match:
                return return_match.group(0).strip()
            lines = response.split('\n')
            code_lines = []
            in_code = False
            for line in lines:
                if 'import ' in line or 'def run_packing' in line:
                    in_code = True
                if in_code:
                    code_lines.append(line)
                    if line.strip().startswith('return ') and len(code_lines) > 10:
                        break
            if len(code_lines) > 5:
                return '\n'.join(code_lines)
            return ""
        except Exception as e:
            logger.warning(f"Fallback code extraction failed: {e}")
            return ""

    def _clean_and_validate_code(self, code: str, line_type: str) -> str:
        if not code:
            return ""
        try:
            cleaned = code.strip()
            cleaned = re.sub(r'```python\s*', '', cleaned)
            cleaned = re.sub(r'```\s*$', '', cleaned)
            if 'def run_packing' not in cleaned:
                logger.warning(f"⚠️ The {line_type} code is missing run_packing; attempting repair")
                if 'import' in cleaned and 'return' in cleaned:
                    cleaned = f"def run_packing():\n    {cleaned}"

            # If generated code lacks geometry helpers, add them automatically.
            if 'compute_min_outer_side' not in cleaned and 'def run_packing' in cleaned:
                logger.info(f"🔧 Adding missing geometry helpers to the {line_type} code")
                cleaned = self._ensure_geometry_helpers(cleaned)

            # Ensure that required import statements are present.
            cleaned = self._ensure_required_imports(cleaned)

            required_keywords = ['def run_packing', 'import', 'return']
            missing_keywords = [kw for kw in required_keywords if kw not in cleaned]
            if missing_keywords:
                logger.warning(f"⚠️ {line_type}Code is missing required elements: {missing_keywords}")
            return cleaned
        except Exception as e:
            logger.error(f"Code-cleanup failure: {e}")
            return code

    def _ensure_geometry_helpers(self, code: str) -> str:
        """Ensure the code includes the required geometry helpers."""
        try:
            # Check whether the required helper functions are already present.
            has_helpers = all(func in code for func in [
                'def hexagon_vertices', 'def compute_min_outer_side', 'def is_valid_packing'
            ])
            if has_helpers:
                return code

            # Insert helpers before def run_packing.
            insert_pos = code.find('def run_packing')
            if insert_pos > 0:
                code = code[:insert_pos] + _GEOMETRY_HELPER_CODE + '\n\n' + code[insert_pos:]
            elif insert_pos == 0:
                code = _GEOMETRY_HELPER_CODE + '\n\n' + code
            else:
                # If run_packing is missing, insert the helpers at the beginning.
                code = _GEOMETRY_HELPER_CODE + '\n\n' + code

            logger.info("✅ Geometry helpers were added automatically")
            return code
        except Exception as e:
            logger.warning(f"Failed to add geometry helpers automatically: {e}")
            return code

    def _ensure_required_imports(self, code: str) -> str:
        """Ensure the required import statements are present."""
        required_imports = [
            ('import numpy as np', 'numpy'),
            ('import math', 'math'),
            ('import random', 'random'),
        ]
        lines = code.split('\n')
        imports_to_add = []
        for import_stmt, module_name in required_imports:
            if module_name not in code:
                imports_to_add.append(import_stmt)

        if imports_to_add:
            # Add missing imports at the beginning of the code.
            import_block = '\n'.join(imports_to_add) + '\n'
            code = import_block + code
        return code

    def _get_positions_from_code(self, code: str) -> Optional[List[Tuple[float, float]]]:
        result = self._get_packing_result_from_code(code)
        if result:
            centers, _, _ = result
            return [(x, y) for x, y in centers]
        return None

    def _plot_single_positions(self, save_dir: str, gen: int, centers: np.ndarray, side_lengths: np.ndarray,
                               score: float, outer_side: float):
        try:
            fig, ax = plt.subplots(figsize=(8, 8))
            outer_vertices = self._get_hexagon_vertices(0, 0, outer_side)
            outer_polygon = patches.Polygon(outer_vertices, fill=False, edgecolor='black', linewidth=2)
            ax.add_patch(outer_polygon)
            for (x, y), side in zip(centers, side_lengths):
                vertices = self._get_hexagon_vertices(x, y, side)
                hexagon = patches.Polygon(vertices, edgecolor='blue', facecolor='lightblue', alpha=0.6)
                ax.add_patch(hexagon)
            ax.set_xlim(-outer_side - 0.1, outer_side + 0.1)
            ax.set_ylim(-outer_side * math.sqrt(3) / 2 - 0.1, outer_side * math.sqrt(3) / 2 + 0.1)
            ax.set_aspect('equal')
            plt.title(f"Hexagon Packing - Generation {gen} (Score: {score:.10f})")
            plt.xlabel("X")
            plt.ylabel("Y")
            img_file = os.path.join(save_dir, f"best_layout_gen_{gen:03d}_score{score:.10f}.png")
            plt.savefig(img_file, dpi=150)
            plt.close()
            logger.info(f"🖼️ Layout plot for generation {gen} saved")
        except Exception as e:
            logger.error(f"Failed to plot the layout for generation {gen}: {e}")

    def _get_hexagon_vertices(self, cx, cy, side, orientation='flat'):
        vertices = []
        if orientation == 'flat':
            for i in range(6):
                angle_deg = 60 * i
                angle_rad = math.radians(angle_deg)
                x = cx + side * math.cos(angle_rad)
                y = cy + side * math.sin(angle_rad)
                vertices.append((x, y))
        else:
            for i in range(6):
                angle_deg = 60 * i + 30
                angle_rad = math.radians(angle_deg)
                x = cx + side * math.cos(angle_rad)
                y = cy + side * math.sin(angle_rad)
                vertices.append((x, y))
        return vertices

    def _execute_phase0_diagnosis(self, gen: int, current_best: float) -> Optional[Dict[str, Any]]:
        logger.info(f"🔍 [Phase 0 - diagnosis] Starting generation {gen} diagnosis")
        if not self.config.get("enable_phase0_diagnosis", True):
            logger.info("⏭️ Skipping Phase 0 diagnosis")
            return None
        try:
            history_stats = self._get_recent_history()
            performance_indicators = {
                "current_best_score": current_best,
                "success_rate": self.generation_stats[-1].success_rate if self.generation_stats else 0.0,
                "quality_score": self.generation_stats[-1].quality_score if self.generation_stats else 0.0
            }
            phase0_prompt = self.prompt_sampler.phase0_diagnosis(
                performance_indicators=performance_indicators,
                history_stats=history_stats
            )
            from utils.hexagon_utils import ResponseParser
            required = {"performance_insights", "technical_effectiveness",
                        "parameter_patterns", "experience_patterns", "design_guidance"}
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "0_diagnosis", generation=self._current_generation, attempt=attempt)
                    prompt = phase0_prompt
                    if retry_feedback:
                        prompt += ("\n\nThe previous diagnosis attempt failed: " + retry_feedback +
                                   ". Return one complete JSON object matching the required schema.\n")
                    phase0_response = phase_client.generate_code(prompt, stream=False)
                    diagnosis_data = (ResponseParser.extract_json_from_response_three_phase(
                        self._ensure_utf8_encoding(phase0_response)) if phase0_response else None)
                    if isinstance(diagnosis_data, dict) and required.issubset(diagnosis_data):
                        self._log_phase_diagnosis_results(diagnosis_data, "phase0")
                        self._last_phase0_data = diagnosis_data
                        return diagnosis_data
                    retry_feedback = "the response was empty or missing required diagnosis fields"
                    logger.warning("Phase 0 response is incomplete (attempt %s/2)", attempt + 1)
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                    logger.warning("Phase 0 request failed (attempt %s/2): %s", attempt + 1, exc)
            return None
        except Exception as e:
            logger.error(f"💥 Phase 0 failed: {e}")
            return None

    def _execute_phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            phase1_prompt = self.prompt_sampler.phase1_crossover_strategy(phase0_diagnosis)
            from utils.hexagon_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_prompt
                    if retry_feedback:
                        prompt += ("\n\nThe previous crossover strategy attempt failed: " + retry_feedback +
                                   ". Return one complete JSON strategy matching the requested schema.\n")
                    response = phase_client.generate_code(prompt, stream=False)
                    decoded = self._ensure_utf8_encoding(response) if response else ""
                    strategy = (ResponseParser.extract_json_from_response_three_phase(decoded)
                                or self._fallback_parse_response(decoded)) if decoded else None
                    if isinstance(strategy, dict) and strategy:
                        strategy["parent_algorithms"] = list(self.prompt_sampler.selected_crossover_parents)
                        self._log_phase1_crossover_results(strategy)
                        return strategy
                    retry_feedback = "the response was empty or did not contain valid strategy JSON"
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                logger.warning("Stage 1 crossover attempt %s failed: %s", attempt + 1, retry_feedback)
            return None
        except Exception as exc:
            logger.error("Stage 1 crossover preparation failed: %s", exc)
            return None

    def _execute_phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            phase1_prompt = self.prompt_sampler.phase1_mutation_strategy(phase0_diagnosis)
            from utils.hexagon_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_prompt
                    if retry_feedback:
                        prompt += ("\n\nThe previous mutation strategy attempt failed: " + retry_feedback +
                                   ". Return one complete JSON strategy matching the requested schema.\n")
                    response = phase_client.generate_code(prompt, stream=False)
                    decoded = self._ensure_utf8_encoding(response) if response else ""
                    strategy = (ResponseParser.extract_json_from_response_three_phase(decoded)
                                or self._fallback_parse_response(decoded)) if decoded else None
                    if isinstance(strategy, dict) and strategy:
                        self._log_phase1_mutation_results(strategy)
                        return strategy
                    retry_feedback = "the response was empty or did not contain valid strategy JSON"
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                logger.warning("Stage 1 mutation attempt %s failed: %s", attempt + 1, retry_feedback)
            return None
        except Exception as exc:
            logger.error("Stage 1 mutation preparation failed: %s", exc)
            return None

    def _log_phase_diagnosis_results(self, data: Dict[str, Any], phase: str):
        if phase == "phase0":
            logger.info("📋 [Phase 0 results] Problem diagnosis completed")
            if data:
                perf_insights = data.get('performance_insights', {})
                exp_patterns = data.get('experience_patterns', {})
                design_guide = data.get('design_guidance', {})
                success_count = len(exp_patterns.get('success_patterns', []))
                fail_count = len(exp_patterns.get('failure_patterns', []))
                crossover_dirs = len(design_guide.get('crossover_directions', []))
                mutation_opps = len(design_guide.get('mutation_opportunities', []))
                logger.info(f"  Successful patterns: {success_count} items, Failure patterns: {fail_count} items")
                logger.info(f"  Crossover directions: {crossover_dirs} items, Mutation opportunities: {mutation_opps} items")

    def _log_phase1_crossover_results(self, crossover_strategy: Dict):
        logger.info("📋 Phase 1 - detailed crossover-strategy design")
        logger.info("========================================")
        if crossover_strategy:
            strategy_name = crossover_strategy.get('strategy_name', 'Unnamed')
            logger.info(f"✅ [Strategy design]: {strategy_name}")
            architecture = crossover_strategy.get('architecture', {})
            logger.info("  📐 Architecture:")
            logger.info(f"    - Main framework: {architecture.get('main_framework', 'Unspecified')}")
            logger.info(f"    - Integration method: {architecture.get('integration_method', 'Unspecified')}")
            logger.info(f"    - Execution flow: {architecture.get('execution_flow', 'Unspecified')}")
            techniques = crossover_strategy.get('techniques', {})
            logger.info("  Technical components:")
            logger.info(f"    - Initialization: {techniques.get('initialization', 'Not specified')}")
            logger.info(f"    - Optimization: {techniques.get('optimization', 'Not specified')}")
            logger.info(f"    - Post-processing: {techniques.get('post_processing', 'Not specified')}")
            logger.info(f"    - Adaptive mechanism: {techniques.get('adaptive_mechanism', 'Not specified')}")
        logger.info("========================================")

    def _log_phase1_mutation_results(self, mutation_strategy: Dict):
        logger.info("📋 Phase 1 - detailed mutation-strategy design")
        logger.info("========================================")
        if mutation_strategy:
            innovation_name = mutation_strategy.get('innovation_name', 'Unnamed')
            logger.info(f"✅ [Modified algorithm]: {innovation_name}")
            problem_focus = mutation_strategy.get('problem_focus', {})
            logger.info("  🎯 Problem focus:")
            logger.info(f"    - Targeted bottlenecks: {problem_focus.get('targeted_bottlenecks', 'Unspecified')}")
            logger.info(f"    - Technical changes: {problem_focus.get('technical_breakthroughs', 'Unspecified')}")
            logger.info(f"    - Performance targets: {problem_focus.get('performance_targets', 'Unspecified')}")
            core_innovations = mutation_strategy.get('core_innovations', {})
            logger.info("  💡 Core modifications:")
            logger.info(f"    - Initialization method: {core_innovations.get('novel_initialization', 'Unspecified')}")
            logger.info(f"    - Optimization method: {core_innovations.get('novel_optimization', 'Unspecified')}")
            logger.info(f"    - Adaptive mechanism: {core_innovations.get('advanced_adaptation', 'Unspecified')}")
            logger.info(f"    - Theoretical basis: {core_innovations.get('theoretical_basis', 'Unspecified')}")
        logger.info("========================================")

    def _fallback_parse_response(self, response: str) -> Optional[Dict]:
        try:
            import json
            if response.strip().startswith('{') and response.strip().endswith('}'):
                return json.loads(response)
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return None
        except Exception as e:
            logger.debug(f"Fallback parsing failed: {e}")
            return None

    def _get_recent_history(self) -> List[Dict]:
        if not hasattr(self, 'generation_stats') or not self.generation_stats:
            return []
        recent_stats = self.generation_stats[-5:] if len(self.generation_stats) > 5 else self.generation_stats
        history_dicts = []
        for stat in recent_stats:
            if hasattr(stat, '__dict__'):
                history_dicts.append({
                    "generation": stat.generation,
                    "best_score": stat.best_score,
                    "mean_score": stat.mean_score,
                    "success_rate": stat.success_rate,
                    "quality_score": stat.quality_score,
                    "code_length": stat.code_length
                })
            else:
                history_dicts.append(stat)
        return history_dicts

    def _ensure_utf8_encoding(self, text: str) -> str:
        if not text:
            return text
        try:
            if isinstance(text, bytes):
                text = text.decode('utf-8')
            text.encode('utf-8')
            char_replacements = {
                '\uFF1A': ':', '\uFF0C': ',', '\uFF1B': ';', '\uFF08': '(', '\uFF09': ')',
                '\u3010': '[', '\u3011': ']', '\u300C': '[', '\u300D': ']', '\uFF5B': '{', '\uFF5D': '}'
            }
            for cn_char, en_char in char_replacements.items():
                text = text.replace(cn_char, en_char)
            return text
        except (UnicodeDecodeError, UnicodeEncodeError) as e:
            logger.warning(f"UTF-8 encoding issue; attempting repair: {e}")
            encodings_to_try = ['utf-8', 'latin-1', 'gbk', 'gb2312', 'cp936']
            if isinstance(text, bytes):
                for encoding in encodings_to_try:
                    try:
                        return text.decode(encoding)
                    except UnicodeDecodeError:
                        continue
            for encoding in encodings_to_try:
                try:
                    encoded = text.encode('utf-8', errors='ignore')
                    return encoded.decode('utf-8', errors='ignore')
                except:
                    continue
            return text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

    def _execute_single_generation(self, gen: int, num_runs: int, max_retries: int,
                                   current_best: float) -> bool:
        logger.info(f"[Generation {gen}] Evolution started; current best: {current_best:.10f}")
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Starting generation {gen} from the current best score: {real_current_best:.10f}")
        improved = False
        retries = 0
        if hasattr(self.prompt_sampler, '_force_sync_performance_records'):
            self.prompt_sampler._force_sync_performance_records()
        if hasattr(self.prompt_sampler, 'algorithm_profiles'):
            self.prompt_sampler.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        while retries < max_retries and not improved:
            try:
                logger.info(f"Attempt {retries + 1}/{max_retries}, score: {real_current_best:.10f}")
                improved = self._execute_three_phase_prompting(gen, retries, num_runs,
                                                               real_current_best)
                if improved and self.generation_stats:
                    gen_scores = []
                    for stats in self.generation_stats:
                        if stats.generation == gen and self._is_valid_score(stats.best_score):
                            gen_scores.append(stats.best_score)
                    if gen_scores:
                        gen_best = min(gen_scores)
                        if gen_best < real_current_best:
                            improvement_rate = (real_current_best - gen_best) / real_current_best if real_current_best != float('inf') else 0
                            logger.info(
                                f"Generation {gen} Generation {retries + 1} attemptImprovement found! {real_current_best:.10f} → {gen_best:.10f} (improvement rate: {improvement_rate:.10%})")
                            real_current_best = gen_best
                            break
                        else:
                            improved = False
                    else:
                        improved = False
                if not improved:
                    retries += 1
                    if retries < max_retries:
                        logger.info(f"Attempt {retries} did not improve the score; continuing...")
            except Exception as e:
                logger.error(f"Generation {gen} Generation {retries + 1}execution error: {e}")
                retries += 1
        if not improved:
            logger.info(f"No improvement after {max_retries} attempts in generation {gen}")
        self._synchronize_global_state()
        return improved

    def _execute_three_phase_prompting(self, gen: int, retry: int, num_runs: int,
                                       current_best: float) -> bool:
        attempt_info = f"Generation {gen} Generation {retry + 1} attemptAttempt"
        logger.info(f"🎯 [Three-stage workflow started: {attempt_info}; current best: {current_best:.10f}]")
        try:
            logger.info(f"\n📊 [Phase 0 - diagnosis] {attempt_info}")
            phase0_diagnosis = self._execute_phase0_diagnosis(gen, current_best)
            if not phase0_diagnosis:
                logger.warning("❌ Phase 0 diagnosis failed; skipping this attempt")
                return False
            logger.info(f"\n🔄 [Phase 1 - crossover strategy] {attempt_info}")
            phase1_crossover = self._execute_phase1_crossover_strategy(phase0_diagnosis)
            if not phase1_crossover:
                logger.warning("❌ Phase 1 crossover strategy failed; skipping the crossover path")
            logger.info(f"\n🧬 [Phase 1 - mutation strategy] {attempt_info}")
            phase1_mutation = self._execute_phase1_mutation_strategy(phase0_diagnosis)
            if not phase1_mutation:
                logger.warning("❌ Phase 1 mutation strategy failed; skipping the mutation path")
            phase1_selection = {}
            if phase1_crossover:
                phase1_selection["crossover_strategy"] = phase1_crossover
            if phase1_mutation:
                phase1_selection["mutation_strategy"] = phase1_mutation
            logger.info(f"\n💻 [Phase 2 - code generation] {attempt_info}")
            improved = self._execute_phase2_generation(num_runs, current_best,
                                                       phase1_selection,
                                                       phase0_diagnosis)
            if improved:
                logger.info(f"🎉 [Three-stage workflow succeeded] {attempt_info} improved the score")
            else:
                logger.info(f"ℹ️ [Three-stage workflow completed: {attempt_info}; no improvement]")
            return improved
        except Exception as e:
            logger.error(f"💥 [Three-stage workflow failed: {attempt_info}; execution error: {e}]")
            return False

    def _update_history_records(self, gen: int, improved: bool):
        if improved:
            if not self.best_positions_history or len(self.best_positions_history) <= gen:
                self.best_positions_history.append([])
            if not self.best_codes_history or len(self.best_codes_history) <= gen:
                self.best_codes_history.append(self.current_code)
        else:
            if self.best_positions_history:
                self.best_positions_history.append(self.best_positions_history[-1])
            else:
                self.best_positions_history.append([])
            if self.best_codes_history:
                self.best_codes_history.append(self.best_codes_history[-1])
            else:
                self.best_codes_history.append(self.current_code)

    def _pre_run_checks(self) -> bool:
        checks = [
            ("Number of hexagons", self.num_units > 0),
            ("LLM client", self.llm_client is not None),
            ("Algorithm library", self.algorithm_library is not None),
            ("Program database", self.program_db is not None),
            ("current code", self.current_code and 'run_packing' in self.current_code),
            ("Prompt sampler", self.prompt_sampler is not None)
        ]
        all_passed = True
        for check_name, check_result in checks:
            if not check_result:
                logger.error(f"Precheck failed: {check_name}")
                all_passed = False
        if not self.library_manager:
            logger.warning("Library manager is not set; algorithm-library functionality is limited")
        return all_passed

    def _force_initialize_components(self):
        logger.info("Initializing key components lazily...")
        if self.library_manager:
            try:
                if hasattr(self.library_manager, 'performance_records'):
                    record_count = len(self.library_manager.performance_records)
                    logger.info(f"Using existing performance records: {record_count} items")
                if (hasattr(self.prompt_sampler, 'algorithm_scorer') and
                        self.prompt_sampler.algorithm_scorer):
                    self.prompt_sampler.algorithm_scorer._ensure_initial_performance_records()
            except Exception as e:
                logger.warning(f"Failed to lazily initialize performance records: {e}")
        logger.info("Lazy initialization of key components completed")

    def _initial_evaluation(self, num_runs: int) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        logger.info("Initial evaluation: saving the best library result as generation 0")
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                if library_status["best_algorithm"] != "None":
                    best_algorithm_name = library_status["best_algorithm"]
                    best_score = library_status["best_score"]
                    best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
                    if best_code and self._is_valid_score(best_score):
                        logger.info(f"✅ Loaded the best algorithm from the library: {best_algorithm_name} (Score: {best_score:.10f})")
                        self.current_code = best_code
                        result = self._get_packing_result_from_code(best_code)
                        if result:
                            _, _, outer_side = result
                        else:
                            outer_side = 4.0
                        init_best = best_score
                        init_mean = best_score
                        init_error = f"Algorithmbest in libraryAlgorithm: {best_algorithm_name}"
                        init_runs = [best_score]
                        init_quality = 0.9
                        self.program_db.add(self.current_code, init_best, init_mean)
                        self._record_generation_stats(0, init_best, init_mean, init_runs, init_error, init_quality)
                        logger.info("💾 Saving the best library result for generation 0...")
                        self._save_generation_best_code(0, self.current_code, init_best)
                        logger.info(f"✅ Initial evaluation completed: best score={init_best:.10f} (from the algorithm library), saved as generation 0")
                        return init_best, init_mean, init_error, init_runs, [], init_quality, outer_side
            except Exception as e:
                logger.warning(f"Failed to retrieve the best algorithm from the library: {e}")
        logger.info("The algorithm library has no valid result; evaluating the default code and saving it as generation 0")
        return self._fallback_to_default_evaluation(num_runs)

    def _fallback_to_default_evaluation(self, num_runs: int) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        default_code = INITIAL_HEXAGON_CODE_TEMPLATE.format(n=self.num_units)
        result = self._get_packing_result_from_code(default_code)
        if result:
            _, _, outer_side = result
            default_best = outer_side
            default_mean = default_best
            default_error = "Default algorithm"
            default_runs = [default_best]
            default_positions = []
            default_quality = 1.0
        else:
            default_best, default_mean, default_error, default_runs, default_positions, default_quality, outer_side = self._evaluate_code(
                default_code, num_runs=num_runs
            )
        self.current_code = default_code
        self.program_db.add(self.current_code, default_best, default_mean)
        self._record_generation_stats(0, default_best, default_mean, default_runs, default_error, default_quality)
        logger.info("💾 Saving the default-algorithm result for generation 0...")
        self._save_generation_best_code(0, self.current_code, default_best)
        logger.info(f"Initial evaluation completed: best score={default_best:.10f} (default algorithm), saved as generation 0")
        return default_best, default_mean, default_error, default_runs, [], default_quality, outer_side

    def _update_current_code_from_library(self) -> bool:
        try:
            if not self.library_manager:
                return False
            library_status = self.library_manager.get_library_status()
            if (library_status["best_algorithm"] != "None" and
                    library_status["best_score"] != float('inf')):
                current_best = self.generation_stats[-1].best_score if self.generation_stats else float('inf')
                library_best = library_status["best_score"]
                if library_best < current_best:
                    best_code = self.algorithm_library.get_algorithm_code(
                        library_status["best_algorithm"]
                    )
                    if best_code and 'run_packing' in best_code:
                        self.current_code = best_code
                        logger.info(f"🔄 Updated to the best algorithm in the library: {library_status['best_algorithm']} "
                                    f"({current_best:.10f} → {library_best:.10f})")
                        return True
            return False
        except Exception as e:
            logger.debug(f"Library update skipped: {e}")
            return False

    def _check_generation_preconditions(self, gen: int) -> bool:
        if gen == 0:
            return True
        if not self.generation_stats:
            logger.error("No historical data is available; evolution cannot continue")
            return False
        if not self.llm_client:
            logger.error("The LLM client is unavailable")
            return False
        return True

    def _synchronize_global_state(self):
        try:
            if self.library_manager:
                self.library_manager.sync_performance_records()
            if self.best_codes_history and len(self.best_codes_history) > 0:
                self.current_code = self.best_codes_history[-1]
        except Exception as e:
            logger.warning(f"Failed to synchronize global state: {e}")

    def run(self, generations: int = 30, num_runs: int = 10, max_retries: int = 1):
        completed = checkpoint_state.load(self, GenerationStats)
        logger.info("=" * 60)
        logger.info("CSM-Evolve hexagon-packing solver started")
        logger.info(f"Framework iterations:{generations},evaluations per candidate algorithm:{num_runs}")
        logger.info("=" * 60)
        logger.info("Running prechecks...")
        if not self._pre_run_checks():
            logger.error("Precheck failed; evolution cannot start")
            return float('inf')
        logger.info("Initializing key components...")
        self._force_initialize_components()
        if completed is None:
            logger.info("\n🎯 Initial evaluation: evaluating and saving the best library result as generation 0")
            init_best, init_mean, init_error, init_runs, init_best_positions, init_quality, init_outer_side = self._initial_evaluation(1)
            current_best = init_best
            self._consecutive_no_improvement = 0
            checkpoint_state.save(self, 0)
        else:
            current_best = min(item.best_score for item in self.generation_stats)
        consecutive_failures = 0
        logger.info(f"📊 Initial baseline established: score={current_best:.10f}")
        for gen in range((completed or 0) + 1, generations + 1):
            self._current_generation = gen
            logger.info(f"\n{'=' * 50}")
            logger.info(f"🚀 Starting framework iteration {gen}/{generations} (score: {current_best:.10f})")
            logger.info(f"{'=' * 50}")
            if self.library_manager and (gen % 5 == 0 or gen == 1):
                try:
                    self.library_manager.sync_performance_records()
                except Exception as e:
                    pass
            if self.generation_stats:
                historical_best = min(stat.best_score for stat in self.generation_stats)
                if current_best > historical_best:
                    logger.info(f"🔄 Corrected baseline: {current_best:.10f} → {historical_best:.10f}")
                    current_best = historical_best
            library_updated = self._update_current_code_from_library()
            if library_updated:
                if self.generation_stats:
                    current_best = min(stat.best_score for stat in self.generation_stats)
            if not self._check_generation_preconditions(gen):
                raise RuntimeError(f"Preconditions failed for generation {gen}; search cannot continue")
            improved = self._execute_single_generation(gen, num_runs, max_retries,
                                                       current_best)
            if self.generation_stats and len(self.generation_stats) > 0:
                latest_stats = self.generation_stats[-1]
                if improved and latest_stats.best_score < current_best:
                    improvement = (current_best - latest_stats.best_score) / current_best if current_best != float('inf') else 0
                    current_best = latest_stats.best_score
                    logger.info(f"🎉 Generation {gen} found an improvement; new score={current_best:.10f} (improvement rate: {improvement:.10%})")
                else:
                    logger.info(f"ℹ️ Generation {gen} did not improve the score; retaining score={current_best:.10f}")
            if improved:
                self._consecutive_no_improvement = 0
                consecutive_failures = 0
            else:
                self._consecutive_no_improvement += 1
                consecutive_failures += 1
                logger.info(f"📉 Consecutive iterations without improvement: {self._consecutive_no_improvement}")
            self._update_history_records(gen, improved)
            logger.info(f"💾 Generation {gen} ended; saving evolution results...")
            self._save_generation_results(gen, current_best)
            checkpoint_state.save(self, gen)
            logger.info(
                f"✅ Generation {gen} completed - current best: {current_best:.10f}, consecutive iterations without improvement: {self._consecutive_no_improvement}")
        logger.info("\n" + "=" * 80)
        logger.info("Evolution completed; preparing final results")
        logger.info("=" * 80)
        final_best_score, final_best_code, final_best_positions = self._process_final_results(current_best)
        self._save_final_results(final_best_score, final_best_code)
        if not self._validate_final_consistency(final_best_score, final_best_code):
            logger.warning("⚠️ Final-result consistency check failed; attempting repair...")
            if self.library_manager:
                try:
                    library_status = self.library_manager.get_library_status()
                    final_best_score = library_status.get("best_score", final_best_score)
                    final_best_code = self.algorithm_library.get_algorithm_code(
                        library_status.get("best_algorithm")
                    )
                    logger.info(f"🔄 Using the best algorithm-library result: {final_best_score:.10f}")
                except Exception as e:
                    logger.error(f"Failed to repair the final result: {e}")
        self._output_final_summary(final_best_score, final_best_code)
        logger.info("🎉 CSM-Evolve hexagon-packing task completed")
        logger.info("=" * 80)
        return final_best_score

    def _process_final_results(self, current_best: float) -> Tuple[float, str, List[Tuple[float, float]]]:
        logger.info("🔍 [Final-result processing] Determining the global best solution")
        final_best_score = float('inf')
        final_best_code = self.current_code
        final_best_positions = []
        best_source = "current code"
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                library_algorithm = library_status.get("best_algorithm", "None")
                if library_algorithm != "None" and self._is_valid_score(library_best):
                    final_best_score = library_best
                    final_best_code = self.algorithm_library.get_algorithm_code(library_algorithm)
                    best_source = f"Library: {library_algorithm}"
                    logger.info(f"🎯 Using the best algorithm-library result: {library_algorithm} (score: {library_best:.10f})")
            except Exception as e:
                logger.warning(f"Failed to retrieve the best result from the algorithm library: {e}")
        if final_best_score == float('inf') and self.generation_stats:
            all_scores = [stats.best_score for stats in self.generation_stats]
            min_score = min(all_scores)
            min_index = all_scores.index(min_score)
            final_best_score = min_score
            if min_index < len(self.best_codes_history):
                final_best_code = self.best_codes_history[min_index]
            best_source = f"Historical generation {min_index} "
            logger.info(f"📊 Using the historical best result: Generation {min_index}  (Score: {min_score:.10f})")
        if final_best_score == float('inf'):
            final_best_score = current_best
            best_source = "current score"
            logger.info(f"ℹ️ Using the current baseline: {current_best:.10f}")
        if final_best_code != self.current_code:
            self.current_code = final_best_code
        return final_best_score, final_best_code, final_best_positions

    def _quick_syntax_check(self, code: str) -> bool:
        """Run a quick syntax check and return True when the code is valid."""
        try:
            compile(code, '<string>', 'exec')
            return True
        except SyntaxError as e:
            logger.error(f"Code syntax error: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Syntax-check exception: {e}")
            return False

    def _get_packing_result_from_code(self, code: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        with open(TEMP_CODE_FILE, 'w', encoding='utf-8') as f:
            f.write(code)
        runner_script = textwrap.dedent(f"""\
        import sys
        import numpy as np
        import json
        sys.path.insert(0, {os.path.dirname(os.path.abspath(TEMP_CODE_FILE))!r})
        spec = __import__('importlib.util').util.spec_from_file_location("program", {TEMP_CODE_FILE!r})
        program = __import__('importlib.util').util.module_from_spec(spec)
        spec.loader.exec_module(program)

        result = program.run_packing()
        if len(result) == 4:
            centers, side_lengths, outer_side, angles = result
        else:
            centers, side_lengths, outer_side = result

        if hasattr(centers, 'tolist'):
            centers = centers.tolist()
        if hasattr(side_lengths, 'tolist'):
            side_lengths = side_lengths.tolist()
        print(json.dumps({{'centers': centers, 'side_lengths': side_lengths, 'outer_side': outer_side}}))
        """)
        with open(TEMP_RUNNER_FILE, 'w', encoding='utf-8') as f:
            f.write(runner_script)
        try:
            completed = subprocess.run(
                [sys.executable, TEMP_RUNNER_FILE],
                capture_output=True,
                text=True,
                timeout=600,
                encoding='utf-8',
                errors='ignore'
            )
            if completed.returncode != 0:
                logger.error(f"Failed to retrieve the result: {completed.stderr}")
                return None
            output = completed.stdout.strip()
            if not output:
                return None
            result = json.loads(output)
            centers = np.array(result['centers'])
            side_lengths = np.array(result['side_lengths'])
            outer_side = result['outer_side']
            return centers, side_lengths, outer_side
        except Exception as e:
            logger.error(f"Error while retrieving the result: {e}")
            return None
        finally:
            for fname in [TEMP_CODE_FILE, TEMP_RUNNER_FILE]:
                if os.path.exists(fname):
                    os.unlink(fname)

    def _validate_final_consistency(self, final_score: float, final_code: str) -> bool:
        logger.info("🔍 Checking final-result consistency...")
        try:
            if not final_code or 'run_packing' not in final_code:
                logger.error("❌ Final code is invalid")
                return False
            if not self._is_valid_score(final_score):
                logger.error(f"❌ Final score is invalid: {final_score}")
                return False
            logger.info("✅ Final-result consistency check passed")
            return True
        except Exception as e:
            logger.error(f"❌ Final-result consistency check failed: {e}")
            return False

    def _save_final_results(self, final_score: float, final_code: str):
        logger.info("💾 [Saving the global best solution]")
        final_dir = os.path.join(self.save_dir, "final_results")
        os.makedirs(final_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_code_file = os.path.join(final_dir, f"final_best_code_score{final_score:.10f}_{timestamp}.py")
        with open(final_code_file, "w", encoding="utf-8") as f:
            f.write(f"# CSM-Evolve hexagon-packing solver - final best algorithm\n")
            f.write(f"# Final score (outer side length): {final_score:.10f}\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Container: regular hexagon; number of unit hexagons: {self.num_units}\n")
            f.write("\"\"\"\n")
            f.write("Final evolution summary:\n")
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - final_score) / initial_score if initial_score != float('inf') else 0
                f.write(f"- Initial score: {initial_score:.10f}\n")
                f.write(f"- Final score: {final_score:.10f}\n")
                f.write(f"- Overall improvement: {improvement:.10%}\n")
                f.write(f"- Total framework iterations: {len(self.generation_stats)}\n")
            f.write("\"\"\"\n\n")
            f.write(final_code)
        logger.info(f"✅ Final best code saved: {final_code_file}")

        result = self._get_packing_result_from_code(final_code)
        if result:
            centers, side_lengths, outer_side = result
            self._plot_final_positions(final_dir, centers, side_lengths, final_score, timestamp, outer_side)
        else:
            logger.warning("Final positions unavailable; skipping the final layout plot")

    def _plot_final_positions(self, save_dir: str, centers: np.ndarray, side_lengths: np.ndarray,
                              score: float, timestamp: str, outer_side: float):
        try:
            plt.figure(figsize=(10, 10))
            ax = plt.gca()
            outer_vertices = self._get_hexagon_vertices(0, 0, outer_side)
            outer_polygon = patches.Polygon(outer_vertices, fill=False, edgecolor='black', linewidth=2)
            ax.add_patch(outer_polygon)
            for (x, y), side in zip(centers, side_lengths):
                vertices = self._get_hexagon_vertices(x, y, side)
                hexagon = patches.Polygon(vertices, edgecolor='blue', facecolor='lightblue', alpha=0.6)
                ax.add_patch(hexagon)
            ax.set_xlim(-outer_side - 0.1, outer_side + 0.1)
            ax.set_ylim(-outer_side * math.sqrt(3) / 2 - 0.1, outer_side * math.sqrt(3) / 2 + 0.1)
            ax.set_aspect('equal')
            plt.title(f"CSM-Evolve best hexagon-packing layout\nFinal score: {score:.10f}", fontsize=16, fontweight='bold')
            plt.xlabel("X coordinate", fontsize=12)
            plt.ylabel("Y coordinate", fontsize=12)
            plt.grid(True, alpha=0.3)
            stats_text = f"Outer hexagon side length: {outer_side:.10f}\nNumber of unit hexagons: {len(centers)}\nFinal score: {score:.10f}"
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - score) / initial_score if initial_score != float('inf') else 0
                stats_text += f"\nOverall improvement: {improvement:.10%}\nTotal generations: {len(self.generation_stats)}"
            plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            final_plot_file = os.path.join(save_dir, f"final_best_layout_score{score:.10f}_{timestamp}.png")
            plt.savefig(final_plot_file, dpi=300, bbox_inches="tight", facecolor='white')
            plt.close()
            logger.info(f"✅ Final layout plot saved: {final_plot_file}")
        except Exception as e:
            logger.error(f"💥 Error while plotting the final layout: {e}")
            raise

    def _output_final_summary(self, final_score: float, final_code: str):
        logger.info("\n" + "🌟" * 40)
        logger.info("🎉 CSM-Evolve final hexagon-packing results")
        logger.info("🌟" * 40)
        logger.info(f"🏆 Final best score (outer side length): {final_score:.10f}")
        logger.info(f"📝 Lines in the best code: {len(final_code.splitlines())}  lines")
        if self.generation_stats:
            initial_score = self.generation_stats[0].best_score
            improvement = (initial_score - final_score) / initial_score if initial_score != float('inf') else 0
            logger.info(f"📈 Performance improvement: {initial_score:.10f} → {final_score:.10f} (improvement rate: {improvement:.10%})")
            logger.info(f"🔄 Total framework iterations: {len(self.generation_stats)}  ")
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                logger.info(f"📚 Algorithm-library status: {library_status.get('total_algorithms', 0)}  algorithms")
            except:
                pass
        logger.info(f"💾 Results saved: {os.path.abspath(self.save_dir)}/final_results/")
        logger.info("🌟" * 40)
        logger.info("🔍 Best-code excerpt:")
        code_lines = final_code.split('\n')
        for i, line in enumerate(code_lines[:10]):
            if line.strip() and not line.strip().startswith('#'):
                logger.info(f"   {line}")
        logger.info("🌟" * 40)
