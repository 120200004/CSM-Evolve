# CSM-Evolve framework for the configured circle-packing instance.
import logging
import math
import os
import re
import textwrap
import time
import subprocess
import sys
import json
import ast
import base64
import pickle
import random
import shutil
from pathlib import Path
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config.circle_config import get_circle_config
from core.evaluator import evaluate as evaluate_program
from core.llm_client import LLMClient
from core.program_db import ProgramDatabase
from core.prompt_sampler import PromptSampler

logger = logging.getLogger(__name__)

INITIAL_CIRCLE_CODE = '''# EVOLVE-BLOCK-START
"""Initial random-placement algorithm for n=21 circle packing in a rectangle with perimeter 4."""
import numpy as np
import random
import math

PERIMETER = 4.0
W_MIN = 0.5
W_MAX = 1.5

def compute_max_radii_strict(centers, w, h, initial_radii=None):
    n = centers.shape[0]
    if initial_radii is None:
        radii = np.zeros(n)
        for i in range(n):
            x, y = centers[i]
            radii[i] = min(x, y, w - x, h - y)
    else:
        radii = initial_radii.copy()
        for i in range(n):
            x, y = centers[i]
            max_r = min(x, y, w - x, h - y)
            radii[i] = min(radii[i], max_r)
    changed = True
    max_iter = 500
    iter_count = 0
    while changed and iter_count < max_iter:
        changed = False
        iter_count += 1
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i,0] - centers[j,0]
                dy = centers[i,1] - centers[j,1]
                dist = math.hypot(dx, dy)
                if dist < 1e-9:
                    radii[i] = 0
                    radii[j] = 0
                    changed = True
                    continue
                sum_r = radii[i] + radii[j]
                if sum_r > dist:
                    factor = dist / sum_r
                    radii[i] *= factor
                    radii[j] *= factor
                    changed = True
    return radii

def construct_packing():
    n = 21
    w = random.uniform(W_MIN, W_MAX)
    h = 2.0 - w
    centers = np.zeros((n, 2))
    radii = np.zeros(n)
    for i in range(n):
        while True:
            x = random.uniform(0.1*w, 0.9*w)
            y = random.uniform(0.1*h, 0.9*h)
            r = 0.05
            ok = True
            for j in range(i):
                dist = np.hypot(x - centers[j,0], y - centers[j,1])
                if dist < r + radii[j]:
                    ok = False
                    break
            if ok:
                centers[i] = [x, y]
                radii[i] = r
                break
    sum_radii = np.sum(radii)
    return centers, radii, sum_radii, w

def run_packing():
    centers, radii, sum_radii, w = construct_packing()
    return centers, radii, sum_radii, w
# EVOLVE-BLOCK-END
'''


def _make_initial_circle_code(num_circles: int, container_type: str) -> str:
    if num_circles != 21 or container_type != "rectangle":
        raise ValueError("This task requires 21 circles in a perimeter-4 rectangle.")
    return INITIAL_CIRCLE_CODE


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
                 region_size: float,
                 circle_radius: float,
                 num_circles: int,
                 llm_client: LLMClient,
                 program_db: ProgramDatabase,
                 algorithm_library,
                 library_manager=None,
                 save_dir: str = "circle_results",
                 config=None,
                 user_mutation_guide=None,
                 container_type: str = None):
        self.region_size = region_size
        self.circle_radius = circle_radius
        self.num_circles = num_circles
        self.llm_client = llm_client
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.library_manager = library_manager
        self.save_dir = save_dir
        self.temp_code_file = os.path.join(os.path.abspath(save_dir), "temp_code.py")
        self.config = config or get_circle_config(num_circles)
        self.container_type = container_type or self.config["container_type"]
        if self.config["num_circles"] != num_circles:
            raise ValueError("The framework and configuration must use the same circle count.")
        self.initial_code = _make_initial_circle_code(num_circles, self.container_type)
        if self.library_manager:
            self.library_manager.config = self.config
        self.prompt_sampler = PromptSampler(algorithm_library, num_circles,
                                            library_manager, llm_client, user_mutation_guide,
                                             container_type=self.container_type,
                                             target_value=self.config.get("target_value"))
        self._setup_component_references()
        self.current_code = self._initialize_current_code()
        self.phase_clients = {}
        self.generation_stats: List[GenerationStats] = []
        self.best_positions_history: List[List[Tuple[float,float]]] = []
        self.best_codes_history: List[str] = []
        self._last_phase0_data: Optional[Dict] = None
        self._current_generation = 0
        self._consecutive_no_improvement = 0
        self.user_mutation_guide = user_mutation_guide or {}
        if hasattr(self.prompt_sampler, 'set_user_mutation_guide'):
            self.prompt_sampler.set_user_mutation_guide(self.user_mutation_guide)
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
            logger.info("Component references initialized")
        except Exception as e:
            logger.error(f"Failed to initialize component references: {e}")
            self._components_initialized = True

    def _evaluate_code(self, code: str, num_runs: int = 10) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        """
        Returns (best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_w).
        """
        logger.info(f"Evaluating code across {num_runs} runs...")
        start_time = time.time()
        run_scores = []
        run_widths = []
        best_score = 0.0
        best_w = 1.0
        error_msg = ""
        failures = []

        for run in range(num_runs):
            try:
                with open(self.temp_code_file, 'w', encoding='utf-8') as f:
                    f.write(code)

                try:
                    result_dict = evaluate_program(
                        self.temp_code_file,
                        num_circles=self.num_circles,
                        container_type=self.container_type,
                    )
                finally:
                    if os.path.exists(self.temp_code_file):
                        os.unlink(self.temp_code_file)

                score = result_dict.get("sum_radii", 0.0)
                validity = result_dict.get("validity", 0.0)
                w = result_dict.get("w", 1.0)
                run_scores.append(score if validity >= 0.5 else 0.0)
                run_widths.append(w)
                if validity < 0.5 or score <= 0:
                    failures.append(f"run {run + 1}: {result_dict.get('error') or 'invalid packing or nonpositive score'}")

                if validity >= 0.5 and score > best_score:
                    best_score = score
                    best_w = w
            except Exception as e:
                logger.error(f"Evaluation failed on run {run}: {e}")
                failures.append(f"run {run + 1}: {type(e).__name__}: {e}"[:500])
                run_scores.append(0.0)
                run_widths.append(1.0)

        valid_scores = [s for s in run_scores if s > 0]
        if self.num_circles == 21 and failures:
            return 0.0, 0.0, "; ".join(failures)[:1000], run_scores, [], 0.0, 1.0
        if not valid_scores:
            return 0.0, 0.0, f"All {num_runs} runs failed", [0.0] * num_runs, [], 0.0, 1.0

        mean_score = np.mean(valid_scores)
        best_score = max(valid_scores)
        quality_score = len(valid_scores) / num_runs
        evaluation_time = time.time() - start_time

        best_positions = []
        if best_score > 0:
            positions = self._get_positions_from_code(code)
            if positions:
                best_positions = positions

        logger.info(
            f"Evaluation complete - best score: {best_score:.10f}, mean score: {mean_score:.10f}, success rate: {quality_score:.2%}, elapsed time: {evaluation_time:.2f} s, best width: {best_w:.10f}")

        return best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_w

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
                            logger.info(f"Loaded the best algorithm from the library: {best_algorithm_name} (score: {best_score:.10f})")
                            return best_code
            except Exception as e:
                logger.warning(f"Failed to load the best algorithm from the library: {e}")
        logger.info("Using the default initial code")
        return self.initial_code

    def _record_generation_stats(self, gen: int, best_score: float, mean_score: float, run_scores: List[float],
                                 error_msg: str, quality_score: float = 0.0) -> None:
        valid_scores = [s for s in run_scores if s != 0.0]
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
                best_score > self.generation_stats[-2].best_score if len(self.generation_stats) > 1 else True):
            self.best_codes_history.append(self.current_code)
            logger.info(f"🟢 Recorded a new best code in generation {gen}: score={best_score:.10f}")
        else:
            self.best_codes_history.append(
                self.best_codes_history[-1] if self.best_codes_history else self.current_code)
        logger.info(
            f"Generation {gen} statistics: best score={best_score:.10f}, success rate={stats.success_rate:.1%}, code length={stats.code_length} lines")

    def _save_generation_results(self, gen: int, current_best: float):
        logger.info(f"💾 Preparing to save generation {gen}: score={current_best:.10f}")
        save_code = self.current_code
        self._save_generation_best_code(gen, save_code, current_best)

    def _save_generation_best_code(self, gen: int, code: str, best_score: float) -> None:
        logger.info(f"💾 [Generation {gen} save] Saving the best result: score={best_score:.10f}")
        gen_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(gen_dir, exist_ok=True)
        code_file = os.path.join(gen_dir, f"best_code_gen_{gen:03d}_score{best_score:.10f}.py")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(f"# Circle-packing solver - best result at generation {gen} (score: {best_score:.10f})\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n")
            f.write(code)
        logger.info(f"✅ Saved the best code from generation {gen}: {code_file}")

        result = self._get_packing_result_from_code(code)
        if result:
            centers, radii, _, w = result
            h = 2.0 - w
            self._plot_single_positions(gen_dir, gen, centers, radii, best_score, w, h)
        else:
            logger.warning(f"No valid positions were found for generation {gen}; skipping the plot")

    def _is_valid_score(self, score: float) -> bool:
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                score > 0 and score <= 3.0)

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
            logger.info(f"Created the client for phase {normalized_phase} (generation {current_gen})")
            return phase_client
        except Exception as e:
            logger.error(f"Failed to create the client for phase {normalized_phase}: {e}")
            return self.llm_client

    def _validate_and_evaluate_algorithm(self, algorithm_name: str, code: str, num_runs: int = None) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        """Returns (best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_w)."""
        if num_runs is None:
            num_runs = self.config.get("evaluation_runs", 10)
        self._last_candidate_error = ""
        if not code or not code.strip():
            logger.warning(f"Algorithm evaluation [{algorithm_name}] received empty code")
            self._last_candidate_error = "Code is empty"
            return 0.0, 0.0, "Code is empty", [0.0] * num_runs, [], 0.0, 1.0
        if 'run_packing' not in code:
            logger.warning(f"Algorithm evaluation [{algorithm_name}] is missing run_packing")
            self._last_candidate_error = "Missing run_packing function"
            return 0.0, 0.0, "Missing run_packing function", [0.0] * num_runs, [], 0.0, 1.0
        try:
            logger.info(f"Algorithm evaluation [{algorithm_name}] started...")
            # Unpack the seven return values.
            best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_w = self._evaluate_code(
                code, num_runs=num_runs
            )
            if not self._is_valid_score(best_score):
                logger.warning(f"Algorithm evaluation [{algorithm_name}] returned an invalid result: {best_score}")
                self._last_candidate_error = error_msg or "Evaluation result is invalid"
                return 0.0, 0.0, error_msg or "Evaluation result is invalid", run_scores, [], 0.0, 1.0
            valid_scores = [s for s in run_scores if s != 0.0]
            success_rate = len(valid_scores) / len(run_scores) if run_scores else 0
            logger.info(
                f"Algorithm evaluation [{algorithm_name}] complete: score={best_score:.10f}, success rate={success_rate:.1%}, width={best_w:.10f}")
            self._update_performance_records_after_evaluation(algorithm_name, best_score)
            if hasattr(self, '_generation_valid_evaluations'):
                self._generation_valid_evaluations.append(
                    (best_score, mean_score, run_scores, quality_score))
            return best_score, mean_score, error_msg, run_scores, best_positions, quality_score, best_w
        except Exception as e:
            logger.error(f"Algorithm evaluation [{algorithm_name}] raised an error during validation: {e}")
            self._last_candidate_error = f"Evaluation error: {type(e).__name__}: {e}"[:1000]
            return 0.0, 0.0, f"Evaluation error: {str(e)}", [0.0] * num_runs, [], 0.0, 1.0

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
                current_score = self.prompt_sampler.algorithm_scorer.performance_records.get(algorithm_name, 0.0)
                if best_score > current_score:
                    self.prompt_sampler.algorithm_scorer.performance_records[algorithm_name] = best_score
            if (is_real_algorithm and self.library_manager and
                    hasattr(self.library_manager, 'performance_records')):
                current_score = self.library_manager.performance_records.get(algorithm_name, 0.0)
                if best_score > current_score:
                    self.library_manager.performance_records[algorithm_name] = best_score
        except Exception as e:
            logger.warning(f"Failed to update the performance record for {algorithm_name}: {e}")

    def _get_real_current_best(self, fallback_best: float) -> float:
        try:
            if self.library_manager:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", 0.0)
                if self._is_valid_score(library_best):
                    return library_best
            if self.generation_stats:
                historical_best = max(stat.best_score for stat in self.generation_stats)
                if self._is_valid_score(historical_best):
                    return historical_best
            return fallback_best if self._is_valid_score(fallback_best) else 0.0
        except Exception as e:
            logger.warning(f"Failed to obtain the current reference score: {e}; using fallback score {fallback_best:.10f}")
            return fallback_best

    def _process_crossover_line_enhanced(self, crossover_code: str, algorithm_info: Dict, num_runs: int,
                                         current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'crossover_algorithm')
        logger.info(f"🔄 [Crossover path] Processing algorithm: {algorithm_name}")
        if not crossover_code.strip():
            logger.warning("⚠️ Crossover code is empty")
            return False, True, 0.0
        original_state = self._save_current_state()
        # Unpack the seven return values.
        crossover_best, crossover_mean, crossover_error, crossover_runs, crossover_positions, crossover_quality, crossover_w = self._validate_and_evaluate_algorithm(
            algorithm_name, crossover_code, num_runs=num_runs
        )
        if (crossover_best == 0.0 or not self._is_valid_score(crossover_best)):
            logger.warning(f"❌ Code execution failed; regeneration is required: {algorithm_name} - {crossover_error}")
            self._restore_original_state(original_state)
            return False, True, 0.0

        new_crossover_code = crossover_code
        performance_improvement = (crossover_best - current_best) / current_best if current_best > 0 else 0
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
            logger.info(f"🎉 [Crossover path accepted] {algorithm_name} - performance improvement: {performance_improvement:.10}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                crossover_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ [Crossover path rejected] Improvement below threshold: {performance_improvement:.10%} < {performance_threshold:.10%}")

        if should_save_to_library and self.library_manager:
            try:
                save_code = new_crossover_code if should_adopt_for_performance else crossover_code
                success = self.library_manager.process_crossover_algorithm(
                    algorithm_name, save_code, crossover_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Crossover algorithm '{algorithm_name}' was added to the library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the crossover algorithm to the library: {e}")

        return should_adopt_for_performance, False, crossover_best

    def _process_innovation_line_enhanced(self, mutation_code: str, algorithm_info: Dict, num_runs: int,
                                          current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'mutation_algorithm')
        logger.info(f"🧬 [Mutation path] Processing algorithm: {algorithm_name}")
        if not mutation_code.strip():
            logger.warning("⚠️ Mutation-path algorithm code is empty")
            return False, True, 0.0
        original_state = self._save_current_state()
        mutation_best, mutation_mean, mutation_error, mutation_runs, mutation_positions, mutation_quality, mutation_w = self._validate_and_evaluate_algorithm(
            algorithm_name, mutation_code, num_runs=num_runs
        )
        if (mutation_best == 0.0 or not self._is_valid_score(mutation_best)):
            logger.warning(f"❌ Mutation-path algorithm failed to run; regeneration is required: {algorithm_name} - {mutation_error}")
            self._restore_original_state(original_state)
            return False, True, 0.0
        new_mutation_code = mutation_code
        performance_improvement = (mutation_best - current_best) / current_best if current_best > 0 else 0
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
            logger.info(f"🎉 [Mutation path accepted] {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                mutation_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ [Mutation path rejected] Improvement below threshold: {performance_improvement:.10%} < {performance_threshold:.10%}")
        if should_save_to_library and self.library_manager:
            try:
                save_code = self.current_code if should_adopt_for_performance else mutation_code
                success = self.library_manager.process_innovative_algorithm(
                    algorithm_name, save_code, mutation_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Mutation-path algorithm '{algorithm_name}' was added to the library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the mutation-path algorithm to the library: {e}")
        return should_adopt_for_performance, False, mutation_best

    def _process_greedy_line_enhanced(self, greedy_code: str, algorithm_info: Dict, num_runs: int,
                                      current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'greedy_algorithm')
        logger.info(f"🎯 [Greedy path] Processing algorithm: {algorithm_name}")
        if not greedy_code.strip():
            logger.warning("⚠️ Greedy-path code is empty")
            return False, True, 0.0
        original_state = self._save_current_state()
        greedy_best, greedy_mean, greedy_error, greedy_runs, greedy_positions, greedy_quality, greedy_w = self._validate_and_evaluate_algorithm(
            algorithm_name, greedy_code, num_runs=num_runs
        )
        if (greedy_best == 0.0 or not self._is_valid_score(greedy_best)):
            logger.warning(f"❌ Greedy-path code failed to run; regeneration is required: {algorithm_name} - {greedy_error}")
            self._restore_original_state(original_state)
            return False, True, 0.0
        new_greedy_code = greedy_code
        if not new_greedy_code or 'run_packing' not in new_greedy_code:
            logger.error("❌ Greedy-path code is invalid; retaining the existing code")
            self._restore_original_state(original_state)
            return False, False, greedy_best
        performance_improvement = (greedy_best - current_best) / current_best if current_best > 0 else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("greedy_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", current_best)
                should_save_to_library = greedy_best > library_best
                logger.info(
                    f"Greedy-path save check: current score={greedy_best:.10f}, library best={library_best:.10f}, save={should_save_to_library}")
            except Exception as e:
                logger.warning(f"Failed to retrieve library status: {e}")
                should_save_to_library = False
        else:
            should_save_to_library = False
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
            logger.info(f"🎉 [Greedy path accepted] {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                greedy_best
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ [Greedy path rejected] Improvement below threshold: {performance_improvement:.10%} < {performance_threshold:.10%}")
        if should_save_to_library and self.library_manager:
            try:
                save_code = new_greedy_code if should_adopt_for_performance else greedy_code
                success = self.library_manager.process_greedy_algorithm(
                    algorithm_name, save_code, greedy_best, skip_validation=True
                )
                if success:
                    logger.info(f"📚 Greedy-path algorithm '{algorithm_name}' was added to the library and replaced the current best algorithm")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the greedy-path algorithm to the library: {e}")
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
                best_score = library_status.get("best_score", 0.0)
                if performance_score > best_score:
                    logger.info(f"Greedy-path save condition met: better than the current best algorithm ({performance_score:.10f} > {best_score:.10f})")
                    return True
                else:
                    logger.info(
                        f"Greedy-path save condition not met: the current best algorithm was not outperformed ({performance_score:.10f} <= {best_score:.10f})")
                    return False
            elif line_type == "innovation":
                if current_count < max_size:
                    return True
                else:
                    worst_score = library_status.get("worst_score", 0.0)
                    return performance_score > worst_score
            else:
                if current_count < max_size:
                    worst_score = library_status.get("worst_score", 0.0)
                    return performance_score > worst_score
                else:
                    worst_score = library_status.get("worst_score", 0.0)
                    return performance_score > worst_score
        except Exception as e:
            logger.warning(f"Failed to check algorithm-library status: {e}")
            return False

    def _execute_phase2_generation(self, num_runs: int,
                                   current_best: float,
                                   phase1_selection: Dict[str, Any],
                                   phase0_diagnosis: Dict[str, Any]) -> bool:
        logger.info("💻 [Stage 2 - generation] Starting code implementation in the three generation paths")
        line_name_mapping = {'crossover': 'crossover', 'mutation': 'mutation', 'greedy': 'greedy'}
        phase1_selection = phase1_selection or {}
        max_code_retries = 2
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Stage 2 is using the current reference score: {real_current_best:.10f}")
        line_states = {
            'crossover': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0, 'evaluated': False
            },
            'mutation': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0, 'evaluated': False
            },
            'greedy': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0, 'evaluated': False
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
            logger.info(f"🎯 Generating code for the {line_name} path...")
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
                        logger.error(f"❌ Failed to build the prompt for the {line_name} path")
                        retry_feedback = "The requested algorithm prompt could not be constructed."
                        continue
                    if retry_feedback:
                        phase2_prompt += ("\n\nThe previous attempt for this same algorithm line failed: "
                                          f"{retry_feedback}\nGenerate a corrected complete algorithm that follows "
                                          "the supplied strategy and return contract.\n")
                    logger.info(f"👨‍💻 Requesting code for the {line_name} path (attempt {code_attempt + 1}/{max_code_retries})...")
                    start_time = time.time()
                    llm_response = phase_client.generate_code(phase2_prompt, stream=False)
                    generation_time = time.time() - start_time
                    if not llm_response:
                        logger.warning(f"⚠️ The {line_name} path returned an empty response")
                        retry_feedback = "The response was empty."
                        continue
                    logger.info(f"✅ LLM generation for the {line_name} path completed in {generation_time:.2f} s")
                    formatted_response = self._validate_and_fix_phase2_format(llm_response, target_line)
                    crossover_code, mutation_code, greedy_code, algorithms_info = self._extract_phase2_algorithms(
                        formatted_response, line_name
                    )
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
                        logger.warning(f"⚠️ No valid code was returned for the {line_name} path; retrying")
                        retry_feedback = "No complete run_packing() code could be extracted."
                        continue
                    code_validation = self._validate_code_structure(line_states[line_name]['code'])
                    if not code_validation['valid']:
                        logger.warning(f"⚠️ Code-structure validation failed for the {line_name} path: {code_validation['reason']}")
                        retry_feedback = code_validation['reason']
                        continue
                    logger.info(f"✅ Code validation passed for the {line_name} path")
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
                    line_states[line_name]['evaluated'] = (
                        self._is_valid_score(line_best_score) and not need_retry)
                    line_states[line_name]['need_retry'] = need_retry and (
                            line_states[line_name]['retry_count'] < max_code_retries)
                    line_states[line_name]['best_score'] = line_best_score
                    if need_retry:
                        retry_feedback = (self._last_candidate_error[:1000] or
                                          f"Evaluation failed; check execution, geometry, and the {self.num_circles}-circle return contract.")
                    if success and self._is_valid_score(line_best_score) and line_best_score > best_score_in_phase:
                        improvement = (
                                              line_best_score - best_score_in_phase) / best_score_in_phase if best_score_in_phase > 0 else 0
                        best_score_in_phase = line_best_score
                        actual_improvement = True
                        logger.info(
                            f"🎉 The {line_name} path improved the score; updated reference: {best_score_in_phase:.10f} (improvement: {improvement:.10%})")
                    if not line_states[line_name]['need_retry']:
                        break
                except Exception as e:
                    logger.error(f"💥 Generation failed for the {line_name} path (attempt {code_attempt + 1}): {e}")
                    retry_feedback = f"{type(e).__name__}: {e}"[:500]
                    line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
        logger.info("📋 [Stage 2 generation report]")
        for line_name in ['crossover', 'mutation', 'greedy']:
            state = line_states[line_name]
            status = "✅ Evaluated" if state['evaluated'] else "❌ Failed"
            retry_status = f"attempts={state['retry_count']}"
            if state.get('skipped'):
                final_status = "skipped: no strategy"
            elif self._is_valid_score(state['best_score']):
                final_status = "evaluated"
            else:
                final_status = "failed: attempt limit reached"
            score_info = f"score: {state['best_score']:.10f}" if self._is_valid_score(state['best_score']) else "score: invalid"
            actual_improve_flag = " 🎉" if (state['success'] and self._is_valid_score(state['best_score']) and
                                           state['best_score'] > real_current_best) else ""
            logger.info(f"  {line_name} path: {status}{actual_improve_flag}, {score_info}, {retry_status}, {final_status}")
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
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                validation_result['reason'] = f'Python syntax error on line {e.lineno}: {e.msg}'
                return validation_result
            run_function = next((node for node in tree.body
                                 if isinstance(node, ast.FunctionDef)
                                 and node.name == 'run_packing'), None)
            if run_function is None:
                validation_result['reason'] = 'Missing run_packing function'
                return validation_result
            validation_result['has_run_packing'] = True
            validation_result['has_imports'] = any(isinstance(node, (ast.Import, ast.ImportFrom))
                                                   for node in tree.body)
            validation_result['has_return'] = any(isinstance(node, ast.Return)
                                                  for node in ast.walk(run_function))
            if not validation_result['has_return']:
                validation_result['reason'] = 'Missing return statement in run_packing'
                return validation_result
            validation_result['valid'] = True
            return validation_result
        except Exception as e:
            validation_result['reason'] = f'Validation error: {str(e)}'
            return validation_result

    def _validate_and_fix_phase2_format(self, llm_response: str, target_line: str = None) -> str:
        if not llm_response:
            return llm_response
        try:
            has_evolve_blocks = '# EVOLVE-BLOCK-START' in llm_response and '# EVOLVE-BLOCK-END' in llm_response
            line_header_map = {
                "crossover": ["=== Crossover-line algorithm ===", "Crossover-line algorithm"],
                "mutation": ["=== Mutation-line algorithm ===", "Mutation-line algorithm"],
                "greedy": ["=== Greedy-line algorithm ===", "Greedy-line algorithm"]
            }
            has_header = False
            if target_line in line_header_map:
                headers = line_header_map[target_line]
                has_header = any(header in llm_response for header in headers)
            else:
                has_header = True
            if has_evolve_blocks and has_header:
                return llm_response
            logger.warning(f"⚠️ Stage 2 response format is nonstandard for target path {target_line}; attempting repair...")
            code_blocks = re.findall(r'```python\s*(.*?)\s*```', llm_response, re.DOTALL)
            if not code_blocks:
                code_blocks = re.findall(r'def run_packing.*?return.*?(?=\n\s*$|\n\s*\"\"\"|\n\s*#|\n\s*def|\Z)',
                                         llm_response, re.DOTALL)
            fixed_response = ""
            if code_blocks:
                line_header_info = {
                    "crossover": ("Crossover-line algorithm", "crossover_algorithm", "Recovered crossover candidate"),
                    "mutation": ("Mutation-line algorithm", "mutation_algorithm", "Recovered mutation candidate"),
                    "greedy": ("Greedy-line algorithm", "greedy_algorithm", "Recovered greedy candidate")
                }
                header_info = line_header_info.get(target_line, ("Algorithm", "recovered_algorithm", "Recovered from the response"))
                fixed_response += f"=== {header_info[0]} ===\n"
                fixed_response += f"Algorithm name: {header_info[1]}\n"
                fixed_response += f"Algorithm description: {header_info[2]}\n\n"
                fixed_response += "# EVOLVE-BLOCK-START\n"
                fixed_response += code_blocks[0].strip() + "\n"
                fixed_response += "# EVOLVE-BLOCK-END"
                logger.info(f"✅ Format repair completed for the {target_line} path")
            return fixed_response if fixed_response else llm_response
        except Exception as e:
            logger.error(f"Format repair failed: {e}")
            return llm_response

    def _extract_phase2_algorithms(self, llm_response: str, target_line: str = None) -> Tuple[str, str, str, Dict]:
        logger.info(f"🔍 [Stage 2 code extraction] Parsing the response for target path {target_line}")
        crossover_code = ""
        mutation_code = ""
        greedy_code = ""
        algorithms_info = {
            'crossover': {'name': 'crossover_algorithm', 'description': ''},
            'mutation': {'name': 'mutation_algorithm', 'description': ''},
            'greedy': {'name': 'greedy_algorithm', 'description': ''}
        }
        try:
            if not llm_response or not llm_response.strip():
                logger.warning("❌ The LLM response is empty")
                return "", "", "", algorithms_info
            code_blocks = self._extract_code_blocks_enhanced(llm_response)
            if code_blocks:
                logger.info(f"✅ Extracted {len(code_blocks)} code block(s)")
                if target_line == "crossover":
                    if len(code_blocks) >= 1:
                        crossover_code = code_blocks[0]
                        algo_name, algo_desc = self._extract_algorithm_info(llm_response, "Crossover-line")
                        algorithms_info['crossover']['name'] = algo_name
                        algorithms_info['crossover']['description'] = algo_desc
                        logger.info("✅ Extracted code for the crossover path")
                elif target_line == "mutation":
                    if len(code_blocks) >= 1:
                        mutation_code = code_blocks[0]
                        algo_name, algo_desc = self._extract_algorithm_info(llm_response, "Mutation-line")
                        algorithms_info['mutation']['name'] = algo_name
                        algorithms_info['mutation']['description'] = algo_desc
                        logger.info("✅ Extracted code for the mutation path")
                elif target_line == "greedy":
                    if len(code_blocks) >= 1:
                        greedy_code = code_blocks[0]
                        algo_name, algo_desc = self._extract_algorithm_info(llm_response, "Greedy-line")
                        algorithms_info['greedy']['name'] = algo_name
                        algorithms_info['greedy']['description'] = algo_desc
                        logger.info("✅ Extracted code for the greedy path")
            if not any([crossover_code, mutation_code, greedy_code]):
                logger.warning("🔄 Code-block extraction failed; trying the fallback extraction strategy...")
                backup_code = self._extract_code_backup(llm_response)
                if backup_code:
                    if target_line == "crossover":
                        crossover_code = backup_code
                        algorithms_info['crossover']['name'] = "recovered_crossover_algorithm"
                        algorithms_info['crossover']['description'] = "Recovered from the response."
                    elif target_line == "mutation":
                        mutation_code = backup_code
                        algorithms_info['mutation']['name'] = "recovered_mutation_algorithm"
                        algorithms_info['mutation']['description'] = "Recovered from the response."
                    elif target_line == "greedy":
                        greedy_code = backup_code
                        algorithms_info['greedy']['name'] = "recovered_greedy_algorithm"
                        algorithms_info['greedy']['description'] = "Recovered from the response."
                    logger.info(f"🔄 Fallback extraction succeeded for the {target_line} path")
            for code, line_type in [
                (crossover_code, 'crossover'),
                (mutation_code, 'mutation'),
                (greedy_code, 'greedy')
            ]:
                if code:
                    cleaned_code = self._clean_and_validate_code(code, line_type)
                    if line_type == 'crossover':
                        crossover_code = cleaned_code
                    elif line_type == 'mutation':
                        mutation_code = cleaned_code
                    elif line_type == 'greedy':
                        greedy_code = cleaned_code
            final_result = (
                crossover_code if target_line == "crossover" else "",
                mutation_code if target_line == "mutation" else "",
                greedy_code if target_line == "greedy" else "",
                algorithms_info
            )
            logger.info(f"📋 [Stage 2 extraction complete] Target path={target_line}")
            return final_result
        except Exception as e:
            logger.error(f"💥 Stage 2 code extraction raised an exception: {e}")
            return "", "", "", algorithms_info

    def _extract_code_blocks_enhanced(self, response: str) -> List[str]:
        code_blocks = []
        try:
            evolve_pattern = r'# EVOLVE-BLOCK-START\s*(.*?)\s*# EVOLVE-BLOCK-END'
            evolve_matches = re.findall(evolve_pattern, response, re.DOTALL)
            if evolve_matches:
                logger.info(f"✅ Extracted {len(evolve_matches)} code block(s) using EVOLVE-BLOCK markers")
                code_blocks.extend(evolve_matches)
                return code_blocks
            python_pattern = r'```python\s*(.*?)\s*```'
            python_matches = re.findall(python_pattern, response, re.DOTALL)
            if python_matches:
                logger.info(f"✅ Extracted {len(python_matches)} code block(s) using Python code fences")
                code_blocks.extend(python_matches)
                return code_blocks
            function_pattern = r'def run_packing\(.*?\):.*?(?=\n\s*def\s|\n\s*$|\Z)'
            function_matches = re.findall(function_pattern, response, re.DOTALL)
            if function_matches:
                logger.info(f"✅ Extracted {len(function_matches)} run_packing function(s)")
                code_blocks.extend(function_matches)
                return code_blocks
            if 'def run_packing' in response:
                start_idx = response.find('def run_packing')
                next_def = response.find('\ndef ', start_idx + 1)
                if next_def == -1:
                    next_def = len(response)
                code_block = response[start_idx:next_def].strip()
                if code_block:
                    logger.info("✅ Found a code block using permissive extraction")
                    code_blocks.append(code_block)
                    return code_blocks
            logger.warning("❌ All code-extraction methods failed")
            return []
        except Exception as e:
            logger.error(f"Code-block extraction raised an exception: {e}")
            return []

    def _extract_algorithm_info(self, response: str, line_type: str) -> Tuple[str, str]:
        try:
            algorithm_name = f"{line_type.lower().replace('-', '_')}_algorithm"
            algorithm_description = f"{line_type} algorithm"
            header_pattern = rf'===\s*{re.escape(line_type)}\s+algorithm\s*===\s*Algorithm name:\s*(.*?)\s*Algorithm description:\s*(.*?)(?=\s*# EVOLVE-BLOCK-START|\s*```|\s*$)'
            match = re.search(header_pattern, response, re.DOTALL)
            if match:
                algo_name = match.group(1).strip() if match.group(1) else algorithm_name
                algo_desc = match.group(2).strip() if match.group(2) else algorithm_description
                return algo_name, algo_desc
            lines = response.split('\n')
            for i, line in enumerate(lines):
                if line_type in line and i + 2 < len(lines):
                    algo_name = line.strip()
                    algo_desc = '\n'.join(lines[i + 1:i + 3]).strip()[:100]
                    return algo_name, algo_desc
            return algorithm_name, algorithm_description
        except Exception as e:
            logger.warning(f"Failed to extract algorithm information: {e}")
            return f"{line_type.lower().replace('-', '_')}_algorithm", f"{line_type} algorithm"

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
                logger.warning(f"⚠️ {line_type} code is missing run_packing; attempting repair")
                if 'import' in cleaned and 'return' in cleaned:
                    cleaned = f"def run_packing():\n    {cleaned}"
            required_keywords = ['def run_packing', 'import', 'return']
            missing_keywords = [kw for kw in required_keywords if kw not in cleaned]
            if missing_keywords:
                logger.warning(f"⚠️ {line_type} code is missing required elements: {missing_keywords}")
            return cleaned
        except Exception as e:
            logger.error(f"Code cleanup failed: {e}")
            return code

    def _get_positions_from_code(self, code: str) -> Optional[List[Tuple[float, float]]]:
        """Extract circle-center positions from the code output."""
        result = self._get_packing_result_from_code(code)
        if result:
            centers, _, _, _ = result  # Unpack four values and retain centers.
            return [(x, y) for x, y in centers]
        return None

    def _plot_single_positions(self, save_dir: str, gen: int, centers: np.ndarray, radii: np.ndarray, score: float,
                               w: float, h: float):
        try:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
            ax.set_aspect('equal')
            ax.add_patch(patches.Rectangle((0, 0), w, h, fill=False, edgecolor='black'))
            for (x, y), r in zip(centers, radii):
                circle = patches.Circle((x, y), r, edgecolor='blue', facecolor='lightblue', alpha=0.6)
                ax.add_patch(circle)
            plt.title(f"Circle Packing - Generation {gen} (Score: {score:.10f})")
            plt.xlabel("X")
            plt.ylabel("Y")
            img_file = os.path.join(save_dir, f"best_layout_gen_{gen:03d}_score{score:.10f}.png")
            plt.savefig(img_file, dpi=150)
            plt.close()
            logger.info(f"🖼️ Saved the layout plot for generation {gen}")
        except Exception as e:
            logger.error(f"Failed to plot the layout for generation {gen}: {e}")

    def _get_fallback_diagnosis(self) -> Dict[str, Any]:
        return {
            "performance_insights": {
                "top_performers_analysis": "No verified algorithm ranking is available in fallback mode.",
                "underperformers_analysis": "No verified underperformer analysis is available in fallback mode.",
                "algorithm_type_performance": "No verified comparison among algorithm types is available in fallback mode."
            },
            "technical_effectiveness": {
                "adaptive_mechanisms": "Not established by the available fallback evidence."
            },
            "parameter_patterns": {
                "effective_ranges": "Use task-specific values from the supplied implementation and configuration.",
                "adaptive_parameters": "Not established by the available fallback evidence."
            },
            "experience_patterns": {
                "success_patterns": [],
                "failure_patterns": []
            },
            "design_guidance": {
                "crossover_directions": [],
                "mutation_opportunities": [],
                "greedy_directions": []
            }
        }

    def _get_fallback_algorithm_selection(self) -> Dict[str, Any]:
        return {
            "crossover_strategy": {
                "strategy_name": "Implementation-based crossover strategy",
                "architecture": {
                    "main_framework": "Use a framework supported by the parent algorithm code.",
                    "integration_method": "Combine compatible operations identified in the parent algorithms.",
                    "execution_flow": "Derive the execution flow from the selected parent algorithms."
                },
                "techniques": {
                    "initialization": "Hexagonal-grid initialization",
                    "optimization": "Use the optimization procedure present in the parent algorithms.",
                    "post_processing": "Use only post-processing steps supported by the parent algorithms.",
                    "adaptive_mechanism": "Derive adaptation from the parent algorithms; do not assume unverified mechanisms."
                },
                "experience_application": {
                    "applied_success_patterns": "Use patterns supported by available evaluation evidence.",
                    "diversity_maintenance": "Use diversity mechanisms present in the parent algorithms.",
                    "exploration_exploitation_balance": "Describe the balance using operations present in the parent algorithms."
                },
                "design_reference": {
                    "followed_directions": "Derive the direction from the parent algorithms.",
                    "performance_basis": "Do not make performance claims without evaluation evidence.",
                    "technical_basis": "Use only mechanisms present in the supplied code."
                }
            },
            "mutation_strategy": {
                "innovation_name": "Implementation-based mutation strategy",
                "problem_focus": {
                    "targeted_bottlenecks": "Derive bottlenecks from the supplied evaluation evidence.",
                    "technical_breakthroughs": "Use mechanisms supported by the parent algorithms.",
                    "performance_targets": "Improve the task objective relative to the current reference; do not assume a numeric target."
                },
                "core_innovations": {
                    "novel_initialization": "Use initialization mechanisms present in the parent algorithms.",
                    "novel_optimization": "Combine compatible optimization steps from the parent algorithms.",
                    "advanced_adaptation": "Do not add adaptation mechanisms unsupported by the parent algorithms.",
                    "theoretical_basis": "Do not assert a theoretical basis unless it is documented in the supplied materials."
                },
                "parameter_system": {
                    "robust_design": "Use parameter handling supported by the parent algorithms.",
                    "intelligent_adaptation": "Use feedback mechanisms present in the parent algorithms.",
                    "convergence_innovation": "Use stopping criteria supported by the supplied implementation."
                },
                "design_reference": {
                    "followed_opportunities": "Derive opportunities from the supplied algorithms and evaluation evidence.",
                    "avoided_failures": "Derive failure modes from the supplied algorithms and evaluation evidence."
                }
            }
        }

    def _execute_phase0_diagnosis(self, gen: int, current_best: float) -> Optional[Dict[str, Any]]:
        logger.info(f"🔍 [Stage 0 - diagnosis] Starting diagnosis for generation {gen}")
        if not self.config.get("enable_phase0_diagnosis", True):
            logger.info("⏭️ Skipping Stage 0 diagnosis")
            return self._get_fallback_diagnosis()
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
            from utils.circle_utils import ResponseParser
            attempts = 2
            retry_feedback = ""
            for attempt in range(attempts):
                try:
                    phase_client = self._get_phase_client(
                        "0_diagnosis", generation=self._current_generation, attempt=attempt)
                    prompt = phase0_prompt
                    if retry_feedback:
                        prompt += ("\n\nThe previous Stage 0 attempt failed: " + retry_feedback +
                                   ". Return one complete JSON object matching the required schema.\n")
                    logger.info("🧠 Requesting problem diagnosis from the LLM (attempt %s/%s)...",
                                attempt + 1, attempts)
                    start_time = time.time()
                    phase0_response = phase_client.generate_code(prompt, stream=False)
                    logger.info("Stage 0 request completed in %.2f s", time.time() - start_time)
                    if not phase0_response or not phase0_response.strip():
                        retry_feedback = "the response was empty"
                        logger.warning("Stage 0 returned an empty response (attempt %s/%s)",
                                       attempt + 1, attempts)
                        continue
                    decoded_response = self._ensure_utf8_encoding(phase0_response)
                    diagnosis_data = ResponseParser.extract_json_from_response_three_phase(decoded_response)
                    if diagnosis_data and (self.num_circles != 21 or self._valid_circle_phase0(diagnosis_data)):
                        self._log_phase_diagnosis_results(diagnosis_data, "phase0")
                        self._last_phase0_data = diagnosis_data
                        logger.info("💾 Stage 0 diagnosis data was saved")
                        return diagnosis_data
                    retry_feedback = "the JSON was invalid or missing required fields"
                    logger.warning("Stage 0 response lacks valid diagnosis fields (attempt %s/%s)",
                                   attempt + 1, attempts)
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                    logger.warning("Stage 0 request failed (attempt %s/%s): %s",
                                   attempt + 1, attempts, retry_feedback)
            return None if self.num_circles == 21 else self._get_fallback_diagnosis()
        except Exception as e:
            logger.error(f"💥 Stage 0 execution failed: {e}")
            if self.config.get("num_circles") == 21:
                return None
            return self._get_fallback_diagnosis()

    def _execute_phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        logger.info("🔄 [Stage 1 - crossover strategy] Designing an algorithm-combination strategy")
        try:
            phase1_crossover_prompt = self.prompt_sampler.phase1_crossover_strategy(phase0_diagnosis)
            from utils.circle_utils import ResponseParser
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    logger.info("Requesting crossover strategy (attempt %s/2)", attempt + 1)
                    phase1_response = phase_client.generate_code(phase1_crossover_prompt, stream=False)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"[:500]
                    logger.warning("Stage 1 crossover attempt %s failed: %s", attempt + 1, reason)
                    phase1_crossover_prompt += ("\n\nThe previous strategy request failed: " + reason +
                                                ". Return one complete JSON strategy with the selected parents.\n")
                    continue
                if not phase1_response:
                    reason = "empty response"
                    crossover_strategy = None
                else:
                    decoded_response = self._ensure_utf8_encoding(phase1_response)
                    crossover_strategy = (ResponseParser.extract_json_from_response_three_phase(decoded_response)
                                          or self._fallback_parse_response(decoded_response))
                    reason = "invalid JSON" if not crossover_strategy else "invalid strategy fields"
                if isinstance(crossover_strategy, dict) and self.num_circles == 21:
                    for section, fields in {
                        'architecture': ('execution_flow',),
                        'experience_application': ('applied_success_patterns',),
                    }.items():
                        values = crossover_strategy.get(section)
                        if isinstance(values, dict):
                            for field in fields:
                                if isinstance(values.get(field), list) and all(
                                        isinstance(item, str) and item.strip() for item in values[field]):
                                    values[field] = '\n'.join(values[field])
                    valid = (self._valid_circle_crossover_strategy(crossover_strategy)
                             and crossover_strategy['parent_algorithms'] == self.prompt_sampler.selected_crossover_parents)
                else:
                    valid = bool(crossover_strategy)
                if valid:
                    crossover_strategy['parent_algorithms'] = self.prompt_sampler.selected_crossover_parents
                    self._log_phase1_crossover_results(crossover_strategy)
                    return crossover_strategy
                logger.warning("Stage 1 crossover attempt %s rejected: %s", attempt + 1, reason)
                phase1_crossover_prompt += ("\n\nThe previous response was rejected: " + reason +
                                            ". Return complete JSON with every requested field and the exact selected parents.")
            return None
        except Exception as e:
            logger.error(f"💥 Stage 1 crossover-strategy execution failed: {e}")
            return None

    def _execute_phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        logger.info("🧬 [Stage 1 - mutation strategy] Designing a mutation strategy")
        try:
            phase_client = self._get_phase_client("1_selection", generation=self._current_generation, attempt=0)
            phase1_mutation_prompt = self.prompt_sampler.phase1_mutation_strategy(phase0_diagnosis)
            from utils.circle_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_mutation_prompt
                    if retry_feedback:
                        prompt += ("\n\nThe previous strategy response failed: " + retry_feedback +
                                   ". Return one complete JSON object matching the requested schema.\n")
                    phase1_response = phase_client.generate_code(prompt, stream=False)
                    decoded = self._ensure_utf8_encoding(phase1_response) if phase1_response else ""
                    mutation_strategy = (ResponseParser.extract_json_from_response_three_phase(decoded)
                                         or self._fallback_parse_response(decoded)) if decoded else None
                    if mutation_strategy and (self.num_circles != 21 or
                                              self._valid_circle_mutation_strategy(mutation_strategy)):
                        self._log_phase1_mutation_results(mutation_strategy)
                        return mutation_strategy
                    retry_feedback = "the response was empty, invalid JSON, or missing required strategy fields"
                    logger.warning("Stage 1 mutation attempt %s returned an invalid strategy", attempt + 1)
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                    logger.warning("Stage 1 mutation attempt %s failed: %s", attempt + 1, retry_feedback)
            return None if self.num_circles == 21 else self._get_fallback_algorithm_selection()["mutation_strategy"]
        except Exception as e:
            logger.error(f"💥 Stage 1 mutation-strategy execution failed: {e}")
            if self.config.get("num_circles") == 21:
                return None
            return self._get_fallback_algorithm_selection()["mutation_strategy"]

    def _log_phase_diagnosis_results(self, data: Dict[str, Any], phase: str):
        if phase == "phase0":
            logger.info("📋 [Stage 0 results] Problem diagnosis complete")
            if data:
                perf_insights = data.get('performance_insights', {})
                tech_effect = data.get('technical_effectiveness', {})
                param_patterns = data.get('parameter_patterns', {})
                exp_patterns = data.get('experience_patterns', {})
                design_guide = data.get('design_guidance', {})
                success_count = len(exp_patterns.get('success_patterns', []))
                fail_count = len(exp_patterns.get('failure_patterns', []))
                crossover_dirs = len(design_guide.get('crossover_directions', []))
                mutation_opps = len(design_guide.get('mutation_opportunities', []))
                logger.info(f"  Successful patterns: {success_count}, failure patterns: {fail_count}")
                logger.info(f"  Crossover directions: {crossover_dirs}, mutation opportunities: {mutation_opps}")

    def _log_phase1_crossover_results(self, crossover_strategy: Dict):
        logger.info("[Phase 1: Crossover strategy]")
        logger.info("========================================")
        if crossover_strategy:
            strategy_name = crossover_strategy.get('strategy_name', 'Unnamed strategy')
            logger.info(f"✅ [Strategy design]: {strategy_name}")
            architecture = crossover_strategy.get('architecture', {})
            logger.info("  📐 Architecture:")
            logger.info(f"    - Main framework: {architecture.get('main_framework', 'Not specified')}")
            logger.info(f"    - Integration method: {architecture.get('integration_method', 'Not specified')}")
            logger.info(f"    - Execution flow: {architecture.get('execution_flow', 'Not specified')}")
            techniques = crossover_strategy.get('techniques', {})
            logger.info("  ⚙️ Technical components:")
            logger.info(f"    - Initialization: {techniques.get('initialization', 'Not specified')}")
            logger.info(f"    - Optimization: {techniques.get('optimization', 'Not specified')}")
            logger.info(f"    - Post-processing: {techniques.get('post_processing', 'Not specified')}")
            logger.info(f"    - Adaptive mechanism: {techniques.get('adaptive_mechanism', 'Not specified')}")
            experience = crossover_strategy.get('experience_application', {})
            logger.info("  📚 Experience application:")
            logger.info(f"    - Applied patterns: {experience.get('applied_success_patterns', 'Not specified')}")
            logger.info(f"    - Diversity maintenance: {experience.get('diversity_maintenance', 'Not specified')}")
            logger.info(f"    - Exploration-exploitation balance: {experience.get('exploration_exploitation_balance', 'Not specified')}")
        logger.info("========================================")

    def _log_phase1_mutation_results(self, mutation_strategy: Dict):
        logger.info("📋 [Stage 1 - mutation strategy details]")
        logger.info("========================================")
        if mutation_strategy:
            innovation_name = mutation_strategy.get('innovation_name', 'Unnamed algorithm')
            logger.info(f"✅ [Mutation algorithm]: {innovation_name}")
            problem_focus = mutation_strategy.get('problem_focus', {})
            logger.info("  🎯 Problem focus:")
            logger.info(f"    - Targeted bottlenecks: {problem_focus.get('targeted_bottlenecks', 'Not specified')}")
            logger.info(f"    - Technical advances: {problem_focus.get('technical_breakthroughs', 'Not specified')}")
            logger.info(f"    - Performance targets: {problem_focus.get('performance_targets', 'Not specified')}")
            core_innovations = mutation_strategy.get('core_innovations', {})
            logger.info("  💡 Core innovations:")
            logger.info(f"    - Initialization: {core_innovations.get('novel_initialization', 'Not specified')}")
            logger.info(f"    - Optimization: {core_innovations.get('novel_optimization', 'Not specified')}")
            logger.info(f"    - Adaptation: {core_innovations.get('advanced_adaptation', 'Not specified')}")
            logger.info(f"    - Theoretical basis: {core_innovations.get('theoretical_basis', 'Not specified')}")
            parameter_system = mutation_strategy.get('parameter_system', {})
            logger.info("  ⚙️ Parameter system:")
            logger.info(f"    - Robustness design: {parameter_system.get('robust_design', 'Not specified')}")
            logger.info(f"    - Adaptation: {parameter_system.get('intelligent_adaptation', 'Not specified')}")
            logger.info(f"    - Convergence: {parameter_system.get('convergence_innovation', 'Not specified')}")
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

    @staticmethod
    def _has_prompt_fields(data: Any, fields: Dict[str, Any]) -> bool:
        if not isinstance(data, dict):
            return False
        for key, expected in fields.items():
            value = data.get(key)
            if isinstance(expected, dict):
                if not CSMEvolve._has_prompt_fields(value, expected):
                    return False
            elif expected is list:
                if not isinstance(value, list) or not all(
                        isinstance(item, str) and item.strip() for item in value):
                    return False
            elif not isinstance(value, str) or not value.strip():
                return False
        return True

    def _valid_circle_phase0(self, data: Any) -> bool:
        return self._has_prompt_fields(data, {
            'performance_insights': dict.fromkeys((
                'top_performers_analysis', 'underperformers_analysis',
                'algorithm_type_performance'), str),
            'technical_effectiveness': {'adaptive_mechanisms': str},
            'parameter_patterns': dict.fromkeys(('effective_ranges', 'adaptive_parameters'), str),
            'experience_patterns': dict.fromkeys(('success_patterns', 'failure_patterns'), list),
            'design_guidance': dict.fromkeys((
                'crossover_directions', 'mutation_opportunities', 'greedy_directions'), list),
        })

    def _valid_circle_crossover_strategy(self, data: Any) -> bool:
        return self._has_prompt_fields(data, {
            'strategy_name': str,
            'parent_algorithms': list,
            'architecture': dict.fromkeys(('main_framework', 'integration_method', 'execution_flow'), str),
            'techniques': dict.fromkeys((
                'initialization', 'optimization', 'post_processing', 'adaptive_mechanism'), str),
            'experience_application': dict.fromkeys((
                'applied_success_patterns', 'diversity_maintenance',
                'exploration_exploitation_balance'), str),
            'design_reference': dict.fromkeys((
                'followed_directions', 'performance_basis', 'technical_basis'), str),
        }) and len(data['parent_algorithms']) == 2

    def _valid_circle_mutation_strategy(self, data: Any) -> bool:
        return self._has_prompt_fields(data, {
            'innovation_name': str,
            'problem_focus': dict.fromkeys((
                'targeted_bottlenecks', 'technical_breakthroughs', 'performance_targets'), str),
            'core_innovations': dict.fromkeys((
                'novel_initialization', 'novel_optimization',
                'advanced_adaptation', 'theoretical_basis'), str),
            'parameter_system': dict.fromkeys((
                'robust_design', 'intelligent_adaptation', 'convergence_innovation'), str),
            'design_reference': dict.fromkeys(('followed_opportunities', 'avoided_failures'), str),
        })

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
            logger.warning(f"UTF-8 decoding issue; attempting repair: {e}")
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
        logger.info(f"[Generation {gen} evolution started] Current best: {current_best:.10f}")
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Starting generation {gen} from the current reference score: {real_current_best:.10f}")
        improved = False
        self._generation_valid_evaluations = []
        self._generation_attempt_completed = False
        retries = 0
        if hasattr(self.prompt_sampler, '_force_sync_performance_records'):
            self.prompt_sampler._force_sync_performance_records()
        if hasattr(self.prompt_sampler, 'algorithm_profiles'):
            self.prompt_sampler.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        while retries < max_retries and not improved:
            try:
                logger.info(f"Attempt {retries + 1}/{max_retries}, reference score: {real_current_best:.10f}")
                improved = self._execute_three_phase_prompting(gen, retries, num_runs,
                                                               real_current_best)
                if improved and self.generation_stats:
                    gen_scores = []
                    for stats in self.generation_stats:
                        if stats.generation == gen and self._is_valid_score(stats.best_score):
                            gen_scores.append(stats.best_score)
                    if gen_scores:
                        gen_best = max(gen_scores)
                        if gen_best > real_current_best:
                            improvement_rate = (gen_best - real_current_best) / real_current_best
                            logger.info(
                                f"Generation {gen}, attempt {retries + 1} improved the score: {real_current_best:.10f} → {gen_best:.10f} (improvement: {improvement_rate:.10%})")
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
                logger.error(f"Generation {gen}, attempt {retries + 1} raised an exception: {e}")
                retries += 1
        if not improved:
            logger.info(f"None of the {max_retries} attempts in generation {gen} improved the score")
        if (not improved and self._generation_attempt_completed
                and self._generation_valid_evaluations):
            gen_best, mean_score, run_scores, quality_score = max(
                self._generation_valid_evaluations, key=lambda item: item[0])
            self._record_generation_stats(
                gen, gen_best, mean_score, run_scores,
                "Valid candidates evaluated; best score unchanged", quality_score)
        if (not self._generation_attempt_completed or
                not any(stat.generation == gen for stat in self.generation_stats)):
            raise RuntimeError(f"Generation {gen} stopped before candidate evaluation completed")
        self._synchronize_global_state()
        return improved

    def _execute_three_phase_prompting(self, gen: int, retry: int, num_runs: int,
                                       current_best: float) -> bool:
        attempt_info = f"generation {gen}, attempt {retry + 1}"
        logger.info(f"🎯 [Three-stage process started] {attempt_info} (current best: {current_best:.10f})")
        try:
            logger.info(f"\n📊 [Stage 0 - diagnosis] {attempt_info}")
            phase0_diagnosis = self._execute_phase0_diagnosis(gen, current_best)
            if not phase0_diagnosis:
                logger.warning("❌ Stage 0 diagnosis failed; skipping this attempt")
                return False
            logger.info(f"\n🔄 [Stage 1 - crossover strategy] {attempt_info}")
            phase1_crossover = self._execute_phase1_crossover_strategy(phase0_diagnosis)
            if not phase1_crossover:
                logger.warning("❌ Stage 1 crossover strategy failed; skipping the crossover path")
            logger.info(f"\n🧬 [Stage 1 - mutation strategy] {attempt_info}")
            phase1_mutation = self._execute_phase1_mutation_strategy(phase0_diagnosis)
            if not phase1_mutation:
                logger.warning("❌ Stage 1 mutation strategy failed; skipping the mutation path")
            phase1_selection = {}
            if phase1_crossover:
                phase1_selection["crossover_strategy"] = phase1_crossover
            if phase1_mutation:
                phase1_selection["mutation_strategy"] = phase1_mutation
            logger.info(f"\n💻 [Stage 2 - generation] {attempt_info}")
            improved = self._execute_phase2_generation(num_runs, current_best,
                                                       phase1_selection, phase0_diagnosis)
            self._generation_attempt_completed = True
            if improved:
                logger.info(f"🎉 [Three-stage process succeeded] {attempt_info}: score improved")
            else:
                logger.info(f"ℹ️ [Three-stage process completed] {attempt_info}: no improvement")
            return improved
        except Exception as e:
            logger.error(f"💥 [Three-stage process failed] {attempt_info}: {e}")
            return False

    def _pre_run_checks(self) -> bool:
        checks = [
            ("Region size", self.region_size > 0),
            ("Number of circles", self.num_circles > 0),
            ("LLM client", self.llm_client is not None),
            ("Algorithm library", self.algorithm_library is not None),
            ("Program database", self.program_db is not None),
            ("Current code", self.current_code and 'run_packing' in self.current_code),
            ("Prompt sampler", self.prompt_sampler is not None)
        ]
        all_passed = True
        for check_name, check_result in checks:
            if not check_result:
                logger.error(f"Preflight check failed: {check_name}")
                all_passed = False
        if not self.library_manager:
            logger.warning("Library manager is not configured; algorithm-library functionality will be limited")
        return all_passed

    def _force_initialize_components(self):
        logger.info("Initializing required components on demand...")
        if self.library_manager:
            try:
                if hasattr(self.library_manager, 'performance_records'):
                    record_count = len(self.library_manager.performance_records)
                    logger.info(f"Using {record_count} existing performance records")
                if (hasattr(self.prompt_sampler, 'algorithm_scorer') and
                        self.prompt_sampler.algorithm_scorer):
                    self.prompt_sampler.algorithm_scorer._ensure_initial_performance_records()
            except Exception as e:
                logger.warning(f"Failed to initialize performance records on demand: {e}")
        logger.info("On-demand initialization of required components is complete")

    def _initial_evaluation(self, num_runs: int) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        logger.info("[Initial evaluation] Saving the best library algorithm as generation 0")
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                if library_status["best_algorithm"] != "None":
                    best_algorithm_name = library_status["best_algorithm"]
                    best_score = library_status["best_score"]
                    best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
                    if best_code and self._is_valid_score(best_score):
                        logger.info(f"✅ Loaded the best algorithm from the library: {best_algorithm_name} (score: {best_score:.10f})")
                        self.current_code = best_code
                        result = self._get_packing_result_from_code(best_code)
                        if result:
                            _, _, _, w = result
                        else:
                            w = 1.0
                        init_best = best_score
                        init_mean = best_score
                        init_error = f"Best algorithm from the library: {best_algorithm_name}"
                        init_runs = [best_score]
                        init_quality = 0.9
                        self.program_db.add(self.current_code, init_best, init_mean)
                        self._record_generation_stats(0, init_best, init_mean, init_runs, init_error, init_quality)
                        logger.info("💾 Saving the best library algorithm as generation 0...")
                        self._save_generation_best_code(0, self.current_code, init_best)
                        logger.info(f"✅ Initial evaluation complete: best score={init_best:.10f} (from the library), saved as generation 0")
                        return init_best, init_mean, init_error, init_runs, [], init_quality, w
            except Exception as e:
                logger.warning(f"Failed to retrieve the best algorithm from the library: {e}")
        logger.info("No valid library result is available; evaluating the default code as generation 0")
        return self._fallback_to_default_evaluation(num_runs)

    def _fallback_to_default_evaluation(self, num_runs: int) -> Tuple[
        float, float, str, List[float], List[Tuple[float, float]], float, float]:
        result = self._get_packing_result_from_code(self.initial_code)
        if result:
            _, _, default_best, w = result
            default_mean = default_best
            default_error = "Default algorithm"
            default_runs = [default_best]
            default_positions = []
            default_quality = 1.0
        else:
            default_best, default_mean, default_error, default_runs, default_positions, default_quality = self._evaluate_code(
                self.initial_code, num_runs=num_runs
            )
            w = 1.0
        self.current_code = self.initial_code
        self.program_db.add(self.current_code, default_best, default_mean)
        self._record_generation_stats(0, default_best, default_mean, default_runs, default_error, default_quality)
        logger.info("💾 Saving the default algorithm result as generation 0...")
        self._save_generation_best_code(0, self.current_code, default_best)
        logger.info(f"Initial evaluation complete: best score={default_best:.10f} (default algorithm), saved as generation 0")
        return default_best, default_mean, default_error, default_runs, [], default_quality, w

    def _update_current_code_from_library(self) -> bool:
        try:
            if not self.library_manager:
                return False
            library_status = self.library_manager.get_library_status()
            if (library_status["best_algorithm"] != "None" and
                    library_status["best_score"] > 0):
                current_best = self.generation_stats[-1].best_score if self.generation_stats else 0.0
                library_best = library_status["best_score"]
                if library_best > current_best:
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
            logger.debug(f"Skipped algorithm-library update: {e}")
            return False

    def _check_generation_preconditions(self, gen: int) -> bool:
        if gen == 0:
            return True
        if not self.generation_stats:
            logger.error("No generation history is available; evolution cannot continue")
            return False
        if not self.llm_client:
            logger.error("LLM client is unavailable")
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

    def _save_checkpoint(self, gen: int):
        checkpoint = Path(self.save_dir) / f"checkpoint_{gen:03d}"
        if os.name == "nt":
            checkpoint = Path("\\\\?\\" + str(checkpoint.resolve()))
        if checkpoint.exists():
            if (checkpoint / "state.json").exists():
                raise ValueError(f"Checkpoint already exists: {checkpoint}")
            shutil.rmtree(checkpoint)
        checkpoint.mkdir()
        shutil.copytree(self.algorithm_library.library_path, checkpoint / "algorithm_library",
                        ignore=shutil.ignore_patterns("debug_profiles"))
        state = {
            "generation": gen,
            "current_code": self.current_code,
            "generation_stats": [asdict(item) for item in self.generation_stats],
            "best_codes_history": self.best_codes_history,
            "best_positions_history": self.best_positions_history,
            "programs": [(code, best, mean) for code, best, mean, _ in self.program_db.programs],
            "performance_records": self.library_manager.performance_records,
            "consecutive_no_improvement": self._consecutive_no_improvement,
            "random_state": base64.b64encode(pickle.dumps((random.getstate(), np.random.get_state()))).decode("ascii"),
        }
        pending = checkpoint / "state.json.tmp"
        pending.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        pending.replace(checkpoint / "state.json")

    def _load_checkpoint(self):
        checkpoints = sorted(Path(self.save_dir).glob("checkpoint_*/state.json"))
        if not checkpoints:
            return None
        state = json.loads(checkpoints[-1].read_text(encoding="utf-8"))
        gen = int(state["generation"])
        if checkpoints[-1].parent.name != f"checkpoint_{gen:03d}":
            raise ValueError("Checkpoint generation does not match its directory")
        self.current_code = state["current_code"]
        self.generation_stats = [GenerationStats(**item) for item in state["generation_stats"]]
        self.best_codes_history = state["best_codes_history"]
        self.best_positions_history = state["best_positions_history"]
        self._consecutive_no_improvement = state["consecutive_no_improvement"]
        random_state, numpy_state = pickle.loads(base64.b64decode(state["random_state"]))
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        run_number = os.environ.get("CSM_EVOLVE_RUN")
        if gen == 0 and run_number in {"2", "3"}:
            random.seed(4200 + int(run_number))
            np.random.seed(4200 + int(run_number))
        for code, best, mean in state["programs"]:
            self.program_db.add(code, best, mean)
        self._current_generation = gen
        return gen

    def run(self, generations: int = 30, num_runs: int = 10, max_retries: int = 1):
        logger.info("=" * 60)
        logger.info("Starting the CSM-Evolve circle-packing workflow")
        logger.info(f"Generations: {generations}; runs per generation: {num_runs}")
        logger.info("=" * 60)
        logger.info("Running preflight checks...")
        if not self._pre_run_checks():
            logger.error("Preflight checks failed; evolution cannot start")
            return 0.0
        logger.info("Initializing required components...")
        self._force_initialize_components()
        completed = self._load_checkpoint()
        if completed is not None:
            current_best = max(item.best_score for item in self.generation_stats)
        else:
            logger.info("\n🎯 [Initial evaluation] Evaluating and saving the best library algorithm as generation 0")
            init_best, init_mean, init_error, init_runs, init_best_positions, init_quality, init_w = self._initial_evaluation(1)
            current_best = init_best
            self._consecutive_no_improvement = 0
            self._save_checkpoint(0)
        logger.info(f"📊 Initial reference established: score={current_best:.10f}")
        for gen in range((completed or 0) + 1, generations + 1):
            self._current_generation = gen
            logger.info(f"\n{'=' * 50}")
            logger.info(f"🚀 Starting generation {gen}/{generations} (reference score: {current_best:.10f})")
            logger.info(f"{'=' * 50}")
            if self.library_manager and (gen % 5 == 0 or gen == 1):
                try:
                    self.library_manager.sync_performance_records()
                except Exception as e:
                    pass
            if self.generation_stats:
                historical_best = max(stat.best_score for stat in self.generation_stats)
                if current_best < historical_best:
                    logger.info(f"🔄 Corrected the reference score: {current_best:.10f} → {historical_best:.10f}")
                    current_best = historical_best
            library_updated = self._update_current_code_from_library()
            if library_updated:
                if self.generation_stats:
                    current_best = max(stat.best_score for stat in self.generation_stats)
            if not self._check_generation_preconditions(gen):
                raise RuntimeError(f"Preconditions failed for generation {gen}; search cannot continue")
            improved = self._execute_single_generation(gen, num_runs, max_retries,
                                                       current_best)
            if self.generation_stats and len(self.generation_stats) > 0:
                latest_stats = self.generation_stats[-1]
                if improved and latest_stats.best_score > current_best:
                    improvement = (latest_stats.best_score - current_best) / current_best if current_best > 0 else 0
                    current_best = latest_stats.best_score
                    logger.info(f"🎉 Generation {gen} improved the score: {current_best:.10f} (improvement: {improvement:.10%})")
                else:
                    logger.info(f"ℹ️ Generation {gen} did not improve the score; retaining {current_best:.10f}")
            if improved:
                self._consecutive_no_improvement = 0
            else:
                self._consecutive_no_improvement += 1
                logger.info(f"📉 Consecutive generations without improvement: {self._consecutive_no_improvement}")
            logger.info(f"💾 Generation {gen} complete; saving evolution results...")
            self._save_generation_results(gen, current_best)
            self._save_checkpoint(gen)
            logger.info(
                f"✅ Generation {gen} complete - current best: {current_best:.10f}, consecutive generations without improvement: {self._consecutive_no_improvement}")
        logger.info("\n" + "=" * 80)
        logger.info("🏁 Evolution complete; preparing final results")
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
                    logger.info(f"🔄 Using the best library result to repair the final result: {final_best_score:.10f}")
                except Exception as e:
                    logger.error(f"Failed to repair the final result: {e}")
        self._output_final_summary(final_best_score, final_best_code)
        logger.info("CSM-Evolve circle-packing workflow completed")
        logger.info("=" * 80)
        return final_best_score

    def _process_final_results(self, current_best: float) -> Tuple[float, str, List[Tuple[float,float]]]:
        logger.info("🔍 [Final-result processing] Determining the global best solution")
        final_best_score = 0.0
        final_best_code = self.current_code
        final_best_positions = []
        best_source = "Current code"
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", 0.0)
                library_algorithm = library_status.get("best_algorithm", "None")
                if library_algorithm != "None" and self._is_valid_score(library_best):
                    final_best_score = library_best
                    final_best_code = self.algorithm_library.get_algorithm_code(library_algorithm)
                    best_source = f"Library: {library_algorithm}"
                    logger.info(f"🎯 Using the best library result: {library_algorithm} (score: {library_best:.10f})")
            except Exception as e:
                logger.warning(f"Failed to retrieve the best library result: {e}")
        if final_best_score == 0.0 and self.generation_stats:
            all_scores = [stats.best_score for stats in self.generation_stats]
            max_score = max(all_scores)
            max_index = all_scores.index(max_score)
            final_best_score = max_score
            if max_index < len(self.best_codes_history):
                final_best_code = self.best_codes_history[max_index]
            best_source = f"Historical generation {max_index}"
            logger.info(f"📊 Using the best historical result: generation {max_index} (score: {max_score:.10f})")
        if final_best_score == 0.0:
            final_best_score = current_best
            best_source = "Current reference"
            logger.info(f"ℹ️ Using the current reference result: {current_best:.10f}")
        if final_best_code != self.current_code:
            self.current_code = final_best_code
        return final_best_score, final_best_code, final_best_positions

    def _get_packing_result_from_code(self, code: str) -> Optional[Tuple[np.ndarray, np.ndarray, float, float]]:
        """Run run_packing() and normalize its result to (centers, radii, score, width)."""
        with open(self.temp_code_file, 'w', encoding='utf-8') as f:
            f.write(code)
        runner_script = textwrap.dedent(f"""\
        import sys
        import numpy as np
        import json
        sys.path.insert(0, {os.path.dirname(self.temp_code_file)!r})
        spec = __import__('importlib.util').util.spec_from_file_location("program", {self.temp_code_file!r})
        program = __import__('importlib.util').util.module_from_spec(spec)
        spec.loader.exec_module(program)

        result = program.run_packing()
        centers, radii, sum_radii, w = result

        if hasattr(centers, 'tolist'):
            centers = centers.tolist()
        if hasattr(radii, 'tolist'):
            radii = radii.tolist()
        print(json.dumps({{'centers': centers, 'radii': radii, 'sum_radii': sum_radii, 'w': w}}))
        """)
        try:
            completed = subprocess.run(
                [sys.executable, '-B', '-c', runner_script],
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
            radii = np.array(result['radii'])
            sum_radii = result['sum_radii']
            w = result['w']
            return centers, radii, sum_radii, w
        except Exception as e:
            logger.error(f"Exception while retrieving the result: {e}")
            return None
        finally:
            if os.path.exists(self.temp_code_file):
                os.unlink(self.temp_code_file)

    def _validate_final_consistency(self, final_score: float, final_code: str) -> bool:
        logger.info("🔍 Validating final-result consistency...")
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
        logger.info("💾 [Final-result save] Saving the global best solution")
        final_dir = os.path.join(self.save_dir, "final_results")
        os.makedirs(final_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_code_file = os.path.join(final_dir, f"final_best_code_score{final_score:.10f}_{timestamp}.py")
        with open(final_code_file, "w", encoding="utf-8") as f:
            f.write(f"# CSM-Evolve circle-packing solver - final best algorithm\n")
            f.write(f"# Final score (sum of radii): {final_score:.10f}\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Container: {self.container_type}\n")
            f.write("\"\"\"\n")
            f.write("Final evolution summary:\n")
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (final_score - initial_score) / initial_score if initial_score > 0 else 0
                f.write(f"- Initial score: {initial_score:.10f}\n")
                f.write(f"- Final score: {final_score:.10f}\n")
                f.write(f"- Total improvement: {improvement:.10%}\n")
                f.write(f"- Total generations: {len(self.generation_stats)}\n")
            f.write("\"\"\"\n\n")
            f.write(final_code)
        logger.info(f"✅ Saved the final best code: {final_code_file}")

        result = self._get_packing_result_from_code(final_code)
        if result:
            centers, radii, _, w = result
            h = 2.0 - w
            self._plot_final_positions(final_dir, centers, radii, final_score, timestamp, w, h)
        else:
            logger.warning("Could not retrieve the final positions; skipping the final layout plot")

    def _plot_final_positions(self, save_dir: str, centers: np.ndarray, radii: np.ndarray, score: float, timestamp: str,
                              w: float, h: float):
        try:
            plt.figure(figsize=(10, 10))
            ax = plt.gca()
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
            ax.set_aspect('equal')
            ax.add_patch(patches.Rectangle((0, 0), w, h, fill=False, edgecolor='black', linewidth=2))
            for (x, y), r in zip(centers, radii):
                circle = patches.Circle((x, y), r, edgecolor='blue', facecolor='lightblue', alpha=0.6)
                ax.add_patch(circle)
            plt.title(f"CSM-Evolve Circle-Packing Best Layout\nFinal Score: {score:.10f}", fontsize=16, fontweight='bold')
            plt.xlabel("X Coordinate", fontsize=12)
            plt.ylabel("Y Coordinate", fontsize=12)
            plt.grid(True, alpha=0.3)
            stats_text = f"Container width: {w:.10f}\nContainer height: {h:.10f}\nNumber of circles: {len(centers)}\nFinal score: {score:.10f}"
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (score - initial_score) / initial_score if initial_score > 0 else 0
                stats_text += f"\nTotal improvement: {improvement:.10%}\nGenerations: {len(self.generation_stats)}"
            plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            final_plot_file = os.path.join(save_dir, f"final_best_layout_score{score:.10f}_{timestamp}.png")
            plt.savefig(final_plot_file, dpi=300, bbox_inches="tight", facecolor='white')
            plt.close()
            logger.info(f"✅ Saved the final layout plot: {final_plot_file}")
        except Exception as e:
            logger.error(f"💥 Exception while plotting the final layout: {e}")
            raise

    def _output_final_summary(self, final_score: float, final_code: str):
        logger.info("\n" + "🌟" * 40)
        logger.info("🎉 CSM-Evolve final circle-packing results")
        logger.info("🌟" * 40)
        logger.info(f"🏆 Final best score (sum of radii): {final_score:.10f}")
        logger.info(f"📝 Number of lines in the best code: {len(final_code.splitlines())}")
        if self.generation_stats:
            initial_score = self.generation_stats[0].best_score
            improvement = (final_score - initial_score) / initial_score if initial_score > 0 else 0
            logger.info(f"📈 Score improvement: {initial_score:.10f} → {final_score:.10f} (improvement: {improvement:.10%})")
            logger.info(f"🔄 Total generations: {len(self.generation_stats)}")
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                logger.info(f"📚 Algorithm-library size: {library_status.get('total_algorithms', 0)}")
            except:
                pass
        logger.info(f"💾 Results saved to: {os.path.abspath(self.save_dir)}/final_results/")
        logger.info("🌟" * 40)
        logger.info("🔍 Key excerpts from the best code:")
        code_lines = final_code.split('\n')
        for i, line in enumerate(code_lines[:10]):
            if line.strip() and not line.strip().startswith('#'):
                logger.info(f"   {line}")
        logger.info("🌟" * 40)
