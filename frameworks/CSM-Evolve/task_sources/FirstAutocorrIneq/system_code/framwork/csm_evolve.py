# CSM-Evolve framework for the first autocorrelation inequality.
import ast
import logging
import math
import os
import re
import time
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import checkpoint_state
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any

import matplotlib.pyplot as plt
import numpy as np

from config.c1_config import get_c1_config
from core.evaluator import evaluate as evaluate_program
from core.llm_client import LLMClient
from core.program_db import ProgramDatabase
from core.prompt_sampler import PromptSampler

logger = logging.getLogger(__name__)


@dataclass
class GenerationStats:
    generation: int
    best_score: float      # best C₁ (lower is better)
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
                 llm_client: LLMClient,
                 program_db: ProgramDatabase,
                 algorithm_library,
                 library_manager=None,
                 save_dir: str = "c1_results",
                 config=None):
        self.llm_client = llm_client
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.library_manager = library_manager
        self.save_dir = save_dir
        self.config = config or get_c1_config()
        if self.library_manager:
            self.library_manager.config = self.config
        self.prompt_sampler = PromptSampler(program_db, algorithm_library, library_manager, llm_client)
        if self.library_manager:
            from core.algorithm_scorer import AlgorithmScorer
            self.algorithm_scorer = AlgorithmScorer(self.library_manager)
            self.prompt_sampler.set_algorithm_scorer(self.algorithm_scorer)
        else:
            self.algorithm_scorer = None
        self._setup_component_references()
        self.current_code = self._initialize_current_code()
        self.phase_clients = {}
        self.generation_stats: List[GenerationStats] = []
        self.best_sequences_history: List[List[float]] = []
        self.best_codes_history: List[str] = []
        self._current_generation = 0
        self._consecutive_no_improvement = 0
        os.makedirs(save_dir, exist_ok=True)
        llm_log_config = self.config.get("llm_logging", {})
        if llm_log_config.get("enabled", True):
            llm_log_dir = llm_log_config.get("log_dir", "llm_logs")
            full_llm_log_dir = os.path.join(save_dir, llm_log_dir)
            os.makedirs(full_llm_log_dir, exist_ok=True)
            logger.info(f"LLM log directory: {os.path.abspath(full_llm_log_dir)}")
        logger.info(f"CSM-Evolve (First Autocorrelation Inequality) initialization completed; results saved to: {os.path.abspath(save_dir)}")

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

    def _initialize_current_code(self) -> str:
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                if library_status["total_algorithms"] > 0:
                    best_algorithm_name = library_status["best_algorithm"]
                    if best_algorithm_name and best_algorithm_name != "None":
                        best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
                        if best_code and 'search_for_best_sequence' in best_code:
                            best_score = library_status["best_score"]
                            logger.info(f"Loaded the best algorithm from the library: {best_algorithm_name} (C₁={best_score:.10f})")
                            return best_code
            except Exception as e:
                logger.warning(f"Failed to load the best algorithm from the library: {e}")
        raise ValueError("No evaluated library algorithm is available; complete the 15-algorithm initialization first.")

    def _evaluate_code(self, code: str, num_runs: int = 10) -> Tuple[
        float, float, str, List[float], List[float], float, float]:
        """
        Evaluate the code and return (best_c1, mean_c1, error_msg, run_scores, best_sequence, quality_score, best_c1)
        """
        logger.info(f"Evaluating code ({num_runs} runs)...")
        start_time = time.time()
        run_scores = []
        temp_code_path = os.path.join(self.save_dir, "temp_code.py")
        best_score = float('inf')
        best_sequence = None
        error_msg = ""

        for run in range(num_runs):
            try:
                final_code = code
                if not self._quick_syntax_check(final_code):
                    logger.error(f"Code syntax check failed on run {run}; skipping this run")
                    run_scores.append(float('inf'))
                    continue

                with open(temp_code_path, 'w', encoding='utf-8') as f:
                    f.write(final_code)

                try:
                    result_dict = evaluate_program(temp_code_path)
                finally:
                    if os.path.exists(temp_code_path):
                        os.unlink(temp_code_path)

                score = result_dict.get("c1", float('inf'))
                validity = result_dict.get("validity", 0.0)
                if validity < 0.5 or not self._is_valid_score(score):
                    score = float('inf')
                    error_msg = result_dict.get("error_detail") or result_dict.get("error_type", "Invalid evaluation")
                run_scores.append(score)

                if score < best_score:
                    best_score = score
                    best_sequence = result_dict.get("sequence")
            except Exception as e:
                logger.error(f"Evaluation error (run{run} attempt): {e}")
                run_scores.append(float('inf'))

        valid_scores = [s for s in run_scores if s != float('inf')]
        if not valid_scores:
            return float('inf'), float('inf'), f"All {num_runs} runs failed", [float(
                'inf')] * num_runs, None, 0.0, float('inf')

        mean_score = np.mean(valid_scores)
        best_score = min(valid_scores)
        quality_score = len(valid_scores) / num_runs
        evaluation_time = time.time() - start_time

        logger.info(f"Evaluation complete - best C₁: {best_score:.10f}, mean C₁: {mean_score:.10f}, "
                    f"success rate: {quality_score:.2%}, elapsed time: {evaluation_time:.2f}s")

        return best_score, mean_score, error_msg, run_scores, best_sequence, quality_score, best_score

    def _quick_syntax_check(self, code: str) -> bool:
        try:
            compile(code, '<string>', 'exec')
            return True
        except SyntaxError as e:
            logger.error(f"❌ Code syntax error: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Syntax-check exception: {e}")
            return False


    def _is_valid_score(self, score: float) -> bool:
        # Match the original evaluator's score range.
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 1e6)

    def _record_generation_stats(self, gen: int, best_score: float, mean_score: float,
                                 run_scores: List[float], error_msg: str,
                                 quality_score: float = 0.0,
                                 best_sequence: List[float] = None) -> None:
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
        if self.generation_stats and self.generation_stats[-1].generation == gen:
            self.generation_stats.pop()
            self.best_codes_history.pop()
            self.best_sequences_history.pop()
        self.generation_stats.append(stats)
        self.best_sequences_history.append(best_sequence if best_sequence is not None else None)
        if gen == 0 or (len(self.generation_stats) == 1) or (
                best_score < self.generation_stats[-2].best_score if len(self.generation_stats) > 1 else True):
            self.best_codes_history.append(self.current_code)
            logger.info(f"🟢 Recorded new best code: generation {gen}, C₁={best_score:.10f}")
        else:
            self.best_codes_history.append(
                self.best_codes_history[-1] if self.best_codes_history else self.current_code)
        logger.info(
            f"Generation {gen} statistics: best C₁={best_score:.10f}, success rate={stats.success_rate:.1%}, code length={stats.code_length} lines")

    def _save_generation_best_code(self, gen: int, code: str, best_score: float,
                                   best_sequence: List[float] = None) -> None:
        logger.info(f"💾 Saving the best result for generation {gen}: C₁={best_score:.10f}")
        gen_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(gen_dir, exist_ok=True)
        code_file = os.path.join(gen_dir, f"best_code_gen_{gen:03d}_c1_{best_score:.10f}.py")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(f"# First Autocorrelation Inequality solver - best result for generation {gen} (C₁: {best_score:.10f})\n")
            f.write(f"# Generated at:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n")
            f.write(code)
        logger.info(f"✅ Best code for generation {gen} saved: {code_file}")

        if best_sequence is not None:
            self._plot_sequence(gen_dir, gen, best_sequence, best_score)
        else:
            logger.warning(f"Generation {gen}: no evaluated sequence available; skipping plot")

    def _plot_sequence(self, save_dir: str, gen: int, sequence: List[float], score: float):
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(range(len(sequence)), sequence, 'b-', linewidth=1.5, alpha=0.8)
            ax.fill_between(range(len(sequence)), sequence, alpha=0.2)
            ax.set_xlabel("Index i")
            ax.set_ylabel("Value a_i")
            ax.set_title(f"Sequence - Generation {gen} (C₁ = {score:.10f})")
            ax.grid(True, alpha=0.3)
            img_file = os.path.join(save_dir, f"seq_gen_{gen:03d}_c1_{score:.10f}.png")
            plt.savefig(img_file, dpi=150)
            plt.close()
            logger.info(f"📊 Generation {gen} Sequence plot saved")
        except Exception as e:
            logger.error(f"Failed to plot the sequence for generation {gen}: {e}")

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
                client_type=normalized_phase,
                reasoning_effort=phase_config.get("llm_reasoning_effort"),
                enable_thinking=phase_config.get("llm_enable_thinking")
            )
            phase_client.generation = current_gen
            phase_client.phase = normalized_phase
            phase_client.attempt = attempt
            phase_client.log_enabled = log_enabled
            phase_client.log_dir = full_log_dir
            self.phase_clients[cache_key] = phase_client
            logger.info(f"Created a dedicated {normalized_phase} client (generation {current_gen})")
            return phase_client
        except Exception as e:
            logger.error(f"Failed to create a dedicated {normalized_phase} client: {e}")
            return self.llm_client

    # ========== Three-stage execution methods ==========
    def _execute_phase0_diagnosis(self, gen: int, current_best: float) -> Optional[Dict[str, Any]]:
        logger.info(f"🔍 [Phase 0 - diagnosis] Starting generation {gen} diagnosis (C₁ minimization)")
        if not self.config.get("enable_phase0_diagnosis", True):
            logger.info("⏭️ Skipping Phase 0 diagnosis")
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
            from utils.c1_utils import ResponseParser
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
                    if self._valid_phase0(diagnosis_data):
                        self._log_phase_diagnosis_results(diagnosis_data, "phase0")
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
        logger.info("🔄 [Phase 1 - crossover strategy] Starting the algorithm-combination strategy design (C₁ minimization)")
        try:
            phase1_crossover_prompt, selected_parents = self.prompt_sampler.phase1_crossover_strategy(phase0_diagnosis)
            if (len(selected_parents) != 2 or len(set(selected_parents)) != 2
                    or not all(self.algorithm_library.algorithm_exists(name) for name in selected_parents)):
                logger.warning("Crossover requires two distinct available parent algorithms")
                return None
            from utils.c1_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client("1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_crossover_prompt + ("\n\nThe previous response failed: " + retry_feedback +
                            ". Return complete strategy JSON matching the requested schema.\n" if retry_feedback else "")
                    phase1_response = phase_client.generate_code(prompt, stream=False)
                    decoded_response = self._ensure_utf8_encoding(phase1_response) if phase1_response else ""
                    strategy = ResponseParser.extract_json_from_response_three_phase(decoded_response) if decoded_response else None
                    if self._valid_crossover_strategy(strategy):
                        parents = strategy.get("parent_algorithms")
                        if (not isinstance(parents, list) or len(parents) != 2
                                or not all(isinstance(name, str) for name in parents)
                                or set(parents) != set(selected_parents)):
                            retry_feedback = "parent_algorithms must contain exactly the two selected parents: " + json.dumps(selected_parents)
                            logger.warning("Crossover strategy substituted or omitted selected parents (attempt %s/2)", attempt + 1)
                            continue
                        self._log_phase1_crossover_results(strategy)
                        return strategy
                    retry_feedback = "the response was empty or missing required strategy fields or field types"
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                logger.warning("Phase 1 crossover attempt %s failed: %s", attempt + 1, retry_feedback)
            return None
        except Exception as e:
            logger.error(f"💥 Phase 1 crossover execution failed: {e}")
            return None

    def _execute_phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        logger.info("🧬 [Phase 1 - mutation strategy] Starting the algorithm-modification strategy design (C₁ minimization)")
        try:
            phase1_mutation_prompt = self.prompt_sampler.phase1_mutation_strategy(phase0_diagnosis)
            from utils.c1_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client("1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_mutation_prompt + ("\n\nThe previous response failed: " + retry_feedback +
                            ". Return complete strategy JSON matching the requested schema.\n" if retry_feedback else "")
                    phase1_response = phase_client.generate_code(prompt, stream=False)
                    decoded_response = self._ensure_utf8_encoding(phase1_response) if phase1_response else ""
                    strategy = ResponseParser.extract_json_from_response_three_phase(decoded_response) if decoded_response else None
                    if self._valid_mutation_strategy(strategy):
                        self._log_phase1_mutation_results(strategy)
                        return strategy
                    retry_feedback = "the response was empty or missing required strategy fields or field types"
                except Exception as exc:
                    retry_feedback = f"{type(exc).__name__}: {exc}"[:500]
                logger.warning("Phase 1 mutation attempt %s failed: %s", attempt + 1, retry_feedback)
            return None
        except Exception as e:
            logger.error(f"💥 Phase 1 mutation failed: {e}")
            return None

    def _execute_phase2_generation(self, num_runs: int,
                                   current_best: float,
                                   phase1_selection: Dict[str, Any],
                                   phase0_diagnosis: Dict[str, Any]) -> bool:
        logger.info("💻 Phase 2 - code generation: starting focused generation for the three lines")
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
            logger.info(f"🎯 Starting focused generation for the {line_name} line...")
            retry_feedback = ""
            for code_attempt in range(max_code_retries):
                line_states[line_name]['retry_count'] = code_attempt + 1
                line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
                try:
                    phase_client = self._get_phase_client("2_generation",
                                                          generation=self._current_generation,
                                                          attempt=code_attempt)
                    target_line = line_name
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
                    logger.info(f"👨‍💻 Calling the LLM to generate {line_name}-line code (attempt {code_attempt + 1}/{max_code_retries})...")
                    start_time = time.time()
                    llm_response = phase_client.generate_code(phase2_prompt, stream=False)
                    generation_time = time.time() - start_time
                    if not llm_response:
                        logger.warning(f"⚠️ {line_name}line response is empty")
                        retry_feedback = "The response was empty."
                        continue
                    logger.info(f"✅ {line_name}line LLM generation completed,elapsed time: {generation_time:.2f}s")
                    formatted_response = self._validate_and_fix_phase2_format(llm_response, target_line)

                    fallback_name = None
                    if line_name == 'crossover':
                        fallback_name = phase1_selection.get('crossover_strategy', {}).get('strategy_name', 'crossover_algorithm')
                    elif line_name == 'mutation':
                        fallback_name = phase1_selection.get('mutation_strategy', {}).get('innovation_name', 'mutation_algorithm')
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
                        improvement = (best_score_in_phase - line_best_score) / best_score_in_phase if best_score_in_phase != float('inf') else 0
                        best_score_in_phase = line_best_score
                        actual_improvement = True
                        logger.info(f"🎉 The {line_name} line improved the score; updated best score: {best_score_in_phase:.10f} (improvement rate: {improvement:.10%})")
                    if not line_states[line_name]['need_retry']:
                        break
                except Exception as e:
                    logger.error(f"💥 Generation failed for the {line_name} line (attempt {code_attempt + 1}): {e}")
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

    # ========== Three-line processing methods ==========
    def _process_crossover_line_enhanced(self, crossover_code: str, algorithm_info: Dict, num_runs: int,
                                         current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'crossover_algorithm')
        logger.info(f"🔄 Crossover-line processing: {algorithm_name}")
        if not crossover_code.strip():
            logger.warning("⚠️ Crossover-improvement code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        crossover_best, crossover_mean, crossover_error, crossover_runs, crossover_sequence, crossover_quality, _ = self._evaluate_code(
            crossover_code, num_runs=num_runs
        )
        if (crossover_best == float('inf') or not self._is_valid_score(crossover_best)):
            logger.warning(f"❌ Crossover code execution failed; regeneration is required: {algorithm_name} - {crossover_error}")
            self._restore_original_state(original_state)
            return False, True, float('inf')

        new_crossover_code = crossover_code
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
                crossover_quality,
                crossover_sequence
            )
            self.program_db.add(self.current_code, crossover_best, crossover_mean)
            logger.info(f"🎉 Crossover line accepted: {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                crossover_best,
                crossover_sequence
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ Crossover line rejected: improvement {performance_improvement:.10%} did not meet threshold {performance_threshold:.10%}")

        if should_save_to_library and self.library_manager:
            try:
                save_code = new_crossover_code if should_adopt_for_performance else crossover_code
                success = self.library_manager.process_crossover_algorithm(
                    algorithm_name, save_code, crossover_best, skip_validation=True,
                    sequence=crossover_sequence
                )
                if success:
                    logger.info(f"📚 Crossover algorithm '{algorithm_name}' added to the algorithm library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the crossover algorithm to the library: {e}")

        return should_adopt_for_performance, False, crossover_best

    def _process_innovation_line_enhanced(self, mutation_code: str, algorithm_info: Dict, num_runs: int,
                                          current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'mutation_algorithm')
        logger.info(f"🧬 Mutation-line processing: {algorithm_name}")
        if not mutation_code.strip():
            logger.warning("⚠️ Modified-algorithm code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        mutation_best, mutation_mean, mutation_error, mutation_runs, mutation_sequence, mutation_quality, _ = self._evaluate_code(
            mutation_code, num_runs=num_runs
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
                mutation_quality,
                mutation_sequence
            )
            self.program_db.add(self.current_code, mutation_best, mutation_mean)
            logger.info(f"🎉 Mutation line accepted: {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                mutation_best,
                mutation_sequence
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ Mutation line rejected: improvement {performance_improvement:.10%} did not meet threshold {performance_threshold:.10%}")

        if should_save_to_library and self.library_manager:
            try:
                save_code = self.current_code if should_adopt_for_performance else mutation_code
                success = self.library_manager.process_innovative_algorithm(
                    algorithm_name, save_code, mutation_best, skip_validation=True,
                    sequence=mutation_sequence
                )
                if success:
                    logger.info(f"📚 Modified algorithm '{algorithm_name}' added to the algorithm library")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the modified algorithm to the library: {e}")

        return should_adopt_for_performance, False, mutation_best

    def _process_greedy_line_enhanced(self, greedy_code: str, algorithm_info: Dict, num_runs: int,
                                      current_best: float) -> Tuple[bool, bool, float]:
        algorithm_name = algorithm_info.get('name', 'greedy_algorithm')
        logger.info(f"🎯 Greedy-line processing: {algorithm_name}")
        if not greedy_code.strip():
            logger.warning("⚠️ Greedy-improvement code is empty")
            return False, True, float('inf')
        original_state = self._save_current_state()
        greedy_best, greedy_mean, greedy_error, greedy_runs, greedy_sequence, greedy_quality, _ = self._evaluate_code(
            greedy_code, num_runs=num_runs
        )
        if (greedy_best == float('inf') or not self._is_valid_score(greedy_best)):
            logger.warning(f"❌ Greedy-line code execution failed; regeneration is required: {algorithm_name} - {greedy_error}")
            self._restore_original_state(original_state)
            return False, True, float('inf')

        new_greedy_code = greedy_code
        if not new_greedy_code or 'search_for_best_sequence' not in new_greedy_code:
            logger.error("❌ Greedy-line code is invalid; retaining the existing code")
            self._restore_original_state(original_state)
            return False, False, greedy_best

        performance_improvement = (current_best - greedy_best) / current_best if current_best != float('inf') else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("greedy_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold

        library_best = float('inf')
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                logger.info(f"Greedy-line save check: current C₁={greedy_best:.10f}, best in library={library_best:.10f}")
            except Exception as e:
                logger.warning(f"Failed to retrieve library status: {e}")
                library_best = float('inf')

        should_save_to_library = greedy_best < library_best

        if should_adopt_for_performance:
            self.current_code = new_greedy_code
            self._record_generation_stats(
                self._current_generation,
                greedy_best,
                greedy_mean,
                greedy_runs,
                greedy_error,
                greedy_quality,
                greedy_sequence
            )
            self.program_db.add(self.current_code, greedy_best, greedy_mean)
            logger.info(f"🎉 Greedy line accepted: {algorithm_name} - performance improvement: {performance_improvement:.10%}")
            self._save_generation_best_code(
                self._current_generation,
                self.current_code,
                greedy_best,
                greedy_sequence
            )
        else:
            self._restore_original_state(original_state)
            logger.info(f"ℹ️ Greedy line rejected: improvement {performance_improvement:.10%} did not meet threshold {performance_threshold:.10%}")

        if should_save_to_library and self.library_manager:
            try:
                save_code = new_greedy_code if should_adopt_for_performance else greedy_code
                success = self.library_manager.process_greedy_algorithm(
                    algorithm_name, save_code, greedy_best, skip_validation=True,
                    sequence=greedy_sequence
                )
                if success:
                    logger.info(f"📚 Greedy-improved algorithm '{algorithm_name}' added to the library and replaced the best algorithm")
            except Exception as e:
                logger.warning(f"⚠️ Failed to add the greedy algorithm to the library: {e}")

        return should_adopt_for_performance, False, greedy_best

    # ========== Helper methods ==========
    def _save_current_state(self):
        return {
            'current_code': self.current_code,
            'stats_length': len(self.generation_stats),
            'codes_length': len(self.best_codes_history),
            'sequences_length': len(self.best_sequences_history)
        }

    def _restore_original_state(self, original_state):
        self.current_code = original_state['current_code']
        while len(self.generation_stats) > original_state['stats_length']:
            self.generation_stats.pop()
        while len(self.best_codes_history) > original_state['codes_length']:
            self.best_codes_history.pop()
        while len(self.best_sequences_history) > original_state['sequences_length']:
            self.best_sequences_history.pop()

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
                    logger.info(f"Greedy-line save condition not met: not better than the current best algorithm ({performance_score:.10f} >= {best_score:.10f})")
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
                        logger.info(f"Modified-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False

            else:
                if current_count < max_size:
                    worst_score = library_status.get("worst_score", -float('inf'))
                    if performance_score < worst_score:
                        logger.info(f"Crossover lineSave condition met: better than the worst algorithm ({performance_score:.10f} < {worst_score:.10f})")
                        return True
                    else:
                        logger.info(f"Crossover-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False
                else:
                    worst_score = library_status.get("worst_score", -float('inf'))
                    if performance_score < worst_score:
                        logger.info(f"Crossover lineSave condition met: better than the worst algorithm ({performance_score:.10f} < {worst_score:.10f})")
                        return True
                    else:
                        logger.info(f"Crossover-line save condition not met: not better than the worst algorithm ({performance_score:.10f} >= {worst_score:.10f})")
                        return False
        except Exception as e:
            logger.warning(f"Failed to check algorithm-library status: {e}")
            return False

    def _validate_code_structure(self, code: str) -> Dict[str, Any]:
        if not code or not code.strip():
            return {"valid": False, "reason": "Code is empty"}
        try:
            tree = ast.parse(code)
            compile(tree, "<candidate>", "exec")
        except (SyntaxError, ValueError) as exc:
            return {"valid": False, "reason": str(exc)}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef)
                     and node.name == "search_for_best_sequence"]
        if not functions:
            return {"valid": False, "reason": "Missing top-level search_for_best_sequence"}
        entry = functions[-1]
        positional = entry.args.posonlyargs + entry.args.args
        if len(positional) > len(entry.args.defaults) or any(
                default is None for default in entry.args.kw_defaults):
            return {"valid": False, "reason": "search_for_best_sequence must be callable without arguments"}
        return {"valid": True, "reason": ""}

    def _validate_and_fix_phase2_format(self, llm_response: str, target_line: str = None) -> str:
        if not llm_response:
            return llm_response
        has_start = re.search(r'#\s*EVOLVE-BLOCK-START', llm_response, re.IGNORECASE) is not None
        has_end = re.search(r'#\s*EVOLVE-BLOCK-END', llm_response, re.IGNORECASE) is not None
        if has_start or has_end:
            return llm_response

        logger.warning(f"⚠️ Phase 2 response is missing EVOLVE block markers; attempting repair (target line: {target_line})")
        line_header_info = {
            "crossover": ("Crossover-line algorithm", "crossover_algorithm", "Recovered crossover candidate"),
            "mutation": ("Mutation-line algorithm", "mutation_algorithm", "Recovered mutation candidate"),
            "greedy": ("Greedy-line algorithm", "greedy_algorithm", "Recovered greedy candidate")
        }
        header_info = line_header_info.get(target_line, ("Algorithm", "recovered_algorithm", "Recovered from the response"))
        fixed_response = f"=== {header_info[0]} ===\n"
        fixed_response += f"Algorithm name: {header_info[1]}\n"
        fixed_response += f"Algorithm description: {header_info[2]}\n\n"
        fixed_response += "# EVOLVE-BLOCK-START\n"
        code_blocks = re.findall(r'```python\s*(.*?)\s*```', llm_response, re.DOTALL)
        if code_blocks:
            fixed_response += code_blocks[0].strip() + "\n"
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

        evolve_pattern = r'#\s*EVOLVE-BLOCK-START\s*(.*?)\s*#\s*EVOLVE-BLOCK-END'
        evolve_matches = re.findall(evolve_pattern, llm_response, re.DOTALL | re.IGNORECASE)
        if not evolve_matches:
            logger.warning("❌ No EVOLVE-BLOCK code block was found")
            return "", "", "", algorithms_info

        code_content = evolve_matches[0].strip()

        if target_line == "crossover":
            crossover_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Crossover-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['crossover']['name'] = name
            algorithms_info['crossover']['description'] = desc
            logger.info(f"✅ Crossover-line code extracted successfully; algorithm name: {name}")
        elif target_line == "mutation":
            mutation_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Mutation-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['mutation']['name'] = name
            algorithms_info['mutation']['description'] = desc
            logger.info(f"✅ Mutation-line code extracted successfully; algorithm name: {name}")
        elif target_line == "greedy":
            greedy_code = code_content
            name, desc = self._extract_algorithm_info(llm_response, "Greedy-line")
            if name.endswith("_algorithm") and fallback_name:
                name = fallback_name
                logger.info(f"🔄 Using fallback algorithm name: {name}")
            algorithms_info['greedy']['name'] = name
            algorithms_info['greedy']['description'] = desc
            logger.info(f"✅ Greedy-line code extracted successfully; algorithm name: {name}")
        else:
            logger.warning(f"Unknown target line: {target_line}")

        if crossover_code:
            crossover_code = self._clean_code(crossover_code)
        if mutation_code:
            mutation_code = self._clean_code(mutation_code)
        if greedy_code:
            greedy_code = self._clean_code(greedy_code)

        return crossover_code, mutation_code, greedy_code, algorithms_info

    def _extract_algorithm_info(self, response: str, line_type: str) -> Tuple[str, str]:
        try:
            pattern = rf'===\s*{re.escape(line_type)}\s+algorithm\s*===\s*\n\s*#?\s*Algorithm name:\s*(.+?)\s*\n\s*#?\s*Algorithm description:\s*(.+?)(?=\s*#\s*EVOLVE-BLOCK|\s*```|\Z)'
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                desc = match.group(2).strip()
                name = re.sub(r'^[#= ]+', '', name)
                name = re.sub(r'[#= ]+$', '', name)
                return name, desc
            return f"{line_type}_algorithm", f"{line_type} algorithm"
        except Exception as e:
            logger.warning(f"Failed to extract algorithm information: {e}")
            return f"{line_type}_algorithm", f"{line_type} algorithm"

    def _clean_code(self, code: str) -> str:
        """Remove an enclosing Markdown fence without rewriting executable code."""
        if not code:
            return ""
        cleaned = code.strip()
        fence = re.fullmatch(r'```(?:python)?\s*(.*?)\s*```', cleaned,
                             re.DOTALL | re.IGNORECASE)
        return fence.group(1).strip() if fence else cleaned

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
            elif isinstance(expected, tuple):
                if not (isinstance(value, str) and value.strip() or
                        isinstance(value, list) and value and
                        all(isinstance(item, str) and item.strip() for item in value)):
                    return False
            elif not isinstance(value, str) or not value.strip():
                return False
        return True

    def _valid_phase0(self, data: Any) -> bool:
        return self._has_prompt_fields(data, {
            'performance_insights': dict.fromkeys((
                'top_performers_analysis', 'underperformers_analysis',
                'algorithm_type_performance'), str),
            'technical_effectiveness': {'adaptive_mechanisms': str},
            'parameter_patterns': dict.fromkeys(('effective_ranges', 'adaptive_parameters'), str),
            'experience_patterns': dict.fromkeys(('success_patterns', 'failure_patterns'), list),
            'design_guidance': dict.fromkeys((
                'crossover_directions', 'mutation_opportunities', 'greedy_directions'), list) |
                {'implementation_considerations': str},
        })

    def _valid_crossover_strategy(self, data: Any) -> bool:
        return self._has_prompt_fields(data, {
            'strategy_name': str,
            'parent_algorithms': list,
            'architecture': {'main_framework': str, 'integration_method': str,
                             'execution_flow': (str, list)},
            'techniques': dict.fromkeys((
                'initialization', 'optimization', 'post_processing', 'adaptive_mechanism'), str),
            'experience_application': dict.fromkeys((
                'applied_success_patterns', 'diversity_maintenance', 'avoided_failures',
                'exploration_exploitation_balance'), str) | {'applied_success_patterns': (str, list)},
            'design_reference': dict.fromkeys((
                'followed_directions', 'performance_basis', 'technical_basis'), str) | {'followed_directions': (str, list)},
        }) and len(data['parent_algorithms']) == 2

    def _valid_mutation_strategy(self, data: Any) -> bool:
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
        """Decode bytes without rewriting punctuation inside JSON strings."""
        return text.decode("utf-8") if isinstance(text, bytes) else text

    def _get_real_current_best(self, fallback_best: float) -> float:
        try:
            scores = []
            if self.library_manager:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                if self._is_valid_score(library_best):
                    scores.append(library_best)
            if self.generation_stats:
                historical_best = min(stat.best_score for stat in self.generation_stats)
                if self._is_valid_score(historical_best):
                    scores.append(historical_best)
            if self._is_valid_score(fallback_best):
                scores.append(fallback_best)
            return min(scores, default=float('inf'))
        except Exception as e:
            logger.warning(f"Failed to retrieve the current best score: {e}; using fallback score {fallback_best:.10f}")
            return fallback_best

    def _get_fallback_diagnosis(self) -> Dict[str, Any]:
        """Return an evidence-neutral schema when diagnosis is explicitly disabled."""
        return {
            "performance_insights": {
                "top_performers_analysis": "Diagnostic evidence unavailable; use only supplied measured records.",
                "underperformers_analysis": "Evidence unavailable; do not infer causes.",
                "algorithm_type_performance": "Evidence unavailable; compare only measured records."
            },
            "technical_effectiveness": {
                "adaptive_mechanisms": "Evidence unavailable."
            },
            "parameter_patterns": {
                "effective_ranges": "Evidence unavailable.",
                "adaptive_parameters": "Evidence unavailable."
            },
            "experience_patterns": {
                "success_patterns": [],
                "failure_patterns": []
            },
            "design_guidance": {
                "crossover_directions": [],
                "mutation_opportunities": [],
                "greedy_directions": [],
                "implementation_considerations": "Preserve evaluator validity and label any unverified idea as a hypothesis."
            }
        }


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
            logger.info("  ⚙️ Technical components:")
            logger.info(f"    - Initialization: {techniques.get('initialization', 'Unspecified')}")
            logger.info(f"    - Optimization: {techniques.get('optimization', 'Unspecified')}")
            logger.info(f"    - Post-processing: {techniques.get('post_processing', 'Unspecified')}")
            logger.info(f"    - Adaptive mechanism: {techniques.get('adaptive_mechanism', 'Unspecified')}")
        logger.info("========================================")

    def _log_phase1_mutation_results(self, mutation_strategy: Dict):
        logger.info("📋 Phase 1 - detailed mutation-strategy design")
        logger.info("========================================")
        if mutation_strategy:
            innovation_name = mutation_strategy.get('innovation_name', 'Unnamed')
            logger.info(f"✅ Modified algorithm: {innovation_name}")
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
                            logger.info(f"Generation {gen} Generation {retries + 1} attemptImprovement found! {real_current_best:.10f} → {gen_best:.10f} (improvement rate: {improvement_rate:.10%})")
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

    def _synchronize_global_state(self):
        try:
            if self.library_manager:
                self.library_manager.sync_performance_records()
            if self.best_codes_history and len(self.best_codes_history) > 0:
                self.current_code = self.best_codes_history[-1]
        except Exception as e:
            logger.warning(f"Failed to synchronize global state: {e}")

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
                    if best_code and 'search_for_best_sequence' in best_code:
                        self.current_code = best_code
                        logger.info(f"🔄 Updated to the best algorithm in the library: {library_status['best_algorithm']} "
                                    f"({current_best:.10f} → {library_best:.10f})")
                        return True
            return False
        except Exception as e:
            logger.debug(f"Library update skipped: {e}")
            return False


    # ========== Main run method ==========
    def run(self, generations: int = 30, num_runs: int = 10, max_retries: int = 1):
        completed = checkpoint_state.load(self, GenerationStats)
        logger.info("=" * 60)
        logger.info("CSM-Evolve First Autocorrelation Inequality solver started")
        logger.info(f"Framework iterations:{generations},evaluations per candidate algorithm:{num_runs}")
        logger.info("=" * 60)

        # ========== Reuse previously evaluated results from the algorithm library ==========
        init_best = float('inf')
        init_mean = float('inf')
        init_error = ""
        init_runs = []
        init_quality = 0.0
        init_sequence = None
        reuse_success = completed is not None

        if self.library_manager and completed is None:
            try:
                # Read directly from library_manager performance records
                performance_records = self.library_manager.performance_records
                library_status = self.library_manager.get_library_status()
                best_algo = library_status.get("best_algorithm", "None")
                best_score = library_status.get("best_score", float('inf'))

                if best_algo != "None" and self._is_valid_score(best_score):
                    # Read the score directly from the performance records
                    if best_algo in performance_records:
                        cached_score = performance_records[best_algo]
                        if abs(cached_score - best_score) < 1e-10:
                            init_best = cached_score
                            init_mean = cached_score
                            init_quality = 1.0
                            init_error = ""
                            init_runs = [cached_score]
                            reuse_success = True
                            logger.info(f"✅ Reused directly from the algorithm-library performance record: Algorithm={best_algo}, C₁={init_best:.10f}")

                    # Retrieve sequence
                    if reuse_success:
                        init_sequence = self.library_manager.get_algorithm_sequence(best_algo)

                        # Ensure current_code is set
                        if not hasattr(self, 'current_code') or not self.current_code:
                            self.current_code = self.algorithm_library.get_algorithm_code(best_algo)

            except Exception as e:
                logger.warning(f"Failed to reuse results from the algorithm library: {e}")
                reuse_success = False

        # Evaluate only when previous results cannot be reused
        if not reuse_success:
            logger.info("\n🎯 [Initial evaluation] Evaluating the best library result")
            init_best, init_mean, init_error, init_runs, init_sequence, init_quality, _ = self._evaluate_code(
                self.current_code, num_runs=1
            )

            # Update the evaluated source algorithm, never create a phantom library entry.
            if self.library_manager and self._is_valid_score(init_best):
                try:
                    best_name = self.library_manager.get_library_status().get("best_algorithm")
                    if best_name and self.algorithm_library.algorithm_exists(best_name):
                        previous = self.library_manager.performance_records.get(best_name)
                        if not self._is_valid_score(previous) or init_best <= previous:
                            self.library_manager.performance_records[best_name] = init_best
                            if init_sequence:
                                self.algorithm_library.save_algorithm_sequence(best_name, init_sequence)
                        logger.info(f"📚 Initial evaluation belongs to existing algorithm: {best_name} (C₁={init_best:.10f})")
                except Exception as e:
                    logger.warning(f"Failed to update the existing algorithm record: {e}")

        if completed is None:
            self._record_generation_stats(0, init_best, init_mean, init_runs, init_error, init_quality, init_sequence)
            self._save_generation_best_code(0, self.current_code, init_best, init_sequence)
            current_best = init_best
            current_quality = init_quality
            self._consecutive_no_improvement = 0
            checkpoint_state.save(self, 0)
        else:
            current_best = min(item.best_score for item in self.generation_stats)
            current_quality = self.generation_stats[-1].quality_score
        logger.info(f"📊 Initial baseline established: C₁={current_best:.10f}")

        consecutive_failures = 0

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

            improved = self._execute_single_generation(gen, num_runs, max_retries,
                                                       current_best)

            if self.generation_stats and len(self.generation_stats) > 0:
                latest_stats = self.generation_stats[-1]
                if improved and latest_stats.best_score < current_best:
                    improvement = (current_best - latest_stats.best_score) / current_best if current_best != float(
                        'inf') else 0
                    current_best = latest_stats.best_score
                    current_quality = latest_stats.quality_score
                    logger.info(f"🎉 Generation {gen} found an improvement; new C₁: {current_best:.10f} (improvement rate: {improvement:.10%})")
                else:
                    logger.info(f"ℹ️ Generation {gen} did not improve the score; retaining C₁: {current_best:.10f}")

            if improved:
                self._consecutive_no_improvement = 0
                consecutive_failures = 0
            else:
                self._consecutive_no_improvement += 1
                consecutive_failures += 1
                logger.info(f"📉 Consecutive iterations without improvement: {self._consecutive_no_improvement}")

            if self.generation_stats[-1].generation != gen:
                self._record_generation_stats(
                    gen, current_best, current_best, [],
                    "No improvement; retained the previously evaluated best.",
                    current_quality, self.best_sequences_history[-1])
            self._save_generation_results(gen, current_best)
            checkpoint_state.save(self, gen)
            logger.info(
                f"✅ Generation {gen} completed - current best C₁: {current_best:.10f}; consecutive iterations without improvement: {self._consecutive_no_improvement}")

        logger.info("\n" + "=" * 80)
        logger.info("Evolution completed; preparing final results")
        logger.info("=" * 80)

        final_best_score, final_best_code, final_best_sequence = self._process_final_results(current_best)
        self._save_final_results(final_best_score, final_best_code, final_best_sequence)
        self._output_final_summary(final_best_score, final_best_code, final_best_sequence)

        logger.info("🎉 CSM-Evolve First Autocorrelation Inequality task completed.")
        logger.info("=" * 80)
        return final_best_score

    def _save_generation_results(self, gen: int, current_best: float):
        logger.info(f"💾 Preparing to save results for generation {gen}: C₁={current_best:.10f}")
        save_code = self.current_code
        sequence = None
        if gen < len(self.best_sequences_history):
            sequence = self.best_sequences_history[gen]
        self._save_generation_best_code(gen, save_code, current_best, sequence)

    def _process_final_results(self, current_best: float) -> Tuple[float, str, List[float]]:
        logger.info("🔍 [Final-result processing] Determining the global best solution")
        final_best_score = float('inf')
        final_best_code = self.current_code
        final_best_sequence = None
        best_source = "current code"

        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", float('inf'))
                library_algorithm = library_status.get("best_algorithm", "None")
                if library_algorithm != "None" and self._is_valid_score(library_best):
                    final_best_score = library_best
                    final_best_code = self.algorithm_library.get_algorithm_code(library_algorithm)
                    final_best_sequence = self.algorithm_library.get_algorithm_sequence(library_algorithm)
                    best_source = f"Library: {library_algorithm}"
                    logger.info(f"🎯 Using the best algorithm-library result: {library_algorithm} (C₁={library_best:.10f})")
            except Exception as e:
                logger.warning(f"Failed to retrieve the best result from the algorithm library: {e}")

        if self.generation_stats:
            all_scores = [stats.best_score for stats in self.generation_stats]
            min_score = min(all_scores)
            min_index = all_scores.index(min_score)
            if min_score < final_best_score:
                final_best_score = min_score
                if min_index < len(self.best_codes_history):
                    final_best_code = self.best_codes_history[min_index]
                if min_index < len(self.best_sequences_history):
                    final_best_sequence = self.best_sequences_history[min_index]
                best_source = f"Historical generation {self.generation_stats[min_index].generation}"
                logger.info(f"📊 Using the historical best result: {best_source} (C₁={min_score:.10f})")

        if final_best_score == float('inf'):
            final_best_score = current_best
            best_source = "current score"
            logger.info(f"ℹ️ Using the current baseline: {current_best:.10f}")

        if final_best_code != self.current_code:
            self.current_code = final_best_code

        return final_best_score, final_best_code, final_best_sequence

    def _save_final_results(self, final_score: float, final_code: str, final_sequence: List[float]):
        logger.info("💾 [Saving the global best solution]")
        final_dir = os.path.join(self.save_dir, "final_results")
        os.makedirs(final_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_code_file = os.path.join(final_dir, f"final_best_code_c1_{final_score:.10f}_{timestamp}.py")
        with open(final_code_file, "w", encoding="utf-8") as f:
            f.write(f"# CSM-Evolve First Autocorrelation Inequality  solver - Final best algorithm\n")
            f.write(f"# Final C₁: {final_score:.10f}\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            sequence_length = len(final_sequence) if final_sequence is not None else "Unavailable"
            f.write(f"# Sequence length n = {sequence_length}\n")
            f.write("\"\"\"\n")
            f.write("Final evolution summary:\n")
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - final_score) / initial_score if initial_score != float('inf') else 0
                f.write(f"- Initial C₁: {initial_score:.10f}\n")
                f.write(f"- Final C₁: {final_score:.10f}\n")
                f.write(f"- Overall improvement: {improvement:.10%}\n")
                f.write(f"- Total framework iterations: {self._current_generation}\n")
            f.write("\"\"\"\n\n")
            f.write(final_code)
        logger.info(f"✅ Final best code saved: {final_code_file}")

        if final_sequence is not None:
            self._plot_final_sequence(final_dir, final_sequence, final_score, timestamp)
        else:
            logger.warning("Final sequence unavailable; skipping final plot")

    def _plot_final_sequence(self, save_dir: str, sequence: List[float], score: float, timestamp: str):
        try:
            plt.figure(figsize=(12, 6))
            plt.plot(range(len(sequence)), sequence, 'b-', linewidth=1.5, alpha=0.8)
            plt.fill_between(range(len(sequence)), sequence, alpha=0.2)
            plt.xlabel("Index i")
            plt.ylabel("Value a_i")
            plt.title(f"CSM-Evolve best sequence\nC₁ = {score:.10f}", fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)

            stats_text = f"Sequence length: {len(sequence)}\nFinal C₁: {score:.10f}"
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - score) / initial_score if initial_score != float('inf') else 0
                stats_text += f"\nOverall improvement: {improvement:.10%}\nTotal generations: {self._current_generation}"
            plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

            final_plot_file = os.path.join(save_dir, f"final_best_sequence_c1_{score:.10f}_{timestamp}.png")
            plt.savefig(final_plot_file, dpi=300, bbox_inches="tight", facecolor='white')
            plt.close()
            logger.info(f"✅ Final sequence plot saved: {final_plot_file}")
        except Exception as e:
            logger.error(f"💥 Error while plotting the final sequence: {e}")

    def _output_final_summary(self, final_score: float, final_code: str, final_sequence: List[float]):
        logger.info("\n" + "🌟" * 40)
        logger.info("🎉 CSM-Evolve final results for the First Autocorrelation Inequality")
        logger.info("🌟" * 40)
        logger.info(f"🏆 Final best C₁: {final_score:.10f}")
        logger.info(f"📝 Lines in the best code: {len(final_code.splitlines())}  lines")
        if final_sequence is not None:
            logger.info(f"📍 Final sequence length: {len(final_sequence)}")
        if self.generation_stats:
            initial_score = self.generation_stats[0].best_score
            improvement = (initial_score - final_score) / initial_score if initial_score != float('inf') else 0
            logger.info(f"📈 Performance improvement: {initial_score:.10f} → {final_score:.10f} (improvement rate: {improvement:.10%})")
            logger.info(f"🔄 Total framework iterations: {self._current_generation}  ")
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
