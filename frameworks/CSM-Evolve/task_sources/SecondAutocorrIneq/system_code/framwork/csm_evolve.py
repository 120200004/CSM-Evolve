# CSM-Evolve framework for the second autocorrelation inequality.
import ast
import logging
import hashlib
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

from config.c2_config import get_c2_config
from core.evaluator import evaluate as evaluate_program
from core.llm_client import LLMClient
from core.program_db import ProgramDatabase
from core.prompt_sampler import PromptSampler

logger = logging.getLogger(__name__)

@dataclass
class GenerationStats:
    generation: int
    best_score: float      # best C₂ (higher is better)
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
                 save_dir: str = "c2_results",
                 config=None,
                 user_mutation_guide=None):
        self.llm_client = llm_client
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.library_manager = library_manager
        self.save_dir = save_dir
        self.temp_code_file = os.path.join(os.path.abspath(save_dir), "temp_code.py")
        self.config = config or get_c2_config()
        if self.library_manager:
            self.library_manager.config = self.config
        self.prompt_sampler = PromptSampler(algorithm_library, library_manager, user_mutation_guide)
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
        self.user_mutation_guide = user_mutation_guide or {}
        os.makedirs(save_dir, exist_ok=True)
        llm_log_config = self.config.get("llm_logging", {})
        if llm_log_config.get("enabled", True):
            llm_log_dir = llm_log_config.get("log_dir", "llm_logs")
            full_llm_log_dir = os.path.join(save_dir, llm_log_dir)
            os.makedirs(full_llm_log_dir, exist_ok=True)
            logger.info(f"LLM log directory: {os.path.abspath(full_llm_log_dir)}")
        logger.info(f"CSM-Evolve (Second Autocorrelation Inequality) initialization completed; results saved to: {os.path.abspath(save_dir)}")

    def _setup_component_references(self):
        if hasattr(self, '_components_initialized') and self._components_initialized:
            return
        try:
            if hasattr(self.prompt_sampler, 'set_csm_evolve_reference'):
                self.prompt_sampler.set_csm_evolve_reference(self)
            if self.library_manager and hasattr(self.prompt_sampler, 'library_manager'):
                self.prompt_sampler.library_manager = self.library_manager
            self._components_initialized = True
            logger.info("Component references configured")
        except Exception as e:
            logger.error(f"Failed to configure component references: {e}")
            self._components_initialized = True

    def _initialize_current_code(self) -> str:
        if not self.library_manager:
            raise ValueError("A measured algorithm library is required")
        status = self.library_manager.get_library_status()
        name = status.get("best_algorithm")
        score = status.get("best_score")
        code = self.algorithm_library.get_algorithm_code(name) if name and name != "None" else ""
        if not self._is_valid_score(score) or not self._validate_code_structure(code)["valid"]:
            raise ValueError("No valid measured best algorithm is available in the library")
        logger.info("Loaded measured library best %s (C2=%.6f)", name, score)
        return code

    def _evaluate_code(self, code: str, num_runs: int = 10) -> Tuple[
            float, float, str, List[float], List[float], float, float]:
        """
        Evaluate the code and return (best_c2, mean_c2, error_msg, run_scores, best_sequence, quality_score, best_c2)
        """
        logger.info(f"Evaluating code ({num_runs} runs)...")
        start_time = time.time()
        run_scores = []
        best_score = 0.0
        best_sequence = None
        error_msg = ""

        for run in range(num_runs):
            try:
                final_code = code
                if not self._quick_syntax_check(final_code):
                    logger.error(f"Code syntax check failed on run {run}; skipping this run")
                    run_scores.append(0.0)
                    continue

                code_hash = hashlib.sha256(final_code.encode("utf-8")).hexdigest()
                candidate_dir = Path(self.save_dir) / f"generation_{self._current_generation:03d}" / "candidates"
                candidate_dir.mkdir(parents=True, exist_ok=True)
                candidate = candidate_dir / f"{code_hash}.py"
                if not candidate.is_file():
                    candidate.write_text(final_code, encoding="utf-8")
                result_dict = evaluate_program(str(candidate))
                with open(Path(self.save_dir) / "candidate_evaluations.jsonl", "a", encoding="utf-8") as audit:
                    json.dump({"generation": self._current_generation,
                               "timestamp": datetime.now().isoformat(),
                               "evaluation": run + 1, "code_sha256": code_hash,
                               "code_path": str(candidate.relative_to(self.save_dir)),
                               **result_dict}, audit)
                    audit.write("\n")

                score = result_dict.get("c2", 0.0)
                validity = result_dict.get("validity", 0.0)

                valid_score = score if validity >= 0.5 and self._is_valid_score(score) else 0.0
                run_scores.append(valid_score)

                if valid_score > best_score:
                    best_score = valid_score
                    seq_result = result_dict.get("sequence")
                    if seq_result is not None:
                        best_sequence = seq_result
            except Exception as e:
                logger.error(f"Evaluation error (run{run} attempt): {e}")
                run_scores.append(0.0)

        valid_scores = [s for s in run_scores if s > 0.0]
        if not valid_scores:
            return 0.0, 0.0, f"All {num_runs} runs failed", [0.0] * num_runs, None, 0.0, 0.0

        mean_score = np.mean(valid_scores)
        best_score = max(valid_scores)
        quality_score = len(valid_scores) / num_runs
        evaluation_time = time.time() - start_time

        if best_sequence is None and best_score > 0:
            best_sequence = self._get_sequence_from_code(code)

        logger.info(f"Evaluation complete - best C₂: {best_score:.6f}, mean C₂: {mean_score:.6f},"
                    f"success rate: {quality_score:.2%}, elapsed time: {evaluation_time:.2f}s")

        return best_score, mean_score, error_msg, run_scores, best_sequence, quality_score, best_score

    def _quick_syntax_check(self, code: str) -> bool:
        try:
            compile(code, '<string>', 'exec')
            return True
        except SyntaxError as e:
            logger.error(f"Code syntax error: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Syntax-check exception: {e}")
            return False

    def _get_sequence_from_code(self, code: str) -> Optional[List[float]]:
        with open(self.temp_code_file, 'w', encoding='utf-8') as f:
            f.write(code)
        try:
            result = evaluate_program(self.temp_code_file)
            return result.get("sequence") if result.get("validity", 0.0) >= 0.5 else None
        except Exception as e:
            logger.error(f"Error while retrieving the sequence: {e}")
            return None
        finally:
            if os.path.exists(self.temp_code_file):
                os.unlink(self.temp_code_file)

    def _is_valid_score(self, score: float) -> bool:
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0.0 < score <= 1.0)

    def _record_generation_stats(self, gen: int, best_score: float, mean_score: float,
                                 run_scores: List[float], error_msg: str,
                                 quality_score: float = 0.0,
                                 best_sequence: List[float] = None) -> None:
        if not (len(self.generation_stats) == len(self.best_codes_history) == len(self.best_sequences_history)):
            raise ValueError("Generation history lengths disagree")
        if gen > len(self.generation_stats) or gen < len(self.generation_stats) - 1:
            raise ValueError(f"Non-contiguous generation: {gen}")
        if self.generation_stats and best_score < self.generation_stats[-1].best_score:
            raise ValueError("Historical best cannot decrease")
        valid_scores = [s for s in run_scores if self._is_valid_score(s)]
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
        if gen == len(self.generation_stats):
            self.generation_stats.append(stats)
            self.best_codes_history.append(self.current_code)
            self.best_sequences_history.append(best_sequence)
        else:
            self.generation_stats[gen] = stats
            self.best_codes_history[gen] = self.current_code
            self.best_sequences_history[gen] = best_sequence
        logger.info(
            f"Generation {gen} statistics: best C₂={best_score:.6f}, success rate={stats.success_rate:.1%}, code length={stats.code_length} lines")

    def _save_generation_best_code(self, gen: int, code: str, best_score: float,
                                   best_sequence: List[float] = None) -> None:
        logger.info(f"Saving the best result for generation {gen}: C₂={best_score:.6f}")
        gen_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(gen_dir, exist_ok=True)
        code_file = os.path.join(gen_dir, f"best_code_gen_{gen:03d}_c2_{best_score:.6f}.py")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(f"# Second Autocorrelation Inequality solver - best result for generation {gen}(C₂:{best_score:.6f})\n")
            f.write(f"# Generated at:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n")
            f.write(code)
        logger.info(f"✅ Best code for generation {gen} saved:{code_file}")

        if best_sequence is not None:
            self._plot_sequence(gen_dir, gen, best_sequence, best_score)
        else:
            logger.warning(f"Generation {gen}: no recorded sequence available; skipping plot")

    def _plot_sequence(self, save_dir: str, gen: int, sequence: List[float], score: float):
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(range(len(sequence)), sequence, 'b-', linewidth=1.5, alpha=0.8)
            ax.fill_between(range(len(sequence)), sequence, alpha=0.2)
            ax.set_xlabel("Index i")
            ax.set_ylabel("Value f_i")
            ax.set_title(f"Step Function - Generation {gen} (C₂ = {score:.6f})")
            ax.grid(True, alpha=0.3)
            img_file = os.path.join(save_dir, f"seq_gen_{gen:03d}_c2_{score:.6f}.png")
            plt.savefig(img_file, dpi=150)
            plt.close()
            logger.info(f"📊 Generation {gen} Sequence plot saved")
        except Exception as e:
            logger.error(f"Failed to plot the sequence for generation {gen}:{e}")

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
            logger.info(f"Created a dedicated {normalized_phase} client ( {current_gen})")
            return phase_client
        except Exception as e:
            logger.error(f"Failed to create a dedicated {normalized_phase} client: {e}")
            raise

    # ========== Three-stage execution methods ==========
    def _execute_phase0_diagnosis(self, gen: int, current_best: float) -> Optional[Dict[str, Any]]:
        logger.info(f"🔍 Phase 0 - diagnosis: starting generation {gen} (C₂ maximization).")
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
            from utils.c2_utils import ResponseParser
            required = {"performance_insights", "technical_effectiveness",
                        "parameter_patterns", "experience_patterns", "design_guidance"}
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "0_diagnosis", generation=self._current_generation, attempt=attempt)
                    prompt = phase0_prompt
                    if retry_feedback:
                        prompt += ("\n\nRequired JSON correction: " + retry_feedback +
                                   ". Return one complete JSON object matching the required schema.\n")
                    phase0_response = phase_client.generate_code(prompt, stream=False)
                    diagnosis_data = (ResponseParser.extract_json_from_response_three_phase(
                        phase0_response) if phase0_response else None)
                    guidance = diagnosis_data.get("design_guidance") if isinstance(diagnosis_data, dict) else None
                    if (isinstance(diagnosis_data, dict) and required.issubset(diagnosis_data)
                            and isinstance(guidance, dict)
                            and all(guidance.get(key) for key in
                                    ("greedy_directions", "crossover_directions", "mutation_opportunities"))):
                        self._log_phase_diagnosis_results(diagnosis_data)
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
            from utils.c2_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_prompt
                    if retry_feedback:
                        prompt += ("\n\nRequired strategy correction: " + retry_feedback +
                                   ". Return one complete JSON strategy matching the requested schema.\n")
                    response = phase_client.generate_code(prompt, stream=False)
                    strategy = ResponseParser.extract_json_from_response_three_phase(response) if response else None
                    parents = self.prompt_sampler.selected_crossover_parents
                    if (isinstance(strategy, dict) and len(parents) == 2
                            and strategy.get("parent_algorithms") == parents
                            and isinstance(strategy.get("architecture"), dict)
                            and strategy["architecture"].get("execution_flow")
                            and isinstance(strategy.get("techniques"), dict)
                            and strategy.get("experience_application")):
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
            from utils.c2_utils import ResponseParser
            retry_feedback = ""
            for attempt in range(2):
                try:
                    phase_client = self._get_phase_client(
                        "1_selection", generation=self._current_generation, attempt=attempt)
                    prompt = phase1_prompt
                    if retry_feedback:
                        prompt += ("\n\nRequired strategy correction: " + retry_feedback +
                                   ". Return one complete JSON strategy matching the requested schema.\n")
                    response = phase_client.generate_code(prompt, stream=False)
                    strategy = ResponseParser.extract_json_from_response_three_phase(response) if response else None
                    if (isinstance(strategy, dict)
                            and isinstance(strategy.get("core_innovations"), dict)
                            and isinstance(strategy.get("problem_focus"), dict)
                            and strategy["problem_focus"].get("targeted_bottlenecks")
                            and strategy.get("design_reference")
                            and strategy.get("execution_flow")):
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

    def _execute_phase2_generation(self, num_runs: int,
                                   current_best: float,
                                   phase1_selection: Dict[str, Any],
                                   phase0_diagnosis: Dict[str, Any]) -> bool:
        logger.info("💻 Phase 2 - code generation: generating candidates for the three lines.")
        max_code_retries = 2
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Phase 2 uses the current best score: {real_current_best:.6f}")
        line_states = {
            'crossover': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0
            },
            'mutation': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0
            },
            'greedy': {
                'code': "", 'info': {}, 'has_code': False, 'success': False, 'need_retry': True,
                'retry_count': 0, 'best_score': 0.0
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
            implementation_to_correct = ""
            for code_attempt in range(max_code_retries):
                line_states[line_name]['retry_count'] = code_attempt + 1
                line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
                try:
                    phase_client = self._get_phase_client("2_generation",
                                                          generation=self._current_generation,
                                                          attempt=code_attempt)
                    phase2_prompt = self.prompt_sampler.phase2_code_generation(
                        phase1_strategy=phase1_selection,
                        target_line=line_name,
                        phase0_diagnosis=phase0_diagnosis
                    )
                    if not phase2_prompt or not isinstance(phase2_prompt, str):
                        logger.error(f"❌ {line_name}line-prompt generation failed")
                        retry_feedback = "The code-generation prompt could not be built."
                        continue
                    if retry_feedback:
                        phase2_prompt += ("\n\nRequired implementation correction: " +
                                          retry_feedback +
                                          "\nAttempted implementation response:\n" +
                                          json.dumps(implementation_to_correct, ensure_ascii=False) +
                                          "\nGenerate corrected code following the strategy and return contract.\n")
                    logger.info(f"👨‍💻 Calling the LLM to generate {line_name}-line code (Attempt {code_attempt + 1}/{max_code_retries})...")
                    start_time = time.time()
                    llm_response = phase_client.generate_code(phase2_prompt, stream=False)
                    implementation_to_correct = llm_response or ""
                    generation_time = time.time() - start_time
                    if not llm_response:
                        logger.warning(f"⚠️ {line_name}line response is empty")
                        retry_feedback = "The response was empty."
                        continue
                    logger.info(f"✅ {line_name}line LLM generation completed,elapsed time: {generation_time:.2f}s")
                    crossover_code, mutation_code, greedy_code, algorithms_info = self._extract_phase2_algorithms(
                        llm_response, line_name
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
                    if success and self._is_valid_score(line_best_score) and line_best_score > best_score_in_phase:
                        improvement = (line_best_score - best_score_in_phase) / best_score_in_phase if best_score_in_phase > 0 else 0
                        best_score_in_phase = line_best_score
                        actual_improvement = True
                        logger.info(f"🎉 The {line_name} line improved the score; updated best score: {best_score_in_phase:.6f} (improvement rate: {improvement:.2%})")
                    if not line_states[line_name]['need_retry']:
                        break
                except Exception as e:
                    logger.error(f"💥 Generation failed for the {line_name} line (Attempt {code_attempt + 1}): {e}")
                    retry_feedback = f"{type(e).__name__}: {e}"[:500]
                    line_states[line_name]['need_retry'] = code_attempt + 1 < max_code_retries
        logger.info("📋 Phase 2 - focused-generation report by line")
        for line_name in ['crossover', 'mutation', 'greedy']:
            state = line_states[line_name]
            status = "✅ Success" if state['success'] else "❌ Failure"
            retry_status = f"Retries: {state['retry_count']} attempt"
            final_status = "Retry required" if state['need_retry'] else "Completed"
            score_info = f"Score: {state['best_score']:.6f}" if self._is_valid_score(state['best_score']) else "Score: Invalid"
            actual_improve_flag = " 🎉" if (state['success'] and self._is_valid_score(state['best_score']) and
                                           state['best_score'] > real_current_best) else ""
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
            return False, True, 0.0
        crossover_best, crossover_mean, crossover_error, crossover_runs, crossover_sequence, crossover_quality, _ = self._evaluate_code(
            crossover_code, num_runs=num_runs
        )
        if crossover_best <= 0.0 or not self._is_valid_score(crossover_best):
            logger.warning(f"❌ Failed to generate crossover and mutation lines; regenerating {algorithm_name}: {crossover_error}")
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
                crossover_quality,
                crossover_sequence
            )
            self.program_db.add(self.current_code, crossover_best, crossover_mean)
            logger.info(f"🎉 Crossover line accepted: {algorithm_name} - performance improvement: {performance_improvement:.2%}")
        else:
            logger.info(f"ℹ️ Crossover line rejected: improvement {performance_improvement:.2%} < threshold {performance_threshold:.2%}")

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
        logger.info(f"🧬 Mutation-line processing: {algorithm_name}")
        if not mutation_code.strip():
            logger.warning("⚠️ Modified-algorithm code is empty")
            return False, True, 0.0
        mutation_best, mutation_mean, mutation_error, mutation_runs, mutation_sequence, mutation_quality, _ = self._evaluate_code(
            mutation_code, num_runs=num_runs
        )
        if mutation_best <= 0.0 or not self._is_valid_score(mutation_best):
            logger.warning(f"❌ Modified-algorithm execution failed; regeneration is required: {algorithm_name} - {mutation_error}")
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
                mutation_quality,
                mutation_sequence
            )
            self.program_db.add(self.current_code, mutation_best, mutation_mean)
            logger.info(f"🎉 Mutation line accepted: {algorithm_name} - performance improvement: {performance_improvement:.2%}")
        else:
            logger.info(f"ℹ️ Mutation line rejected: improvement {performance_improvement:.2%} < threshold {performance_threshold:.2%}")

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
        logger.info(f"🎯 Greedy-line processing: {algorithm_name}")
        if not greedy_code.strip():
            logger.warning("⚠️ Greedy-improvement code is empty.")
            return False, True, 0.0
        greedy_best, greedy_mean, greedy_error, greedy_runs, greedy_sequence, greedy_quality, _ = self._evaluate_code(
            greedy_code, num_runs=num_runs
        )
        if greedy_best <= 0.0 or not self._is_valid_score(greedy_best):
            logger.warning(f"❌ Greedy-line code execution failed; regeneration is required: {algorithm_name} - {greedy_error}")
            return False, True, 0.0

        new_greedy_code = greedy_code
        if not new_greedy_code or 'construct_function' not in new_greedy_code:
            logger.error("❌ Greedy-line code is invalid; retaining the existing code")
            return False, False, greedy_best

        performance_improvement = (greedy_best - current_best) / current_best if current_best > 0 else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("greedy_improvement", 0)
        should_adopt_for_performance = performance_improvement > performance_threshold

        library_best = 0.0
        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", 0.0)
                logger.info(f"Greedy-line save check: current C₂={greedy_best:.6f}, best in library={library_best:.6f}")
            except Exception as e:
                logger.warning(f"Failed to retrieve library status: {e}")
                library_best = 0.0

        should_save_to_library = greedy_best > library_best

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
            logger.info(f"🎉 Greedy line accepted: {algorithm_name} - performance improvement: {performance_improvement:.2%}")
        else:
            logger.info(f"ℹ️ Greedy line rejected: improvement {performance_improvement:.2%} < threshold {performance_threshold:.2%}")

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

    # ========== Helper methods ==========

    def _check_library_save_condition(self, performance_score: float,
                                      line_type: str = "crossover") -> bool:
        if not self.library_manager:
            return False
        try:
            status = self.library_manager.get_library_status()
            if (line_type == "innovation" and status["total_algorithms"] <
                    self.library_manager.config.get("max_library_size", 30)):
                return True
            return performance_score > status.get("worst_score", 1.0)
        except Exception as exc:
            logger.warning("Failed to check algorithm-library status: %s", exc)
            return False

    def _validate_code_structure(self, code: str) -> Dict[str, Any]:
        """Check the callable contract without rewriting the generated program."""
        try:
            tree = ast.parse(code)
            compile(tree, '<candidate>', 'exec')
            functions = [node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == 'construct_function']
            if not functions:
                return {'valid': False, 'reason': 'Missing top-level synchronous construct_function()'}
            args = functions[-1].args
            required_positional = len(args.posonlyargs) + len(args.args) - len(args.defaults)
            if required_positional or any(default is None for default in args.kw_defaults):
                return {'valid': False, 'reason': 'construct_function() must have no required arguments'}
            return {'valid': True, 'reason': ''}
        except (SyntaxError, TypeError, ValueError) as exc:
            return {'valid': False, 'reason': f'Invalid Python program: {exc}'}

    def _extract_phase2_algorithms(self, llm_response: str, target_line: str = None) -> \
    Tuple[str, str, str, Dict]:
        logger.info(f"🔍 Phase 2 code extraction: parsing response; target line: {target_line}")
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

        evolve_pattern = r'^\s*#\s*EVOLVE-BLOCK-START[^\S\n]*\n(.*?)^\s*#\s*EVOLVE-BLOCK-END[^\S\n]*$'
        evolve_matches = re.findall(evolve_pattern, llm_response, re.DOTALL | re.IGNORECASE | re.MULTILINE)
        if len(evolve_matches) != 1:
            logger.warning("❌ No EVOLVE-BLOCK code block was found")
            return "", "", "", algorithms_info

        code_content = evolve_matches[0].strip()
        if target_line not in {"crossover", "mutation", "greedy"}:
            logger.warning("Unknown target line: %s", target_line)
            return "", "", "", algorithms_info
        name, desc = self._extract_algorithm_info(llm_response, target_line.capitalize() + "-line")
        if not name or not desc:
            logger.warning("Phase 2 response lacks an algorithm name or description")
            return "", "", "", algorithms_info

        if target_line == "crossover":
            crossover_code = code_content
            algorithms_info['crossover']['name'] = name
            algorithms_info['crossover']['description'] = desc
            logger.info(f"✅ Crossover-line code extracted successfully,Algorithm name: {name}")
        elif target_line == "mutation":
            mutation_code = code_content
            algorithms_info['mutation']['name'] = name
            algorithms_info['mutation']['description'] = desc
            logger.info(f"✅ Mutation-line code extracted successfully,Algorithm name: {name}")
        elif target_line == "greedy":
            greedy_code = code_content
            algorithms_info['greedy']['name'] = name
            algorithms_info['greedy']['description'] = desc
            logger.info(f"✅ Greedy-line code extracted successfully,Algorithm name: {name}")
        return crossover_code, mutation_code, greedy_code, algorithms_info

    def _extract_algorithm_info(self, response: str, line_type: str) -> Tuple[str, str]:
        try:
            english_line_type = line_type
            pattern = rf'===\s*{re.escape(english_line_type)}\s+algorithm\s*===\s*\n\s*#?\s*Algorithm name:\s*(.+?)\s*\n\s*#?\s*Algorithm description:\s*(.+?)(?=\s*#\s*EVOLVE-BLOCK|\s*```|\Z)'
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                desc = match.group(2).strip()
                name = re.sub(r'^[#= ]+', '', name)
                name = re.sub(r'[#= ]+$', '', name)
                return name, desc
            return "", ""
        except Exception as e:
            logger.warning(f"Failed to extract algorithm information: {e}")
            return "", ""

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

    def _get_real_current_best(self, fallback_best: float) -> float:
        scores = [fallback_best]
        scores.extend(stat.best_score for stat in self.generation_stats)
        if self.library_manager:
            try:
                scores.append(self.library_manager.get_library_status().get("best_score", 0.0))
            except Exception as exc:
                logger.warning("Failed to read library best: %s", exc)
        return max((score for score in scores if self._is_valid_score(score)), default=0.0)

    def _log_phase_diagnosis_results(self, data: Dict[str, Any]):
        logger.info("📋 Phase 0 results: problem diagnosis completed.")
        if data:
            exp_patterns = data.get('experience_patterns', {})
            design_guide = data.get('design_guidance', {})
            success_count = len(exp_patterns.get('success_patterns', []))
            fail_count = len(exp_patterns.get('failure_patterns', []))
            greedy_dirs = len(design_guide.get('greedy_directions', []))
            crossover_dirs = len(design_guide.get('crossover_directions', []))
            mutation_opps = len(design_guide.get('mutation_opportunities', []))
            logger.info(f"  Successful patterns: {success_count} items, Failure patterns: {fail_count} items")
            logger.info(f"  Greedy directions: {greedy_dirs} items, Crossover directions: {crossover_dirs} items, Mutation opportunities: {mutation_opps} items")

    def _log_phase1_crossover_results(self, crossover_strategy: Dict):
        logger.info("📋 Phase 1 - detailed crossover-strategy design")
        logger.info("========================================")
        if crossover_strategy:
            strategy_name = crossover_strategy.get('strategy_name', 'Unnamed')
            logger.info(f"✅ Strategy design: {strategy_name}")
            architecture = crossover_strategy.get('architecture', {})
            logger.info("  📐 Architecture:")
            logger.info(f"    - Main framework: {architecture.get('main_framework', 'Unspecified')}")
            logger.info(f"    - Integration method: {architecture.get('integration_method', 'Unspecified')}")
            logger.info(f"    - Execution flow: {architecture.get('execution_flow', 'Unspecified')}")
            techniques = crossover_strategy.get('techniques', {})
            logger.info("  ⚙️ Technical components:")
            logger.info(f"    - Initialization: {techniques.get('initialization', 'Not specified')}")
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
        logger.info(f"Generation {gen} evolution started; current best: {current_best:.6f}")
        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"🔄 Starting generation {gen} from the current best score: {real_current_best:.6f}")
        improved = False
        retries = 0
        if hasattr(self.prompt_sampler, '_force_sync_performance_records'):
            self.prompt_sampler._force_sync_performance_records()
        if hasattr(self.prompt_sampler, 'algorithm_profiles'):
            self.prompt_sampler.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        while retries < max_retries and not improved:
            try:
                logger.info(f"Attempt {retries + 1}/{max_retries}, score: {real_current_best:.6f}")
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
                            improvement_rate = (gen_best - real_current_best) / real_current_best if real_current_best > 0 else 0
                            logger.info(f"Generation {gen} Generation {retries + 1} attemptImprovement found! {real_current_best:.6f} → {gen_best:.6f} (improvement rate: {improvement_rate:.2%})")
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
        logger.info(f"🎯 Three-stage workflow started: {attempt_info} (current best: {current_best:.6f})")
        try:
            logger.info(f"\n📊 Phase 0 - diagnosis: {attempt_info}")
            phase0_diagnosis = self._execute_phase0_diagnosis(gen, current_best)
            if not phase0_diagnosis:
                logger.warning("❌ Phase 0 diagnosis failed; skipping this attempt")
                return False
            logger.info(f"\n🔄 Phase 1 - crossover strategy: {attempt_info}")
            phase1_crossover = self._execute_phase1_crossover_strategy(phase0_diagnosis)
            if not phase1_crossover:
                logger.warning("❌ Phase 1 crossover strategy failed; skipping the crossover path")
            logger.info(f"\n🧬 Phase 1 - mutation strategy: {attempt_info}")
            phase1_mutation = self._execute_phase1_mutation_strategy(phase0_diagnosis)
            if not phase1_mutation:
                logger.warning("❌ Phase 1 mutation strategy failed; skipping the mutation path")
            phase1_selection = {}
            if phase1_crossover:
                phase1_selection["crossover_strategy"] = phase1_crossover
            if phase1_mutation:
                phase1_selection["mutation_strategy"] = phase1_mutation
            logger.info(f"\n💻 Phase 2 - code generation: {attempt_info}")
            improved = self._execute_phase2_generation(num_runs, current_best,
                                                       phase1_selection,
                                                       phase0_diagnosis)
            if improved:
                logger.info(f"🎉 Three-stage workflow succeeded: {attempt_info} improved the score.")
            else:
                logger.info(f"ℹ️ Three-stage workflow completed: {attempt_info}; no improvement.")
            return improved
        except Exception as e:
            logger.error(f"💥 Three-stage workflow failed: {attempt_info}; execution error: {e}")
            return False

    def _synchronize_global_state(self):
        try:
            if self.library_manager:
                self.library_manager.sync_performance_records()
            if self.best_codes_history:
                self.current_code = self.best_codes_history[-1]
            self._update_current_code_from_library()
        except Exception as e:
            logger.warning(f"Failed to synchronize global state: {e}")

    def _update_current_code_from_library(self) -> bool:
        try:
            if not self.library_manager:
                return False
            library_status = self.library_manager.get_library_status()
            if (library_status["best_algorithm"] != "None" and
                    library_status["best_score"] > 0.0):
                current_best = self.generation_stats[-1].best_score if self.generation_stats else 0.0
                library_best = library_status["best_score"]
                if library_best > current_best:
                    best_code = self.algorithm_library.get_algorithm_code(
                        library_status["best_algorithm"]
                    )
                    if best_code and self._validate_code_structure(best_code)['valid']:
                        self.current_code = best_code
                        self._record_generation_stats(
                            self._current_generation, library_best, library_best, [], "",
                            best_sequence=self.algorithm_library.get_algorithm_sequence(
                                library_status["best_algorithm"]))
                        logger.info(f"🔄 Updated to the best algorithm in the library: {library_status['best_algorithm']} "
                                    f"({current_best:.6f} → {library_best:.6f})")
                        return True
            return False
        except Exception as e:
            logger.debug(f"Library update skipped: {e}")
            return False

    def _update_history_records(self, gen: int):
        if len(self.generation_stats) == gen:
            previous = self.generation_stats[-1]
            self.current_code = self.best_codes_history[-1]
            self._record_generation_stats(
                gen, previous.best_score, previous.best_score, [], "",
                best_sequence=self.best_sequences_history[-1])

    # ========== Main run method ==========
    def run(self, generations: int = 30, num_runs: int = 10, max_retries: int = 1):
        completed = checkpoint_state.load(self, GenerationStats)
        logger.info("=" * 60)
        logger.info("CSM-Evolve Second Autocorrelation Inequality solver started")
        logger.info(f"Framework iterations:{generations},evaluations per candidate algorithm:{num_runs}")
        logger.info("=" * 60)

        # Reuse previously evaluated results from the algorithm library
        init_best = 0.0
        init_mean = 0.0
        init_error = ""
        init_runs = []
        init_quality = 0.0
        init_sequence = None
        reuse_success = completed is not None

        if self.library_manager and completed is None:
            try:
                performance_records = self.library_manager.performance_records
                library_status = self.library_manager.get_library_status()
                best_algo = library_status.get("best_algorithm", "None")
                best_score = library_status.get("best_score", 0.0)

                if best_algo != "None" and self._is_valid_score(best_score):
                    if best_algo in performance_records:
                        cached_score = performance_records[best_algo]
                        if abs(cached_score - best_score) < 1e-10:
                            init_best = cached_score
                            init_mean = cached_score
                            init_quality = 1.0
                            init_error = ""
                            init_runs = [cached_score]
                            reuse_success = True
                            logger.info(f"✅ Reused directly from the algorithm-library performance record: Algorithm={best_algo}, C₂={init_best:.6f}")

                    if reuse_success:
                        init_sequence = self.library_manager.get_algorithm_sequence(best_algo)
                        if init_sequence is None:
                            best_code = self.algorithm_library.get_algorithm_code(best_algo)
                            if best_code:
                                init_sequence = self._get_sequence_from_code(best_code)

                        if not hasattr(self, 'current_code') or not self.current_code:
                            self.current_code = self.algorithm_library.get_algorithm_code(best_algo)

            except Exception as e:
                logger.warning(f"Failed to reuse a result from the algorithm library: {e}")
                reuse_success = False

        if not reuse_success:
            logger.info("\n🎯 Initial evaluation: evaluating the best library result")
            init_best, init_mean, init_error, init_runs, init_sequence, init_quality, _ = self._evaluate_code(
                self.current_code, num_runs=1
            )

            if self.library_manager and self._is_valid_score(init_best):
                try:
                    temp_name = f"initial_best_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    self.library_manager.performance_records[temp_name] = init_best
                    if init_sequence:
                        self.algorithm_library.save_algorithm_sequence(temp_name, init_sequence)
                    logger.info(f"📚 Initial-generation evaluation results added to the algorithm-library performance records: {temp_name} (C₂={init_best:.6f})")
                except Exception as e:
                    logger.warning(f"Failed to add initial results to the library: {e}")

        if completed is None:
            self._record_generation_stats(0, init_best, init_mean, init_runs, init_error, init_quality, init_sequence)
            self._save_generation_best_code(0, self.current_code, init_best, init_sequence)
            current_best = init_best
            self._consecutive_no_improvement = 0
            checkpoint_state.save(self, 0)
        else:
            current_best = max(item.best_score for item in self.generation_stats)
        logger.info(f"📊 Initial baseline established: C₂={current_best:.6f}")

        for gen in range((completed or 0) + 1, generations + 1):
            self._current_generation = gen
            if self.library_manager:
                self.library_manager.profile_llm_client.generation = gen
            logger.info(f"\n{'=' * 50}")
            logger.info(f"🚀 Starting framework iteration {gen}/{generations} (score: {current_best:.6f})")
            logger.info(f"{'=' * 50}")

            if self.library_manager and (gen % 5 == 0 or gen == 1):
                try:
                    self.library_manager.sync_performance_records()
                except Exception as e:
                    pass

            if self.generation_stats:
                historical_best = max(stat.best_score for stat in self.generation_stats)
                if current_best < historical_best:
                    logger.info(f"🔄 Corrected baseline: {current_best:.6f} → {historical_best:.6f}")
                    current_best = historical_best

            library_updated = self._update_current_code_from_library()
            if library_updated:
                if self.generation_stats:
                    current_best = max(stat.best_score for stat in self.generation_stats)

            baseline = current_best
            self._execute_single_generation(gen, num_runs, max_retries, current_best)
            self._update_history_records(gen)
            current_best = self.generation_stats[gen].best_score
            improved = current_best > baseline
            logger.info("Generation %s: best C2=%s; improved=%s", gen, current_best, improved)

            if improved:
                self._consecutive_no_improvement = 0
            else:
                self._consecutive_no_improvement += 1
                logger.info(f"📉 Consecutive iterations without improvement: {self._consecutive_no_improvement}")

            self._save_generation_results(gen, current_best)
            checkpoint_state.save(self, gen)
            logger.info(
                f"✅ Generation {gen} complete - current best C₂: {current_best:.6f}, consecutive non-improving generations: {self._consecutive_no_improvement} ")

        logger.info("\n" + "=" * 80)
        logger.info("Evolution completed; preparing final results")
        logger.info("=" * 80)

        final_best_score, final_best_code, final_best_sequence = self._process_final_results()
        self._save_final_results(final_best_score, final_best_code, final_best_sequence)
        self._output_final_summary(final_best_score, final_best_code, final_best_sequence)

        logger.info("🎉 CSM-Evolve Second Autocorrelation Inequality task completed.")
        logger.info("=" * 80)
        return final_best_score

    def _save_generation_results(self, gen: int, current_best: float):
        logger.info(f"💾 Preparing to save results for generation {gen}: C₂={current_best:.6f}")
        save_code = self.current_code
        sequence = None
        if gen < len(self.best_sequences_history):
            sequence = self.best_sequences_history[gen]
        self._save_generation_best_code(gen, save_code, current_best, sequence)

    def _process_final_results(self) -> Tuple[float, str, List[float]]:
        """Choose a measured best together with its matching code and sequence."""
        final_best_score = 0.0
        final_best_code = self.current_code
        final_best_sequence = None
        for index, stats in enumerate(self.generation_stats):
            if self._is_valid_score(stats.best_score) and stats.best_score > final_best_score:
                final_best_score = stats.best_score
                final_best_code = self.best_codes_history[index]
                final_best_sequence = self.best_sequences_history[index]
        if self.library_manager:
            try:
                status = self.library_manager.get_library_status()
                score = status.get("best_score", 0.0)
                name = status.get("best_algorithm")
                if self._is_valid_score(score) and score > final_best_score:
                    code = self.algorithm_library.get_algorithm_code(name)
                    if code and self._validate_code_structure(code)['valid']:
                        final_best_score = score
                        final_best_code = code
                        final_best_sequence = self.algorithm_library.get_algorithm_sequence(name)
            except Exception as exc:
                logger.warning("Failed to read library final result: %s", exc)
        if not self._is_valid_score(final_best_score):
            raise ValueError("No measured valid final result is available")
        self.current_code = final_best_code
        return final_best_score, final_best_code, final_best_sequence

    def _save_final_results(self, final_score: float, final_code: str, final_sequence: List[float]):
        logger.info("💾 Saving the global best solution")
        final_dir = os.path.join(self.save_dir, "final_results")
        os.makedirs(final_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_code_file = os.path.join(final_dir, f"final_best_code_c2_{final_score:.6f}_{timestamp}.py")
        with open(final_code_file, "w", encoding="utf-8") as f:
            f.write(f"# CSM-Evolve Second Autocorrelation Inequality  solver - Final best algorithm\n")
            f.write(f"# Final C₂: {final_score:.6f}\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Sequence length n = {len(final_sequence) if final_sequence is not None else 'unavailable'}\n")
            f.write("# Final evolution summary:\n")
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (final_score - initial_score) / initial_score if initial_score > 0 else 0
                f.write(f"# - Initial C₂: {initial_score:.6f}\n")
                f.write(f"# - Final C₂: {final_score:.6f}\n")
                f.write(f"# - Overall improvement: {improvement:.2%}\n")
                f.write(f"# - Total framework iterations: {self.generation_stats[-1].generation}\n")
            f.write("\n")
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
            plt.ylabel("Value f_i")
            plt.title(f"CSM-Evolve best step sequence\nC₂ = {score:.6f}", fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)

            stats_text = f"Sequence length: {len(sequence)}\nFinal C₂: {score:.6f}"
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (score - initial_score) / initial_score if initial_score > 0 else 0
                stats_text += f"\nOverall improvement: {improvement:.2%}\nTotal generations: {self.generation_stats[-1].generation}"
            plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

            final_plot_file = os.path.join(save_dir, f"final_best_sequence_c2_{score:.6f}_{timestamp}.png")
            plt.savefig(final_plot_file, dpi=300, bbox_inches="tight", facecolor='white')
            plt.close()
            logger.info(f"✅ Final sequence plot saved: {final_plot_file}")
        except Exception as e:
            logger.error(f"💥 Error while plotting the final sequence: {e}")

    def _output_final_summary(self, final_score: float, final_code: str, final_sequence: List[float]):
        logger.info("\n" + "🌟" * 40)
        logger.info("🎉 CSM-Evolve final results for the Second Autocorrelation Inequality")
        logger.info("🌟" * 40)
        logger.info(f"🏆 Final best C₂: {final_score:.6f}")
        logger.info(f"📝 Lines in the best code: {len(final_code.splitlines())}  lines")
        if final_sequence is not None:
            logger.info(f"📍 Final sequence length: {len(final_sequence)}")
        if self.generation_stats:
            initial_score = self.generation_stats[0].best_score
            improvement = (final_score - initial_score) / initial_score if initial_score > 0 else 0
            logger.info(f"📈 Performance improvement: {initial_score:.6f} → {final_score:.6f} (improvement rate: {improvement:.2%})")
            logger.info(f"🔄 Total framework iterations: {self.generation_stats[-1].generation}  ")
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
