"""
CSM-Evolve - LLM-based code evolution framework
Automatically optimizes TSP solvers.
"""

import csv
import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any

import matplotlib.pyplot as plt
import numpy as np

from core.evaluator import TSPEvaluator
from core.llm_client import LLMClient
from core.prompt_sampler import PromptSampler
from utils.tsp_utils import ResponseParser, build_solver_script, compute_total_distance, validate_path

# Module logger
logger = logging.getLogger(__name__)

@dataclass
class GenerationStats:
    """Statistics recorded for one evolution generation."""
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
    """
    CSM-Evolve framework.
    Runs the staged TSP-evolution workflow.
    """

    def __init__(self,
                 dist_matrix: np.ndarray,
                 cities: np.ndarray,
                 algorithm_library,
                 library_manager,
                 save_dir: str,
                 config: Dict,
                 user_mutation_guide=None):
        """
        Initialize the CSM-Evolve framework.
        """
        self.dist_matrix = dist_matrix
        self.cities = cities
        self.algorithm_library = algorithm_library
        self.library_manager = library_manager
        self.save_dir = save_dir
        self.config = config
        self._validate_ablation_configuration()

        if self.library_manager:
            self.library_manager.config = self.config

        self.evaluator = TSPEvaluator(
            dist_matrix,
            timeout_seconds=self.config.get("evaluation_timeout_seconds", 600),
            seeds=self.config["evaluation_seeds"],
        )
        self.prompt_sampler = PromptSampler(
            algorithm_library=algorithm_library,
            library_manager=library_manager,
            user_mutation_guide=user_mutation_guide,
        )
        self.prompt_sampler.set_ablation_variant(self.config.get("ablation_variant", "full_system"))
        self.prompt_sampler.set_csm_evolve_reference(self)

        self.current_code = self._initialize_current_code()
        self.phase_clients = {}
        self.generation_stats: List[GenerationStats] = []
        self.best_paths_history: List[List[int]] = []
        self.best_codes_history: List[str] = []
        self._last_accepted_candidate: Optional[Dict[str, Any]] = None
        self._last_phase2_rejection_reason = ""
        self._last_phase2_evaluation_error = ""
        self._current_generation = 0
        self._consecutive_no_improvement = 0
        os.makedirs(save_dir, exist_ok=True)
        llm_log_config = self.config.get("llm_logging", {})
        if llm_log_config.get("enabled", True):
            llm_log_dir = llm_log_config.get("log_dir", "llm_logs")
            full_llm_log_dir = os.path.join(save_dir, llm_log_dir)
            os.makedirs(full_llm_log_dir, exist_ok=True)
            logger.info("LLM log directory ready | path=%s", os.path.abspath(full_llm_log_dir))

        logger.info("CSM-Evolve initialized | save_dir=%s", os.path.abspath(save_dir))

    def _evaluate_code(self, code: str, num_runs: int = 10) -> Tuple[float, float, str, List[float], List[int], float]:
        """Evaluate code directly without using cached scores."""
        logger.info("Code evaluation started")
        start_time = time.time()

        try:
            result = self.evaluator.evaluate(code, num_runs=num_runs)
            evaluation_time = time.time() - start_time

            best_score, mean_score, error_msg, run_scores, best_path, quality_score = result

            valid_scores = [s for s in run_scores if s != float('inf')]
            success_rate = len(valid_scores) / len(run_scores) if run_scores else 0

            logger.info(
                "Code evaluation finished | best=%.4f | mean=%.4f | success_rate=%.1f%% | seconds=%.2f",
                best_score,
                mean_score,
                success_rate * 100,
                evaluation_time,
            )

            return result

        except Exception as e:
            logger.error("Code evaluation raised an exception | error=%s", e)
            return float('inf'), float('inf'), f"evaluation exception: {str(e)}", [float('inf')] * num_runs, [], 0.0

    def _initialize_current_code(self) -> str:
        """Initialize the working solver from the current best library entry."""
        if not self.library_manager:
            raise RuntimeError("Algorithm-library manager is required")
        library_status = self.library_manager.get_library_status()
        best_algorithm_name = library_status.get("best_algorithm")
        if library_status.get("total_algorithms", 0) <= 0 or not best_algorithm_name or best_algorithm_name == "None":
            raise RuntimeError("Algorithm library has no evaluated baseline")
        best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
        if not best_code or "def solve_tsp" not in best_code:
            raise RuntimeError(f"Best library solver is invalid: {best_algorithm_name}")
        logger.info(
            "Loaded best library solver | algorithm=%s | score=%.4f",
            best_algorithm_name,
            library_status["best_score"],
        )
        return best_code

    def _is_resume_enabled(self) -> bool:
        return bool(self.config.get("_resume_from_existing_run"))

    def _resume_summary_path(self) -> str:
        return os.path.join(self.save_dir, "generation_summary.csv")

    def _load_resume_rows(self) -> List[Dict[str, Any]]:
        path = self._resume_summary_path()
        rows: List[Dict[str, Any]] = []
        if not os.path.exists(path):
            return rows

        with open(path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    rows.append({
                        "timestamp": row.get("timestamp", ""),
                        "generation": int(row["generation"]),
                        "best_score": float(row["best_score"]),
                        "mean_score": float(row["mean_score"]),
                        "std_score": float(row["std_score"]),
                        "success_count": int(float(row["success_count"])),
                        "total_runs": int(float(row["total_runs"])),
                        "success_rate": float(row["success_rate"]),
                        "quality_score": float(row["quality_score"]),
                        "code_length": int(float(row["code_length"])),
                        "error_msg": row.get("error_msg", ""),
                        "run_scores": [
                            float(item)
                            for item in (row.get("run_scores") or "").split("|")
                            if item.strip()
                        ],
                    })
                except (KeyError, TypeError, ValueError):
                    continue

        rows.sort(key=lambda item: item["generation"])
        return rows

    def _load_resume_generation_code(self, generation: int) -> str:
        generation_dir = os.path.join(self.save_dir, f"generation_{generation:03d}")
        if not os.path.isdir(generation_dir):
            return ""
        selected = os.path.join(generation_dir, "selected_code.py")
        if os.path.isfile(selected):
            with open(selected, "r", encoding="utf-8") as handle:
                return handle.read()

        prefix = f"best_code_gen_{generation:03d}_"
        candidates = [
            os.path.join(generation_dir, name)
            for name in os.listdir(generation_dir)
            if name.startswith(prefix) and name.endswith(".py")
        ]
        if not candidates:
            return ""

        candidates.sort(key=os.path.getmtime, reverse=True)
        try:
            with open(candidates[0], "r", encoding="utf-8") as handle:
                return handle.read()
        except Exception as exc:
            logger.warning("Resume generation code load failed | generation=%s | error=%s", generation, exc)
            return ""

    def _load_resume_generation_path(self, generation: int) -> List[int]:
        path = os.path.join(self.save_dir, f"generation_{generation:03d}", "sample_path.json")
        if not os.path.isfile(path):
            return []
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return list(payload["path"])

    def _load_resume_final_code(self) -> str:
        final_dir = os.path.join(self.save_dir, "final_results")
        if not os.path.isdir(final_dir):
            return ""

        candidates = [
            os.path.join(final_dir, name)
            for name in os.listdir(final_dir)
            if name.startswith("final_best_code_score") and name.endswith(".py")
        ]
        if not candidates:
            return ""

        candidates.sort(key=os.path.getmtime, reverse=True)
        try:
            with open(candidates[0], "r", encoding="utf-8") as handle:
                return handle.read()
        except Exception as exc:
            logger.warning("Resume final code load failed | path=%s | error=%s", candidates[0], exc)
            return ""

    def _load_resume_final_path(self) -> List[int]:
        final_dir = os.path.join(self.save_dir, "final_results")
        if not os.path.isdir(final_dir):
            return []

        candidates = [
            os.path.join(final_dir, name)
            for name in os.listdir(final_dir)
            if name.startswith("final_best_path_score") and name.endswith(".json")
        ]
        if not candidates:
            return []

        candidates.sort(key=os.path.getmtime, reverse=True)
        try:
            with open(candidates[0], "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            best_path = payload.get("best_path", [])
            return list(best_path) if isinstance(best_path, list) else []
        except Exception as exc:
            logger.warning("Resume final path load failed | path=%s | error=%s", candidates[0], exc)
            return []

    def _calculate_resume_no_improvement_streak(self, rows: List[Dict[str, Any]]) -> int:
        if len(rows) <= 1:
            return 0
        current_best = rows[-1]["best_score"]
        streak = 0
        for row in reversed(rows[:-1]):
            if row["best_score"] == current_best:
                streak += 1
            else:
                break
        return streak

    def _restore_resume_state(self) -> Optional[Tuple[float, float, int]]:
        if not self._is_resume_enabled():
            return None

        rows = self._load_resume_rows()
        if not rows:
            logger.info("Resume requested but no prior generation history was found")
            return None

        expected = list(range(rows[-1]["generation"] + 1))
        actual = [row["generation"] for row in rows]
        if actual != expected:
            raise RuntimeError(
                f"Resume generation history is not contiguous | expected={expected} | actual={actual}"
            )

        self.generation_stats = []
        self.best_codes_history = []
        self.best_paths_history = []

        current_code = self._load_resume_final_code()
        if not current_code or "def solve_tsp" not in current_code:
            current_code = self.current_code

        current_path = self._load_resume_final_path()
        if not current_path and self.library_manager:
            try:
                best_algorithm = self.library_manager.get_library_status().get("best_algorithm")
                if best_algorithm and best_algorithm != "None":
                    current_path = self.library_manager.get_algorithm_path(best_algorithm) or []
            except Exception:
                current_path = []

        for row in rows:
            generation_code = self._load_resume_generation_code(row["generation"])
            if generation_code and "def solve_tsp" in generation_code:
                current_code = generation_code

            self.generation_stats.append(
                GenerationStats(
                    generation=row["generation"],
                    best_score=row["best_score"],
                    mean_score=row["mean_score"],
                    std_score=row["std_score"],
                    success_count=row["success_count"],
                    total_runs=row["total_runs"],
                    success_rate=row["success_rate"],
                    code_length=row["code_length"],
                    error_msg=row["error_msg"],
                    run_scores=row["run_scores"],
                    quality_score=row["quality_score"],
                    timestamp=row["timestamp"],
                )
            )
            self.best_codes_history.append(current_code)
            generation_path = self._load_resume_generation_path(row["generation"])
            if generation_path:
                current_path = generation_path
            self.best_paths_history.append(list(current_path))

        if self.best_codes_history:
            self.current_code = self.best_codes_history[-1]

        resumed_best = self.generation_stats[-1].best_score
        resumed_quality = self.generation_stats[-1].quality_score
        resumed_generation = self.generation_stats[-1].generation
        self._current_generation = resumed_generation
        self._consecutive_no_improvement = self._calculate_resume_no_improvement_streak(rows)

        logger.info(
            "Resume state restored | generation=%s | best_score=%.4f | no_improvement_streak=%s",
            resumed_generation,
            resumed_best,
            self._consecutive_no_improvement,
        )
        return resumed_best, resumed_quality, resumed_generation

    def _record_generation_stats(self, gen: int, best_score: float, mean_score: float, run_scores: List[float],
                                 error_msg: str, quality_score: float = 0.0, best_path: List[int] = None) -> None:
        """Record one generation and append a concise CSV summary."""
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

        if best_path:
            self.best_paths_history.append(best_path)
        else:
            self.best_paths_history.append([])

        if gen == 0 or (len(self.generation_stats) == 1) or (
                best_score < self.generation_stats[-2].best_score if len(self.generation_stats) > 1 else True):
            self.best_codes_history.append(self.current_code)
            logger.info(f"Generation {gen}: best code recorded, score={best_score:.4f}")
        else:
            self.best_codes_history.append(
                self.best_codes_history[-1] if self.best_codes_history else self.current_code)

        generation_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(generation_dir, exist_ok=True)
        selected_code = self.best_codes_history[-1]
        selected_path = self.best_paths_history[-1]
        with open(os.path.join(generation_dir, "selected_code.py"), "w", encoding="utf-8") as handle:
            handle.write(selected_code)
        if selected_path:
            with open(os.path.join(generation_dir, "sample_path.json"), "w", encoding="utf-8") as handle:
                json.dump({"path": selected_path,
                           "closed_tour_length": compute_total_distance(selected_path, self.dist_matrix)}, handle)

        try:
            import csv
            csv_path = os.path.join(self.save_dir, "generation_summary.csv")
            csv_exists = os.path.exists(csv_path)
            with open(csv_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "generation", "best_score", "mean_score", "std_score",
                    "success_count", "total_runs", "success_rate", "quality_score",
                    "code_length", "error_msg", "run_scores"
                ])
                if not csv_exists:
                    writer.writeheader()
                writer.writerow({
                    "timestamp": stats.timestamp,
                    "generation": gen,
                    "best_score": best_score,
                    "mean_score": mean_score,
                    "std_score": stats.std_score,
                    "success_count": stats.success_count,
                    "total_runs": stats.total_runs,
                    "success_rate": stats.success_rate,
                    "quality_score": quality_score,
                    "code_length": stats.code_length,
                    "error_msg": error_msg,
                    "run_scores": "|".join(str(s) for s in run_scores),
                })
        except Exception as e:
            logger.warning(f"Generation summary CSV write failed: {e}")

        logger.info(
            f"Generation {gen}: best={best_score:.4f}, mean={mean_score:.4f}, success_rate={stats.success_rate:.1%}, quality={quality_score:.3f}")

    def _save_generation_results(self, gen: int, current_best: float):
        """Save the generation result snapshot."""
        logger.info("Generation save requested | generation=%s | score=%.4f", gen, current_best)

        save_conditions = [
            gen == 0,
            gen == self._current_generation,
        ]

        if not any(save_conditions):
            return

        logger.info("Generation snapshot saving | generation=%s | score=%.4f", gen, current_best)

        if gen < len(self.best_codes_history) and gen < len(self.best_paths_history):
            save_code = self.best_codes_history[gen]
            save_path = self.best_paths_history[gen]
        else:
            save_code = self.current_code
            save_path = self._get_path_from_code(self.current_code)

        self._save_generation_best_code(
            gen,
            save_code,
            current_best,
            save_path if save_path else (self.best_paths_history[-1] if self.best_paths_history else [])
        )

    def _get_path_from_code(self, code: str) -> Optional[List[int]]:
        """Extract a path by executing the solver in isolation."""
        solver_script = build_solver_script(code)

        try:
            import subprocess
            import sys

            dynamic_timeout = self.evaluator.solver_timeout_seconds
            with tempfile.TemporaryDirectory(prefix="csm_evolve_path_", dir=self.evaluator.temp_root) as temp_dir_name:
                temp_dir = Path(temp_dir_name)
                solver_path = temp_dir / "tmp_solver.py"
                solver_path.write_text(solver_script, encoding="utf-8")
                np.save(temp_dir / "tmp_dist.npy", self.dist_matrix)

                completed = subprocess.run(
                    [sys.executable, solver_path.name],
                    cwd=temp_dir,
                    capture_output=True,
                    text=True,
                    timeout=dynamic_timeout,
                    encoding='utf-8',
                    errors='ignore'
                )

            if completed.returncode != 0 or completed.stdout.startswith("EXECUTION_ERROR:"):
                return None

            import json
            return json.loads(completed.stdout.strip())

        except subprocess.TimeoutExpired:
            logger.error("Path extraction timed out | seconds=%s", dynamic_timeout)
            return None
        except Exception as e:
            logger.error("Path extraction failed | error=%s", e)
            return None

    def _ensure_utf8_encoding(self, text: str) -> str:
        """Normalize response text into a safe UTF-8 string."""
        if not text:
            return text

        try:
            if isinstance(text, bytes):
                text = text.decode('utf-8')

            text.encode('utf-8')

            return text

        except (UnicodeDecodeError, UnicodeEncodeError) as e:
            logger.warning("UTF-8 normalization issue detected | error=%s", e)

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

    def _validate_phase0_diagnosis(self, diagnosis_data: Dict) -> bool:
        """Validate Phase 0 diagnosis JSON without injecting default text."""
        if not isinstance(diagnosis_data, dict) or not diagnosis_data:
            logger.warning("Phase0 validation failed: empty or non-object diagnosis")
            return False

        required_sections = {
            'performance_insights': {
                'top_performers_analysis': str,
                'underperformers_analysis': str,
                'algorithm_type_performance': str,
            },
            'technical_effectiveness': {
                'effective_strategies': list,
                'adaptive_mechanisms': str,
                'balance_strategies': str,
            },
            'parameter_patterns': {
                'effective_ranges': str,
                'termination_conditions': str,
                'adaptive_parameters': str,
            },
            'experience_patterns': {
                'success_patterns': list,
                'failure_patterns': list,
                'scalability_insights': str,
            },
            'design_guidance': {
                'risk_controls': list,
            },
        }
        if self._get_ablation_flags().get("enable_crossover", True):
            required_sections["design_guidance"]["crossover_directions"] = list
        if self._get_ablation_flags().get("enable_mutation", True):
            required_sections["design_guidance"]["mutation_opportunities"] = list
        if self._get_ablation_flags().get("enable_greedy", True):
            required_sections["design_guidance"]["greedy_opportunities"] = list

        for section, subfields in required_sections.items():
            section_value = diagnosis_data.get(section)
            if not isinstance(section_value, dict):
                logger.warning(f"Phase0 validation failed: section '{section}' must be an object")
                return False
            for subfield, field_type in subfields.items():
                if subfield not in section_value:
                    logger.warning(f"Phase0 validation failed: missing field '{section}.{subfield}'")
                    return False
                value = section_value[subfield]
                if not isinstance(value, field_type):
                    logger.warning(f"Phase0 validation failed: invalid field '{section}.{subfield}'")
                    return False
                if field_type is str and not value.strip():
                    logger.warning(f"Phase0 validation failed: empty field '{section}.{subfield}'")
                    return False
                if field_type is list and not value:
                    logger.warning(f"Phase0 validation failed: empty field '{section}.{subfield}'")
                    return False

        logger.info("Phase0 validation passed")
        return True

    def _get_ablation_flags(self) -> Dict[str, bool]:
        ablation = self.config.get("ablation", {}) or {}
        return {
            "enable_phase0": bool(ablation.get("enable_phase0", True)),
            "enable_phase1": bool(ablation.get("enable_phase1", True)),
            "enable_crossover": bool(ablation.get("enable_crossover", True)),
            "enable_mutation": bool(ablation.get("enable_mutation", True)),
            "enable_greedy": bool(ablation.get("enable_greedy", True)),
        }

    def _validate_ablation_configuration(self) -> None:
        variant = str(self.config.get("ablation_variant", "full_system") or "full_system").strip()
        disabled_by_variant = {
            "full_system": None,
            "no_phase0": "enable_phase0",
            "no_phase1": "enable_phase1",
            "no_crossover": "enable_crossover",
            "no_mutation": "enable_mutation",
            "no_greedy": "enable_greedy",
        }
        if variant not in disabled_by_variant:
            raise ValueError(f"Unsupported ablation variant: {variant}")

        expected = {key: True for key in self._get_ablation_flags()}
        disabled_flag = disabled_by_variant[variant]
        if disabled_flag:
            expected[disabled_flag] = False
        actual = self._get_ablation_flags()
        if actual != expected:
            raise ValueError(
                "Ablation variant and component flags do not match | "
                f"variant={variant} | expected={expected} | actual={actual}"
            )

    def _get_active_evolution_lines(self) -> List[str]:
        flags = self._get_ablation_flags()
        return [
            line for line, enabled in (
                ("crossover", flags["enable_crossover"]),
                ("mutation", flags["enable_mutation"]),
                ("greedy", flags["enable_greedy"]),
            ) if enabled
        ]

    def _extract_phase2_algorithms(
        self,
        llm_response: str,
        target_line: str = None,
        expected_name: str = "",
    ) -> Tuple[str, str, str, Dict]:
        """Extract exactly one executable solver block from the raw Phase 2 response."""
        logger.info("Phase2 extraction | line=%s", target_line)

        algorithms_info = {
            "crossover": {
                "name": "",
                "description": "",
            },
            "mutation": {
                "name": "",
                "description": "",
            },
            "greedy": {
                "name": "",
                "description": "",
            },
        }

        if not llm_response or not llm_response.strip():
            logger.info("Phase2 extraction failed: empty response")
            return "", "", "", algorithms_info

        try:
            code_blocks = self._extract_code_blocks_enhanced(llm_response, target_line or "")
            if not code_blocks:
                logger.info("Phase2 extraction failed: no executable solve_tsp block")
                return "", "", "", algorithms_info

            selected_code = code_blocks[0]

            line_key = target_line if target_line in algorithms_info else "crossover"
            algo_name, algo_desc = self._extract_algorithm_info(
                llm_response,
                line_key,
                expected_name=expected_name,
            )
            algorithms_info[line_key]["name"] = algo_name
            algorithms_info[line_key]["description"] = algo_desc

            if line_key == "crossover":
                return selected_code, "", "", algorithms_info
            if line_key == "mutation":
                return "", selected_code, "", algorithms_info
            if line_key == "greedy":
                return "", "", selected_code, algorithms_info
            return "", "", "", algorithms_info
        except Exception as e:
            self._last_phase2_rejection_reason = str(e)
            logger.error("Phase2 extraction error: %s", e)
            return "", "", "", algorithms_info

    @staticmethod
    def _validate_generated_algorithm_name(raw_name: str) -> Tuple[bool, str]:
        name = str(raw_name or "").strip()
        if not name:
            return False, "missing algorithm name"
        if len(name) > 48:
            return False, "algorithm name exceeds 48 characters"
        if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
            return False, "algorithm name must be lowercase snake_case"
        return True, ""

    @staticmethod
    def _normalize_algorithm_name_or_fallback(raw_name: Any, fallback_name: str) -> str:
        if not isinstance(raw_name, str):
            return fallback_name
        cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", raw_name.strip()).strip("_").lower()
        cleaned = re.sub(r"_+", "_", cleaned)
        if cleaned and cleaned[0].isdigit():
            cleaned = f"algo_{cleaned}"
        cleaned = cleaned[:48].rstrip("_")
        return cleaned or fallback_name

    @classmethod
    def _resolve_generated_algorithm_name(
        cls,
        line_type: str,
        raw_name: Any,
        preferred_fallback: str = "",
    ) -> str:
        fallback_name = cls._normalize_algorithm_name_or_fallback(
            preferred_fallback,
            f"{line_type}_algorithm",
        )
        return cls._normalize_algorithm_name_or_fallback(raw_name, fallback_name)

    def _extract_code_blocks_enhanced(self, response: str, target_line: str) -> List[str]:
        """Extract one executable solver while tolerating common LLM wrappers."""
        line_label = target_line or "phase2"
        response_text = response or ""
        self._last_phase2_rejection_reason = ""
        patterns = (
            r"#\s*EVOLVE-BLOCK-START\s*(.*?)\s*#\s*EVOLVE-BLOCK-END",
            r"```python\s*(.*?)\s*```",
            r"```\s*(.*?)\s*```",
        )
        candidate_blocks: List[str] = []
        for pattern in patterns:
            candidate_blocks = re.findall(pattern, response_text, re.DOTALL)
            if candidate_blocks:
                break

        if not candidate_blocks and "def solve_tsp" in response_text:
            candidate_blocks = [response_text[response_text.find("def solve_tsp"):]]

        valid_blocks: List[str] = []
        seen_blocks = set()
        for block in candidate_blocks:
            cleaned = self._clean_and_validate_code(block, line_label)
            if not cleaned:
                continue
            dedupe_key = re.sub(r"\s+", "", cleaned)
            if dedupe_key in seen_blocks:
                continue
            seen_blocks.add(dedupe_key)
            valid_blocks.append(cleaned)

        if len(valid_blocks) > 1:
            self._last_phase2_rejection_reason = "multiple executable solver blocks"
            logger.info("Rejected generated response | reason=%s", self._last_phase2_rejection_reason)
            return []
        if not valid_blocks:
            self._last_phase2_rejection_reason = "missing executable solve_tsp code"
            logger.info("Rejected generated response | reason=%s", self._last_phase2_rejection_reason)
            return []
        return valid_blocks

    def _extract_algorithm_info(
        self,
        response: str,
        line_type: str,
        expected_name: str = "",
    ) -> Tuple[str, str]:
        """Extract LLM identity metadata, using a concise fallback without rejecting valid code."""
        fallback_name = self._resolve_generated_algorithm_name(
            line_type,
            "",
            expected_name,
        )
        fallback_description = f"{line_type} generated TSP solver"
        header_pattern = (
            r"Algorithm name:\s*([^\r\n]+)\s*"
            r"Algorithm description:\s*(.*?)(?=\s*#\s*EVOLVE-BLOCK-START)"
        )
        match = re.search(header_pattern, response or "", re.DOTALL)
        if not match:
            logger.info(
                "Phase2 %s identity metadata missing; using fallback name=%s",
                line_type,
                fallback_name,
            )
            return fallback_name, fallback_description

        algorithm_name = (match.group(1) or "").strip()
        valid_name, name_reason = self._validate_generated_algorithm_name(algorithm_name)
        if not valid_name:
            logger.info(
                "Phase2 %s identity name invalid (%s); using fallback name=%s",
                line_type,
                name_reason,
                fallback_name,
            )
            algorithm_name = fallback_name

        algorithm_description = (match.group(2) or "").strip()
        if not algorithm_description:
            algorithm_description = fallback_description
        return algorithm_name, algorithm_description

    def _clean_and_validate_code(self, code: str, line_type: str) -> str:
        """Normalize generated code without synthesizing missing solver logic."""
        if not code:
            return ""

        try:
            import textwrap
            cleaned = code.strip()
            cleaned = textwrap.dedent(cleaned).strip()

            if 'def solve_tsp' not in cleaned:
                logger.warning(f"{line_type} code rejected: missing solve_tsp")
                return ""

            return cleaned

        except Exception as e:
            logger.error(f"Code cleanup failed: {e}")
            return ""

    def _log_phase_diagnosis_results(self, data: Dict[str, Any], phase: str):
        """Write concise English phase summaries to the runtime log."""
        if phase == "phase0":
            logger.info("Phase0 summary ready")
            if data:
                perf_insights = data.get('performance_insights', {})
                exp_patterns = data.get('experience_patterns', {})
                design_guide = data.get('design_guidance', {})
                success_count = len(exp_patterns.get('success_patterns', []))
                fail_count = len(exp_patterns.get('failure_patterns', []))
                crossover_dirs = len(design_guide.get('crossover_directions', []))
                mutation_opps = len(design_guide.get('mutation_opportunities', []))
                greedy_opps = len(design_guide.get('greedy_opportunities', []))
                logger.info(
                    "Phase0 summary | success_patterns=%s | failure_patterns=%s | crossover_directions=%s | mutation_opportunities=%s | greedy_opportunities=%s",
                    success_count,
                    fail_count,
                    crossover_dirs,
                    mutation_opps,
                    greedy_opps,
                )

        elif phase == "phase1":
            logger.info("Phase1 summary ready")
            if isinstance(data, dict):
                if 'strategy_name' in data:
                    strategy_name = data.get('strategy_name', 'unknown')
                    architecture = data.get('architecture', {})
                    main_framework = architecture.get('main_framework', 'unknown')
                    logger.info("Phase1 crossover summary | strategy=%s | framework=%s", strategy_name, main_framework)
                elif 'innovation_name' in data:
                    innovation_name = data.get('innovation_name', 'unknown')
                    problem_focus = data.get('problem_focus', {})
                    bottlenecks = problem_focus.get('targeted_bottlenecks', 'unknown')
                    logger.info("Phase1 mutation summary | strategy=%s | bottlenecks=%s", innovation_name, bottlenecks)

        elif phase == "phase2":
            logger.info("Phase2 summary ready")

    def _get_real_current_best(self, fallback_best: float) -> float:
        """Resolve the best known score without allowing resume re-evaluation to worsen history."""
        try:
            candidates = []
            if self.generation_stats:
                historical_best = min(stat.best_score for stat in self.generation_stats)
                if self._is_valid_score(historical_best):
                    candidates.append(historical_best)

            if self._is_valid_score(fallback_best):
                candidates.append(fallback_best)

            return min(candidates) if candidates else float('inf')

        except Exception as e:
            logger.warning("Failed to resolve best baseline | error=%s | fallback=%.4f", e, fallback_best)
            return fallback_best

    def _synchronize_global_state(self):
        """Synchronize shared runtime state."""
        try:
            if self.library_manager:
                self.library_manager.sync_performance_records()

            if self.best_codes_history and len(self.best_codes_history) > 0:
                self.current_code = self.best_codes_history[-1]

        except Exception as e:
            logger.warning("Global state synchronization failed | error=%s", e)

    def _process_phase_response(self, phase_name: str, response: str) -> Optional[Dict]:
        """Parse and validate one stage response."""
        try:
            response_data = ResponseParser.extract_json_from_response_three_phase(response)

            if not response_data:
                logger.warning("Stage response parse failed | phase=%s", phase_name)
                return None

            validation_passed = False
            if phase_name == "phase0":
                guidance = response_data.get("design_guidance")
                if isinstance(guidance, dict):
                    risks = guidance.get("risk_controls")
                    if isinstance(risks, str) and risks.strip():
                        guidance["risk_controls"] = [risks.strip()]
                validation_passed = self._validate_phase0_diagnosis(response_data)
            else:
                validation_passed = True

            if not validation_passed:
                logger.warning("Stage response validation failed | phase=%s", phase_name)
                return None

            logger.info("Stage response parsed | phase=%s", phase_name)
            return response_data

        except Exception as e:
            logger.error("Stage response handling failed | phase=%s | error=%s", phase_name, e)
            return None

    def _execute_three_phase_prompting(self, gen: int, retry: int, num_runs: int,
                                       current_best: float, current_quality: float) -> bool:
        """Execute exactly the enabled components for one ablation generation."""
        attempt_info = f"generation={gen}, attempt={retry + 1}"
        flags = self._get_ablation_flags()
        active_lines = self._get_active_evolution_lines()
        logger.info("Three-stage workflow started | %s | active_lines=%s", attempt_info, active_lines)

        try:
            if not active_lines:
                logger.warning("No active evolution lines; generation stopped")
                return False

            if flags["enable_phase0"]:
                phase0_diagnosis = self._execute_phase0_diagnosis(gen, current_best)
                if phase0_diagnosis is None:
                    logger.warning("Phase0 failed; generation stopped")
                    return False
            else:
                phase0_diagnosis = {}
                self.prompt_sampler.update_problem_diagnosis({})

            stage_context = {
                "phase0_diagnosis": phase0_diagnosis,
                "phase1_enabled": flags["enable_phase1"],
                "active_lines": active_lines,
            }

            if flags["enable_phase1"]:
                if "crossover" in active_lines:
                    crossover_strategy = self._execute_phase1_crossover_strategy(phase0_diagnosis)
                    if crossover_strategy is None:
                        logger.warning("Phase1 crossover failed; generation stopped")
                        return False
                    stage_context["crossover_strategy"] = crossover_strategy
                if "mutation" in active_lines:
                    mutation_strategy = self._execute_phase1_mutation_strategy(phase0_diagnosis)
                    if mutation_strategy is None:
                        logger.warning("Phase1 mutation failed; generation stopped")
                        return False
                    stage_context["mutation_strategy"] = mutation_strategy
            elif "crossover" in active_lines:
                # In the no_phase1 ablation, crossover still needs source selection but skips strategy planning.
                stage_context["crossover_sources"] = self.prompt_sampler.select_crossover_sources_without_phase1()

            improved = self._execute_phase2_generation(gen, num_runs, current_best,
                                                       current_quality, stage_context)
            logger.info("Three-stage workflow complete | %s | improved=%s", attempt_info, improved)

            return improved

        except Exception as e:
            logger.error("Three-stage workflow failed | %s | error=%s", attempt_info, e)
            return False

    def _log_phase1_mutation_results(self, mutation_strategy: Dict):
        """Log a compact mutation-strategy summary."""
        if not mutation_strategy:
            logger.warning("Phase1 mutation strategy missing")
            return
        logger.info(
            "Phase1 mutation | name=%s | bottlenecks=%s | mechanism_present=%s | adaptation_present=%s",
            mutation_strategy.get("innovation_name", "unknown"),
            mutation_strategy.get("problem_focus", {}).get("targeted_bottlenecks", "unknown"),
            bool(mutation_strategy.get("core_innovations", {}).get("new_search_mechanism")),
            bool(mutation_strategy.get("parameter_system", {}).get("intelligent_adaptation")),
        )

    def _log_phase1_crossover_results(self, crossover_strategy: Dict):
        """Log a compact crossover-strategy summary."""
        if not crossover_strategy:
            logger.warning("Phase1 crossover strategy missing")
            return
        logger.info(
            "Phase1 crossover | name=%s | primary=%s | adapted=%s | framework=%s",
            crossover_strategy.get("strategy_name", "unknown"),
            crossover_strategy.get("source_algorithms", {}).get("primary", "unknown"),
            crossover_strategy.get("source_algorithms", {}).get("adapted", []),
            crossover_strategy.get("architecture", {}).get("main_framework", "unknown"),
        )

    def _validate_phase1_crossover_data(self, crossover_data: Dict) -> bool:
        """Validate Phase 1 crossover JSON against the Phase 2 prompt contract."""
        if not isinstance(crossover_data, dict) or not crossover_data:
            logger.warning("Phase1 crossover validation failed: empty or non-object data")
            return False

        raw_strategy_name = crossover_data.get("strategy_name")
        crossover_data["strategy_name"] = self._normalize_algorithm_name_or_fallback(
            raw_strategy_name,
            "crossover_algorithm",
        )
        if crossover_data["strategy_name"] != str(raw_strategy_name or "").strip():
            logger.info(
                "Phase1 crossover name normalized | original=%s | effective=%s",
                raw_strategy_name,
                crossover_data["strategy_name"],
            )

        required_structure = {
            "source_algorithms": {
                "primary": str,
                "adapted": list,
                "selection_reason": str,
            },
            "strategy_name": str,
            "architecture": {
                "main_framework": str,
                "integration_method": str,
                "execution_flow": (str, list),
                "operator_roles": list,
                "repair_and_validity": str,
                "fallback_rule": str,
            },
            "techniques": {
                "search_strategy": str,
                "mutation_method": str,
                "local_optimization": str,
                "adaptive_mechanism": str,
            },
            "parameters": {
                "mutation_rate": str,
                "local_search_prob": str,
                "population_size": str,
                "termination": str,
            },
            "implementation_hints": {
                "backbone_flow": str,
                "performance_anchors": list,
                "component_transplants": list,
                "trigger_rules": str,
                "runtime_budget_controls": (str, list),
                "failure_prevention": (str, list),
            },
            "experience_application": {
                "diversity_maintenance": str,
                "exploration_exploitation_balance": str,
            },
        }

        for field, expected_type in required_structure.items():
            if field not in crossover_data:
                logger.warning(f"Phase1 crossover validation failed: missing field '{field}'")
                return False
            value = crossover_data[field]
            if expected_type is str:
                if not isinstance(value, str) or not value.strip():
                    logger.warning(f"Phase1 crossover validation failed: invalid field '{field}'")
                    return False
                continue
            if not isinstance(value, dict):
                logger.warning(f"Phase1 crossover validation failed: field '{field}' must be an object")
                return False
            for subfield, subfield_type in expected_type.items():
                if subfield not in value:
                    logger.warning(f"Phase1 crossover validation failed: missing field '{field}.{subfield}'")
                    return False
                subvalue = value[subfield]
                if field == "parameters" and subfield in {
                    "mutation_rate",
                    "local_search_prob",
                    "population_size",
                    "termination",
                }:
                    normalized = self._normalize_phase1_text_value(subvalue)
                    if normalized is None:
                        logger.warning(f"Phase1 crossover validation failed: invalid field '{field}.{subfield}'")
                        return False
                    value[subfield] = normalized
                    continue
                allowed_types = subfield_type if isinstance(subfield_type, tuple) else (subfield_type,)
                if not isinstance(subvalue, allowed_types):
                    logger.warning(f"Phase1 crossover validation failed: invalid field '{field}.{subfield}'")
                    return False
                if isinstance(subvalue, str) and not subvalue.strip():
                    logger.warning(f"Phase1 crossover validation failed: empty field '{field}.{subfield}'")
                    return False
                if isinstance(subvalue, list) and not subvalue:
                    logger.warning(f"Phase1 crossover validation failed: empty field '{field}.{subfield}'")
                    return False
                if isinstance(subvalue, list) and not all(isinstance(item, str) and item.strip() for item in subvalue):
                    logger.warning(f"Phase1 crossover validation failed: invalid list field '{field}.{subfield}'")
                    return False

        expected_sources = getattr(self.prompt_sampler, "_last_crossover_sources", {}) or {}
        actual_sources = crossover_data.get("source_algorithms", {})
        if expected_sources:
            if actual_sources.get("primary") != expected_sources.get("primary"):
                logger.warning("Phase1 crossover validation failed: primary source mismatch")
                return False
            if set(actual_sources.get("adapted", [])) != set(expected_sources.get("adapted", [])):
                logger.warning("Phase1 crossover validation failed: adapted source mismatch")
                return False

        logger.info("Phase1 crossover validation passed")
        return True

    @staticmethod
    def _normalize_phase1_text_value(value: Any, allow_structured: bool = False) -> Optional[str]:
        """Normalize semantically equivalent JSON values used as downstream text."""
        if isinstance(value, str):
            normalized = value.strip()
            return normalized or None
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return str(value)
        if allow_structured and isinstance(value, (dict, list)) and value:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return None

    def _validate_phase1_mutation_data(self, mutation_data: Dict) -> bool:
        """Validate Phase 1 mutation JSON against the Phase 2 prompt contract."""
        if not isinstance(mutation_data, dict) or not mutation_data:
            logger.warning("Phase1 mutation validation failed: empty or non-object data")
            return False

        raw_innovation_name = mutation_data.get("innovation_name")
        mutation_data["innovation_name"] = self._normalize_algorithm_name_or_fallback(
            raw_innovation_name,
            "mutation_algorithm",
        )
        if mutation_data["innovation_name"] != str(raw_innovation_name or "").strip():
            logger.info(
                "Phase1 mutation name normalized | original=%s | effective=%s",
                raw_innovation_name,
                mutation_data["innovation_name"],
            )

        required_structure = {
            "innovation_name": str,
            "problem_focus": {
                "targeted_bottlenecks": str,
                "technical_breakthroughs": str,
            },
            "core_innovations": {
                "new_search_mechanism": str,
                "novel_optimization": str,
                "advanced_adaptation": str,
                "theoretical_basis": str,
            },
            "parameter_system": {
                "robust_design": str,
                "intelligent_adaptation": str,
                "convergence_innovation": str,
            },
            "implementation_hints": {
                "primary_state_structure": str,
                "key_operator_pipeline": list,
                "performance_anchors": list,
                "runtime_budget_controls": (str, list),
                "validity_and_repair": (str, list),
                "fallback_rule": str,
            },
        }

        for field, expected_type in required_structure.items():
            if field not in mutation_data:
                logger.warning(f"Phase1 mutation validation failed: missing field '{field}'")
                return False
            value = mutation_data[field]
            if expected_type is str:
                if not isinstance(value, str) or not value.strip():
                    logger.warning(f"Phase1 mutation validation failed: invalid field '{field}'")
                    return False
                continue
            if not isinstance(value, dict):
                logger.warning(f"Phase1 mutation validation failed: field '{field}' must be an object")
                return False
            for subfield, subfield_type in expected_type.items():
                if subfield not in value:
                    logger.warning(f"Phase1 mutation validation failed: missing field '{field}.{subfield}'")
                    return False
                subvalue = value[subfield]
                if field == "implementation_hints" and subfield == "primary_state_structure":
                    normalized = self._normalize_phase1_text_value(subvalue, allow_structured=True)
                    if normalized is None:
                        logger.warning(f"Phase1 mutation validation failed: invalid field '{field}.{subfield}'")
                        return False
                    value[subfield] = normalized
                    continue
                allowed_types = subfield_type if isinstance(subfield_type, tuple) else (subfield_type,)
                if not isinstance(subvalue, allowed_types):
                    logger.warning(f"Phase1 mutation validation failed: invalid field '{field}.{subfield}'")
                    return False
                if isinstance(subvalue, str) and not subvalue.strip():
                    logger.warning(f"Phase1 mutation validation failed: empty field '{field}.{subfield}'")
                    return False
                if isinstance(subvalue, list):
                    if not subvalue:
                        logger.warning(f"Phase1 mutation validation failed: empty field '{field}.{subfield}'")
                        return False
                    if not all(isinstance(item, str) and item.strip() for item in subvalue):
                        logger.warning(f"Phase1 mutation validation failed: invalid list field '{field}.{subfield}'")
                        return False

        logger.info("Phase1 mutation validation passed")
        return True

    def _execute_phase0_diagnosis(self, gen: int, current_best: float) -> Optional[Dict[str, Any]]:
        """Execute Phase 0 diagnosis and keep runtime logs concise."""
        logger.info("Phase0 start | generation=%s", gen)

        if not self._get_ablation_flags()["enable_phase0"]:
            logger.info("Phase0 skipped by ablation flag")
            self.prompt_sampler.update_problem_diagnosis({})
            return {}

        try:
            phase_client = self._get_phase_client("0_diagnosis", generation=self._current_generation)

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

            diagnosis_data = None
            for attempt in range(2):
                start_time = time.time()
                prompt = phase0_prompt
                if attempt:
                    prompt += (
                        "\nYour previous response did not pass JSON parsing or schema validation. "
                        "Return one complete JSON object: keep every required section inside "
                        "the outer braces, separate sibling fields with commas, and use the "
                        "exact field names and value types in the schema. In particular, "
                        "design_guidance.risk_controls must be a nonempty JSON array of "
                        "strings, not a single string."
                    )
                phase0_response = phase_client.generate_code(prompt, stream=False)
                logger.info("Phase0 response received | seconds=%.2f", time.time() - start_time)
                if phase0_response and phase0_response.strip():
                    decoded_response = self._ensure_utf8_encoding(phase0_response)
                    diagnosis_data = self._process_phase_response("phase0", decoded_response)
                if diagnosis_data:
                    break
                logger.warning("Phase0 response invalid | attempt=%s/2", attempt + 1)
            if not diagnosis_data:
                raise RuntimeError("Phase0 did not produce a valid diagnosis after two attempts")

            self.prompt_sampler.update_problem_diagnosis(diagnosis_data)

            self._log_phase_diagnosis_results(diagnosis_data, "phase0")
            logger.info("Phase0 completed | generation=%s", gen)
            return diagnosis_data

        except Exception as e:
            logger.error("Phase0 execution failed | generation=%s | error=%s", gen, e)
            return None

    def _execute_phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Execute Phase 1 crossover planning."""
        logger.info("Phase1 crossover start")

        try:
            phase_client = self._get_phase_client("1_strategy", generation=self._current_generation)
            phase1_crossover_prompt = self.prompt_sampler.phase1_crossover_strategy(phase0_diagnosis)

            start_time = time.time()
            phase1_response = phase_client.generate_code(phase1_crossover_prompt, stream=False)
            strategy_time = time.time() - start_time

            if not phase1_response:
                logger.warning("Phase1 crossover failed: empty response")
                return None

            logger.info("Phase1 crossover response received | seconds=%.2f", strategy_time)

            decoded_response = self._ensure_utf8_encoding(phase1_response)
            crossover_strategy = ResponseParser.extract_json_from_response_three_phase(decoded_response)

            if not crossover_strategy:
                logger.warning("Phase1 crossover failed: response parsing")
                return None

            if not self._validate_phase1_crossover_data(crossover_strategy):
                logger.warning("Phase1 crossover failed: schema validation")
                return None

            self._log_phase1_crossover_results(crossover_strategy)
            return crossover_strategy

        except Exception as e:
            logger.error("Phase1 crossover execution failed | error=%s", e)
            return None

    def _execute_phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Execute Phase 1 mutation planning."""
        logger.info("Phase1 mutation start")

        try:
            phase_client = self._get_phase_client("1_strategy", generation=self._current_generation)
            phase1_mutation_prompt = self.prompt_sampler.phase1_mutation_strategy(phase0_diagnosis)

            start_time = time.time()
            phase1_response = phase_client.generate_code(phase1_mutation_prompt, stream=False)
            strategy_time = time.time() - start_time

            if not phase1_response:
                logger.warning("Phase1 mutation failed: empty response")
                return None

            logger.info("Phase1 mutation response received | seconds=%.2f", strategy_time)

            decoded_response = self._ensure_utf8_encoding(phase1_response)
            mutation_strategy = ResponseParser.extract_json_from_response_three_phase(decoded_response)

            if not mutation_strategy:
                logger.warning("Phase1 mutation failed: response parsing")
                return None

            if not self._validate_phase1_mutation_data(mutation_strategy):
                logger.warning("Phase1 mutation failed: schema validation")
                return None

            self._log_phase1_mutation_results(mutation_strategy)
            return mutation_strategy

        except Exception as e:
            logger.error("Phase1 mutation execution failed | error=%s", e)
            return None

    def _execute_phase2_generation(self, gen: int, num_runs: int,
                                   current_best: float, current_quality: float,
                                   stage_context: Dict[str, Any]) -> bool:
        """Execute Phase 2 code generation for each independent track."""
        active_lines = stage_context.get("active_lines") or self._get_active_evolution_lines()
        logger.info("Phase2 start | active_lines=%s", active_lines)

        if not stage_context:
            logger.error("Phase2 stopped: missing Phase 1 strategy data")
            return False

        phase1_enabled = bool(stage_context.get("phase1_enabled", True))
        required_sections = []
        if phase1_enabled and "crossover" in active_lines:
            required_sections.append("crossover_strategy")
        if phase1_enabled and "mutation" in active_lines:
            required_sections.append("mutation_strategy")
        for section in required_sections:
            if section not in stage_context:
                logger.warning(f"Phase2 input missing {section}; generation stopped")
                return False

        max_code_retries = max(1, int(self.config.get("phase2_code_regeneration_attempts", 1) or 1))

        real_current_best = self._get_real_current_best(current_best)
        logger.info(f"Phase2 baseline: {real_current_best:.4f}")

        line_template = {
                'code': "",
                'info': {},
                'has_code': False,
                'success': False,
                'retry_count': 0,
                'best_score': float('inf')
        }
        line_states = {line_name: dict(line_template) for line_name in active_lines}

        actual_improvement = False
        best_score_in_phase = real_current_best
        accepted_candidates = []

        for line_name in active_lines:
            logger.info(f"Phase2 {line_name}: generation started")
            retry_feedback = ""

            for code_attempt in range(max_code_retries):
                try:
                    self._last_accepted_candidate = None
                    self._last_phase2_evaluation_error = ""
                    phase_client = self._get_phase_client(
                        "2_generation",
                        generation=self._current_generation,
                    )

                    phase2_prompt = self.prompt_sampler.phase2_code_generation(
                        phase1_strategy=stage_context,
                        target_line=line_name
                    )

                    if not phase2_prompt or not isinstance(phase2_prompt, str):
                        logger.error(f"Phase2 {line_name}: prompt generation failed")
                        break

                    if retry_feedback:
                        if phase1_enabled:
                            continuity_rule = "Keep the supplied strategy unchanged."
                        else:
                            continuity_rule = (
                                "Keep the supplied direct evidence and selected source code unchanged. "
                                "Do not introduce a strategy, blueprint, or planning step."
                            )
                        phase2_prompt += (
                            "\n\nThe previous implementation failed for this reason:\n"
                            f"- {retry_feedback}\n"
                            "Regenerate a complete solver that fixes the failure and returns a valid tour. "
                            f"{continuity_rule}"
                        )

                    expected_name = ""
                    if phase1_enabled and line_name == "crossover":
                        expected_name = str(
                            stage_context.get("crossover_strategy", {}).get("strategy_name", "")
                        ).strip()
                    elif phase1_enabled and line_name == "mutation":
                        expected_name = str(
                            stage_context.get("mutation_strategy", {}).get("innovation_name", "")
                        ).strip()

                    logger.info(
                        "Phase2 %s: LLM call %s/%s using the same upstream strategy context",
                        line_name,
                        code_attempt + 1,
                        max_code_retries,
                    )
                    start_time = time.time()
                    llm_response = phase_client.generate_code(phase2_prompt, stream=False)
                    generation_time = time.time() - start_time
                    line_states[line_name]['retry_count'] += 1

                    if not llm_response:
                        logger.info("Phase2 %s: empty response", line_name)
                        retry_feedback = "empty model response"
                        continue

                    logger.info(f"Phase2 {line_name}: LLM response received in {generation_time:.2f}s")

                    crossover_code, mutation_code, greedy_code, algorithms_info = self._extract_phase2_algorithms(
                        llm_response,
                        line_name,
                        expected_name=expected_name,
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
                        retry_feedback = (
                            self._last_phase2_rejection_reason or "no valid executable solve_tsp block"
                        )
                        logger.info(
                            "Phase2 %s: no valid executable code on attempt %s/%s",
                            line_name,
                            code_attempt + 1,
                            max_code_retries,
                        )
                        if code_attempt + 1 < max_code_retries:
                            continue
                        break

                    code_validation = self._validate_code_structure(line_states[line_name]['code'], line_name)
                    if not code_validation['valid']:
                        retry_feedback = code_validation['reason']
                        logger.info(
                            "Phase2 %s: validation failed on attempt %s/%s: %s",
                            line_name,
                            code_attempt + 1,
                            max_code_retries,
                            code_validation['reason'],
                        )
                        if code_attempt + 1 < max_code_retries:
                            continue
                        break

                    logger.info(f"Phase2 {line_name}: validation passed")

                    current_line_best = best_score_in_phase

                    if line_name == 'crossover':
                        success, line_best_score = self._process_crossover_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )
                    elif line_name == 'mutation':
                        success, line_best_score = self._process_innovation_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )
                    elif line_name == 'greedy':
                        success, line_best_score = self._process_greedy_line_enhanced(
                            line_states[line_name]['code'],
                            line_states[line_name]['info'],
                            num_runs, current_line_best
                        )

                    if success and self._last_accepted_candidate:
                        accepted_candidates.append(dict(self._last_accepted_candidate))

                    line_states[line_name]['success'] = success
                    line_states[line_name]['best_score'] = line_best_score

                    if not self._is_valid_score(line_best_score):
                        retry_feedback = self._last_phase2_evaluation_error or "invalid evaluation score or tour"
                        logger.info(
                            "Phase2 %s: evaluation invalid on attempt %s/%s: %s",
                            line_name, code_attempt + 1, max_code_retries, retry_feedback,
                        )
                        continue

                    if success and self._is_valid_score(line_best_score) and line_best_score < best_score_in_phase:
                        improvement = (
                                              best_score_in_phase - line_best_score) / best_score_in_phase if best_score_in_phase > 0 else 0
                        best_score_in_phase = line_best_score
                        actual_improvement = True
                        logger.info(
                            f"Phase2 {line_name}: improved baseline to {best_score_in_phase:.4f} ({improvement:.2%})")

                    break

                except Exception as e:
                    logger.error(f"Phase2 {line_name}: generation error on attempt {code_attempt + 1}: {e}")
                    raise

        crossover_success = line_states.get('crossover', {}).get('success', False)
        innovation_success = line_states.get('mutation', {}).get('success', False)
        greedy_success = line_states.get('greedy', {}).get('success', False)

        logger.info("Phase2 summary:")
        for line_name in active_lines:
            state = line_states[line_name]
            status = "success" if state['success'] else "failed"
            retry_status = f"attempts={state['retry_count']}"
            score_info = f"score={state['best_score']:.4f}" if self._is_valid_score(state['best_score']) else "score=invalid"

            improved_flag = ", improved=true" if (state['success'] and self._is_valid_score(state['best_score']) and
                                                  state['best_score'] < real_current_best) else ""
            logger.info(f"  {line_name}: {status}, {score_info}, {retry_status}{improved_flag}")

        logger.info(
            f"Phase2 result: crossover={crossover_success}, mutation={innovation_success}, greedy={greedy_success}, improved={actual_improvement}")

        if accepted_candidates and actual_improvement:
            generation_result = min(accepted_candidates, key=lambda item: item["best_score"])
            self.current_code = generation_result["code"]
            self._record_generation_stats(
                gen,
                generation_result["best_score"],
                generation_result["mean_score"],
                generation_result["run_scores"],
                generation_result["error_msg"],
                generation_result["quality_score"],
                generation_result["best_path"],
            )
        else:
            best_path = self.best_paths_history[-1] if self.best_paths_history else []
            if not best_path and self.library_manager:
                try:
                    best_name = self.library_manager.get_library_status().get("best_algorithm")
                    if best_name and best_name != "None":
                        best_path = self.library_manager.get_algorithm_path(best_name) or []
                except Exception:
                    best_path = []
            if not best_path and self.best_paths_history:
                best_path = self.best_paths_history[-1]
            previous = self.generation_stats[-1]
            self._record_generation_stats(
                gen,
                previous.best_score,
                previous.mean_score,
                [],
                "No accepted candidate",
                current_quality,
                best_path,
            )

        return actual_improvement

    def _is_degenerate_phase2_code(self, code: str) -> Tuple[bool, str]:
        """Reject explicit placeholders without guessing algorithm quality from keywords."""
        normalized = re.sub(r'\s+', ' ', (code or '').lower())
        if not normalized:
            return True, "empty code"

        banned_fragments = [
            "implement the requested track logic here",
            "placeholder",
            "todo",
            "ellipsis",
        ]
        for fragment in banned_fragments:
            if fragment in normalized:
                return True, f"placeholder fragment detected: {fragment}"

        return False, ""

    def _validate_phase2_ast(self, code: str) -> Tuple[bool, str]:
        """Reject empty function bodies without rejecting valid conditional pass statements."""
        import ast

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"syntax error: {exc.msg}"

        function_nodes = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if not any(node.name == "solve_tsp" for node in function_nodes):
            return False, "missing solve_tsp function"

        for node in function_nodes:
            body = [
                item for item in node.body
                if not (
                    isinstance(item, ast.Expr)
                    and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str)
                )
            ]
            if not body or all(isinstance(item, ast.Pass) for item in body):
                return False, f"empty function body: {node.name}"

        return True, ""

    def _validate_code_structure(self, code: str, line_type: str) -> Dict[str, Any]:
        """Validate generated Phase 2 code before expensive evaluation."""
        validation_result = {
            'valid': False,
            'reason': '',
        }

        if not code or not code.strip():
            validation_result['reason'] = 'empty code'
            return validation_result

        try:
            function_valid, function_reason = self.evaluator._check_solver_function(code, require_budget=True)
            if not function_valid:
                validation_result['reason'] = function_reason
                return validation_result

            degenerate, degenerate_reason = self._is_degenerate_phase2_code(code)
            if degenerate:
                validation_result['reason'] = degenerate_reason
                return validation_result

            ast_valid, ast_reason = self._validate_phase2_ast(code)
            if not ast_valid:
                validation_result['reason'] = ast_reason
                return validation_result

            safety_valid, safety_reason = self.evaluator._check_code_safety(code)
            if not safety_valid:
                validation_result['reason'] = safety_reason
                return validation_result

            if line_type in {"crossover", "mutation", "greedy"}:
                smoke_valid, smoke_reason = self._validate_phase2_code_smoke(code)
                if not smoke_valid:
                    validation_result['reason'] = smoke_reason
                    return validation_result

            validation_result['valid'] = True
            return validation_result

        except Exception as e:
            validation_result['reason'] = f'validation exception: {str(e)}'
            return validation_result

    def _validate_phase2_code_smoke(self, code: str) -> Tuple[bool, str]:
        """Run generated code in a subprocess and verify returned paths."""
        try:
            import json
            import os
            import subprocess
            import sys
            import tempfile
            import textwrap

            code = textwrap.dedent(code or "").strip()
            if not code:
                return False, "smoke-test received empty code"

            test_matrices = [
                [
                    [0],
                ],
                [
                    [0, 1],
                    [1, 0],
                ],
                [
                    [0, 4, 2],
                    [4, 0, 3],
                    [2, 3, 0],
                ],
                [
                    [0, 3, 8, 4],
                    [3, 0, 5, 7],
                    [8, 5, 0, 2],
                    [4, 7, 2, 0],
                ],
                [
                    [0, 2, 9, 10, 7],
                    [2, 0, 6, 4, 3],
                    [9, 6, 0, 8, 5],
                    [10, 4, 8, 0, 6],
                    [7, 3, 5, 6, 0],
                ],
                [
                    [0, 1, 3, 4, 2, 8],
                    [1, 0, 5, 2, 6, 7],
                    [3, 5, 0, 6, 1, 4],
                    [4, 2, 6, 0, 3, 5],
                    [2, 6, 1, 3, 0, 2],
                    [8, 7, 4, 5, 2, 0],
                ],
            ]
            seeds = [0, 1]
            temp_script = None

            runner = "\n".join([
                "import json",
                "import random",
                "import numpy as np",
                "",
                code,
                "",
                f"matrices = {json.dumps(test_matrices)}",
                f"seeds = {json.dumps(seeds)}",
                "results = []",
                "for seed in seeds:",
                "    random.seed(seed)",
                "    np.random.seed(seed)",
                "    for matrix in matrices:",
                "        dist_matrix = np.array(matrix, dtype=float)",
                "        result = solve_tsp(dist_matrix, iterations=1000)",
                "        path = result[0] if isinstance(result, tuple) else result",
                "        results.append([int(city) for city in path])",
                "print(json.dumps(results))",
                "",
            ])

            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8",
                                             dir=self.evaluator.temp_root) as f:
                f.write(runner)
                temp_script = f.name

            completed = subprocess.run(
                [sys.executable, temp_script],
                capture_output=True,
                text=True,
                timeout=20,
                encoding="utf-8",
                errors="replace",
            )

            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip().splitlines()
                return False, f"smoke-test execution failed: {detail[-1] if detail else 'unknown error'}"

            try:
                paths = json.loads(completed.stdout.strip())
            except Exception as e:
                return False, f"smoke-test output is not valid JSON: {e}"

            expected_lengths = [len(matrix) for _seed in seeds for matrix in test_matrices]
            if len(paths) != len(expected_lengths):
                return False, f"smoke-test returned {len(paths)} paths, expected {len(expected_lengths)}"

            for n, path in zip(expected_lengths, paths):
                if not isinstance(path, list):
                    return False, "smoke-test returned a non-list path"
                try:
                    path = [int(city) for city in path]
                except Exception:
                    return False, "smoke-test path contains non-integer city ids"
                if len(path) != n:
                    return False, f"invalid smoke-test path length: expected {n}, got {len(path)}"
                if set(path) != set(range(n)):
                    return False, "invalid smoke-test path city set"
                if len(set(path)) != n:
                    return False, "invalid smoke-test path contains duplicates"

            return True, ''
        except subprocess.TimeoutExpired:
            return False, "smoke-test timed out"
        except Exception as e:
            return False, f'smoke-test execution failed: {type(e).__name__}: {str(e)}'
        finally:
            if 'temp_script' in locals() and temp_script:
                try:
                    os.remove(temp_script)
                except OSError:
                    pass

    def _get_recent_history(self) -> List[Dict]:
        """Return a compact view of recent generation statistics."""
        if not self.generation_stats:
            return []

        recent_stats = self.generation_stats[-5:] if len(self.generation_stats) > 5 else self.generation_stats

        history_dicts = []
        for stat in recent_stats:
            history_dicts.append({
                "generation": stat.generation,
                "best_score": stat.best_score,
                "mean_score": stat.mean_score,
                "success_rate": stat.success_rate,
                "quality_score": stat.quality_score,
                "code_length": stat.code_length
            })

        return history_dicts

    def _process_crossover_line_enhanced(self, crossover_code: str, algorithm_info: Dict, num_runs: int,
                                         current_best: float) -> Tuple[bool, float]:
        """Evaluate the crossover line and adopt the candidate when warranted."""
        algorithm_name = self._resolve_generated_algorithm_name("crossover", algorithm_info.get('name'))
        algorithm_info['name'] = algorithm_name
        logger.info("Crossover candidate evaluation | algorithm=%s", algorithm_name)

        if not crossover_code.strip():
            logger.info("Crossover line skipped: empty code")
            return False, float('inf')

        crossover_best, crossover_mean, crossover_error, crossover_runs, crossover_path, crossover_quality = self._validate_and_evaluate_algorithm(
            algorithm_name, crossover_code, num_runs=num_runs
        )

        if (crossover_best == float('inf') or
                not crossover_path or
                len(crossover_path) == 0 or
                not self._is_valid_score(crossover_best)):
            self._last_phase2_evaluation_error = crossover_error or "invalid score or tour"
            logger.info("Crossover candidate rejected | algorithm=%s | reason=%s", algorithm_name, crossover_error)
            return False, float('inf')

        performance_improvement = (current_best - crossover_best) / current_best if current_best > 0 else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("crossover_improvement", 0)

        should_adopt_for_performance = performance_improvement > performance_threshold
        should_save_to_library = self._check_library_save_condition(crossover_best)

        if should_adopt_for_performance:
            # Replace the current solver only after acceptance.
            self.current_code = crossover_code
            self._last_accepted_candidate = {
                "code": crossover_code,
                "best_score": crossover_best,
                "mean_score": crossover_mean,
                "run_scores": crossover_runs,
                "error_msg": crossover_error,
                "quality_score": crossover_quality,
                "best_path": crossover_path,
            }
            logger.info("Crossover candidate accepted | algorithm=%s | improvement=%.4f%%", algorithm_name, performance_improvement * 100)
        else:
            logger.info("Crossover candidate rejected | algorithm=%s | improvement=%.4f%% | threshold=%.4f%%", algorithm_name, performance_improvement * 100, performance_threshold * 100)

        if should_save_to_library and self.library_manager:
            try:
                success = self.library_manager.process_crossover_algorithm(
                    algorithm_name,
                    crossover_code,
                    crossover_best,
                    skip_validation=True,
                    evaluation_payload={
                        "best_score": crossover_best,
                        "mean_score": crossover_mean,
                        "error_msg": crossover_error,
                        "run_scores": crossover_runs,
                        "quality_score": crossover_quality,
                        "best_path": crossover_path,
                    },
                )
                if success:
                    stored_name = self.library_manager.get_last_saved_algorithm_name() or algorithm_name
                    algorithm_info["name"] = stored_name
                    logger.info("Crossover candidate stored | requested=%s | stored=%s", algorithm_name, stored_name)
            except Exception as e:
                logger.warning("Crossover candidate storage failed | algorithm=%s | error=%s", algorithm_name, e)

        return should_adopt_for_performance, crossover_best

    def _process_innovation_line_enhanced(self, mutation_code: str, algorithm_info: Dict, num_runs: int,
                                          current_best: float) -> Tuple[bool, float]:
        """Evaluate the mutation line and adopt the candidate when warranted."""
        algorithm_name = self._resolve_generated_algorithm_name("mutation", algorithm_info.get('name'))
        algorithm_info['name'] = algorithm_name
        logger.info("Mutation candidate evaluation | algorithm=%s", algorithm_name)

        if not mutation_code.strip():
            logger.info("Mutation line skipped: empty code")
            return False, float('inf')

        mutation_best, mutation_mean, mutation_error, mutation_runs, mutation_path, mutation_quality = self._validate_and_evaluate_algorithm(
            algorithm_name, mutation_code, num_runs=num_runs
        )

        if (mutation_best == float('inf') or
                not mutation_path or
                len(mutation_path) == 0 or
                not self._is_valid_score(mutation_best)):
            self._last_phase2_evaluation_error = mutation_error or "invalid score or tour"
            logger.info("Mutation candidate rejected | algorithm=%s | reason=%s", algorithm_name, mutation_error)
            return False, float('inf')

        performance_improvement = (current_best - mutation_best) / current_best if current_best > 0 else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("innovation_improvement", 0)

        should_adopt_for_performance = performance_improvement > performance_threshold
        should_save_to_library = self._check_library_save_condition(mutation_best, "innovation")

        if should_adopt_for_performance:
            self.current_code = mutation_code
            self._last_accepted_candidate = {
                "code": mutation_code,
                "best_score": mutation_best,
                "mean_score": mutation_mean,
                "run_scores": mutation_runs,
                "error_msg": mutation_error,
                "quality_score": mutation_quality,
                "best_path": mutation_path,
            }

            logger.info("Mutation candidate accepted | algorithm=%s | improvement=%.4f%%", algorithm_name, performance_improvement * 100)
        else:
            logger.info("Mutation candidate rejected | algorithm=%s | improvement=%.4f%% | threshold=%.4f%%", algorithm_name, performance_improvement * 100, performance_threshold * 100)

        if should_save_to_library and self.library_manager:
            try:
                success = self.library_manager.process_innovative_algorithm(
                    algorithm_name,
                    mutation_code,
                    mutation_best,
                    skip_validation=True,
                    evaluation_payload={
                        "best_score": mutation_best,
                        "mean_score": mutation_mean,
                        "error_msg": mutation_error,
                        "run_scores": mutation_runs,
                        "quality_score": mutation_quality,
                        "best_path": mutation_path,
                    },
                )

                if success:
                    stored_name = self.library_manager.get_last_saved_algorithm_name() or algorithm_name
                    algorithm_info["name"] = stored_name
                    logger.info("Mutation candidate stored | requested=%s | stored=%s", algorithm_name, stored_name)

            except Exception as e:
                logger.warning("Mutation candidate storage failed | algorithm=%s | error=%s", algorithm_name, e)

        return should_adopt_for_performance, mutation_best

    def _process_greedy_line_enhanced(self, greedy_code: str, algorithm_info: Dict, num_runs: int,
                                      current_best: float) -> Tuple[bool, float]:
        """Evaluate the greedy line and adopt the candidate when warranted."""
        algorithm_name = self._resolve_generated_algorithm_name("greedy", algorithm_info.get('name'))
        algorithm_info['name'] = algorithm_name
        logger.info("Greedy candidate evaluation | algorithm=%s", algorithm_name)

        if not greedy_code.strip():
            logger.info("Greedy line skipped: empty code")
            return False, float('inf')

        greedy_best, greedy_mean, greedy_error, greedy_runs, greedy_path, greedy_quality = self._validate_and_evaluate_algorithm(
            algorithm_name, greedy_code, num_runs=num_runs
        )

        if (greedy_best == float('inf') or
                not greedy_path or
                len(greedy_path) == 0 or
                not self._is_valid_score(greedy_best)):
            self._last_phase2_evaluation_error = greedy_error or "invalid score or tour"
            logger.info("Greedy candidate rejected | algorithm=%s | reason=%s", algorithm_name, greedy_error)
            return False, float('inf')

        performance_improvement = (current_best - greedy_best) / current_best if current_best > 0 else 0
        performance_threshold = self.config.get("performance_thresholds", {}).get("greedy_improvement", 0)

        should_adopt_for_performance = performance_improvement > performance_threshold

        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                library_best = library_status.get("best_score", current_best)
                should_save_to_library = greedy_best < library_best
                logger.info(
                    "Greedy storage check | score=%.4f | library_best=%.4f | store=%s",
                    greedy_best,
                    library_best,
                    should_save_to_library,
                )
            except Exception as e:
                logger.warning("Greedy storage check failed | error=%s", e)
                should_save_to_library = False
        else:
            should_save_to_library = False

        if should_adopt_for_performance:
            self.current_code = greedy_code
            self._last_accepted_candidate = {
                "code": greedy_code,
                "best_score": greedy_best,
                "mean_score": greedy_mean,
                "run_scores": greedy_runs,
                "error_msg": greedy_error,
                "quality_score": greedy_quality,
                "best_path": greedy_path,
            }
            logger.info("Greedy candidate accepted | algorithm=%s | improvement=%.4f%%", algorithm_name, performance_improvement * 100)
        else:
            logger.info("Greedy candidate rejected | algorithm=%s | improvement=%.4f%% | threshold=%.4f%%", algorithm_name, performance_improvement * 100, performance_threshold * 100)

        if should_save_to_library and self.library_manager:
            try:
                success = self.library_manager.process_greedy_algorithm(
                    algorithm_name,
                    greedy_code,
                    greedy_best,
                    skip_validation=True,
                    evaluation_payload={
                        "best_score": greedy_best,
                        "mean_score": greedy_mean,
                        "error_msg": greedy_error,
                        "run_scores": greedy_runs,
                        "quality_score": greedy_quality,
                        "best_path": greedy_path,
                    },
                )
                if success:
                    stored_name = self.library_manager.get_last_saved_algorithm_name() or algorithm_name
                    algorithm_info["name"] = stored_name
                    logger.info("Greedy candidate stored | requested=%s | stored=%s", algorithm_name, stored_name)
            except Exception as e:
                logger.warning("Greedy candidate storage failed | algorithm=%s | error=%s", algorithm_name, e)

        return should_adopt_for_performance, greedy_best

    def _check_library_save_condition(self, performance_score: float,
                                      line_type: str = "crossover") -> bool:
        """Decide whether a candidate should be stored in the library."""
        if not self.library_manager:
            return False

        try:
            library_status = self.library_manager.get_library_status()
            max_size = self.library_manager.config.get("max_library_size", 30)
            current_count = library_status["total_algorithms"]

            if line_type == "greedy":
                best_score = library_status.get("best_score", float('inf'))
                if performance_score < best_score:
                    logger.info(
                        "Greedy storage accepted | score=%.4f | current_best=%.4f",
                        performance_score,
                        best_score,
                    )
                    return True
                else:
                    logger.info(
                        "Greedy storage rejected | score=%.4f | current_best=%.4f",
                        performance_score,
                        best_score,
                    )
                    return False

            elif line_type == "innovation":
                if current_count < max_size:
                    return True
                else:
                    worst_score = library_status.get("worst_score", float('inf'))
                    return performance_score < worst_score

            else:
                worst_score = library_status.get("worst_score", float('inf'))
                return performance_score < worst_score

        except Exception as e:
            logger.warning("Library-status check failed | error=%s", e)
            return False

    def _execute_single_generation(self, gen: int, num_runs: int, max_retries: int,
                                   current_best: float, current_quality: float) -> bool:
        """Execute one generation with the configured retry budget."""
        real_current_best = self._get_real_current_best(current_best)
        logger.info("Generation baseline resolved | generation=%s | real_baseline=%.4f", gen, real_current_best)

        improved = False
        retries = 0

        self.prompt_sampler._force_sync_performance_records()
        self.prompt_sampler.algorithm_profiles = self.algorithm_library.load_algorithm_profile()

        while retries < max_retries and not improved:
            try:
                logger.info(
                    "Generation attempt | generation=%s | attempt=%s/%s | baseline=%.4f",
                    gen,
                    retries + 1,
                    max_retries,
                    real_current_best,
                )
                improved = self._execute_three_phase_prompting(gen, retries, num_runs,
                                                               real_current_best, current_quality)

                if improved and self.generation_stats:
                    gen_scores = []
                    for stats in self.generation_stats:
                        if stats.generation == gen and self._is_valid_score(stats.best_score):
                            gen_scores.append(stats.best_score)

                    if gen_scores:
                        gen_best = min(gen_scores)
                        if gen_best < real_current_best:
                            improvement_rate = (real_current_best - gen_best) / real_current_best
                            logger.info(
                                "Generation improved | generation=%s | attempt=%s | from=%.4f | to=%.4f | improvement=%.2f%%",
                                gen,
                                retries + 1,
                                real_current_best,
                                gen_best,
                                improvement_rate * 100,
                            )
                            real_current_best = gen_best
                            break
                        else:
                            improved = False
                    else:
                        improved = False

                if not improved:
                    retries += 1
                    if retries < max_retries:
                        logger.info("Generation attempt finished without improvement | next_attempt=%s", retries + 1)

            except Exception as e:
                logger.error("Generation attempt failed | generation=%s | attempt=%s | error=%s", gen, retries + 1, e)
                retries += 1

        if not improved:
            logger.info("Generation finished without improvement | generation=%s | attempts=%s", gen, max_retries)

        if not any(stat.generation == gen for stat in self.generation_stats):
            raise RuntimeError(f"Generation {gen} stopped before candidate generation completed")

        self._synchronize_global_state()

        return improved

    def _get_phase_client(self, phase_name: str, generation: int = None) -> LLMClient:
        """Create or reuse a client for one workflow stage."""
        phase_mapping = {
            "0_diagnosis": "phase0_diagnosis",
            "1_strategy": "phase1_strategy",
            "2_generation": "phase2_generation"
        }

        normalized_phase = phase_mapping.get(phase_name, phase_name)
        current_gen = generation if generation is not None else self._current_generation
        cache_key = f"{normalized_phase}_gen{current_gen}"

        if cache_key in self.phase_clients:
            client = self.phase_clients[cache_key]
            client.generation = current_gen
            client.phase = normalized_phase
            return client

        try:
            phase_config = self.config["phase_configs"][normalized_phase]
            log_config = self.config.get("llm_logging", {})
            log_enabled = log_config.get("enabled", True)
            log_dir = log_config.get("log_dir", "llm_logs")
            full_log_dir = os.path.join(self.save_dir, log_dir)
            if log_enabled:
                os.makedirs(full_log_dir, exist_ok=True)

            phase_client = LLMClient(
                base_url=phase_config["llm_base_url"],
                model=phase_config["llm_model"],
                api_key=phase_config["llm_api_key"],
                max_tokens=phase_config["llm_max_tokens"],
                temperature=phase_config["llm_temperature"],
                top_p=phase_config["llm_top_p"],
                stream=phase_config.get("llm_stream", False),
                timeout=phase_config["llm_timeout"],
                frequency_penalty=0.0,
                presence_penalty=0.0,
                top_k=-1,
                repetition_penalty=1.0,
                typical_p=1.0,
                do_sample=True,
                encoder_repetition_penalty=1.0,
                length_penalty=1.0,
                client_type=normalized_phase,
                early_stopping=None,
                num_beams=None,
                no_repeat_ngram_size=None,
                diversity_penalty=None,
                bad_words_ids=None,
                reasoning_effort=None,
                enable_thinking=None
            )

            phase_client.generation = current_gen
            phase_client.phase = normalized_phase
            phase_client.log_enabled = log_enabled
            phase_client.log_dir = full_log_dir
            phase_client.save_prompts = log_config.get("save_prompts", True)
            phase_client.save_responses = log_config.get("save_responses", True)
            phase_client.save_token_counts = log_config.get("save_token_counts", True)
            phase_client.save_raw_json = log_config.get("save_raw_json", False)

            self.phase_clients[cache_key] = phase_client
            logger.info("Phase client ready | phase=%s | generation=%s", normalized_phase, current_gen)
            return phase_client

        except Exception as e:
            raise RuntimeError(
                f"Phase client creation failed | phase={normalized_phase}"
            ) from e

    def _validate_and_evaluate_algorithm(self, algorithm_name: str, code: str, num_runs: int) -> Tuple[float, float, str, List[float], List[int], float]:
        """Validate generated code and evaluate it with repeated local runs."""

        if not code or not code.strip():
            logger.info("Algorithm evaluation failed | algorithm=%s | reason=empty code", algorithm_name)
            return float('inf'), float('inf'), "empty code", [float('inf')] * num_runs, [], 0.0

        if 'def solve_tsp' not in code:
            logger.info("Algorithm evaluation failed | algorithm=%s | reason=missing solve_tsp", algorithm_name)
            return float('inf'), float('inf'), "missing solve_tsp", [float('inf')] * num_runs, [], 0.0

        try:
            logger.info("Algorithm evaluation started | algorithm=%s", algorithm_name)

            best_score, mean_score, error_msg, run_scores, best_path, quality_score = self._evaluate_code(
                code, num_runs=num_runs
            )

            if not self._is_valid_score(best_score):
                logger.info("Algorithm evaluation failed | algorithm=%s | reason=invalid score | score=%s", algorithm_name, best_score)
                return float('inf'), float('inf'), error_msg or "invalid evaluation result", [float('inf')] * num_runs, [], 0.0

            if not best_path or len(best_path) == 0:
                logger.info("Algorithm evaluation failed | algorithm=%s | reason=no valid path", algorithm_name)
                return float('inf'), float('inf'), "no valid path was produced", [float('inf')] * num_runs, [], 0.0

            valid_scores = [s for s in run_scores if s != float('inf')]
            success_rate = len(valid_scores) / len(run_scores) if run_scores else 0

            logger.info(
                "Algorithm evaluation finished | algorithm=%s | best=%.4f | success_rate=%.1f%%",
                algorithm_name,
                best_score,
                success_rate * 100,
            )

            return best_score, mean_score, error_msg, run_scores, best_path, quality_score

        except Exception as e:
            logger.error("Algorithm evaluation raised an exception | algorithm=%s | error=%s", algorithm_name, e)
            return float('inf'), float('inf'), f"evaluation exception: {str(e)}", [float('inf')] * num_runs, [], 0.0

    def _save_generation_best_code(self, gen: int, code: str, best_score: float, best_path: List[int]) -> None:
        """Save the best artifact for one generation."""
        logger.info("Best generation artifact saving | generation=%s | score=%.4f", gen, best_score)

        # Create the generation directory.
        gen_dir = os.path.join(self.save_dir, f"generation_{gen:03d}")
        os.makedirs(gen_dir, exist_ok=True)

        actual_best_score = best_score
        actual_best_path = best_path

        if not actual_best_path or len(actual_best_path) == 0:
            if self.best_paths_history and len(self.best_paths_history) > gen:
                actual_best_path = self.best_paths_history[gen]
            else:
                actual_best_path = self._get_path_from_code(code)

        draw_conditions = [
            gen == 0,
            (actual_best_path and len(actual_best_path) > 0 and
             self.cities is not None and
             (gen == self._current_generation and best_score < self.generation_stats[-2].best_score if len(
                 self.generation_stats) > 1 else True))
        ]

        if any(draw_conditions):
            code_file = os.path.join(gen_dir, f"best_code_gen_{gen:03d}_score{actual_best_score:.4f}.py")
            with open(code_file, "w", encoding="utf-8") as f:
                f.write(f"# TSP solver - generation {gen} best (score: {actual_best_score:.4f})\n")
                f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Path length: {len(actual_best_path) if actual_best_path else 0}\n")
                f.write("\n")
                f.write(code)

            logger.info("Best generation code saved | generation=%s | path=%s", gen, code_file)

            if actual_best_path:
                with open(os.path.join(gen_dir, "sample_path.json"), "w", encoding="utf-8") as handle:
                    json.dump({"path": actual_best_path,
                               "closed_tour_length": compute_total_distance(actual_best_path, self.dist_matrix)}, handle)

            if actual_best_path and self.cities is not None and len(actual_best_path) > 0:
                try:
                    self._plot_single_path(gen_dir, gen, actual_best_path, actual_best_score)
                    logger.info("Generation path plot saved | generation=%s", gen)
                except Exception as e:
                    logger.warning("Generation path plot failed | generation=%s | error=%s", gen, e)

    def _pre_run_checks(self) -> bool:
        """Run lightweight pre-run checks."""
        checks = [
            ("distance_matrix", self.dist_matrix is not None and len(self.dist_matrix) > 0),
            ("algorithm_library", self.algorithm_library is not None),
            ("library_manager", self.library_manager is not None),
            ("current_code", self.current_code and 'def solve_tsp' in self.current_code),
            ("prompt_sampler", self.prompt_sampler is not None)
        ]

        all_passed = True
        for check_name, check_result in checks:
            if not check_result:
                logger.error("Pre-run check failed | check=%s", check_name)
                all_passed = False

        return all_passed

    def _initial_evaluation(self) -> Tuple[float, float, str, List[float], List[int], float]:
        """Load the common evaluated baseline at the start of a run."""
        logger.info("Initial evaluation started from shared library state")

        if not self.library_manager:
            raise RuntimeError("Shared algorithm-library manager is unavailable")
        library_status = self.library_manager.get_library_status()
        best_algorithm_name = library_status.get("best_algorithm")
        best_score = library_status.get("best_score")
        if not best_algorithm_name or best_algorithm_name == "None" or not self._is_valid_score(best_score):
            raise RuntimeError("Shared algorithm library has no valid evaluated baseline")

        best_code = self.algorithm_library.get_algorithm_code(best_algorithm_name)
        if not best_code or "def solve_tsp" not in best_code:
            raise RuntimeError(f"Shared baseline code is invalid | algorithm={best_algorithm_name}")

        details = getattr(self.library_manager, "evaluation_details", {}).get(best_algorithm_name)
        if not details:
            raise RuntimeError(f"Missing shared evaluation details | algorithm={best_algorithm_name}")
        required_detail_fields = ("best_score", "mean_score", "run_scores")
        missing_fields = [field for field in required_detail_fields if field not in details]
        if missing_fields:
            raise RuntimeError(
                f"Shared evaluation details are incomplete | algorithm={best_algorithm_name} | fields={missing_fields}"
            )

        init_best_path = self.library_manager.get_algorithm_path(best_algorithm_name)
        if not init_best_path:
            init_best_path = self._get_path_from_code(best_code)
        if not init_best_path:
            raise RuntimeError(f"Shared baseline path is unavailable | algorithm={best_algorithm_name}")

        init_best = float(details["best_score"])
        init_mean = float(details["mean_score"])
        init_error = details.get("error_msg", "")
        init_runs = [float(score) for score in details["run_scores"]]
        init_quality = float(details.get("quality_score", 0.0))
        if not self._is_valid_score(init_best) or not init_runs:
            raise RuntimeError(f"Shared baseline evaluation is invalid | algorithm={best_algorithm_name}")

        self.current_code = best_code
        self._record_generation_stats(
            0,
            init_best,
            init_mean,
            init_runs,
            init_error,
            init_quality,
            init_best_path,
        )
        self._save_generation_best_code(0, self.current_code, init_best, init_best_path)
        logger.info(
            "Initial evaluation complete | source=shared_library | algorithm=%s | best_score=%.4f",
            best_algorithm_name,
            init_best,
        )
        return init_best, init_mean, init_error, init_runs, init_best_path, init_quality

    def _plot_single_path(self, save_dir: str, gen: int, path: List[int], score: float) -> None:
        """Render the best path for one generation when available."""
        try:
            x = [self.cities[i][0] for i in path]
            y = [self.cities[i][1] for i in path]
            x.append(x[0])
            y.append(y[0])

            plt.figure(figsize=(10, 8))
            plt.plot(x, y, 'b-', marker='o', markersize=6, linewidth=1.5, alpha=0.7)
            plt.plot(x[0], y[0], 'ro', markersize=8, label='Start')

            plt.title(f"TSP Path - Generation {gen} (Score: {score:.4f})", fontsize=14)
            plt.xlabel("X Coordinate", fontsize=12)
            plt.ylabel("Y Coordinate", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.legend()

            path_img = os.path.join(save_dir, f"best_path_gen_{gen:03d}_score{score:.4f}.png")
            plt.savefig(path_img, dpi=300, bbox_inches="tight")
            plt.close()

        except Exception as e:
            logger.error("Generation path plot failed | generation=%s | error=%s", gen, e)

    def _check_generation_preconditions(self, gen: int) -> bool:
        """Validate generation-level prerequisites."""
        if gen == 0:
            return True

        if not self.generation_stats:
            logger.error("Generation precondition failed: missing history")
            return False

        return True

    def run(self, generations: int = 30, num_runs: int = 10, max_retries: int = 1):
        """Run the CSM-Evolve workflow."""
        logger.info("=" * 60)
        logger.info("CSM-Evolve run started")
        logger.info("Run configuration | generations=%s", generations)
        logger.info("=" * 60)

        logger.info("Pre-run checks started")
        if not self._pre_run_checks():
            logger.error("Pre-run checks failed")
            return float('inf')

        resume_state = self._restore_resume_state()
        if resume_state:
            current_best, current_quality, resumed_generation = resume_state
            start_generation = resumed_generation + 1
            logger.info(
                "Resume baseline ready | start_generation=%s | current_best=%.4f",
                start_generation,
                current_best,
            )
        else:
            logger.info("Initial shared baseline evaluation started")
            init_best, init_mean, init_error, init_runs, init_best_path, init_quality = self._initial_evaluation()
            current_best = init_best
            current_quality = init_quality
            self._consecutive_no_improvement = 0
            start_generation = 1
            logger.info("Initial baseline ready | score=%.4f", current_best)

        theoretical_optimum = self.config.get("theoretical_optimum")
        if theoretical_optimum is not None:
            try:
                theoretical_optimum = float(theoretical_optimum)
            except (TypeError, ValueError) as exc:
                raise ValueError("theoretical_optimum must be numeric when configured") from exc
            if not math.isfinite(theoretical_optimum) or theoretical_optimum <= 0:
                raise ValueError("theoretical_optimum must be a positive finite value when configured")
            if current_best <= theoretical_optimum:
                logger.info(
                    "Theoretical optimum already available | score=%.4f | target=%.4f",
                    current_best,
                    theoretical_optimum,
                )
                start_generation = generations + 1

        for gen in range(start_generation, generations + 1):
            self._current_generation = gen

            logger.info(f"\n{'=' * 50}")
            logger.info("Generation start | generation=%s/%s | baseline=%.4f", gen, generations, current_best)
            logger.info(f"{'=' * 50}")

            if self.library_manager and (gen % 5 == 0 or gen == 1):
                try:
                    self.library_manager.sync_performance_records()
                except Exception as e:
                    logger.warning("Performance-record synchronization failed | error=%s", e)

            if self.generation_stats:
                historical_best = min(stat.best_score for stat in self.generation_stats)
                if current_best > historical_best:
                    logger.info("Baseline synchronized | from=%.4f | to=%.4f", current_best, historical_best)
                    current_best = historical_best

            if not self._check_generation_preconditions(gen):
                logger.warning("Generation skipped: preconditions failed | generation=%s", gen)
                continue

            improved = self._execute_single_generation(gen, num_runs, max_retries,
                                                       current_best, current_quality)

            if self.generation_stats and len(self.generation_stats) > 0:
                latest_stats = self.generation_stats[-1]
                if improved and latest_stats.best_score < current_best:
                    improvement = (current_best - latest_stats.best_score) / current_best if current_best > 0 else 0
                    current_best = latest_stats.best_score
                    current_quality = latest_stats.quality_score
                    logger.info("Generation improved | generation=%s | best_score=%.4f | improvement=%.4f%%", gen, current_best, improvement * 100)
                else:
                    logger.info("Generation unchanged | generation=%s | best_score=%.4f", gen, current_best)

            if improved:
                self._consecutive_no_improvement = 0
            else:
                self._consecutive_no_improvement += 1
                logger.info("No-improvement streak | generations=%s", self._consecutive_no_improvement)

            logger.info("Generation saving | generation=%s", gen)
            self._save_generation_results(gen, current_best)

            logger.info(
                "Generation complete | generation=%s | current_best=%.4f | no_improvement_streak=%s",
                gen,
                current_best,
                self._consecutive_no_improvement,
            )

            if theoretical_optimum is not None and current_best <= theoretical_optimum:
                logger.info(
                    "Theoretical optimum reached | generation=%s | score=%.4f | target=%.4f",
                    gen,
                    current_best,
                    theoretical_optimum,
                )
                break

        logger.info("\n" + "=" * 80)
        logger.info("Run completed, resolving final result")
        logger.info("=" * 80)

        final_best_score, final_best_code, final_best_path = self._process_final_results(current_best)

        if not self._validate_final_consistency(final_best_score, final_best_code, final_best_path):
            logger.warning("Final consistency check failed, attempting repair")
            if self.library_manager:
                try:
                    library_status = self.library_manager.get_library_status()
                    best_algorithm = library_status.get("best_algorithm")
                    if not best_algorithm or best_algorithm == "None":
                        raise RuntimeError("Algorithm library has no repair candidate")
                    final_best_score = library_status.get("best_score", final_best_score)
                    final_best_code = self.algorithm_library.get_algorithm_code(best_algorithm)
                    final_best_path = self.library_manager.get_algorithm_path(best_algorithm)
                    logger.info("Final result repaired from library | best_score=%.4f", final_best_score)
                except Exception as e:
                    logger.error("Final result repair failed | error=%s", e)

        if not self._validate_final_consistency(final_best_score, final_best_code, final_best_path):
            raise RuntimeError("Final result remains inconsistent after library repair")

        self._save_final_results(final_best_score, final_best_code, final_best_path)

        self._output_final_summary(final_best_score, final_best_code, final_best_path)

        logger.info("CSM-Evolve run finished")
        logger.info("=" * 80)

        return final_best_score

    def _process_final_results(self, current_best: float) -> Tuple[float, str, List[int]]:
        """Resolve the final best solver, score, and path."""
        logger.info("Final result resolution started")

        final_best_score = float('inf')
        final_best_code = self.current_code
        final_best_path = []
        best_source = "current_code"

        if self.generation_stats:
            all_scores = [stats.best_score for stats in self.generation_stats]
            min_score = min(all_scores)
            min_index = all_scores.index(min_score)

            if min_score < final_best_score:
                final_best_score = min_score
                if min_index < len(self.best_codes_history):
                    final_best_code = self.best_codes_history[min_index]
                best_source = f"history_generation_{min_index}"
                logger.info("Final result candidate | source=history | generation=%s | score=%.4f", min_index, min_score)

        if final_best_score == float('inf'):
            final_best_score = current_best
            best_source = "current_baseline"
            logger.info("Final result candidate | source=current_baseline | score=%.4f", current_best)

        if not final_best_path:
            if best_source.startswith("history_generation_"):
                history_index = int(best_source.rsplit("_", 1)[-1])
                if history_index < len(self.best_paths_history):
                    final_best_path = self.best_paths_history[history_index]
            if not final_best_path:
                final_best_path = self._get_path_from_code(final_best_code)

        if not final_best_path or len(final_best_path) == 0:
            raise RuntimeError("Final result has no valid path; failure must not be masked by a default route")

        logger.info(
            "Final result resolved | source=%s | score=%.4f | path_length=%s",
            best_source,
            final_best_score,
            len(final_best_path),
        )

        if final_best_code != self.current_code:
            self.current_code = final_best_code

        return final_best_score, final_best_code, final_best_path

    def _is_valid_score(self, score: float) -> bool:
        """Check whether a performance score is valid."""
        if not isinstance(score, (int, float)):
            return False
        if score == float('inf') or math.isnan(score):
            return False
        if score <= 0:
            return False
        if self.dist_matrix is not None:
            n = len(self.dist_matrix)
            if n > 0:
                min_possible = np.min(self.dist_matrix) * n
                max_possible = np.max(self.dist_matrix) * n * 10
                return min_possible * 0.5 <= score <= max_possible * 2
        return 10 <= score <= 500000

    def _validate_final_consistency(self, final_score: float, final_code: str, final_path: List[int]) -> bool:
        """Match the selected best score and sample path to one evaluated solver."""
        logger.info("Final consistency validation started")

        try:
            if not final_code or 'def solve_tsp' not in final_code:
                logger.error("Final consistency validation failed: invalid code")
                return False

            if not self._is_valid_score(final_score):
                logger.error("Final consistency validation failed: invalid score | score=%s", final_score)
                return False

            path_valid, path_error, normalized_path = validate_path(final_path, len(self.dist_matrix))
            if not path_valid:
                logger.error("Final consistency validation failed: invalid path | reason=%s", path_error)
                return False

            measured_score = compute_total_distance(normalized_path, self.dist_matrix)
            matching_records = []
            for index, code in enumerate(self.best_codes_history):
                if code == final_code and index < len(self.generation_stats):
                    stat = self.generation_stats[index]
                    matching_records.append((stat.best_score, stat.run_scores))
            if self.library_manager:
                library_status = self.library_manager.get_library_status()
                name = library_status.get("best_algorithm")
                if name and name != "None" and self.algorithm_library.get_algorithm_code(name) == final_code:
                    detail = self.library_manager.evaluation_details.get(name, {})
                    matching_records.append((detail.get("best_score"), detail.get("run_scores", [])))
            if not any(
                score is not None and scores
                and math.isclose(float(score), float(final_score), rel_tol=1e-9, abs_tol=1e-6)
                and math.isclose(float(min(scores)), float(final_score), rel_tol=1e-9, abs_tol=1e-6)
                and any(math.isclose(float(s), float(measured_score), rel_tol=1e-9, abs_tol=1e-6) for s in scores)
                for score, scores in matching_records
            ):
                logger.error(
                    "Final consistency validation failed: best score or sample path does not match an evaluation record | best=%.6f | path_length=%.6f",
                    final_score,
                    measured_score,
                )
                return False

            logger.info("Final consistency validation passed")
            return True

        except Exception as e:
            logger.error("Final consistency validation failed | error=%s", e)
            return False

    def _save_final_results(self, final_score: float, final_code: str, final_path: List[int]):
        """Save final solver artifacts."""
        logger.info("Final result saving started")

        final_dir = os.path.join(self.save_dir, "final_results")
        os.makedirs(final_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save the final best solver.
        final_code_file = os.path.join(final_dir, f"final_best_code_score{final_score:.4f}_{timestamp}.py")
        with open(final_code_file, "w", encoding="utf-8") as f:
            f.write("# CSM-Evolve TSP solver - final best algorithm\n")
            f.write(f"# Selection score (best closed-tour length): {final_score:.4f}\n")
            f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Path length: {len(final_path)}\n")
            f.write(f"# City count: {len(self.dist_matrix) if self.dist_matrix is not None else 0}\n")
            f.write("\"\"\"\n")
            f.write("Final evolution summary:\n")
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - final_score) / initial_score if initial_score > 0 else 0
                f.write(f"- Initial score: {initial_score:.4f}\n")
                f.write(f"- Final selection best: {final_score:.4f}\n")
                f.write(f"- Total improvement: {improvement:.2%}\n")
                f.write(f"- Generations: {len(self.generation_stats)}\n")
            f.write("\"\"\"\n\n")
            f.write(final_code)

        logger.info("Final code saved | path=%s", final_code_file)

        # Save the final path data.
        final_path_file = os.path.join(final_dir, f"final_best_path_score{final_score:.4f}_{timestamp}.json")
        try:
            import json
            path_data = {
                "selection_best_score": final_score,
                "sample_path_score": compute_total_distance(final_path, self.dist_matrix),
                "path_length": len(final_path),
                "cities_count": len(self.dist_matrix) if self.dist_matrix is not None else 0,
                "best_path": final_path,
                "timestamp": datetime.now().isoformat()
            }
            with open(final_path_file, "w", encoding="utf-8") as f:
                json.dump(path_data, f, indent=2, ensure_ascii=False)
            logger.info("Final path data saved | path=%s", final_path_file)
        except Exception as e:
            logger.warning("Final path data save failed | error=%s", e)

        if final_path and len(final_path) > 0 and self.cities is not None:
            try:
                self._plot_final_path(final_dir, final_path, final_score, timestamp)
            except Exception as e:
                logger.error("Final path plot failed | error=%s", e)

        logger.info("Final result saving complete")

    def _plot_final_path(self, save_dir: str, path: List[int], score: float, timestamp: str):
        """Plot the final best tour with ASCII labels for strict batch runs."""
        logger.info("Final path plot started")
        try:
            plt.figure(figsize=(12, 10))
            x = [self.cities[i][0] for i in path]
            y = [self.cities[i][1] for i in path]
            x.append(x[0])
            y.append(y[0])

            plt.plot(x, y, "b-", linewidth=2, alpha=0.7, label="Best tour")
            plt.scatter(x[:-1], y[:-1], c="red", s=50, alpha=0.8, label="Cities")
            plt.scatter(x[0], y[0], c="green", s=100, marker="*", label="Start/End")

            for city_idx, (xi, yi) in enumerate(zip(x[:-1], y[:-1])):
                plt.annotate(
                    str(city_idx),
                    (xi, yi),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                    alpha=0.7,
                )

            sample_score = compute_total_distance(path, self.dist_matrix)
            plt.title(f"CSM-Evolve TSP Sample Tour\nTour length: {sample_score:.4f}", fontsize=16, fontweight="bold")
            plt.xlabel("X coordinate", fontsize=12)
            plt.ylabel("Y coordinate", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.legend()

            stats_text = f"Cities: {len(path)}\nSample tour length: {sample_score:.4f}\nSelection best: {score:.4f}"
            if self.generation_stats:
                initial_score = self.generation_stats[0].best_score
                improvement = (initial_score - score) / initial_score if initial_score > 0 else 0
                stats_text += f"\nTotal improvement: {improvement:.2%}\nGenerations: {len(self.generation_stats)}"

            plt.figtext(
                0.02,
                0.02,
                stats_text,
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
            )

            final_plot_file = os.path.join(save_dir, f"final_best_path_score{score:.4f}_{timestamp}.png")
            plt.savefig(final_plot_file, dpi=300, bbox_inches="tight", facecolor="white")
            plt.close()
            logger.info("Final path plot saved | path=%s", final_plot_file)
        except Exception as e:
            plt.close()
            logger.error("Final path plot failed | error=%s", e)
            raise
    def _output_final_summary(self, final_score: float, final_code: str, final_path: List[int]):
        """Write a concise final summary to the runtime log."""
        logger.info("=" * 60)
        logger.info("CSM-Evolve final summary")
        logger.info("Final score | %.4f", final_score)
        logger.info("Final path length | %s", len(final_path))
        logger.info("Final code lines | %s", len(final_code.splitlines()))

        if self.generation_stats:
            initial_score = self.generation_stats[0].best_score
            improvement = (initial_score - final_score) / initial_score if initial_score > 0 else 0
            logger.info("Improvement | from=%.4f | to=%.4f | rate=%.2f%%", initial_score, final_score, improvement * 100)
            logger.info("Generations recorded | %s", len(self.generation_stats))

        if self.library_manager:
            try:
                library_status = self.library_manager.get_library_status()
                logger.info("Library size | %s", library_status.get('total_algorithms', 0))
            except Exception:
                pass

        logger.info("Results directory | %s", os.path.abspath(os.path.join(self.save_dir, "final_results")))
        logger.info("=" * 60)

        logger.info("=" * 40)
