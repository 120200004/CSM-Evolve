# manager.py - First Autocorrelation Inequality (C₁ minimization)
import hashlib
import logging
import math
import os
import time
from datetime import datetime
from typing import Dict, Tuple, Optional, Any, List


from config.c1_config import get_c1_config
from core.evaluator import evaluate as evaluate_program

logger = logging.getLogger(__name__)

class AlgorithmLibraryManager:
    """Algorithm-library manager - First Autocorrelation Inequality,objective C1 (lower is better)"""

    def __init__(self, algorithm_library, code_llm_client,
                 profile_llm_client=None, config=None):
        self.library = algorithm_library
        self.code_llm_client = code_llm_client
        self.profile_llm_client = profile_llm_client or code_llm_client

        self.performance_records = {}
        self._evaluation_cache = {}
        self._cache_timestamps = {}
        self.config = config or get_c1_config()
        self.target_value = self.config.get("target_value", 1.50313)  # C₁ reference value
        self._initialize()

    def _initialize(self):
        try:
            logger.info("Initializing the algorithm-library manager...")
            self._initialize_performance_records()
            self._validate_library_state()
            logger.info("Algorithm-library manager initialized.")
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            self._create_fallback_state()

    def _is_valid_score(self, score: float) -> bool:
        # C₁ valid range (0, 1e6],reference value approximately 1.50313
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 1e6)

    def _initialize_performance_records(self):
        resume_state_path = self.config.get("resume_state_path")
        if resume_state_path:
            import pickle
            from pathlib import Path
            self.performance_records = pickle.loads(Path(resume_state_path).read_bytes())["performance_records"]
            self._performance_initialized = True
            return
        algorithm_names = self.library.get_algorithm_names()
        if not algorithm_names:
            logger.info("The algorithm library is empty; skipping performance-record initialization.")
            return

        if (hasattr(self, '_performance_initialized') and
                self._performance_initialized and
                len(self.performance_records) == len(algorithm_names)):
            logger.info("Performance records are already initialized; skipping duplicate initialization.")
            return

        logger.info(f"Initializing performance records for {len(algorithm_names)} algorithms.")
        valid_count = 0
        evaluated_count = 0
        cached_count = 0  #  number restored from cache
        num_runs = 1
        temp_code_path = os.path.join(self.config.get("save_dir", self.library.library_path), "temp_code.py")

        for idx, algo_name in enumerate(algorithm_names, 1):
            try:
                # Check whether a valid record already exists
                if (algo_name in self.performance_records and
                        self._is_valid_score(self.performance_records[algo_name])):
                    valid_count += 1
                    logger.debug(f"Algorithm {algo_name} already has a performance record: {self.performance_records[algo_name]:.10f}")
                    continue

                if not self.library.algorithm_exists(algo_name):
                    logger.warning(f"Algorithm {algo_name} does not exist; skipping.")
                    self.performance_records[algo_name] = float('inf')
                    continue

                # ========== Added: try to restore the record from the archived sequence ==========
                existing_sequence = self.library.get_algorithm_sequence(algo_name)
                if existing_sequence is not None:
                    try:
                        from core.evaluator import compute_c1_from_sequence
                        c1_value = compute_c1_from_sequence(existing_sequence)
                        if self._is_valid_score(c1_value):
                            self.performance_records[algo_name] = c1_value
                            valid_count += 1
                            cached_count += 1
                            logger.info(f"Restored the performance record from the archived sequence: {algo_name} (C₁={c1_value:.10f})")
                            continue
                    except Exception as e:
                        logger.debug(f"Could not restore the record from the archived sequence: {e}")

                # ========== existing evaluation logic ==========
                code = self.library.get_algorithm_code(algo_name)
                if not code:
                    logger.warning(f"Could not retrieve the code for algorithm {algo_name}.")
                    self.performance_records[algo_name] = float('inf')
                    continue

                logger.info(f"Evaluating algorithm {algo_name} ({idx}/{len(algorithm_names)}), with {num_runs} runs")

                run_scores = []
                validities = []
                run_sequences = []
                for run in range(num_runs):
                    with open(temp_code_path, 'w', encoding='utf-8') as f:
                        f.write(code)
                    try:
                        result_dict = evaluate_program(temp_code_path)
                    finally:
                        if os.path.exists(temp_code_path):
                            os.unlink(temp_code_path)

                    score = result_dict.get("c1", float('inf'))
                    validity = result_dict.get("validity", 0.0)
                    sequence = result_dict.get("sequence")
                    run_scores.append(score)
                    validities.append(validity)
                    run_sequences.append(sequence)

                valid_scores = [s for s, v in zip(run_scores, validities) if v >= 0.5 and self._is_valid_score(s)]
                if not valid_scores:
                    logger.warning(f"Algorithm {algo_name} All {num_runs} runs were invalid")
                    self.performance_records[algo_name] = float('inf')
                else:
                    best_score = min(valid_scores)  # C1: lower is better
                    best_idx = next(i for i, (score, validity) in enumerate(zip(run_scores, validities))
                                    if validity >= 0.5 and score == best_score)
                    best_sequence = run_sequences[best_idx] if best_idx < len(run_sequences) else None
                    self.performance_records[algo_name] = best_score
                    if best_sequence is not None and isinstance(best_sequence, list):
                        self.library.save_algorithm_sequence(algo_name, best_sequence)
                    valid_count += 1
                    evaluated_count += 1
                    logger.info(
                        f"Algorithm {algo_name} evaluation succeeded: best C1={best_score:.10f} (based on {len(valid_scores)}/{num_runs} valid runs)")
            except Exception as e:
                logger.error(f"Exception while evaluating algorithm {algo_name}: {e}")
                self.performance_records[algo_name] = float('inf')

        valid_records = {k: v for k, v in self.performance_records.items() if self._is_valid_score(v)}
        logger.info(f"Performance-record initialization completed: {len(valid_records)}/{len(algorithm_names)} valid, "
                    f"evaluated: {evaluated_count} algorithms, restored from cache: {cached_count} algorithms")
        if valid_records:
            best_algo = min(valid_records.items(), key=lambda x: x[1])
            logger.info(f"Best algorithm: {best_algo[0]} (C₁={best_algo[1]:.10f})")
        self._performance_initialized = True

    def _calculate_improvement_ratio(self, new_score: float, old_score: float) -> float:
        # For C1 (lower is better), improvement ratio = (old - new) / old.
        if old_score == float('inf'):
            return 1.0 if new_score < old_score else 0.0
        return (old_score - new_score) / old_score

    def get_library_status(self) -> Dict:
        algorithm_names = self.library.get_algorithm_names()
        profiles = self.library.load_algorithm_profile()
        valid_performance = {k: v for k, v in self.performance_records.items()
                             if self._is_valid_score(v) and k in algorithm_names}
        performance_ranking = []
        for algo_name in algorithm_names:
            if algo_name in valid_performance:
                performance_ranking.append({
                    "algorithm": algo_name,
                    "score": valid_performance[algo_name]
                })
        performance_ranking.sort(key=lambda x: x["score"])   # ascending order; lower C1 is better
        status = {
            "total_algorithms": len(algorithm_names),
            "valid_algorithms_count": len(valid_performance),
            "valid_performance_records": len(valid_performance),
            "best_algorithm": performance_ranking[0]["algorithm"] if performance_ranking else "None",
            "best_score": performance_ranking[0]["score"] if performance_ranking else float('inf'),
            "worst_algorithm": performance_ranking[-1]["algorithm"] if performance_ranking else "None",
            "worst_score": performance_ranking[-1]["score"] if performance_ranking else -float('inf'),
            "profiles_coverage": f"{len(profiles)}/{len(algorithm_names)}",
            "coverage_rate": len(profiles) / len(algorithm_names) if algorithm_names else 0.0,
            "status": "healthy" if algorithm_names else "empty"
        }
        return status

    def _get_worst_algorithm(self) -> Tuple[Optional[str], float]:
        # Return the algorithm with the largest C1 (the worst entry).
        valid_records = {k: v for k, v in self.performance_records.items()
                         if self._is_valid_score(v) and self.library.algorithm_exists(k)}
        if not valid_records:
            return None, float('inf')
        worst_algo = max(valid_records.items(), key=lambda x: x[1])
        return worst_algo

    def process_crossover_algorithm(self, algorithm_name: str, algorithm_code: str,
                                    performance_score: float, skip_validation: bool = False,
                                    sequence: Optional[List[float]] = None) -> bool:
        logger.info(f"Processing crossover-improved algorithm: {algorithm_name} (C₁={performance_score:.10f})")
        if not skip_validation:
            if not self._validate_algorithm_code(algorithm_code):
                logger.warning(f"Algorithm-code validation failed: {algorithm_name}")
                return False
            if not self._is_valid_score(performance_score):
                logger.warning(f"Invalid performance score: {algorithm_name} - {performance_score}")
                return False
        else:
            logger.info(f"Skipping duplicate validation and using the validated result: {algorithm_name}")

        existing_names = self.library.get_algorithm_names()
        if algorithm_name in existing_names:
            logger.warning(f"Algorithm name already exists: {algorithm_name}")
            algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
            logger.info(f"Using the new name: {algorithm_name}")

        max_size = self.config.get("max_library_size", 30)
        current_count = len(existing_names)

        if current_count < max_size:
            logger.info(f"The algorithm library is not full ({current_count}/{max_size}); checking whether it outperforms the worst algorithm")
            worst_algo, worst_score = self._get_worst_algorithm()
            if worst_algo is None:
                logger.info("The algorithm library is empty; saving the new algorithm directly.")
                return self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
            elif performance_score < worst_score:   # C1: lower is better
                logger.info(f"The new algorithm outperforms the worst algorithm ({performance_score:.10f} < {worst_score:.10f}); saving it")
                return self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
            else:
                logger.info(f"The new algorithm does not outperform the worst algorithm ({performance_score:.10f} >= {worst_score:.10f}); skipping the save")
                return False
        else:
            logger.info(f"The algorithm library is full ({current_count}/{max_size}); checking the replacement condition")
            return self._replace_algorithm_if_better(algorithm_name, algorithm_code, performance_score, "crossover", sequence)

    def process_innovative_algorithm(self, algorithm_name: str, algorithm_code: str,
                                     performance_score: float, skip_validation: bool = False,
                                    sequence: Optional[List[float]] = None) -> bool:
        logger.info(f"Processing innovative algorithm: {algorithm_name} (C₁={performance_score:.10f})")
        if not skip_validation:
            if not algorithm_code or 'search_for_best_sequence' not in algorithm_code:
                logger.warning(f"Invalid algorithm code: {algorithm_name}")
                return False
            if not self._is_valid_score(performance_score):
                logger.warning(f"Invalid performance score: {algorithm_name} - {performance_score}")
                return False
        else:
            logger.info(f"Skipping duplicate validation and using the validated result: {algorithm_name}")

        existing_names = self.library.get_algorithm_names()
        if algorithm_name in existing_names:
            logger.warning(f"Algorithm name already exists: {algorithm_name}")
            algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
            logger.info(f"Using the new name: {algorithm_name}")

        max_size = self.config.get("max_library_size", 30)
        current_count = len(existing_names)

        if current_count < max_size:
            logger.info(f"The algorithm library is not full ({current_count}/{max_size}),saving the innovative algorithm directly")
            return self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
        else:
            logger.info(f"The algorithm library is full ({current_count}/{max_size}); checking whether the new algorithm outperforms the worst algorithm")
            worst_algo, worst_score = self._get_worst_algorithm()
            if worst_algo and performance_score < worst_score:
                logger.info(f"The innovative algorithm outperforms the worst algorithm ({performance_score:.10f} < {worst_score:.10f}), replacing the current entry")
                return self._replace_algorithm_if_better(algorithm_name, algorithm_code, performance_score,
                                                         "innovation", sequence)
            else:
                comparison = f"({performance_score:.10f} >= {worst_score:.10f})" if worst_algo else "not comparable"
                logger.info(f"The innovative algorithm does not outperform the worst algorithm {comparison}; skipping the save")
                return False

    def process_greedy_algorithm(self, algorithm_name: str, algorithm_code: str,
                                 performance_score: float, skip_validation: bool = False,
                                    sequence: Optional[List[float]] = None) -> bool:
        logger.info(f"Processing greedy-improved algorithm: {algorithm_name} (C₁={performance_score:.10f})")
        if not skip_validation:
            if not self._validate_algorithm_code(algorithm_code):
                logger.warning(f"Greedy-algorithm code validation failed: {algorithm_name}")
                return False
            if not self._is_valid_score(performance_score):
                logger.warning(f"Invalid performance score: {algorithm_name} - {performance_score}")
                return False
        else:
            logger.info(f"Skipping duplicate validation and using the validated result: {algorithm_name}")

        existing_names = self.library.get_algorithm_names()
        if algorithm_name in existing_names:
            logger.warning(f"Algorithm name already exists: {algorithm_name}")
            algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
            logger.info(f"Using the new name: {algorithm_name}")

        library_status = self.get_library_status()
        best_algorithm = library_status.get("best_algorithm", "None")
        best_score = library_status.get("best_score", float('inf'))

        logger.info(f"Best algorithm in the current library: {best_algorithm} (C₁={best_score:.10f})")
        logger.info(f"Greedy-algorithm C1: {performance_score:.10f}")

        if best_algorithm != "None" and self._is_valid_score(best_score):
            if performance_score < best_score:   # C1: lower is better
                logger.info(f"The greedy algorithm outperforms the current best algorithm ({performance_score:.10f} < {best_score:.10f}), replacing the current entry")
                eliminated_code = self.library.get_algorithm_code(best_algorithm)
                eliminated_profile = self.library.load_algorithm_profile().get(best_algorithm, {})
                elimination_success = self._eliminate_algorithm(best_algorithm, algorithm_name,
                                                                best_score, performance_score)
                if not elimination_success:
                    logger.error(f"Failed to eliminate the current best algorithm: {best_algorithm}")
                    return False
                save_success = self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
                if not save_success:
                    logger.error(f"Failed to save the new algorithm: {algorithm_name}")
                    self._restore_active_algorithm(best_algorithm, eliminated_code,
                                                   eliminated_profile, best_score)
                    return False
                self.sync_performance_records()
                logger.info(f"🎉 Best algorithm replaced successfully: {best_algorithm}({best_score:.10f}) → "
                            f"{algorithm_name}({performance_score:.10f})")
                return True
            else:
                logger.info(f"The greedy algorithm does not outperform the current best algorithm ({performance_score:.10f} >= {best_score:.10f}); skipping the save")
                return False
        else:
            logger.info("The algorithm library is empty or its current best entry is invalid; saving the greedy algorithm directly")
            return self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)

    def _save_algorithm_with_profile(self, algorithm_name: str, algorithm_code: str,
                                     performance_score: float, sequence: Optional[List[float]] = None) -> bool:
        try:
            logger.info(f"🟢 Saving algorithm: {algorithm_name} (C₁={performance_score:.10f})")
            self.performance_records[algorithm_name] = performance_score
            logger.info(f"🟢 Performance record updated: {algorithm_name} = {performance_score:.10f}")
            profile_success = self._update_algorithm_profile_sync(algorithm_name, algorithm_code)
            if not profile_success:
                logger.error(f"Could not generate the algorithm profile: {algorithm_name}")
                if algorithm_name in self.performance_records:
                    del self.performance_records[algorithm_name]
                return False
            save_success = self.library.save_algorithm_code(algorithm_name, algorithm_code)
            if not save_success:
                logger.error(f"Failed to save algorithm code: {algorithm_name}")
                self._rollback_algorithm_profile(algorithm_name)
                if algorithm_name in self.performance_records:
                    del self.performance_records[algorithm_name]
                return False
            if not self._verify_core_integrity(algorithm_name):
                logger.error(f"Algorithm-core integrity validation failed: {algorithm_name}")
                self._rollback_algorithm_save(algorithm_name)
                return False
            if sequence is not None:
                self.library.save_algorithm_sequence(algorithm_name, sequence)
            current_names = self.library.get_algorithm_names()
            if algorithm_name not in current_names:
                logger.warning(f"Algorithm name not found in the name library; adding it manually: {algorithm_name}")
                self.library._add_algorithm_name(algorithm_name)
            logger.info(f"🎉 Algorithm saved successfully: {algorithm_name} (C₁={performance_score:.10f})")
            self.refresh_algorithm_profiles_cache()
            return True
        except Exception as e:
            logger.error(f"💥 Failed to save algorithm {algorithm_name}: {e}")
            self._rollback_algorithm_save(algorithm_name)
            return False

    def _validate_algorithm_code(self, code: str) -> bool:
        if not code or 'search_for_best_sequence' not in code:
            return False
        try:
            compile(code, '<string>', 'exec')
            return True
        except Exception as e:
            logger.warning(f"Algorithm-code syntax validation failed: {e}")
            return False

    def _replace_algorithm_if_better(self, algorithm_name: str, algorithm_code: str,
                                     performance_score: float, line_type: str = "crossover",
                                     sequence: Optional[List[float]] = None) -> bool:
        worst_algo, worst_score = self._get_worst_algorithm()
        if not worst_algo:
            logger.error("Could not find the worst algorithm to replace")
            return False
        if line_type == "greedy":
            library_status = self.get_library_status()
            best_algo = library_status.get("best_algorithm")
            best_score = library_status.get("best_score", float('inf'))
            if best_algo and performance_score < best_score:
                logger.info(f"The greedy line meets the replacement condition: outperforms the current best algorithm ({performance_score:.10f} < {best_score:.10f})")
                old_code = self.library.get_algorithm_code(best_algo)
                old_profile = self.library.load_algorithm_profile().get(best_algo, {})
                elimination_success = self._eliminate_algorithm(best_algo, algorithm_name,
                                                                best_score, performance_score)
                if not elimination_success:
                    logger.error(f"Failed to eliminate the current best algorithm: {best_algo}")
                    return False
                save_success = self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
                if save_success:
                    logger.info(
                        f"Algorithm replaced successfully: {best_algo} → {algorithm_name} (C₁: {best_score:.10f} → {performance_score:.10f})")
                    return True
                else:
                    logger.error(f"Failed to save the new algorithm: {algorithm_name}")
                    self._restore_active_algorithm(best_algo, old_code, old_profile, best_score)
                    return False
            else:
                logger.info(f"The greedy algorithm does not outperform the current best algorithm ({performance_score:.10f} >= {best_score:.10f}); skipping replacement")
                return False
        else:
            if performance_score < worst_score:
                old_code = self.library.get_algorithm_code(worst_algo)
                old_profile = self.library.load_algorithm_profile().get(worst_algo, {})
                elimination_success = self._eliminate_algorithm(worst_algo, algorithm_name,
                                                                worst_score, performance_score)
                if not elimination_success:
                    logger.error(f"Failed to eliminate the lowest-performing algorithm: {worst_algo}")
                    return False
                save_success = self._save_algorithm_with_profile(algorithm_name, algorithm_code, performance_score, sequence)
                if save_success:
                    logger.info(
                        f"Algorithm replaced successfully: {worst_algo} → {algorithm_name} (C₁: {worst_score:.10f} → {performance_score:.10f})")
                    return True
                else:
                    logger.error(f"Failed to save the new algorithm: {algorithm_name}")
                    self._restore_active_algorithm(worst_algo, old_code, old_profile, worst_score)
                    return False
            else:
                logger.info(f"The new algorithm does not outperform the worst algorithm ({performance_score:.10f} >= {worst_score:.10f}); skipping replacement")
                return False

    def _eliminate_algorithm(self, eliminated_algo: str, new_algo: str,
                             eliminated_score: float, new_score: float) -> bool:
        logger.info(f"Starting algorithm elimination: {eliminated_algo} → {new_algo}")
        try:
            if not self._pre_validate_elimination(eliminated_algo):
                return False
            eliminated_code = self.library.get_algorithm_code(eliminated_algo)
            eliminated_profiles = self.library.load_algorithm_profile()
            eliminated_profile = eliminated_profiles.get(eliminated_algo, {})
            if not eliminated_code:
                logger.error(f"Could not retrieve the code for eliminated algorithm: {eliminated_algo}")
                return False
            elimination_reason = self._generate_detailed_elimination_reason(
                eliminated_algo, new_algo, eliminated_score, new_score
            )
            save_success = self.library.save_to_eliminated(
                eliminated_algo, eliminated_code, eliminated_profile,
                elimination_reason, eliminated_score, new_algo
            )
            if not save_success:
                logger.error(f"Failed to save to the eliminated-algorithm library: {eliminated_algo}")
                self._restore_active_algorithm(eliminated_algo, eliminated_code,
                                               eliminated_profile, eliminated_score)
                return False
            if not self._verify_elimination_integrity(eliminated_algo):
                logger.error(f"Eliminated-library integrity validation failed: {eliminated_algo}")
                self._restore_active_algorithm(eliminated_algo, eliminated_code,
                                               eliminated_profile, eliminated_score)
                return False
            delete_success = self.library.delete_algorithm(eliminated_algo)
            if not delete_success:
                logger.error(f"Failed to delete from the main library: {eliminated_algo}")
                self._restore_active_algorithm(eliminated_algo, eliminated_code,
                                               eliminated_profile, eliminated_score)
                return False
            if not self._verify_main_library_removal(eliminated_algo):
                logger.error(f"Main-library deletion validation failed: {eliminated_algo}")
                self._restore_active_algorithm(eliminated_algo, eliminated_code,
                                               eliminated_profile, eliminated_score)
                return False
            self._cleanup_algorithm_data(eliminated_algo)
            self.sync_performance_records()
            logger.info(f"Algorithm elimination completed: {eliminated_algo}")
            self.refresh_algorithm_profiles_cache()
            return True
        except Exception as e:
            logger.error(f"Failed to eliminate algorithm {eliminated_algo}: {e}")
            if 'eliminated_code' in locals() and eliminated_code:
                self._restore_active_algorithm(eliminated_algo, eliminated_code,
                                               eliminated_profile, eliminated_score)
            return False

    def _restore_active_algorithm(self, algorithm_name: str, code: str,
                                  profile: Dict, score: float) -> bool:
        if not code or not self.library.save_algorithm_code(algorithm_name, code):
            return False
        profiles = self.library.load_algorithm_profile()
        profiles[algorithm_name] = profile
        self.library.save_algorithm_profile(profiles)
        eliminated_names = self.library.get_eliminated_names()
        if algorithm_name in eliminated_names:
            eliminated_names.remove(algorithm_name)
            self.library._save_eliminated_names(eliminated_names)
        eliminated_profiles = self.library.load_eliminated_profiles()
        if algorithm_name in eliminated_profiles:
            del eliminated_profiles[algorithm_name]
            self.library.save_eliminated_profiles(eliminated_profiles)
        eliminated_path = os.path.join(
            self.library.eliminated_path,
            f"{self.library._normalize_filename(algorithm_name)}.py",
        )
        if os.path.exists(eliminated_path):
            os.remove(eliminated_path)
        self.performance_records[algorithm_name] = score
        self.sync_performance_records()
        self.refresh_algorithm_profiles_cache()
        return True

    def _generate_detailed_elimination_reason(self, eliminated_algorithm: str, new_algorithm: str,
                                              old_performance: float, new_performance: float) -> str:
        improvement_ratio = self._calculate_improvement_ratio(new_performance, old_performance)
        timestamp = self._get_timestamp()
        old_profile = self.library.load_algorithm_profile().get(eliminated_algorithm, {})
        old_type = old_profile.get('algorithm_type', 'Unknown')
        old_characteristics = old_profile.get('characteristics', [])
        reason = f"""
    Elimination time: {timestamp}
    Eliminated algorithm: {eliminated_algorithm} ({old_type})
    Replacement algorithm: {new_algorithm}
    Performance comparison: C₁ = {old_performance:.10f} → {new_performance:.10f}
    Performance improvement: {improvement_ratio:.2%}
    Elimination type: {'substantial improvement' if improvement_ratio > 0.1 else 'modest improvement'}
    Characteristics of the eliminated algorithm: {', '.join(old_characteristics[:3]) if old_characteristics else 'unknown'}
    Elimination rationale: the new algorithm outperformed the previous algorithm on C1 by {improvement_ratio:.2%}
    Historical performance: the eliminated algorithm best C1 was {old_performance:.10f}
    """
        return reason.strip()

    def _pre_validate_elimination(self, algorithm_name: str) -> bool:
        checks = [
            ("Algorithm exists", self.library.algorithm_exists(algorithm_name)),
            ("In the name registry", algorithm_name in self.library.get_algorithm_names()),
            ("Has a performance record", algorithm_name in self.performance_records),
            ("Has an algorithm profile", algorithm_name in self.library.load_algorithm_profile())
        ]
        for check_name, check_result in checks:
            if not check_result:
                logger.error(f"Pre-elimination validation failed - {check_name}: {algorithm_name}")
                return False
        return True

    def _verify_elimination_integrity(self, algorithm_name: str) -> bool:
        checks = [
            ("Eliminated-name registry", algorithm_name in self.library.get_eliminated_names()),
            ("Eliminated code file", os.path.exists(
                os.path.join(self.library.eliminated_path, f"{self.library._normalize_filename(algorithm_name)}.py"))),
            ("Eliminated-library profile", algorithm_name in self.library.load_eliminated_profiles())
        ]
        all_passed = True
        for check_name, check_result in checks:
            if not check_result:
                logger.error(f"Eliminated-library integrity check failed - {check_name}: {algorithm_name}")
                all_passed = False
        return all_passed

    def _verify_main_library_removal(self, algorithm_name: str) -> bool:
        checks = [
            ("Algorithm file removed", not self.library.algorithm_exists(algorithm_name)),
            ("Name removed from registry", algorithm_name not in self.library.get_algorithm_names()),
            ("Profile removed", algorithm_name not in self.library.load_algorithm_profile())
        ]
        all_passed = True
        for check_name, check_result in checks:
            if not check_result:
                logger.error(f"Main-library deletion validation failed - {check_name}: {algorithm_name}")
                all_passed = False
        return all_passed


    def _cleanup_algorithm_data(self, algorithm_name: str):
        if algorithm_name in self.performance_records:
            del self.performance_records[algorithm_name]
        keys_to_remove = [k for k in self._evaluation_cache.keys()
                          if k.startswith(f"{algorithm_name}_")]
        for key in keys_to_remove:
            del self._evaluation_cache[key]
        if algorithm_name in self._cache_timestamps:
            del self._cache_timestamps[algorithm_name]

    def _generate_unique_algorithm_name(self, base_name: str) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}"

    def _update_algorithm_profile_sync(self, algorithm_name: str, code: str) -> bool:
        max_retries = self.config.get("max_retries", 2)
        for attempt in range(max_retries):
            try:
                from algorithm_library.profile_generator import \
                    AlgorithmProfileGenerator
                profile_generator = AlgorithmProfileGenerator(self.profile_llm_client, self.library.library_path)
                success = profile_generator.update_algorithm_profile(algorithm_name, code)
                if success:
                    logger.info(f"Generated profile for algorithm {algorithm_name} (attempt {attempt + 1})")
                    return True
                else:
                    if attempt < max_retries - 1:
                        continue
                    logger.info(f"Creating a basic fallback profile: {algorithm_name}")
                    return profile_generator._create_fallback_profile_and_save(algorithm_name)
            except Exception as e:
                logger.error(f"Profile update exception for {algorithm_name} (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    continue
                return False
        return False

    def _rollback_algorithm_save(self, algorithm_name: str):
        try:
            if self.library.algorithm_exists(algorithm_name):
                file_path = self.library._get_algorithm_file_path(algorithm_name)
                if os.path.exists(file_path):
                    os.remove(file_path)
            self.library.remove_algorithm_name(algorithm_name)
            if algorithm_name in self.performance_records:
                del self.performance_records[algorithm_name]
            profiles = self.library.load_algorithm_profile()
            if algorithm_name in profiles:
                del profiles[algorithm_name]
                self.library.save_algorithm_profile(profiles)
            logger.info(f"Algorithm-save rollback completed for {algorithm_name}")
        except Exception as e:
            logger.error(f"Failed to roll back saving algorithm {algorithm_name}: {e}")

    def _rollback_algorithm_profile(self, algorithm_name: str):
        try:
            profiles = self.library.load_algorithm_profile()
            if algorithm_name in profiles:
                del profiles[algorithm_name]
                self.library.save_algorithm_profile(profiles)
            logger.info(f"Profile rollback completed for algorithm {algorithm_name}")
        except Exception as e:
            logger.error(f"Failed to roll back the profile for algorithm {algorithm_name}: {e}")

    def _get_cache_key(self, algorithm_name: str, code: str = "") -> str:
        if code:
            code_hash = hashlib.md5(code.encode('utf-8')).hexdigest()
            return f"{algorithm_name}_{code_hash}"
        else:
            algo_code = self.library.get_algorithm_code(algorithm_name)
            if algo_code:
                code_hash = hashlib.md5(algo_code.encode('utf-8')).hexdigest()
                return f"{algorithm_name}_{code_hash}"
            else:
                return f"{algorithm_name}_unknown"

    def _get_timestamp(self) -> str:
        return datetime.now().strftime("%Y%m%d%H%M%S")

    def _validate_library_state(self):
        algorithm_names = self.library.get_algorithm_names()
        valid_records = len([v for v in self.performance_records.values()
                             if self._is_valid_score(v)])
        logger.info(f" Library-state validation: {len(algorithm_names)} algorithms, {valid_records} valid performance records")

    def _create_fallback_state(self):
        logger.warning("Initialization failed; no synthetic performance scores were assigned.")

    def refresh_algorithm_profiles_cache(self):
        try:
            refreshed_profiles = self.library.load_algorithm_profile()
            if hasattr(self, 'algorithm_profiles') and isinstance(self.algorithm_profiles, dict):
                self.algorithm_profiles.clear()
                self.algorithm_profiles.update(refreshed_profiles)
            else:
                self.algorithm_profiles = refreshed_profiles
            algorithm_names = self.library.get_algorithm_names()
            logger.info(f"🔄 Algorithm-profile cache refreshed: {len(refreshed_profiles)}/{len(algorithm_names)}  algorithms have profiles")
            missing = [name for name in algorithm_names if name not in refreshed_profiles]
            if missing:
                logger.warning(f"{len(missing)} algorithms still lack profiles; first three: {missing[:3]}")
            return True
        except Exception as e:
            logger.error(f"Failed to refresh the algorithm-profile cache: {e}")
            return False

    def sync_performance_records(self) -> Dict[str, Any]:
        """
        Synchronize performance records, reusing existing records to avoid duplicate evaluations.
        """
        try:
            algorithm_names = self.library.get_algorithm_names()
            temp_code_path = os.path.join(self.config.get("save_dir", self.library.library_path), "temp_code.py")
            synced_count = 0
            removed_count = 0
            skipped_count = 0

            # Remove records for algorithms that have been removed.
            for algo_name in list(self.performance_records.keys()):
                if algo_name not in algorithm_names:
                    del self.performance_records[algo_name]
                    removed_count += 1

            # Add records for algorithms without one
            for algo_name in algorithm_names:
                if algo_name not in self.performance_records:
                    # First try to estimate performance from a sequence already stored in the library
                    existing_sequence = self.library.get_algorithm_sequence(algo_name)
                    if existing_sequence is not None:
                        # If a sequence is available, C1 can be computed directly
                        try:
                            from core.evaluator import compute_c1_from_sequence
                            c1_value = compute_c1_from_sequence(existing_sequence)
                            if self._is_valid_score(c1_value):
                                self.performance_records[algo_name] = c1_value
                                synced_count += 1
                                logger.info(f"Restored the performance record from the archived sequence: {algo_name} (C₁={c1_value:.10f})")
                                continue
                        except Exception as e:
                            logger.debug(f"Could not compute C1 from the sequence: {e}")

                    # Evaluate the code if no sequence is available or sequence-based computation fails.
                    code = self.library.get_algorithm_code(algo_name)
                    if code:
                        # Check whether a cached result is available.
                        cache_key = self._get_cache_key(algo_name, code)
                        if cache_key in self._evaluation_cache:
                            cached_result = self._evaluation_cache[cache_key]
                            cache_age = time.time() - self._cache_timestamps.get(cache_key, 0)
                            if cache_age < 3600:  # Cache valid for one hour.
                                best_score = cached_result.get("c1", float('inf'))
                                if self._is_valid_score(best_score):
                                    self.performance_records[algo_name] = best_score
                                    synced_count += 1
                                    logger.info(f"Restored the performance record from cache: {algo_name} (C₁={best_score:.10f})")
                                    continue

                        # Evaluation required.
                        best_result = None
                        for _ in range(self.config["evaluation_runs"]):
                            with open(temp_code_path, 'w', encoding='utf-8') as f:
                                f.write(code)
                            try:
                                result_dict = evaluate_program(temp_code_path)
                                score = result_dict.get("c1", float('inf'))
                                if result_dict.get("validity", 0.0) >= 0.5 and self._is_valid_score(score) and (
                                    best_result is None or score < best_result["c1"]
                                ):
                                    best_result = result_dict
                            except Exception as exc:
                                logger.warning("Library score synchronization evaluation failed: %s", exc)
                            finally:
                                if os.path.exists(temp_code_path):
                                    os.unlink(temp_code_path)
                        if best_result is not None:
                            best_score = best_result["c1"]
                            self.performance_records[algo_name] = best_score
                            synced_count += 1
                            sequence = best_result.get("sequence")
                            if sequence is not None:
                                self.library.save_algorithm_sequence(algo_name, sequence)
                            self._evaluation_cache[cache_key] = best_result
                            self._cache_timestamps[cache_key] = time.time()
                            logger.info(f"Evaluated and recorded performance: {algo_name} (C₁={best_score:.10f})")
                    else:
                        skipped_count += 1

            return {
                "is_synced": True,
                "synced_count": synced_count,
                "removed_count": removed_count,
                "skipped_count": skipped_count,
                "total_algorithms": len(algorithm_names),
                "message": f"Synchronization completed: +{synced_count} added, -{removed_count} removed, {skipped_count} skipped"
            }
        except Exception as e:
            logger.error(f"Failed to synchronize performance records: {e}")
            return {
                "is_synced": False,
                "synced_count": 0,
                "removed_count": 0,
                "total_algorithms": 0,
                "message": f"Synchronization failed: {str(e)}"
            }

    def get_algorithm_sequence(self, algorithm_name: str) -> Optional[List[float]]:
        """Retrieve a sequence from the underlying algorithm library."""
        return self.library.get_algorithm_sequence(algorithm_name)

    def _verify_core_integrity(self, algorithm_name: str) -> bool:
        core_checks = [
            ("Code file", self.library.algorithm_exists(algorithm_name)),
            ("Name registry", algorithm_name in self.library.get_algorithm_names()),
            ("performance record", algorithm_name in self.performance_records)
        ]
        all_passed = True
        for check_name, check_result in core_checks:
            if not check_result:
                logger.error(f"Core-integrity check failed - {check_name}: {algorithm_name}")
                all_passed = False
        if all_passed:
            logger.info(f"✅ Core integrity check passed: {algorithm_name}")
        return all_passed

    def check_library_integrity(self) -> Dict:
        return self.library.validate_library_state()
