# algorithm_scorer.py - MinimizeMaxMinDist (n=14,d=3); combined_score is minimized
import logging
import math
import time
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)


class AlgorithmScorer:
    """Algorithm scorer for combined_score = (d_max/d_min)^2; lower is better."""

    def __init__(self, library_manager):
        self.library_manager = library_manager
        self.performance_records = {}
        self._last_sync_time = 0
        self._ensure_initial_performance_records()

    def _ensure_initial_performance_records(self):
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                self._force_sync_performance_records()
                if self.performance_records:
                    valid_records = {k: v for k, v in self.performance_records.items()
                                     if self._is_valid_score(v)}
                    if valid_records:
                        logger.info(f"Initialized performance records: {len(valid_records)}  valid records")
                        return
                time.sleep(1)
            except Exception as e:
                logger.error(f"Performance-record initialization attempt {attempt + 1} failed: {e}")
        logger.warning("No valid measured performance records are available; scoring will use the uniform fallback.")

    def _force_sync_performance_records(self):
        if hasattr(self, '_sync_in_progress') and self._sync_in_progress:
            return
        if hasattr(self, '_performance_synced') and self._performance_synced:
            return
        try:
            self._sync_in_progress = True
            if not self.library_manager:
                logger.warning("Library manager is not configured; cannot synchronize performance records")
                return
            current_records = self.library_manager.performance_records
            if not current_records:
                logger.info("No performance records are available; waiting for initial evaluations")
            else:
                added_count = 0
                updated_count = 0
                for algo_name, score in current_records.items():
                    if algo_name not in self.performance_records:
                        self.performance_records[algo_name] = score
                        added_count += 1
                    elif self.performance_records[algo_name] != score:
                        self.performance_records[algo_name] = score
                        updated_count += 1
                if added_count > 0 or updated_count > 0:
                    logger.info(f"Synchronized performance records: +{added_count} added, updated {updated_count} updates, total {len(self.performance_records)} records")
            self._performance_synced = True
        except Exception as e:
            logger.error(f"Failed to synchronize performance records: {e}")
            self._performance_synced = True
        finally:
            self._sync_in_progress = False

    def _is_valid_score(self, score: float) -> bool:
        # For 14 points in three dimensions, combined_score is expected to be approximately in (1, 30], with a reference value near 4.17
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 100)

    def score_algorithms(self) -> Dict[str, float]:
        try:
            self._force_sync_performance_records()
            algorithm_names = self.library_manager.library.get_algorithm_names()
            if not algorithm_names:
                logger.warning("The algorithm library is empty; cannot score algorithms")
                return {}
            logger.debug(f"Scoring {len(algorithm_names)} algorithms")
            valid_records = {}
            for algo_name in algorithm_names:
                if (hasattr(self.library_manager, 'performance_records') and
                        algo_name in self.library_manager.performance_records):
                    score = self.library_manager.performance_records[algo_name]
                    if self._is_valid_score(score):
                        valid_records[algo_name] = score
                        continue
                if algo_name in self.performance_records and self._is_valid_score(self.performance_records[algo_name]):
                    valid_records[algo_name] = self.performance_records[algo_name]
            if not valid_records:
                logger.warning("No valid performance records; using a uniform distribution")
                n = len(algorithm_names)
                return {algo: 1.0 / n for algo in algorithm_names}
            return self.normalize_scores_to_probabilities(valid_records)
        except Exception as e:
            logger.error(f"Algorithm scoring failed: {e}")
            algorithm_names = self.library_manager.library.get_algorithm_names()
            n = len(algorithm_names)
            return {algo: 1.0 / n for algo in algorithm_names} if n > 0 else {}

    def normalize_scores_to_probabilities(self, scores: Dict[str, float]) -> Dict[str, float]:
        if not scores:
            logger.warning("Scores are empty; cannot normalize them")
            return {}
        valid_scores = {k: v for k, v in scores.items() if self._is_valid_score(v)}
        if not valid_scores:
            logger.warning("All scores are invalid; using a uniform distribution")
            n = len(scores)
            return {algo: 1.0 / n for algo in scores}
        min_score = min(valid_scores.values())
        max_score = max(valid_scores.values())
        if max_score == min_score:
            n = len(valid_scores)
            prob = 1.0 / n
            return {algo: prob for algo in valid_scores}
        # Lower scores are better, so invert the mapping to assign them higher probabilities
        probabilities = {}
        total = 0
        for algo, score in valid_scores.items():
            # Map scores to [0, 1], with lower scores receiving larger mapped values
            inverted = (max_score - score) / (max_score - min_score)
            # Add a small offset to avoid zero
            prob = inverted + 0.1
            probabilities[algo] = prob
            total += prob
        if total > 0:
            final_probabilities = {algo: prob / total for algo, prob in probabilities.items()}
            return final_probabilities
        else:
            n = len(valid_scores)
            return {algo: 1.0 / n for algo in valid_scores}

    def select_algorithm_by_probability(self, probabilities: Dict[str, float]) -> str:
        if not probabilities:
            logger.warning("The probability distribution is empty; cannot select an algorithm")
            return ""
        algorithms = list(probabilities.keys())
        probs = list(probabilities.values())
        if len(algorithms) != len(probs) or len(algorithms) == 0:
            logger.error("The probability distribution is invalid")
            return ""
        prob_sum = sum(probs)
        if abs(prob_sum - 1.0) > 1e-6:
            logger.debug(f"Probability sum is not 1 ({prob_sum:.10f}); renormalizing")
            probs = [p / prob_sum for p in probs]
        try:
            selected_index = np.random.choice(len(algorithms), p=probs)
            selected = algorithms[selected_index]
            logger.debug(f"Probability-based selection result: {selected}")
            if not self.library_manager.library.algorithm_exists(selected):
                logger.warning(f"Selected algorithm {selected} does not exist; using fallback selection")
                return self._select_algorithm_fallback(probabilities)
            return selected
        except Exception as e:
            logger.error(f"Probability-based selection failed: {e}")
            return self._select_algorithm_fallback(probabilities)

    def _select_algorithm_fallback(self, probabilities: Dict[str, float]) -> str:
        if not probabilities:
            return ""
        best_algo = max(probabilities.items(), key=lambda x: x[1])[0]
        logger.info(f"Selected using the fallback strategy: {best_algo}")
        if self.library_manager.library.algorithm_exists(best_algo):
            return best_algo
        else:
            for algo in probabilities.keys():
                if self.library_manager.library.algorithm_exists(algo):
                    logger.info(f"Selected the first available algorithm: {algo}")
                    return algo
            return ""
