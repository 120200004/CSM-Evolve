import logging
import math
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)


class AlgorithmScorer:
    """Score algorithms using real measured TSP performance records."""

    def __init__(self, library_manager):
        self.library_manager = library_manager
        self.performance_records = {}
        self._sync_in_progress = False
        self._performance_synced = False
        self._ensure_initial_performance_records()

    def _ensure_initial_performance_records(self):
        """Initialize scorer state from real records only."""
        self._force_sync_performance_records()
        valid_records = {
            name: score
            for name, score in self.performance_records.items()
            if self._is_valid_score(score)
        }
        if not valid_records:
            raise RuntimeError("No valid performance records are available for algorithm scoring")
        logger.info("Performance records ready | valid=%s", len(valid_records))

    def _force_sync_performance_records(self):
        """Synchronize scorer records with library-manager records once per refresh."""
        if self._sync_in_progress:
            logger.debug("Performance-record sync already in progress")
            return

        if self._performance_synced:
            logger.debug("Performance records already synchronized | count=%s", len(self.performance_records))
            return

        self._sync_in_progress = True
        try:
            current_records = self.library_manager.performance_records
            if not current_records:
                raise RuntimeError("Algorithm-library performance records are unavailable")

            added_count = 0
            updated_count = 0
            for algo_name, score in current_records.items():
                if not self._is_valid_score(score):
                    continue
                if algo_name not in self.performance_records:
                    self.performance_records[algo_name] = score
                    added_count += 1
                elif self.performance_records[algo_name] != score:
                    self.performance_records[algo_name] = score
                    updated_count += 1

            self._performance_synced = True
            logger.info(
                "Performance-record sync complete | total=%s | added=%s | updated=%s",
                len(self.performance_records),
                added_count,
                updated_count,
            )
        finally:
            self._sync_in_progress = False

    def _is_valid_score(self, score: float) -> bool:
        """Check whether a score is a usable finite positive value."""
        return (
            isinstance(score, (int, float))
            and math.isfinite(float(score))
            and score > 0
        )

    def score_algorithms(self) -> Dict[str, float]:
        """Return selection probabilities derived from real measured scores."""
        try:
            self._force_sync_performance_records()
            algorithm_names = self.library_manager.library.get_algorithm_names()
            if not algorithm_names:
                logger.warning("Algorithm library is empty; cannot score algorithms")
                return {}

            valid_records = {}
            manager_records = self.library_manager.performance_records
            for algo_name in algorithm_names:
                manager_score = manager_records.get(algo_name)
                if self._is_valid_score(manager_score):
                    valid_records[algo_name] = manager_score
                    continue

                local_score = self.performance_records.get(algo_name)
                if self._is_valid_score(local_score):
                    valid_records[algo_name] = local_score

            if not valid_records:
                logger.warning("No valid performance records available for algorithm scoring")
                return {}

            return self.normalize_scores_to_probabilities(valid_records)
        except Exception as e:
            logger.error("Algorithm scoring failed: %s", e)
            return {}

    def get_real_scores(self) -> Dict[str, float]:
        """Expose real measured scores for prompts and audit checks."""
        self._force_sync_performance_records()
        algorithm_names = self.library_manager.library.get_algorithm_names()
        manager_records = self.library_manager.performance_records
        real_scores = {}
        for algo_name in algorithm_names:
            score = manager_records.get(algo_name)
            if score is None:
                score = self.performance_records.get(algo_name)
            if self._is_valid_score(score):
                real_scores[algo_name] = float(score)
        return real_scores

    def normalize_scores_to_probabilities(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Convert lower-is-better scores into a smoothed probability distribution."""
        if not scores:
            logger.warning("Scores are empty; cannot normalize")
            return {}

        valid_scores = {name: score for name, score in scores.items() if self._is_valid_score(score)}
        if not valid_scores:
            logger.warning("All scores are invalid; no probability distribution created")
            return {}

        min_score = min(valid_scores.values())
        max_score = max(valid_scores.values())
        if max_score == min_score:
            prob = 1.0 / len(valid_scores)
            return {algo: prob for algo in valid_scores}

        probabilities = {}
        total = 0.0
        for algo, score in valid_scores.items():
            normalized_score = (max_score - score) / (max_score - min_score)
            weight = normalized_score + 0.1
            probabilities[algo] = weight
            total += weight

        if total <= 0:
            prob = 1.0 / len(valid_scores)
            return {algo: prob for algo in valid_scores}
        return {algo: prob / total for algo, prob in probabilities.items()}

    def select_algorithm_by_probability(self, probabilities: Dict[str, float]) -> str:
        """Sample a real algorithm name from the probability distribution."""
        if not probabilities:
            logger.warning("Probability distribution is empty; cannot select algorithm")
            return ""

        algorithms = list(probabilities.keys())
        probs = list(probabilities.values())
        if not algorithms or len(algorithms) != len(probs):
            logger.error("Probability distribution is invalid")
            return ""

        prob_sum = sum(probs)
        if prob_sum <= 0:
            return ""
        if abs(prob_sum - 1.0) > 1e-6:
            probs = [p / prob_sum for p in probs]

        try:
            selected_index = np.random.choice(len(algorithms), p=probs)
            selected = algorithms[selected_index]
            if not self.library_manager.library.algorithm_exists(selected):
                logger.warning("Selected algorithm does not exist | algorithm=%s", selected)
                return ""
            return selected
        except Exception as e:
            logger.error("Probability-based algorithm selection failed: %s", e)
            return ""
