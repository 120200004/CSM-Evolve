# Program database used by the CSM-Evolve task runner.
import hashlib
import logging
from typing import List, Tuple, Dict, Optional, Callable, Set

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ProgramDatabase:
    def __init__(self,
                 map_elites_bins: Dict = None,
                 score_compare_func: Callable[[float, float], bool] = lambda new, old: new < old,
                 feature_extractor: Optional[Callable[[str], Dict]] = None,
                 feature_key_generator: Optional[Callable[[Dict, Dict], Tuple]] = None,
                 island_specialization: Dict = None,
                 migration_strategy: str = "adaptive_multi_criteria_enhanced",
                 migration_triggers: Dict = None):
        self.map_elites_bins = map_elites_bins or self._get_default_feature_bins()
        self.programs: List[Tuple[str, float, float, str]] = []
        self._program_hashes: Set[str] = set()
        self.mutation_history: List[Tuple[str, float]] = []
        self.best_features: List[str] = []
        self.island_specialization = island_specialization or {0: {"focus": "hybrid", "mutation_rate": 0.1}}
        self.num_islands = len(self.island_specialization)
        self.islands: List[List[Tuple[str, float, float, str]]] = [[] for _ in range(self.num_islands)]
        self.migration_interval = 4
        self.migration_size = 3
        self.current_generation = 0
        self.max_island_size = 25
        self.migration_strategy = migration_strategy
        self.migration_triggers = migration_triggers or {
            "diversity_threshold": 0.25,
            "performance_stall_generations": 2,
        }
        self.island_diversity: List[float] = [0.0 for _ in range(self.num_islands)]
        self.island_performance: List[float] = [0.0 for _ in range(self.num_islands)]
        self.generations_since_improvement = 0
        self.map_elites: Dict[Tuple, Tuple[str, float, str]] = {}
        self.feature_bins = self.map_elites_bins
        self.is_better = score_compare_func
        self._extract_features = feature_extractor if feature_extractor else self._default_extract_features
        self._generate_feature_key = feature_key_generator if feature_key_generator else self._default_generate_feature_key

    def _get_default_feature_bins(self) -> Dict:
        return {
            "code_complexity": [0, 25, 60, 120, 250, float("inf")],
            "algorithm_family": ["simulated_annealing", "genetic", "particle_swarm", "tabu_search", "ant_colony",
                                 "hybrid", "other_metaheuristic"],
            "integration_strategy": ["serial", "parallel", "embedded", "cross_algorithm", "adaptive"]
        }

    @staticmethod
    def _compute_code_hash(code: str) -> str:
        return hashlib.md5(code.encode('utf-8')).hexdigest()

    def add(self, code: str, best_score: float, mean_score: float) -> bool:
        if not isinstance(code, str):
            logger.error(f"Cannot add non-string code:{type(code)}")
            return False
        code_hash = self._compute_code_hash(code)
        if code_hash in self._program_hashes:
            logger.debug("Skipping duplicate code")
            return False
        if best_score == float('inf') or best_score == float('-inf'):
            logger.warning(f"Skipping a program with an invalid score(best_score={best_score})")
            return False
        self.programs.append((code, best_score, mean_score, code_hash))
        self._program_hashes.add(code_hash)
        self.programs.sort(key=lambda x: x[1], reverse=not self.is_better(1, 2))
        self._add_to_islands(code, best_score, mean_score, code_hash)
        self._add_to_map_elites(code, best_score, code_hash)
        current_best = self.get_best_score()
        if current_best == float('inf') or self.is_better(best_score, current_best):
            self._update_best_features(code)
            self.generations_since_improvement = 0
        else:
            self.generations_since_improvement += 1
        self._update_island_diversity()
        self._update_island_performance()
        return True

    def _add_to_islands(self, code: str, best_score: float, mean_score: float, code_hash: str) -> None:
        features = self._extract_features(code)
        match_scores = []
        for island_id, spec in self.island_specialization.items():
            match_score = self._calculate_island_match(features, spec)
            match_scores.append((island_id, match_score))
        match_scores.sort(key=lambda x: x[1], reverse=True)
        best_island_id = match_scores[0][0]
        self.islands[best_island_id].append((code, best_score, mean_score, code_hash))
        self.islands[best_island_id].sort(key=lambda x: x[1], reverse=not self.is_better(1, 2))
        max_size = self.island_specialization[best_island_id].get("archive_size", self.max_island_size)
        if len(self.islands[best_island_id]) > max_size:
            self.islands[best_island_id] = self.islands[best_island_id][:max_size]

    def _calculate_island_match(self, features: Dict, island_spec: Dict) -> float:
        focus = island_spec.get("focus", "balanced_hybrid")
        target_algorithms = island_spec.get("target_algorithms", [])
        match_score = 0.0
        if focus == "algorithm_exploration":
            if features["algorithm_novelty"] in ["innovative", "breakthrough"]:
                match_score += 0.4
            if features["algorithm_family"] == "hybrid":
                match_score += 0.3
            if "novel_hybrids" in target_algorithms and features["integration_strategy"] == "cross_algorithm":
                match_score += 0.3
        elif focus == "quality_refinement":
            if features["solution_quality"] in ["good", "excellent"]:
                match_score += 0.5
            if features["convergence_characteristic"] == "fast_precise":
                match_score += 0.3
            if "memetic_algorithms" in target_algorithms and features["optimization_strength"] == "very_strong":
                match_score += 0.2
        elif focus == "balanced_hybrid":
            if features["algorithm_family"] == "hybrid":
                match_score += 0.4
            if features["code_complexity"] == "medium":
                match_score += 0.3
            if features["integration_strategy"] in ["adaptive", "cross_algorithm"]:
                match_score += 0.3
        elif focus == "radical_innovation":
            if features["algorithm_novelty"] == "breakthrough":
                match_score += 0.6
            if features["algorithm_family"] not in ["simulated_annealing", "genetic"]:
                match_score += 0.2
            if "unconventional_approaches" in target_algorithms:
                match_score += 0.2
        return match_score

    def _default_extract_features(self, code: str) -> Dict:
        features = {
            "algorithm_family": "other_metaheuristic",
            "integration_strategy": "serial",
            "code_complexity": len(code.splitlines()),
            "optimization_strength": "medium",
            "parallelism_level": "single",
            "solution_quality": "fair",
            "convergence_characteristic": "fast_rough",
            "algorithm_novelty": "conventional"
        }
        code_lower = code.lower()
        algo_patterns = {
            "simulated_annealing": ["temperature", "annealing", "sa"],
            "genetic": ["genetic", "crossover", "mutation", "ga"],
            "particle_swarm": ["particle", "pso", "swarm"],
            "tabu_search": ["tabu"],
            "ant_colony": ["ant", "aco", "pheromone"],
            "hybrid": ["hybrid", "combine", "integrate", "→", "then", "followed by"]
        }
        for algo_family, patterns in algo_patterns.items():
            if any(p in code_lower for p in patterns):
                features["algorithm_family"] = algo_family
                break
        if "parallel" in code_lower and "process" in code_lower:
            features["integration_strategy"] = "parallel"
        elif any(p in code_lower for p in ["adaptive", "dynamic"]):
            features["integration_strategy"] = "adaptive"
        elif "cross" in code_lower and "algorithm" in code_lower:
            features["integration_strategy"] = "cross_algorithm"
        elif any(p in code_lower for p in ["embed", "inner", "nested"]):
            features["integration_strategy"] = "embedded"
        elif features["algorithm_family"] == "hybrid":
            features["integration_strategy"] = "serial"
        complexity = len(code.splitlines())
        complexity_bins = self.feature_bins.get("code_complexity", [0, 25, 60, 120, 250, float("inf")])
        for i in range(1, len(complexity_bins)):
            if complexity <= complexity_bins[i]:
                features["code_complexity"] = f"bin_{i - 1}"
                break
        if "iterations" in code_lower or "epochs" in code_lower:
            for n in [1000, 5000, 10000]:
                if f"{n}" in code_lower:
                    if n <= 1000:
                        features["optimization_strength"] = "weak"
                    elif n <= 5000:
                        features["optimization_strength"] = "medium"
                    else:
                        features["optimization_strength"] = "strong"
                    break
            else:
                if features["algorithm_family"] in ["tabu_search", "genetic"]:
                    features["optimization_strength"] = "strong"
                elif features["algorithm_family"] in ["simulated_annealing", "particle_swarm"]:
                    features["optimization_strength"] = "medium"
        else:
            features["optimization_strength"] = "weak"
        if "multiprocessing" in code_lower or "Process" in code_lower:
            features["parallelism_level"] = "heavy_parallel"
        elif "thread" in code_lower or "Thread" in code_lower:
            features["parallelism_level"] = "light_parallel"
        else:
            features["parallelism_level"] = "single"
        if features["optimization_strength"] == "very_strong" and features["algorithm_family"] != "random":
            features["solution_quality"] = "good"
        elif features["optimization_strength"] in ["medium", "strong"]:
            features["solution_quality"] = "fair"
        else:
            features["solution_quality"] = "poor"
        if "fast" in code_lower and "precise" in code_lower:
            features["convergence_characteristic"] = "fast_precise"
        elif "fast" in code_lower:
            features["convergence_characteristic"] = "fast_rough"
        elif "precise" in code_lower or "accurate" in code_lower:
            features["convergence_characteristic"] = "slow_precise"
        else:
            features["convergence_characteristic"] = "slow_rough"
        innovative_patterns = [
            "new", "novel", "innovative", "original", "breakthrough",
            "unconventional", "revolutionary"
        ]
        if any(p in code_lower for p in innovative_patterns):
            features["algorithm_novelty"] = "breakthrough"
        elif features["algorithm_family"] == "hybrid" and features["integration_strategy"] == "cross_algorithm":
            features["algorithm_novelty"] = "innovative"
        else:
            features["algorithm_novelty"] = "conventional"
        return features

    def _default_generate_feature_key(self, features: Dict, bins: Dict) -> Tuple:
        feature_key = []
        algo_family = features["algorithm_family"]
        if algo_family not in bins.get("algorithm_family", []):
            algo_family = "other_metaheuristic"
        feature_key.append(algo_family)
        integration = features["integration_strategy"]
        if integration not in bins.get("integration_strategy", []):
            integration = "serial"
        feature_key.append(integration)
        feature_key.append(features["code_complexity"])
        feature_key.append(features["optimization_strength"])
        feature_key.append(features["parallelism_level"])
        feature_key.append(features["solution_quality"])
        feature_key.append(features["convergence_characteristic"])
        feature_key.append(features["algorithm_novelty"])
        return tuple(feature_key)

    def _add_to_map_elites(self, code: str, best_score: float, code_hash: str) -> None:
        try:
            features = self._extract_features(code)
            feature_key = self._generate_feature_key(features, self.feature_bins)
            if (feature_key not in self.map_elites or
                    self.is_better(best_score, self.map_elites[feature_key][1])):
                self.map_elites[feature_key] = (code, best_score, code_hash)
                logger.debug(f"MAP-Elites updated feature niche {feature_key}(score: {best_score:.10f})")
        except Exception as e:
            logger.warning(f"MAP-Elites feature processing failed: {str(e)}")

    def _update_best_features(self, code: str) -> None:
        self.best_features = []
        features = self._extract_features(code)
        algo_family_map = {
            "simulated_annealing": "Simulated annealing",
            "genetic": "Genetic algorithm",
            "particle_swarm": "Particle swarm optimization",
            "tabu_search": "Tabu search",
            "ant_colony": "Ant colony optimization",
            "hybrid": "Hybrid algorithm",
            "other_metaheuristic": "Metaheuristic algorithm"
        }
        algo_name = algo_family_map.get(features["algorithm_family"], "Optimization algorithm")
        self.best_features.append(f"- Uses {algo_name}")
        integration_map = {
            "serial": "serial integration",
            "parallel": "parallel integration",
            "embedded": "embedded integration",
            "cross_algorithm": "cross-algorithm integration",
            "adaptive": "adaptive integration"
        }
        integration_desc = integration_map.get(features["integration_strategy"], "basic integration")
        self.best_features.append(f"- Uses {integration_desc}")
        strength_map = {
            "weak": "weak optimization",
            "medium": "moderate optimization",
            "strong": "strong optimization",
            "very_strong": "very strong optimization"
        }
        strength_desc = strength_map.get(features["optimization_strength"], "standard optimization")
        self.best_features.append(f"- {strength_desc}")
        parallel_map = {
            "single": "single-threaded",
            "light_parallel": "light parallelism",
            "heavy_parallel": "heavy parallelism"
        }
        parallel_desc = parallel_map.get(features["parallelism_level"], "single-threaded")
        self.best_features.append(f"- Execution mode: {parallel_desc}")
        novelty_map = {
            "conventional": "conventional method",
            "innovative": "innovative method",
            "breakthrough": "breakthrough method"
        }
        novelty_desc = novelty_map.get(features["algorithm_novelty"], "conventional method")
        self.best_features.append(f"- {novelty_desc}")

    def _update_island_diversity(self) -> None:
        for i, island in enumerate(self.islands):
            if not island:
                self.island_diversity[i] = 0.0
                continue
            features_list = [self._extract_features(prog[0]) for prog in island]
            algo_families = [f["algorithm_family"] for f in features_list]
            type_counts = {}
            for t in algo_families:
                type_counts[t] = type_counts.get(t, 0) + 1
            total = len(algo_families)
            entropy = 0.0
            for count in type_counts.values():
                p = count / total
                entropy -= p * np.log2(p) if p > 0 else 0
            self.island_diversity[i] = entropy

    def _update_island_performance(self) -> None:
        for i, island in enumerate(self.islands):
            if not island:
                self.island_performance[i] = 0.0
                continue
            scores = [prog[1] for prog in island]
            if self.is_better(1, 2):
                normalized_scores = [1.0 / (score + 1e-8) for score in scores]
            else:
                max_score = max(scores) if scores else 1.0
                normalized_scores = [score / max_score for score in scores]
            self.island_performance[i] = np.mean(normalized_scores)

    def _should_migrate(self) -> bool:
        if self.current_generation % self.migration_interval == 0:
            return True
        min_diversity = min(self.island_diversity) if self.island_diversity else 0
        if min_diversity < self.migration_triggers["diversity_threshold"]:
            logger.info(f"Diversity below threshold({min_diversity:.10f} < {self.migration_triggers['diversity_threshold']}),migration triggered")
            return True
        if self.generations_since_improvement >= self.migration_triggers["performance_stall_generations"]:
            logger.info(f"No performance improvement for {self.generations_since_improvement} generations; migration triggered")
            return True
        return False

    def migrate_between_islands(self) -> None:
        if not self._should_migrate():
            return
        migration_size = self.migration_size
        if self.migration_strategy == "adaptive_multi_criteria_enhanced":
            diversity_range = max(self.island_diversity) - min(self.island_diversity) if self.island_diversity else 0
            performance_range = max(self.island_performance) - min(
                self.island_performance) if self.island_performance else 0
            if diversity_range > 0.3:
                migration_size = int(self.migration_size * 1.5)
            if performance_range > 0.4:
                migration_size = int(migration_size * 1.3)
            logger.info(f"Adaptively set migration size to{migration_size}")
        elites = []
        for i, island in enumerate(self.islands):
            if island:
                strategy = self.island_specialization.get(i, {})
                take_ratio = 0.4 if strategy.get("focus") in ["algorithm_exploration", "radical_innovation"] else 0.2
                take = max(1, int(len(island) * take_ratio))
                elites.extend(island[:take])
        migrated_count = 0
        for elite in elites:
            code, best_score, mean_score, code_hash = elite
            current_island_idx = None
            for i, island in enumerate(self.islands):
                if any(prog[3] == code_hash for prog in island):
                    current_island_idx = i
                    break
            if current_island_idx is None:
                continue
            target_candidates = []
            for j in range(self.num_islands):
                if j == current_island_idx:
                    continue
                diversity_gain = max(0, self.migration_triggers["diversity_threshold"] - self.island_diversity[j])
                performance_gap = max(0, self.island_performance[current_island_idx] - self.island_performance[j])
                migration_score = diversity_gain + performance_gap
                target_candidates.append((j, migration_score))
            if target_candidates:
                target_island_idx = max(target_candidates, key=lambda x: x[1])[0]
                target_island = self.islands[target_island_idx]
                if not any(prog[3] == code_hash for prog in target_island):
                    target_island.append(elite)
                    target_island.sort(key=lambda x: x[1], reverse=not self.is_better(1, 2))
                    max_size = self.island_specialization[target_island_idx].get("archive_size", self.max_island_size)
                    if len(target_island) > max_size:
                        target_island.pop()
                    migrated_count += 1
        logger.info(f"Performed island migration at generation {self.current_generation}; migrated {migrated_count} elite programs")

    def select_top_k_programs(self, k: int) -> List[str]:
        if k <= 0:
            return []
        main_candidates = [p for p in self.programs[:2 * k]
                           if p[1] != float('inf') and p[1] != float('-inf')]
        island_candidates = []
        for i, island in enumerate(self.islands):
            if island:
                strategy = self.island_specialization.get(i, {})
                take_ratio = 0.4 if strategy.get("focus") in ["algorithm_exploration", "radical_innovation"] else 0.2
                take = max(1, int(len(island) * take_ratio))
                island_candidates.extend(island[:take])
        map_elites_candidates = []
        for feature_key, elite in self.map_elites.items():
            code, score, code_hash = elite
            map_elites_candidates.append((code, score, score, code_hash))
        combined: Dict[str, Tuple[str, float, float, str]] = {}
        for prog in main_candidates + island_candidates + map_elites_candidates:
            code, best_score, mean_score, code_hash = prog
            if code_hash not in combined:
                combined[code_hash] = prog
            else:
                existing = combined[code_hash]
                if self.is_better(best_score, existing[1]):
                    combined[code_hash] = prog
        sorted_progs = sorted(combined.values(),
                              key=lambda x: x[1],
                              reverse=not self.is_better(1, 2))
        return [p[0] for p in sorted_progs[:k]]

    def increment_generation(self) -> None:
        self.current_generation += 1
        self.migrate_between_islands()

    def get_best_score(self) -> float:
        return self.programs[0][1] if self.programs else (float('inf') if self.is_better(1, 2) else float('-inf'))

    def get_baseline_score(self) -> float:
        if not self.programs:
            return float('inf') if self.is_better(1, 2) else float('-inf')
        top_k = max(1, len(self.programs) // 10)
        top_scores = [p[1] for p in self.programs[:top_k]]
        return sum(top_scores) / len(top_scores)

    def get_recent_mutations(self, k: int = 5) -> List[Tuple[str, float]]:
        return self.mutation_history[-k:] if self.mutation_history else []

    def get_diversity_metrics(self) -> Dict:
        return {
            "island_diversities": self.island_diversity,
            "overall_diversity": np.mean(self.island_diversity) if self.island_diversity else 0.0,
            "min_diversity": min(self.island_diversity) if self.island_diversity else 0.0,
            "map_elites_coverage": len(self.map_elites)
        }
