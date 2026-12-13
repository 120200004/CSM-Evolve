import hashlib
import json
import logging
import math
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AlgorithmLibraryManager:
    """Manage evaluated performance, persistence, and library replacement rules."""

    def __init__(self, algorithm_library, evaluator, profile_llm_client, config):
        self.library = algorithm_library
        self.evaluator = evaluator
        self.profile_llm_client = profile_llm_client
        self.config = config

        self.performance_records: Dict[str, float] = {}
        self.evaluation_details: Dict[str, Dict[str, Any]] = {}
        self.algorithm_paths: Dict[str, List[int]] = {}
        self.algorithm_profiles: Dict[str, Dict[str, Any]] = {}
        self._performance_initialized = False
        self.last_saved_algorithm_name: Optional[str] = None

        self._initialize()

    def _initialize(self) -> None:
        logger.info("Initializing algorithm-library manager")
        self._initialize_performance_records()
        self.refresh_algorithm_profiles_cache()
        logger.info("Algorithm-library manager initialized")

    def _initialize_performance_records(self) -> None:
        algorithm_names = self.library.get_algorithm_names()
        if not algorithm_names:
            logger.info("Algorithm library is empty; performance initialization skipped")
            self._performance_initialized = True
            return

        if self.config.get("_resume_from_existing_run"):
            protocol_path = self._get_workspace_state_paths()["protocol"]
            if os.path.isfile(protocol_path):
                with open(protocol_path, "r", encoding="utf-8") as handle:
                    saved_protocol = json.load(handle)
                if saved_protocol != self._evaluation_protocol():
                    raise RuntimeError("Existing CSM workspace uses a different evaluation protocol")
            state_path = self._get_workspace_state_paths()["performance_records"]
            if os.path.exists(state_path):
                if not os.path.isfile(protocol_path):
                    raise RuntimeError("Existing CSM performance state lacks an evaluation-protocol record")
                if self._load_resume_workspace_state(algorithm_names):
                    return

        shared_records = self.config.get("_shared_initial_performance_records", {}) or {}
        if shared_records:
            missing = [name for name in algorithm_names if name not in shared_records]
            invalid = [name for name in algorithm_names if not self._is_valid_score(shared_records.get(name))]
            if missing or invalid:
                raise ValueError(f"Shared initial state is incomplete | missing={missing} | invalid={invalid}")

            self.performance_records = {name: float(shared_records[name]) for name in algorithm_names}
            self.evaluation_details = self.config.get("_shared_initial_evaluation_details", {}) or {}
            self.algorithm_paths = self.config.get("_shared_initial_algorithm_paths", {}) or {}
            self._performance_initialized = True
            logger.info("Shared initial performance state loaded | algorithms=%s", len(algorithm_names))
            return

        if self._performance_initialized and len(self.performance_records) == len(algorithm_names):
            return

        logger.info("Initial algorithm evaluation started | algorithms=%s", len(algorithm_names))
        if not self.config.get("_resume_from_existing_run"):
            self.algorithm_paths = {}
        valid_count = 0
        evaluated_count = 0
        evaluation_runs = int(self.config.get("initial_evaluation_runs", self.config.get("evaluation_runs", 10)) or 10)
        if evaluation_runs < 1 or evaluation_runs > len(self.evaluator.seeds):
            raise ValueError("Initial evaluation count exceeds configured search seeds")

        for index, algorithm_name in enumerate(algorithm_names, 1):
            if algorithm_name in self.performance_records:
                continue
            logger.info(
                "Initial algorithm evaluation | algorithm=%s | index=%s/%s",
                algorithm_name,
                index,
                len(algorithm_names),
            )
            if not self.library.algorithm_exists(algorithm_name):
                self.performance_records[algorithm_name] = float("inf")
                continue

            code = self.library.get_algorithm_code(algorithm_name)
            if not code:
                self.performance_records[algorithm_name] = float("inf")
                continue

            try:
                search_seeds = self.evaluator.seeds
                self.evaluator.seeds = search_seeds[:evaluation_runs]
                try:
                    best_score, mean_score, error_msg, run_scores, best_path, quality_score = self.evaluator.evaluate(
                        code,
                        num_runs=evaluation_runs,
                    )
                finally:
                    self.evaluator.seeds = search_seeds
                evaluated_count += 1
                self.evaluation_details[algorithm_name] = {
                    "best_score": float(best_score),
                    "mean_score": float(mean_score),
                    "error_msg": error_msg or "",
                    "run_scores": [float(score) for score in run_scores],
                    "quality_score": float(quality_score),
                    "best_path": list(best_path or []),
                }
                if self._is_valid_score(best_score):
                    self.performance_records[algorithm_name] = float(best_score)
                    if best_path:
                        self.algorithm_paths[algorithm_name] = list(best_path)
                    valid_count += 1
                else:
                    self.performance_records[algorithm_name] = float("inf")
            except Exception as exc:
                logger.error(
                    "Initial algorithm evaluation failed | algorithm=%s | error=%s",
                    algorithm_name,
                    exc,
                )
                self.performance_records[algorithm_name] = float("inf")
            self._persist_workspace_state()

        logger.info(
            "Initial algorithm evaluation finished | valid=%s/%s | evaluated=%s",
            valid_count,
            len(algorithm_names),
            evaluated_count,
        )
        self._performance_initialized = True
        self._persist_workspace_state()

    def _get_workspace_state_paths(self) -> Dict[str, str]:
        root = self.library.library_path
        return {
            "protocol": os.path.join(root, "evaluation_protocol.json"),
            "performance_records": os.path.join(root, "performance_records.json"),
            "algorithm_paths": os.path.join(root, "algorithm_paths.json"),
            "evaluation_details": os.path.join(root, "evaluation_details.json"),
        }

    def _evaluation_protocol(self) -> Dict[str, Any]:
        return {
            "selection_metric": "best_score",
            "initial_evaluation_runs": self.config["initial_evaluation_runs"],
            "evaluation_runs": self.config["evaluation_runs"],
            "evaluation_seeds": self.config["evaluation_seeds"],
            "solver_iterations": self.config["solver_iterations"],
        }

    def _load_resume_workspace_state(self, algorithm_names: List[str]) -> bool:
        paths = self._get_workspace_state_paths()
        if os.path.exists(paths["protocol"]):
            with open(paths["protocol"], "r", encoding="utf-8") as handle:
                saved_protocol = json.load(handle)
            if saved_protocol != self._evaluation_protocol():
                raise RuntimeError("Initial-library checkpoint uses a different evaluation protocol")
        performance_path = paths["performance_records"]
        raw_records: Dict[str, Any] = {}

        if os.path.exists(performance_path):
            try:
                with open(performance_path, "r", encoding="utf-8") as handle:
                    loaded_records = json.load(handle)
                if isinstance(loaded_records, dict):
                    raw_records = loaded_records
            except Exception as exc:
                logger.warning("Resume workspace performance load failed | path=%s | error=%s", performance_path, exc)

        self.performance_records = {}
        missing = []
        for name in algorithm_names:
            if name in raw_records:
                self.performance_records[name] = float(raw_records[name])
            else:
                missing.append(name)

        self.algorithm_paths = {}
        algorithm_paths_path = paths["algorithm_paths"]
        if os.path.exists(algorithm_paths_path):
            try:
                with open(algorithm_paths_path, "r", encoding="utf-8") as handle:
                    raw_paths = json.load(handle)
                if isinstance(raw_paths, dict):
                    for name, path in raw_paths.items():
                        if name in algorithm_names and isinstance(path, list):
                            self.algorithm_paths[name] = list(path)
            except Exception as exc:
                logger.warning("Resume workspace path load failed | path=%s | error=%s", algorithm_paths_path, exc)

        self.evaluation_details = {}
        evaluation_details_path = paths["evaluation_details"]
        if os.path.exists(evaluation_details_path):
            try:
                with open(evaluation_details_path, "r", encoding="utf-8") as handle:
                    raw_details = json.load(handle)
                if isinstance(raw_details, dict):
                    self.evaluation_details = {
                        name: raw_details[name]
                        for name in algorithm_names
                        if name in raw_details and isinstance(raw_details[name], dict)
                    }
            except Exception as exc:
                logger.warning(
                    "Resume workspace evaluation-details load failed | path=%s | error=%s",
                    evaluation_details_path,
                    exc,
                )

        self._performance_initialized = not missing
        self._persist_workspace_state()
        valid_count = sum(1 for score in self.performance_records.values() if self._is_valid_score(score))
        logger.info("Resume workspace state loaded | completed=%s/%s | valid_scores=%s",
                    len(self.performance_records), len(algorithm_names), valid_count)
        return not missing

    def _persist_workspace_state(self) -> None:
        paths = self._get_workspace_state_paths()
        payloads = {
            paths["protocol"]: self._evaluation_protocol(),
            paths["performance_records"]: self.performance_records,
            paths["algorithm_paths"]: self.algorithm_paths,
            paths["evaluation_details"]: self.evaluation_details,
        }
        for path, payload in payloads.items():
            try:
                temp_path = path + ".tmp"
                with open(temp_path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                os.replace(temp_path, path)
            except Exception as exc:
                logger.warning("Workspace state persist skipped | path=%s | error=%s", path, exc)

    def get_algorithm_path(self, algorithm_name: str) -> Optional[List[int]]:
        if algorithm_name in self.algorithm_paths and self.algorithm_paths[algorithm_name]:
            return list(self.algorithm_paths[algorithm_name])
        return self._get_path_from_other_sources(algorithm_name)

    def _get_path_from_other_sources(self, algorithm_name: str) -> Optional[List[int]]:
        try:
            details = self.evaluation_details.get(algorithm_name, {})
            best_path = details.get("best_path") if isinstance(details, dict) else None
            if best_path:
                return list(best_path)

            profile = self.library.get_algorithm_profile(algorithm_name)
            history = profile.get("evaluation_history", []) if isinstance(profile, dict) else []
            for record in reversed(history):
                candidate = record.get("best_path")
                if candidate:
                    return list(candidate)

            path_file = os.path.join("library_paths", f"{algorithm_name}_path.npy")
            if os.path.exists(path_file):
                return np.load(path_file, allow_pickle=True).tolist()
        except Exception as exc:
            logger.debug("Algorithm-path lookup failed | algorithm=%s | error=%s", algorithm_name, exc)
        return None

    def check_library_integrity(self) -> Dict:
        try:
            algorithm_names = self.library.get_algorithm_names()
            profiles = self.library.load_algorithm_profile()
            issues: List[str] = []
            auto_fixed_count = 0

            for algorithm_name in algorithm_names:
                if not self.library.algorithm_exists(algorithm_name):
                    issues.append(f"missing_algorithm_file:{algorithm_name}")

            for stale_name in list(self.performance_records.keys()):
                if stale_name not in algorithm_names:
                    del self.performance_records[stale_name]
                    auto_fixed_count += 1

            for algorithm_name in algorithm_names:
                if algorithm_name not in profiles:
                    issues.append(f"missing_profile:{algorithm_name}")

            return {
                "is_healthy": not issues,
                "issues_found": issues,
                "algorithms_with_issues": len(issues),
                "auto_fixed_count": auto_fixed_count,
                "total_algorithms": len(algorithm_names),
            }
        except Exception as exc:
            logger.error("Library integrity check failed | error=%s", exc)
            return {
                "is_healthy": False,
                "issues_found": [f"integrity_check_failed:{exc}"],
                "algorithms_with_issues": 0,
                "auto_fixed_count": 0,
                "total_algorithms": 0,
            }

    def process_crossover_algorithm(
        self,
        algorithm_name: str,
        algorithm_code: str,
        performance_score: float,
        skip_validation: bool = False,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        logger.info("Crossover candidate processing | algorithm=%s | score=%.4f", algorithm_name, performance_score)
        self.last_saved_algorithm_name = None
        if not skip_validation:
            if not self._validate_algorithm_code(algorithm_code) or not self._is_valid_score(performance_score):
                return False

        algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
        existing_names = self.library.get_algorithm_names()
        max_size = int(self.config.get("max_library_size", 30) or 30)

        if len(existing_names) < max_size:
            worst_algorithm, worst_score = self._get_worst_algorithm()
            if worst_algorithm is None or performance_score < worst_score:
                return self._save_algorithm_with_profile(
                    algorithm_name,
                    algorithm_code,
                    performance_score,
                    evaluation_payload=evaluation_payload,
                )
            return False

        return self._replace_algorithm_if_better(
            algorithm_name,
            algorithm_code,
            performance_score,
            evaluation_payload=evaluation_payload,
        )

    def process_innovative_algorithm(
        self,
        algorithm_name: str,
        algorithm_code: str,
        performance_score: float,
        skip_validation: bool = False,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        logger.info("Mutation candidate processing | algorithm=%s | score=%.4f", algorithm_name, performance_score)
        self.last_saved_algorithm_name = None
        if not skip_validation:
            if not self._validate_algorithm_code(algorithm_code) or not self._is_valid_score(performance_score):
                return False

        algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
        existing_names = self.library.get_algorithm_names()
        max_size = int(self.config.get("max_library_size", 30) or 30)

        if len(existing_names) < max_size:
            return self._save_algorithm_with_profile(
                algorithm_name,
                algorithm_code,
                performance_score,
                evaluation_payload=evaluation_payload,
            )

        return self._replace_algorithm_if_better(
            algorithm_name,
            algorithm_code,
            performance_score,
            evaluation_payload=evaluation_payload,
        )

    def process_greedy_algorithm(
        self,
        algorithm_name: str,
        algorithm_code: str,
        performance_score: float,
        skip_validation: bool = False,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        logger.info("Greedy candidate processing | algorithm=%s | score=%.4f", algorithm_name, performance_score)
        self.last_saved_algorithm_name = None
        if not skip_validation:
            if not self._validate_algorithm_code(algorithm_code) or not self._is_valid_score(performance_score):
                return False

        algorithm_name = self._generate_unique_algorithm_name(algorithm_name)
        library_status = self.get_library_status()
        best_algorithm = library_status.get("best_algorithm", "None")
        best_score = library_status.get("best_score", float("inf"))

        if best_algorithm == "None" or not self._is_valid_score(best_score):
            return self._save_algorithm_with_profile(
                algorithm_name,
                algorithm_code,
                performance_score,
                evaluation_payload=evaluation_payload,
            )
        if performance_score >= best_score:
            return False
        return self._replace_active_algorithm(
            best_algorithm,
            algorithm_name,
            algorithm_code,
            best_score,
            performance_score,
            evaluation_payload=evaluation_payload,
        )

    def _save_algorithm_with_profile(
        self,
        algorithm_name: str,
        algorithm_code: str,
        performance_score: float,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        try:
            self.performance_records[algorithm_name] = float(performance_score)

            if not self.library.save_algorithm_code(algorithm_name, algorithm_code):
                self.performance_records.pop(algorithm_name, None)
                return False

            if not self._update_algorithm_profile_sync(algorithm_name, algorithm_code):
                self._rollback_algorithm_save(algorithm_name)
                return False

            if not self._verify_algorithm_integrity(algorithm_name):
                self._rollback_algorithm_save(algorithm_name)
                return False

            self._update_evaluation_state(
                algorithm_name,
                performance_score,
                evaluation_payload=evaluation_payload,
            )
            self.refresh_algorithm_profiles_cache()
            self._persist_workspace_state()
            self.last_saved_algorithm_name = algorithm_name
            return True
        except Exception as exc:
            logger.error("Algorithm persistence failed | algorithm=%s | error=%s", algorithm_name, exc)
            self._rollback_algorithm_save(algorithm_name)
            self.last_saved_algorithm_name = None
            return False

    def get_last_saved_algorithm_name(self) -> Optional[str]:
        return self.last_saved_algorithm_name

    def _replace_algorithm_if_better(
        self,
        algorithm_name: str,
        algorithm_code: str,
        performance_score: float,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        worst_algorithm, worst_score = self._get_worst_algorithm()
        if worst_algorithm is None:
            return False
        if performance_score >= worst_score:
            return False
        return self._replace_active_algorithm(
            worst_algorithm,
            algorithm_name,
            algorithm_code,
            worst_score,
            performance_score,
            evaluation_payload=evaluation_payload,
        )

    def _replace_active_algorithm(
        self,
        replaced_algorithm: str,
        new_algorithm: str,
        new_code: str,
        replaced_score: float,
        new_score: float,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not self._save_algorithm_with_profile(
            new_algorithm,
            new_code,
            new_score,
            evaluation_payload=evaluation_payload,
        ):
            return False

        if self._eliminate_algorithm(replaced_algorithm, new_algorithm, replaced_score, new_score):
            return True

        self._rollback_algorithm_save(new_algorithm)
        self.last_saved_algorithm_name = None
        return False

    def _update_evaluation_state(
        self,
        algorithm_name: str,
        performance_score: float,
        evaluation_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = evaluation_payload or {}
        best_path = payload.get("best_path") if isinstance(payload.get("best_path"), list) else []
        run_scores = payload.get("run_scores") if isinstance(payload.get("run_scores"), list) else []
        mean_score = payload.get("mean_score", performance_score)
        quality_score = payload.get("quality_score", 0.0)
        error_msg = payload.get("error_msg", "") or ""

        self.evaluation_details[algorithm_name] = {
            "best_score": float(payload.get("best_score", performance_score)),
            "mean_score": float(mean_score) if self._is_valid_score(mean_score) else float(performance_score),
            "error_msg": str(error_msg),
            "run_scores": [
                float(score)
                for score in run_scores
                if isinstance(score, (int, float)) and math.isfinite(float(score))
            ],
            "quality_score": float(quality_score) if isinstance(quality_score, (int, float)) else 0.0,
            "best_path": list(best_path),
        }

        if best_path:
            self.algorithm_paths[algorithm_name] = list(best_path)

    def _get_worst_algorithm(self) -> Tuple[Optional[str], float]:
        valid_records = {
            name: score
            for name, score in self.performance_records.items()
            if self._is_valid_score(score) and self.library.algorithm_exists(name)
        }
        if not valid_records:
            return None, float("inf")
        return max(valid_records.items(), key=lambda item: item[1])

    def _generate_unique_algorithm_name(self, base_name: str) -> str:
        cleaned_base = re.sub(r"[^0-9A-Za-z_]+", "_", str(base_name or "").strip()).strip("_").lower()
        cleaned_base = re.sub(r"_+", "_", cleaned_base)
        if cleaned_base and cleaned_base[0].isdigit():
            cleaned_base = f"algo_{cleaned_base}"
        cleaned_base = cleaned_base[:48].rstrip("_") or "generated_algorithm"

        def bounded_name(name: str) -> str:
            if len(name) <= 64:
                return name
            digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]
            return f"{name[:53]}_{digest}"

        cleaned_base = bounded_name(cleaned_base)
        existing_names = set(self.library.get_algorithm_names())
        if cleaned_base not in existing_names:
            return cleaned_base
        timestamp_suffix = datetime.now().strftime("%m%d%H%M")
        candidate = bounded_name(f"{cleaned_base}_{timestamp_suffix}")
        if candidate not in existing_names:
            return candidate
        counter = 1
        while counter <= 1000:
            candidate = bounded_name(f"{cleaned_base}_{counter}")
            if candidate not in existing_names:
                return candidate
            counter += 1
        raise ValueError(f"Failed to create unique algorithm name | base_name={base_name}")

    def _validate_algorithm_code(self, code: str) -> bool:
        try:
            function_valid, function_reason = self.evaluator._check_solver_function(code)
            if not function_valid:
                logger.info("Algorithm code validation failed | reason=%s", function_reason)
                return False

            syntax_valid, syntax_reason = self.evaluator._check_code_syntax(code)
            if not syntax_valid:
                logger.info("Algorithm code validation failed | reason=%s", syntax_reason)
                return False

            safety_valid, safety_reason = self.evaluator._check_code_safety(code)
            if not safety_valid:
                logger.info("Algorithm code validation failed | reason=%s", safety_reason)
                return False

            return True
        except Exception as exc:
            logger.warning("Algorithm code validation failed | error=%s", exc)
            return False

    def sync_performance_records(self) -> Dict[str, Any]:
        try:
            algorithm_names = self.library.get_algorithm_names()
            removed_count = 0
            synced_count = 0

            for algorithm_name in list(self.performance_records.keys()):
                if algorithm_name not in algorithm_names:
                    del self.performance_records[algorithm_name]
                    removed_count += 1

            evaluation_runs = int(self.config.get("evaluation_runs", 10) or 10)
            initial_names = set(self.config.get("initial_algorithm_names", ()))
            for algorithm_name in algorithm_names:
                if algorithm_name in initial_names:
                    continue
                if algorithm_name in self.performance_records and self._is_valid_score(self.performance_records[algorithm_name]):
                    continue
                code = self.library.get_algorithm_code(algorithm_name)
                if not code:
                    continue
                try:
                    best_score, mean_score, error_msg, run_scores, best_path, quality_score = self.evaluator.evaluate(
                        code,
                        num_runs=evaluation_runs,
                    )
                    self.evaluation_details[algorithm_name] = {
                        "best_score": float(best_score),
                        "mean_score": float(mean_score),
                        "error_msg": error_msg or "",
                        "run_scores": [float(score) for score in run_scores],
                        "quality_score": float(quality_score),
                        "best_path": list(best_path or []),
                    }
                    if best_path:
                        self.algorithm_paths[algorithm_name] = list(best_path)
                    if self._is_valid_score(best_score):
                        self.performance_records[algorithm_name] = float(best_score)
                        synced_count += 1
                except Exception as exc:
                    logger.warning("Performance sync evaluation failed | algorithm=%s | error=%s", algorithm_name, exc)

            self._persist_workspace_state()
            return {
                "is_synced": True,
                "synced_count": synced_count,
                "removed_count": removed_count,
                "total_algorithms": len(algorithm_names),
                "message": f"sync_complete:+{synced_count}/-{removed_count}",
            }
        except Exception as exc:
            logger.error("Performance-record sync failed | error=%s", exc)
            return {
                "is_synced": False,
                "synced_count": 0,
                "removed_count": 0,
                "total_algorithms": 0,
                "message": f"sync_failed:{exc}",
            }

    def _update_algorithm_profile_sync(self, algorithm_name: str, code: str) -> bool:
        max_retries = int(self.config.get("max_retries", 1) or 1)
        for attempt in range(max_retries):
            try:
                from algorithm_library.profile_generator import AlgorithmProfileGenerator

                profile_generator = AlgorithmProfileGenerator(
                    self.profile_llm_client,
                    library_path=self.library.library_path,
                )
                if profile_generator.update_algorithm_profile(algorithm_name, code):
                    return True
            except Exception as exc:
                logger.error(
                    "Profile update failed | algorithm=%s | attempt=%s | error=%s",
                    algorithm_name,
                    attempt + 1,
                    exc,
                )
        return False

    def _verify_algorithm_integrity(self, algorithm_name: str) -> bool:
        checks = [
            self.library.algorithm_exists(algorithm_name),
            algorithm_name in self.library.get_algorithm_names(),
            algorithm_name in self.performance_records,
            algorithm_name in self.library.load_algorithm_profile(),
        ]
        return all(checks)

    def _rollback_algorithm_save(self, algorithm_name: str) -> None:
        try:
            if self.library.algorithm_exists(algorithm_name):
                path = self.library._get_algorithm_file_path(algorithm_name)
                if os.path.exists(path):
                    os.remove(path)
            self.library.remove_algorithm_name(algorithm_name)
            profiles = self.library.load_algorithm_profile()
            if algorithm_name in profiles:
                del profiles[algorithm_name]
                self.library.save_algorithm_profile(profiles)
            self.performance_records.pop(algorithm_name, None)
            self.evaluation_details.pop(algorithm_name, None)
            self.algorithm_paths.pop(algorithm_name, None)
            self._persist_workspace_state()
        except Exception as exc:
            logger.error("Algorithm rollback failed | algorithm=%s | error=%s", algorithm_name, exc)

    def _eliminate_algorithm(
        self,
        eliminated_algo: str,
        new_algo: str,
        eliminated_score: float,
        new_score: float,
    ) -> bool:
        logger.info(
            "Algorithm elimination started | eliminated=%s | replacement=%s | old=%.4f | new=%.4f",
            eliminated_algo,
            new_algo,
            eliminated_score,
            new_score,
        )
        try:
            if not self._pre_validate_elimination(eliminated_algo):
                return False

            eliminated_code = self.library.get_algorithm_code(eliminated_algo)
            if not eliminated_code:
                return False
            eliminated_profile = self.library.load_algorithm_profile().get(eliminated_algo, {})
            elimination_reason = self._generate_detailed_elimination_reason(
                eliminated_algo,
                new_algo,
                eliminated_score,
                new_score,
            )
            if not self.library.save_to_eliminated(
                eliminated_algo,
                eliminated_code,
                eliminated_profile,
                elimination_reason,
                eliminated_score,
                new_algo,
            ):
                return False
            if not self._verify_elimination_integrity(eliminated_algo):
                self._rollback_elimination(eliminated_algo)
                return False
            if not self.library.delete_algorithm(eliminated_algo):
                self._rollback_elimination(eliminated_algo)
                return False
            if not self._verify_main_library_removal(eliminated_algo):
                self._rollback_elimination(eliminated_algo)
                return False

            self._cleanup_algorithm_data(eliminated_algo)
            self.sync_performance_records()
            self.refresh_algorithm_profiles_cache()
            self._persist_workspace_state()
            return True
        except Exception as exc:
            logger.error("Algorithm elimination failed | algorithm=%s | error=%s", eliminated_algo, exc)
            self._rollback_elimination(eliminated_algo)
            return False

    def _pre_validate_elimination(self, algorithm_name: str) -> bool:
        checks = [
            self.library.algorithm_exists(algorithm_name),
            algorithm_name in self.library.get_algorithm_names(),
            algorithm_name in self.performance_records,
            algorithm_name in self.library.load_algorithm_profile(),
        ]
        return all(checks)

    def _verify_elimination_integrity(self, algorithm_name: str) -> bool:
        checks = [
            algorithm_name in self.library.get_eliminated_names(),
            os.path.exists(self.library._get_eliminated_file_path(algorithm_name)),
            algorithm_name in self.library.load_eliminated_profiles(),
        ]
        return all(checks)

    def _verify_main_library_removal(self, algorithm_name: str) -> bool:
        checks = [
            not self.library.algorithm_exists(algorithm_name),
            algorithm_name not in self.library.get_algorithm_names(),
            algorithm_name not in self.library.load_algorithm_profile(),
        ]
        return all(checks)

    def _generate_detailed_elimination_reason(
        self,
        eliminated_algorithm: str,
        new_algorithm: str,
        old_performance: float,
        new_performance: float,
    ) -> str:
        improvement_ratio = self._calculate_improvement_ratio(new_performance, old_performance)
        old_profile = self.library.load_algorithm_profile().get(eliminated_algorithm, {})
        old_type = old_profile.get("algorithm_type", "unknown")
        old_characteristics = old_profile.get("characteristics", [])
        return (
            f"timestamp={self._get_timestamp()} | "
            f"eliminated={eliminated_algorithm} | "
            f"eliminated_type={old_type} | "
            f"replacement={new_algorithm} | "
            f"old_score={old_performance:.4f} | "
            f"new_score={new_performance:.4f} | "
            f"improvement_ratio={improvement_ratio:.4%} | "
            f"eliminated_characteristics={old_characteristics}"
        )

    def _rollback_elimination(self, algorithm_name: str) -> None:
        try:
            eliminated_names = self.library.get_eliminated_names()
            eliminated_profiles = self.library.load_eliminated_profiles()
            eliminated_path = self.library._get_eliminated_file_path(algorithm_name)
            archived_profile = eliminated_profiles.get(algorithm_name, {})

            if not self.library.algorithm_exists(algorithm_name):
                if not os.path.isfile(eliminated_path):
                    raise FileNotFoundError(
                        f"Cannot restore algorithm after failed elimination | algorithm={algorithm_name}"
                    )
                with open(eliminated_path, "r", encoding="utf-8") as handle:
                    archived_code = handle.read()
                if not self.library.save_algorithm_code(algorithm_name, archived_code):
                    raise RuntimeError(f"Failed to restore algorithm code | algorithm={algorithm_name}")

            if algorithm_name not in self.library.get_algorithm_names():
                self.library.add_algorithm_name(algorithm_name)

            if algorithm_name not in self.library.load_algorithm_profile():
                if not isinstance(archived_profile, dict):
                    raise RuntimeError(f"Archived algorithm profile is unavailable | algorithm={algorithm_name}")
                metadata_fields = {
                    "code",
                    "original_name",
                    "replaced_by",
                    "old_performance",
                    "elimination_reason",
                    "elimination_timestamp",
                }
                original_profile = {
                    key: value for key, value in archived_profile.items() if key not in metadata_fields
                }
                if not self.library.update_algorithm_profile(algorithm_name, original_profile):
                    raise RuntimeError(f"Failed to restore algorithm profile | algorithm={algorithm_name}")

            if algorithm_name not in self.performance_records:
                old_performance = archived_profile.get("old_performance")
                if self._is_valid_score(old_performance):
                    self.performance_records[algorithm_name] = float(old_performance)

            if algorithm_name in eliminated_names:
                eliminated_names.remove(algorithm_name)
                self.library._save_eliminated_names(eliminated_names)
            if algorithm_name in eliminated_profiles:
                del eliminated_profiles[algorithm_name]
                self.library.save_eliminated_profiles(eliminated_profiles)
            if os.path.exists(eliminated_path):
                os.remove(eliminated_path)
            self._persist_workspace_state()
        except Exception as exc:
            logger.error("Elimination rollback failed | algorithm=%s | error=%s", algorithm_name, exc)

    def _is_valid_score(self, score: float) -> bool:
        return (
            isinstance(score, (int, float))
            and math.isfinite(float(score))
            and score > 0
        )

    def _calculate_improvement_ratio(self, new_score: float, old_score: float) -> float:
        if old_score <= 0:
            return 1.0
        return (old_score - new_score) / old_score

    def _cleanup_algorithm_data(self, algorithm_name: str) -> None:
        self.performance_records.pop(algorithm_name, None)
        self.evaluation_details.pop(algorithm_name, None)
        self.algorithm_paths.pop(algorithm_name, None)
        self._persist_workspace_state()

    def _get_timestamp(self) -> str:
        return datetime.now().strftime("%Y%m%d%H%M%S")

    def get_library_status(self) -> Dict:
        algorithm_names = self.library.get_algorithm_names()
        profiles = self.library.load_algorithm_profile()
        valid_performance = {
            name: score
            for name, score in self.performance_records.items()
            if self._is_valid_score(score) and name in algorithm_names
        }
        ranking = sorted(valid_performance.items(), key=lambda item: item[1])
        best_algorithm, best_score = ranking[0] if ranking else ("None", float("inf"))
        worst_algorithm, worst_score = ranking[-1] if ranking else ("None", float("inf"))
        return {
            "total_algorithms": len(algorithm_names),
            "valid_algorithms_count": len(valid_performance),
            "valid_performance_records": len(valid_performance),
            "best_algorithm": best_algorithm,
            "best_score": best_score,
            "worst_algorithm": worst_algorithm,
            "worst_score": worst_score,
            "profiles_coverage": f"{len(profiles)}/{len(algorithm_names)}",
            "coverage_rate": len(profiles) / len(algorithm_names) if algorithm_names else 0.0,
            "status": "healthy" if algorithm_names else "empty",
        }

    def refresh_algorithm_profiles_cache(self) -> bool:
        try:
            self.algorithm_profiles = self.library.load_algorithm_profile()
            logger.info(
                "Algorithm profile cache refreshed | profiles=%s | algorithms=%s",
                len(self.algorithm_profiles),
                len(self.library.get_algorithm_names()),
            )
            return True
        except Exception as exc:
            logger.error("Algorithm profile cache refresh failed | error=%s", exc)
            return False
