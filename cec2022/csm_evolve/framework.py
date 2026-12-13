from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import shutil
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from csm_evolve.paths import REFERENCE_DIR
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu

from csm_evolve.code_validation import CandidateSource, parse_candidate_response, sanitize_name, validate_candidate_code
from csm_evolve.benchmark import cec2022_checkpoints, cec2022_run_seeds
from csm_evolve.evaluation import EvaluationService, cec2022_terminal_error
from csm_evolve.library import CSMLibrary
from csm_evolve.llm import LLMClient, parse_json_object
from csm_evolve.prompts import (
    PROFILE_ARRAY_FIELDS,
    PROFILE_FIELDS,
    crossover_parent_prompt,
    crossover_strategy_prompt,
    diagnosis_prompt,
    generation_prompt,
    mutation_strategy_prompt,
    problem_description_for_prompt,
    profile_prompt,
)
from csm_evolve.scoring import normalized_selection_probabilities


logger = logging.getLogger(__name__)


class PhaseInformationError(RuntimeError):
    """A phase-0/phase-1 contract failed after its regeneration attempts."""


class CSMEvolve:
    PATH_ORDER = ("crossover", "mutation", "greedy")
    CANDIDATE_SMOKE_FE_BUDGET = 64
    CANDIDATE_SMOKE_TIMEOUT_SECONDS = 30
    PHASE0_REGENERATION_ATTEMPTS = 3
    PHASE1_REGENERATION_ATTEMPTS = 3
    PHASE2_EVALUATION_REGENERATION_ATTEMPTS = 2
    GENERATION_RETRY_ATTEMPTS = 3

    def __init__(
        self,
        config: dict[str, Any],
        run_dir: str | Path,
        *,
        initial_evaluation_dir: str | Path | None = None,
        resume: bool = False,
    ):
        self.config = config
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.framework_config = config["framework"]
        self.final_config = config["final_evaluation"]
        self.initial_evaluation_dir = (
            Path(initial_evaluation_dir).resolve() if initial_evaluation_dir else None
        )
        self.resume_requested = bool(resume)
        self.prompt_problem = problem_description_for_prompt(config["problem"])
        self.prompt_problem["screening_protocol"] = {
            "runs_per_algorithm": int(self.framework_config["candidate_runs"]),
            "max_objective_evaluations_per_run": int(self.framework_config["candidate_fe_budget"]),
            "per_run_timeout_seconds": int(self.framework_config["run_timeout_seconds"]),
            "termination": "The evaluator may stop at the FE ceiling or its configured target-tolerance condition; the target value is hidden from the candidate.",
            "fe_term": "record the actual function-evaluation count at termination",
            "score": "mean CEC-recorded terminal error; mean FEterm breaks ties during internal screening",
            "raw_diagnostic_error": "unrounded F(best)-F* is retained only for diagnostics",
            "standard_deviation": "reported as variability; not combined into the score",
        }
        self.initial_dir = Path(__file__).resolve().parent.parent / "algorithm_library" / "initial"
        self.library = CSMLibrary(self.run_dir / "algorithm_library", self.framework_config["library_capacity"])
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.evaluator = EvaluationService(
            self.framework_config["run_timeout_seconds"],
            global_optimum=float(config["problem"]["global_optimum"]),
            error_tolerance=float(config["problem"].get("error_tolerance", 1e-8)),
            function_id=int(config["problem"]["function_id"]),
        )
        self.llm = LLMClient(config["llm"], function_id=int(config["problem"]["function_id"]))
        self.llm.configure_logging(self.run_dir / "llm_logs")
        self.search_seeds = [
            int(self.framework_config["seed_start"]) + i
            for i in range(int(self.framework_config["candidate_runs"]))
        ]
        self.candidate_fe = int(self.framework_config["candidate_fe_budget"])
        self.history: list[dict[str, Any]] = []
        self.run_dir.joinpath("candidate_records").mkdir(exist_ok=True)
        self.completed_generation = 0
        self.state_signature = self._state_signature()

    @staticmethod
    def _validate_prompt_structure(payload: Any, schema: dict[str, Any]) -> bool:
        if not isinstance(payload, dict) or not payload:
            return False
        for key, expected in schema.items():
            if key not in payload:
                return False
            value = payload[key]
            if isinstance(expected, dict):
                if not CSMEvolve._validate_prompt_structure(value, expected):
                    return False
                continue
            expected_types = expected if isinstance(expected, tuple) else (expected,)
            if not isinstance(value, expected_types):
                return False
            if isinstance(value, str) and not value.strip():
                return False
            if isinstance(value, list) and (
                not value or not all(isinstance(item, str) and item.strip() for item in value)
            ):
                return False
            if isinstance(value, dict) and not value:
                return False
        return True

    @classmethod
    def _validate_diagnosis(cls, diagnosis: Any) -> bool:
        return cls._validate_prompt_structure(diagnosis, {
            "crossover": {"direction": str, "evidence": str, "risk": str},
            "mutation": {"opportunity": str, "evidence": str, "risk": str},
            "greedy": {"target_hypothesis": str, "evidence": str, "risk": str},
        })

    @classmethod
    def _crossover_strategy_validation_error(
        cls, strategy: Any, primary: str, complementary: str
    ) -> str:
        if not cls._validate_prompt_structure(strategy, {
            "source_algorithms": {
                "primary": str,
                "adapted": list,
                "selection_reason": str,
            },
            "strategy_name": str,
            "primary_backbone": str,
            "transferred_component": str,
            "integration": (str, dict),
            "execution_flow": list,
            "parameters": dict,
            "bounds_and_fe_handling": str,
            "fallback_rule": str,
            "runtime_risk": str,
        }):
            return "missing or invalid crossover strategy fields"
        sources = strategy["source_algorithms"]
        strategy["strategy_name"] = sanitize_name(strategy["strategy_name"])
        if sources["primary"] != primary:
            return "source_algorithms.primary does not match the selected primary"
        if sources["adapted"] != [complementary]:
            return "source_algorithms.adapted must contain exactly the selected complementary algorithm"
        if not bool(sources["selection_reason"].strip()):
            return "source_algorithms.selection_reason is empty"
        return "valid"

    @classmethod
    def _validate_mutation_strategy(cls, strategy: Any) -> bool:
        return cls._mutation_strategy_validation_error(strategy) == "valid"

    @classmethod
    def _mutation_strategy_validation_error(cls, strategy: Any) -> str:
        required = {
            "innovation_name": str,
            "diagnostic_basis": str,
            "core_mechanism": str,
            "main_state": dict,
            "operator_flow": list,
            "parameters": dict,
            "bounds_and_fe_handling": str,
            "fallback_rule": str,
            "runtime_contract": str,
        }
        if not isinstance(strategy, dict) or not strategy:
            return "response is not a non-empty JSON object"

        def check(value: Any, schema: Any, path: str) -> str | None:
            if isinstance(schema, dict):
                if not isinstance(value, dict):
                    return f"{path} must be an object"
                for key, child_schema in schema.items():
                    if key not in value:
                        return f"missing field {path}.{key}"
                    error = check(value[key], child_schema, f"{path}.{key}")
                    if error:
                        return error
                return None
            expected_types = schema if isinstance(schema, tuple) else (schema,)
            if not isinstance(value, expected_types):
                return f"{path} has type {type(value).__name__}, expected {', '.join(t.__name__ for t in expected_types)}"
            if isinstance(value, str) and not value.strip():
                return f"{path} must not be empty"
            if isinstance(value, list):
                if not value:
                    return f"{path} must not be empty"
                if not all(isinstance(item, str) and item.strip() for item in value):
                    return f"{path} must contain non-empty strings"
            if isinstance(value, dict) and not value:
                return f"{path} must not be empty"
            return None

        return check(strategy, required, "strategy") or "valid"

    def run(
        self,
        *,
        max_generations: int | None = None,
        final_evaluation: bool = False,
    ) -> Path:
        if final_evaluation:
            if not self.resume_requested:
                raise ValueError("Final evaluation requires resuming a completed CSM run.")
            self._load_completed_run_for_final_evaluation()
            if self.completed_generation != int(self.framework_config["iterations"]):
                raise RuntimeError("Final comparison is available only after all configured CSM generations.")
            if len(self.history) != self.completed_generation or any(
                record.get("status") == "skipped" for record in self.history
            ):
                raise RuntimeError("Final comparison requires a complete result for every generation.")
            if (self.run_dir / "final_evaluation" / "final_selection.json").exists():
                raise FileExistsError("Final evaluation already exists; refusing to overwrite its 30-run results.")
            self._run_final_benchmark()
            self._update_run_status("final_evaluation_complete")
            return self.run_dir

        if max_generations is not None and int(max_generations) < 1:
            raise ValueError("max_generations must be positive when supplied.")
        if self.resume_requested:
            try:
                self._restore_latest_checkpoint()
            except FileNotFoundError:
                self._restart_incomplete_initialization()
            self._update_run_status("running")
        else:
            if (self.run_dir / "run_manifest.json").exists():
                raise RuntimeError("Run directory already has a manifest; use --resume to continue it.")
            if self.initial_evaluation_dir is None:
                raise ValueError("A validated 10-run initial-evaluation directory is required for a new CSM run.")
            self._write_manifest()
            try:
                self._initialize_library()
                self.history = []
                self._write_json(self.run_dir / "framework_history.json", self.history)
                self._save_checkpoint(0)
            except BaseException:
                self._update_run_status("initialization_incomplete")
                raise

        total_generations = int(self.framework_config["iterations"])
        final_generation = total_generations
        if max_generations is not None:
            final_generation = min(total_generations, self.completed_generation + int(max_generations))
        for generation in range(self.completed_generation + 1, final_generation + 1):
            logger.info("CSM iteration %s/%s", generation, self.framework_config["iterations"])
            phase_retry = 0
            while True:
                try:
                    record = self._run_iteration(generation)
                    self.history.append(record)
                    self._write_json(self.run_dir / "framework_history.json", self.history)
                    self._save_checkpoint(generation)
                    self.completed_generation = generation
                    self._update_run_status("running")
                    break
                except KeyboardInterrupt:
                    self._restore_latest_checkpoint()
                    self._update_run_status("paused_after_interrupt")
                    logger.warning("Interrupted generation was rolled back; resume starts at generation %s.", self.completed_generation + 1)
                    return self.run_dir
                except PhaseInformationError as exc:
                    self._restore_latest_checkpoint()
                    phase_retry += 1
                    if phase_retry >= self.GENERATION_RETRY_ATTEMPTS:
                        self._update_run_status("paused_after_retries", extra={"retry_generation": generation})
                        raise
                    delay = min(60, 5 * (2 ** min(phase_retry - 1, 4)))
                    self._update_run_status("retrying_phase", extra={"retry_generation": generation})
                    logger.warning(
                        "Generation %s phase information was invalid; retrying in %ss (attempt %s).",
                        generation,
                        delay,
                        phase_retry,
                    )
                    time.sleep(delay)
                except Exception as exc:
                    self._restore_latest_checkpoint()
                    phase_retry += 1
                    if phase_retry >= self.GENERATION_RETRY_ATTEMPTS:
                        self._update_run_status("paused_after_retries", extra={"retry_generation": generation})
                        raise
                    delay = min(60, 5 * (2 ** min(phase_retry - 1, 4)))
                    self._update_run_status("retrying_generation", extra={"retry_generation": generation})
                    logger.warning(
                        "Generation %s failed after rollback; retrying in %ss (attempt %s) | error=%s",
                        generation, delay, phase_retry, type(exc).__name__,
                    )
                    time.sleep(delay)
        status = "search_complete" if self.completed_generation >= total_generations else "paused_at_generation_limit"
        self._update_run_status(status)
        return self.run_dir

    def generate_initial_profiles(self) -> Path:
        """Build the isolated initial library and stop before generation 1."""
        if (self.run_dir / "run_manifest.json").exists():
            raise RuntimeError("Profile-only run directory already has a manifest; use a new directory.")
        if self.initial_evaluation_dir is None:
            raise ValueError("A validated initial-evaluation directory is required.")
        self._write_manifest()
        try:
            self._initialize_library()
            self.history = []
            self._write_json(self.run_dir / "framework_history.json", self.history)
            self._save_checkpoint(0)
            self._update_run_status("profiles_complete")
        except BaseException:
            self._update_run_status("profile_initialization_incomplete")
            raise
        return self.run_dir

    def _load_completed_run_for_final_evaluation(self) -> None:
        """Load an already completed search without changing its search state.

        Final baselines are deliberately independent of the initial CSM pool,
        so changing the final-comparison set must not invalidate a completed
        search or trigger another 30-generation run.
        """
        manifest_path = self.run_dir / "run_manifest.json"
        checkpoint_path = self.checkpoints_dir / "latest_checkpoint.zip"
        history_path = self.run_dir / "framework_history.json"
        if not manifest_path.is_file() or not checkpoint_path.is_file() or not history_path.is_file():
            raise FileNotFoundError("A completed CSM manifest, checkpoint, and history are required for final evaluation.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        completed = int(manifest.get("last_completed_generation", 0))
        with zipfile.ZipFile(checkpoint_path, "r") as archive:
            checkpoint = json.loads(archive.read("checkpoint.json").decode("utf-8"))
        checkpoint_generation = int(checkpoint.get("complete_generation", -1))
        if completed != checkpoint_generation:
            raise RuntimeError("The manifest and rolling checkpoint do not describe the same completed generation.")
        self.completed_generation = completed
        self.history = json.loads(history_path.read_text(encoding="utf-8"))
        if not self.library.names():
            raise RuntimeError("The completed CSM algorithm library is empty.")

    def _initialize_library(self) -> None:
        names = self.config["initial_algorithm_names"]
        if len(names) < 2:
            raise ValueError("The CSM initial library requires at least two algorithms.")
        existing_names = set(self.library.names())
        if not existing_names.issubset(set(names)):
            raise RuntimeError("Run directory contains algorithms outside the configured initial library.")
        cache_manifest, cache_manifest_hash = self._read_initial_evaluation_manifest()
        if cache_manifest.get("initial_algorithm_names") != names:
            raise ValueError("Initial-evaluation cache algorithm order does not match the configured 15 algorithms.")
        function_id = int(self.config["problem"]["function_id"])
        if function_id not in cache_manifest.get("function_ids", []):
            raise ValueError(f"Initial-evaluation cache does not contain F{function_id}.")
        protocol = cache_manifest.get("protocol", {})
        expected_seeds = self.search_seeds
        if (
            protocol.get("runs_per_algorithm") != len(expected_seeds)
            or protocol.get("fe_budget_per_run") != self.candidate_fe
            or protocol.get("seeds") != expected_seeds
        ):
            raise ValueError("Initial-evaluation cache does not match the 10-run, 200,000-FE search protocol.")
        function_dir = self.initial_evaluation_dir / f"F{function_id:02d}_{self.config['problem']['function_name'].replace(' ', '_')}"
        cached_profiles = self._read_initial_profile_cache(function_id)
        logger.info("Loading the initial library: %s algorithms", len(names))
        for name in names:
            source_path = self.initial_dir / f"{name}.py"
            if not source_path.is_file():
                raise FileNotFoundError(f"Initial algorithm source is missing: {source_path}")
            code = source_path.read_text(encoding="utf-8")
            valid, reason = validate_candidate_code(code)
            if not valid:
                raise ValueError(f"Invalid initial algorithm {name}: {reason}")
            source_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
            evaluation_path = function_dir / "per_algorithm" / name / "evaluation.json"
            payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
            evaluation = payload.get("evaluation", {})
            if payload.get("source_sha256") != source_hash:
                raise ValueError(f"Initial-evaluation source hash no longer matches {name}.")
            run_results = evaluation.get("run_results", [])
            actual_seeds = [item.get("seed") for item in run_results]
            if (
                evaluation.get("requested_runs") != len(expected_seeds)
                or evaluation.get("valid_runs") != len(expected_seeds)
                or evaluation.get("fe_budget") != self.candidate_fe
                or len(run_results) != len(expected_seeds)
                or len(set(actual_seeds)) != len(expected_seeds)
                or any(item.get("status") not in {"ok", "target_reached"} for item in run_results)
                or evaluation.get("mean_error") is None
            ):
                raise ValueError(f"Initial-evaluation record is incomplete or uses a different protocol: {name}.")
            if name in existing_names:
                profile = self.library.profiles().get(name)
                performance = self.library.scores().get(name, {})
                if self.library.code(name) != code:
                    raise ValueError(f"Interrupted initialization contains changed source code for {name}.")
                self._validate_profile(profile, name)
                if (
                    profile.get("algorithm_name") != name
                    or performance.get("requested_runs") != len(expected_seeds)
                    or performance.get("valid_runs") != len(expected_seeds)
                    or performance.get("fe_budget") != self.candidate_fe
                    or not np.isclose(
                        float(performance.get("search_score", math.nan)),
                        float(evaluation["mean_error"]), rtol=1e-12, atol=1e-15,
                    )
                ):
                    raise ValueError(f"Interrupted initialization has a mismatched evaluation record for {name}.")
                logger.info("Initial algorithm already profiled; reusing verified record | name=%s", name)
                continue
            profile = cached_profiles.get(name)
            if profile is not None:
                self._validate_profile(profile, name)
                profile = dict(profile)
                profile["algorithm_name"] = name
                logger.info("Initial algorithm description reused | name=%s", name)
            else:
                profile = self._generate_profile(name, code, evaluation)
            self.library.initialize_entry(name, code, profile, evaluation)
            logger.info(
                "Initial algorithm ready | name=%s | search_mean_error=%.12g",
                name, evaluation["mean_error"],
            )
        self._update_run_status("initial_library_ready", extra={
            "initial_evaluation_dir": str(self.initial_evaluation_dir),
            "initial_evaluation_manifest_sha256": cache_manifest_hash,
            "initial_algorithm_count": len(names),
        })

    def _read_initial_evaluation_manifest(self) -> tuple[dict[str, Any], str]:
        if self.initial_evaluation_dir is None:
            raise ValueError("Initial-evaluation directory is required.")
        manifest_path = self.initial_evaluation_dir / "initial_evaluation_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Initial-evaluation manifest not found: {manifest_path}")
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError("Initial-evaluation cache is not marked complete.")
        return manifest, hashlib.sha256(raw).hexdigest()

    def _read_initial_profile_cache(self, function_id: int) -> dict[str, dict[str, Any]]:
        profile_cache = self.initial_dir / "algorithm_profiles.json"
        if not profile_cache.is_file():
            return {}
        try:
            payload = json.loads(profile_cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Initial algorithm description cache is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Initial algorithm description cache must be a JSON object.")
        return {
            name: payload[name]
            for name in self.config["initial_algorithm_names"]
            if (
                name in payload
                and isinstance(payload[name], dict)
                and payload[name].get("problem_function_id") == int(function_id)
            )
        }

    def _restart_incomplete_initialization(self) -> None:
        manifest_path = self.run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("state_signature") != self.state_signature:
            if not self._refresh_incomplete_initialization_manifest(manifest_path, manifest):
                raise ValueError("Run configuration or source code differs from its manifest; refusing initialization restart.")
        if int(manifest.get("last_completed_generation", 0)) != 0:
            raise FileNotFoundError("No complete checkpoint exists for a run that already completed generations.")
        if self.initial_evaluation_dir is None:
            saved_path = manifest.get("initial_evaluation_dir")
            if saved_path:
                self.initial_evaluation_dir = Path(saved_path)
        if self.initial_evaluation_dir is None:
            raise FileNotFoundError("No checkpoint exists and the initial-evaluation cache path is unavailable.")
        self.library = CSMLibrary(self.run_dir / "algorithm_library", self.framework_config["library_capacity"])
        self.history = []
        self._initialize_library()
        self._write_json(self.run_dir / "framework_history.json", self.history)
        self._save_checkpoint(0)

    def _state_signature(self) -> str:
        source_hashes = {}
        for name in self.config["initial_algorithm_names"]:
            source_path = self.initial_dir / f"{name}.py"
            if source_path.is_file():
                source_hashes[name] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        module_root = Path(__file__).resolve().parent
        module_hashes = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(module_root.glob("*.py"))
        }
        benchmark_fingerprints = self._benchmark_fingerprints(
            int(self.config["problem"]["function_id"])
        )
        state = {
            "problem": self.config["problem"],
            "user_guidance": self.config.get("user_guidance_by_function", {}).get(
                str(self.config["problem"]["function_id"]), {}
            ),
            "framework": self.framework_config,
            "final_evaluation": self.final_config,
            "initial_algorithm_names": self.config["initial_algorithm_names"],
            "initial_algorithm_source_hashes": source_hashes,
            "benchmark_fingerprints": benchmark_fingerprints,
            "module_hashes": module_hashes,
        }
        canonical = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _benchmark_fingerprints(function_id: int) -> dict[str, Any]:
        benchmark_dir = REFERENCE_DIR
        data_dir = benchmark_dir / "input_data"
        filenames = [
            f"M_{function_id}_D10.txt", f"shift_data_{function_id}.txt", "Rand_Seeds.txt"
        ]
        if 6 <= function_id <= 8:
            filenames.append(f"shuffle_data_{function_id}_D10.txt")
        return {
            "cec2022_reference_sha256": hashlib.sha256(
                (benchmark_dir / "CEC2022.py").read_bytes()
            ).hexdigest(),
            "benchmark_data_sha256": {
                filename: hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()
                for filename in filenames
            },
        }

    def _save_checkpoint(self, complete_generation: int) -> None:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        target = self.checkpoints_dir / "latest_checkpoint.zip"
        temp = self.checkpoints_dir / f".latest_checkpoint.{uuid.uuid4().hex}.tmp"
        library_hashes = {
            path.relative_to(self.library.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(self.library.root.rglob("*")) if path.is_file()
        }
        try:
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(self.library.root.rglob("*")):
                    if path.is_file():
                        member = f"algorithm_library/{path.relative_to(self.library.root).as_posix()}"
                        archive.write(path, member)
                archive.writestr(
                    "framework_history.json",
                    json.dumps(self.history, ensure_ascii=False, indent=2, allow_nan=False),
                )
                archive.writestr("checkpoint.json", json.dumps({
                    "complete_generation": complete_generation,
                    "state_signature": self.state_signature,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "active_algorithms": self.library.names(),
                    "history_records": len(self.history),
                    "library_sha256": library_hashes,
                }, ensure_ascii=False, indent=2, allow_nan=False))
            os.replace(temp, target)
        except BaseException:
            if temp.exists():
                temp.unlink()
            raise
        self.completed_generation = complete_generation

    def _restore_latest_checkpoint(self) -> None:
        manifest_path = self.run_dir / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Cannot resume without run manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_signature_matches = manifest.get("state_signature") == self.state_signature
        if not manifest_signature_matches and not self._compatible_persisted_run(manifest):
            if not self._refresh_incomplete_initialization_manifest(manifest_path, manifest):
                raise ValueError("Run configuration or source code differs from its checkpoint; refusing an unsafe resume.")

        checkpoint_path = self.checkpoints_dir / "latest_checkpoint.zip"
        if not checkpoint_path.is_file():
            raise FileNotFoundError("No complete generation checkpoint is available to resume.")
        restore_dir = self.run_dir / f".checkpoint_restore_{uuid.uuid4().hex}"
        restore_dir.mkdir()
        try:
            with zipfile.ZipFile(checkpoint_path, "r") as archive:
                members = archive.namelist()
                if any(Path(member).is_absolute() or ".." in Path(member).parts for member in members):
                    raise ValueError("Checkpoint contains an unsafe path.")
                checkpoint = json.loads(archive.read("checkpoint.json").decode("utf-8"))
                checkpoint_signature_matches = checkpoint.get("state_signature") == self.state_signature
                if not checkpoint_signature_matches and not self._compatible_persisted_run(manifest):
                    raise ValueError("Checkpoint signature mismatch; refusing an unsafe resume.")
                history = json.loads(archive.read("framework_history.json").decode("utf-8"))
                generation = int(checkpoint["complete_generation"])
                active_dir = restore_dir / "algorithm_library"
                archive.extractall(restore_dir)
                if not active_dir.is_dir():
                    raise ValueError("Checkpoint does not contain the active algorithm library.")
                restored_hashes = {
                    path.relative_to(active_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(active_dir.rglob("*")) if path.is_file()
                }
                if restored_hashes != checkpoint.get("library_sha256"):
                    raise ValueError("Checkpoint algorithm-library hashes do not match its contents.")
                if (
                    not 0 <= generation <= int(self.framework_config["iterations"])
                    or len(history) != generation
                    or checkpoint.get("history_records") != generation
                    or [record.get("generation") for record in history] != list(range(1, generation + 1))
                ):
                    raise ValueError("Checkpoint history does not describe consecutive completed generations.")

            active_hashes = {
                path.relative_to(self.library.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(self.library.root.rglob("*")) if path.is_file()
            } if self.library.root.is_dir() else {}
            if active_hashes != checkpoint.get("library_sha256"):
                if self.library.root.exists():
                    shutil.rmtree(self.library.root)
                shutil.move(str(active_dir), str(self.library.root))
            self.library = CSMLibrary(self.library.root, self.framework_config["library_capacity"])
            self.history = history
            self.completed_generation = generation
            self._write_json(self.run_dir / "framework_history.json", history)
            if not manifest_signature_matches:
                manifest["state_signature"] = self.state_signature
                self._write_json(manifest_path, manifest)
        finally:
            if restore_dir.exists():
                shutil.rmtree(restore_dir)

    def _compatible_persisted_run(self, manifest: dict[str, Any]) -> bool:
        """Allow a checked-in framework repair to resume an otherwise identical run."""
        if manifest.get("config") != self._public_config():
            return False
        saved_cache = manifest.get("initial_evaluation_dir")
        if not saved_cache or self.initial_evaluation_dir is None:
            return False
        if Path(saved_cache).resolve() != self.initial_evaluation_dir.resolve():
            return False
        expected_benchmark = self._benchmark_fingerprints(int(self.config["problem"]["function_id"]))
        if (
            manifest.get("cec2022_reference_sha256") != expected_benchmark["cec2022_reference_sha256"]
            or manifest.get("benchmark_data_sha256") != expected_benchmark["benchmark_data_sha256"]
        ):
            return False
        saved_cache_hash = manifest.get("initial_evaluation_manifest_sha256")
        if not saved_cache_hash:
            return False
        try:
            _, current_cache_hash = self._read_initial_evaluation_manifest()
        except (OSError, ValueError, json.JSONDecodeError):
            return False
        return saved_cache_hash == current_cache_hash

    def _can_refresh_incomplete_initialization(self, manifest: dict[str, Any]) -> bool:
        if manifest.get("status") not in {"created", "initialization_incomplete"} or int(manifest.get("last_completed_generation", -1)) != 0:
            return False
        saved = manifest.get("config", {})
        saved_problem = saved.get("problem")
        if saved_problem != self.config.get("problem"):
            return False
        if saved.get("initial_algorithm_names") != self.config.get("initial_algorithm_names"):
            return False
        saved_framework = saved.get("framework", {})
        keys = (
            "iterations", "candidate_runs", "candidate_fe_budget", "library_capacity",
            "seed_start", "run_timeout_seconds",
        )
        if any(saved_framework.get(key) != self.framework_config.get(key) for key in keys):
            return False
        if saved.get("final_evaluation") != self.final_config:
            return False
        if saved.get("user_guidance_by_function", {}) != self.config.get("user_guidance_by_function", {}):
            return False
        saved_cache = manifest.get("initial_evaluation_dir")
        return bool(
            saved_cache and self.initial_evaluation_dir
            and Path(saved_cache).resolve() == self.initial_evaluation_dir.resolve()
        )

    def _refresh_incomplete_initialization_manifest(
        self, manifest_path: Path, manifest: dict[str, Any]
    ) -> bool:
        if not self._can_refresh_incomplete_initialization(manifest):
            return False
        public_config = self._public_config()
        manifest["config"] = public_config
        manifest["state_signature"] = self.state_signature
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        self._write_json(manifest_path, manifest)
        return True

    def _update_run_status(self, status: str, *, extra: dict[str, Any] | None = None) -> None:
        path = self.run_dir / "run_manifest.json"
        if not path.exists():
            return
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["status"] = status
        manifest["last_completed_generation"] = self.completed_generation
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        if status not in {"retrying_phase", "retrying_generation", "paused_after_retries"}:
            manifest.pop("retry_generation", None)
        if extra:
            manifest.update(extra)
        self._write_json(path, manifest)

    def _request_diagnosis(self) -> dict[str, Any]:
        prompt = diagnosis_prompt(
            self.prompt_problem,
            self.library.records(),
            self.library.eliminated_profiles(),
            self.history,
        )
        last_error: Exception | None = None
        for attempt in range(self.PHASE0_REGENERATION_ATTEMPTS):
            try:
                response = self.llm.complete(
                    "diagnosis",
                    prompt if attempt == 0 else prompt +
                    "\n\nReturn the same three-part JSON contract with complete, evidence-grounded fields.",
                    track="" if attempt == 0 else "diagnosis_retry",
                )
                diagnosis = parse_json_object(response)
                if not self._validate_diagnosis(diagnosis):
                    raise ValueError("missing required structured evidence or path guidance")
                return diagnosis
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Retrying invalid phase 0 diagnosis | attempt=%s/%s",
                    attempt + 1,
                    self.PHASE0_REGENERATION_ATTEMPTS,
                )
        raise PhaseInformationError("Phase 0 diagnosis failed after regeneration attempts") from last_error

    def _request_parent_recommendation(
        self,
        primary_record: dict[str, Any],
        other_records: list[dict[str, Any]],
    ) -> tuple[str, str]:
        prompt = crossover_parent_prompt(self.prompt_problem, primary_record, other_records)
        eligible_names = {record["name"] for record in other_records}
        last_error: Exception | None = None
        for attempt in range(self.PHASE1_REGENERATION_ATTEMPTS):
            try:
                response = self.llm.complete(
                    "strategy",
                    prompt if attempt == 0 else prompt +
                    "\n\nSelect exactly one eligible complementary algorithm and return its rationale in the required JSON.",
                    track=(
                        "crossover_parent_recommendation"
                        if attempt == 0 else "crossover_parent_recommendation_retry"
                    ),
                )
                recommendation = parse_json_object(response)
                recommended = str(recommendation.get("recommended_parent", "")).strip()
                reason = str(recommendation.get("selection_reason", "")).strip()
                if recommended in eligible_names and reason:
                    return recommended, reason
                raise ValueError("invalid complementary parent recommendation")
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Retrying invalid crossover parent recommendation | attempt=%s/%s",
                    attempt + 1,
                    self.PHASE1_REGENERATION_ATTEMPTS,
                )
        raise PhaseInformationError("Crossover parent recommendation failed after regeneration attempts") from last_error

    def _request_crossover_strategy(
        self,
        prompt: str,
        primary: str,
        recommended: str,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.PHASE1_REGENERATION_ATTEMPTS):
            try:
                response = self.llm.complete(
                    "strategy",
                    prompt if attempt == 0 else prompt +
                    f"\n\nReturn the exact complete JSON schema. Set source_algorithms.primary exactly to {primary!r} and source_algorithms.adapted exactly to [{recommended!r}]; do not swap them.",
                    track="crossover_strategy" if attempt == 0 else "crossover_strategy_retry",
                )
                strategy = parse_json_object(response)
                validation_error = self._crossover_strategy_validation_error(
                    strategy, primary, recommended
                )
                if validation_error == "valid":
                    return strategy
                raise ValueError(validation_error)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Retrying malformed crossover strategy | attempt=%s/%s | reason=%s",
                    attempt + 1,
                    self.PHASE1_REGENERATION_ATTEMPTS,
                    str(exc),
                )
        raise PhaseInformationError("Crossover strategy failed after regeneration attempts") from last_error

    def _request_mutation_strategy(
        self,
        prompt: str,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.PHASE1_REGENERATION_ATTEMPTS):
            try:
                response = self.llm.complete(
                    "strategy",
                    prompt if attempt == 0 else prompt +
                    "\n\nReturn the exact complete JSON schema with all required fields.",
                    track="mutation_strategy" if attempt == 0 else "mutation_strategy_retry",
                )
                strategy = parse_json_object(response)
                validation_error = self._mutation_strategy_validation_error(strategy)
                if validation_error == "valid":
                    return strategy
                raise ValueError(validation_error)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Retrying malformed mutation strategy | attempt=%s/%s",
                    attempt + 1,
                    self.PHASE1_REGENERATION_ATTEMPTS,
                )
        raise PhaseInformationError("Mutation strategy failed after regeneration attempts") from last_error

    def _run_iteration(self, generation: int) -> dict[str, Any]:
        start = time.perf_counter()
        if hasattr(self.llm, "set_generation"):
            self.llm.set_generation(generation)
        else:
            setattr(self.llm, "generation", generation)
        diagnosis = self._request_diagnosis()

        names = self.library.names()
        if len(names) < 2:
            raise RuntimeError("At least two retained algorithms are required for Crossover.")
        probabilities = normalized_selection_probabilities(self.library.scores())
        ordered_names = list(probabilities)
        rng = np.random.default_rng(int(self.framework_config["seed_start"]) + generation)
        primary = str(rng.choice(ordered_names, p=[probabilities[name] for name in ordered_names]))
        profiles = self.library.profiles()
        score_records = self.library.scores()
        primary_record = {
            "name": primary,
            "profile": profiles[primary],
            "performance": score_records[primary],
        }
        other_records = [
            {
                "name": name,
                "profile": profiles[name],
                "performance": score_records[name],
            }
            for name in names if name != primary
        ]

        recommended, selection_reason = self._request_parent_recommendation(
            primary_record,
            other_records,
        )

        recommended_record = next(record for record in other_records if record["name"] == recommended)
        primary_with_code = {**primary_record, "code": self.library.code(primary)}
        recommended_with_code = {**recommended_record, "code": self.library.code(recommended)}
        crossover_prompt = crossover_strategy_prompt(
            self.prompt_problem,
            diagnosis,
            primary_with_code,
            recommended_with_code,
            selection_reason,
        )
        crossover_strategy = self._request_crossover_strategy(
            crossover_prompt,
            primary,
            recommended,
        )

        user_guidance = self.config.get("user_guidance_by_function", {}).get(
            str(self.config["problem"]["function_id"]), {}
        )
        mutation_prompt = mutation_strategy_prompt(self.prompt_problem, diagnosis, user_guidance)
        mutation_strategy = self._request_mutation_strategy(mutation_prompt)

        strategies = {"crossover": crossover_strategy, "mutation": mutation_strategy, "greedy": None}
        context_dir = self.run_dir / "candidate_records" / f"generation_{generation:03d}"
        context_dir.mkdir(parents=True, exist_ok=True)
        iteration_context = {
            "generation": generation,
            "status": "running",
            "path_order": list(self.PATH_ORDER),
            "phase0_status": "validated",
            "phase1_status": "validated",
            "phase2_status": "pending",
            "phase0_diagnosis": diagnosis,
            "phase1_strategies": {
                "crossover": crossover_strategy,
                "mutation": mutation_strategy,
            },
            "primary_parent": primary,
            "crossover_complementary_parent": recommended,
            "parent_code_sha256": {
                record["name"]: hashlib.sha256(record["code"].encode("utf-8")).hexdigest()
                for record in (primary_with_code, recommended_with_code)
            },
            "selection_probabilities": probabilities,
            "greedy_source_rule": "Select the active current-best algorithm immediately before Greedy code generation, after Crossover and Mutation have been evaluated and processed.",
            "phase2_sources": {},
            "paths": [],
        }
        context_path = context_dir / "generation_context.json"
        self._write_json(context_path, iteration_context)

        ordered_outcomes = []
        used_candidate_names = set(self.library.names())
        for path in self.PATH_ORDER:
            if path == "crossover":
                track_sources = [primary_with_code, recommended_with_code]
            elif path == "mutation":
                track_sources = []
            else:
                best_name = self.library.best_name()
                track_sources = [{
                    "name": best_name,
                    "profile": self.library.profiles().get(best_name, {}),
                    "performance": self.library.scores().get(best_name, {}),
                    "code": self.library.code(best_name),
                }]

            iteration_context["phase2_sources"][path] = {
                "algorithm_names": [record["name"] for record in track_sources],
                "code_sha256": {
                    record["name"]: hashlib.sha256(record["code"].encode("utf-8")).hexdigest()
                    for record in track_sources
                },
            }
            self._write_json(context_path, iteration_context)

            outcome = None
            regeneration_reason = ""
            for evaluation_attempt in range(self.PHASE2_EVALUATION_REGENERATION_ATTEMPTS):
                try:
                    source = self._generate_candidate(
                        generation=generation,
                        path=path,
                        diagnosis=diagnosis,
                        strategy=strategies[path],
                        track_sources=track_sources,
                        reserved_names=used_candidate_names,
                        regeneration_reason=regeneration_reason,
                    )
                except PhaseInformationError:
                    raise
                except Exception as exc:
                    source = None
                    logger.warning(
                        "Candidate generation failed; continuing with next path | generation=%s path=%s error=%s",
                        generation, path, type(exc).__name__,
                    )
                if source is None:
                    regeneration_reason = "previous code generation failed parsing, validation, or runtime preflight"
                    if evaluation_attempt + 1 < self.PHASE2_EVALUATION_REGENERATION_ATTEMPTS:
                        logger.warning(
                            "Regenerating code after generation or preflight failure | generation=%s path=%s attempt=%s/%s",
                            generation,
                            path,
                            evaluation_attempt + 1,
                            self.PHASE2_EVALUATION_REGENERATION_ATTEMPTS,
                        )
                        continue
                    outcome = {
                        "path": path,
                        "status": "generation_failed",
                        "reason": "candidate generation failed after regeneration attempts",
                    }
                    break
                try:
                    outcome = self._evaluate_and_update(path, source, generation)
                except Exception as exc:
                    outcome = {
                        "path": path,
                        "name": source.name,
                        "status": "evaluation_error",
                        "best": None,
                        "mean": None,
                        "search_score": None,
                        "valid_runs": 0,
                        "requested_runs": len(self.search_seeds),
                        "fe_budget": self.candidate_fe,
                        "reason": "candidate evaluation raised an unexpected error",
                        "regeneration_reason": "formal evaluation raised an unexpected error",
                    }
                    logger.warning(
                        "Candidate evaluation raised an error; regenerating code | generation=%s path=%s error=%s",
                        generation, path, type(exc).__name__,
                    )
                if outcome.get("status") not in {"evaluation_code_error", "evaluation_error"}:
                    break
                regeneration_reason = str(outcome.get("regeneration_reason", "formal evaluation found a code error"))
                if evaluation_attempt + 1 < self.PHASE2_EVALUATION_REGENERATION_ATTEMPTS:
                    logger.warning(
                        "Regenerating candidate after formal code error | generation=%s path=%s attempt=%s/%s",
                        generation,
                        path,
                        evaluation_attempt + 1,
                        self.PHASE2_EVALUATION_REGENERATION_ATTEMPTS,
                    )
            ordered_outcomes.append(outcome)
            iteration_context["paths"] = ordered_outcomes
            self._write_json(context_path, iteration_context)
            logger.info(
                "Candidate outcome | generation=%s path=%s name=%s status=%s score=%s runs=%s/%s reason=%s replaced=%s",
                generation,
                path,
                outcome.get("name", ""),
                outcome.get("status", ""),
                outcome.get("search_score"),
                outcome.get("valid_runs", 0),
                outcome.get("requested_runs", 0),
                outcome.get("reason", ""),
                outcome.get("replaced", ""),
            )

        iteration_context["status"] = "complete"
        iteration_context["phase2_status"] = "complete"
        iteration_context["paths"] = ordered_outcomes
        self._write_json(context_path, iteration_context)
        return {
            "generation": generation,
            "primary_parent": primary,
            "recommended_parent": recommended,
            "best_after_iteration": self.library.best_name(),
            "best_search_score_after_iteration": self.library.scores()[self.library.best_name()]["search_score"],
            "paths": ordered_outcomes,
            "elapsed_seconds": time.perf_counter() - start,
        }

    def _generate_candidate(
        self,
        *,
        generation: int,
        path: str,
        diagnosis: dict[str, Any],
        strategy: dict | None,
        track_sources: list[dict[str, Any]],
        reserved_names: set[str],
        regeneration_reason: str = "",
    ) -> CandidateSource | None:
        folder = self.run_dir / "candidate_records" / f"generation_{generation:03d}" / path
        folder.mkdir(parents=True, exist_ok=True)
        self._remove_candidate_artifacts(folder)
        max_attempts = max(1, int(self.framework_config.get("phase2_code_regeneration_attempts", 2)))
        # Phase 1 plans are self-contained for Crossover and Mutation. Only
        # Greedy receives source code directly at implementation time.
        prompt_sources = track_sources if path == "greedy" else []
        retry_reason = regeneration_reason
        attempts: list[dict[str, Any]] = []
        source: CandidateSource | None = None
        request_failures = 0

        for attempt in range(max_attempts):
            prompt = generation_prompt(
                path=path,
                problem=self.prompt_problem,
                diagnosis=diagnosis,
                strategy=strategy,
                source_algorithms=prompt_sources,
            )
            if retry_reason:
                prompt += (
                    "\n\nValidation feedback: "
                    f"{retry_reason}\n"
                    "Return a complete corrected implementation of the assigned design."
                )
            try:
                response = self.llm.complete(
                    "code",
                    prompt,
                    track=f"{path}_generation_attempt_{attempt + 1}",
                )
            except Exception as exc:
                request_error = f"code-generation request failed: {exc}"
                request_failures += 1
                attempts.append({"attempt": attempt + 1, "valid_source": False, "reason": request_error})
                logger.error(
                    "Candidate generation request failed | generation=%s path=%s attempt=%s error=%s",
                    generation, path, attempt + 1, exc,
                )
                continue
            if not response or not response.strip():
                retry_reason = "empty code-generation response"
                attempts.append({"attempt": attempt + 1, "valid_source": False, "reason": retry_reason})
                continue

            try:
                source = parse_candidate_response(response, f"{path}_generation_{generation:03d}")
                valid, validation_error = validate_candidate_code(source.code)
                smoke_test = None
                if valid:
                    smoke_test = self._smoke_test_candidate(source.code)
                    if not smoke_test["passed"]:
                        valid = False
                        validation_error = smoke_test["reason"]
            except Exception as exc:
                source = None
                valid = False
                validation_error = f"generated code could not be parsed or checked: {type(exc).__name__}"
                smoke_test = None
            attempts.append({
                "attempt": attempt + 1,
                "valid_source": valid,
                "reason": validation_error,
                "source_sha256": (
                    hashlib.sha256(source.code.encode("utf-8")).hexdigest()
                    if source is not None else None
                ),
                "runtime_preflight": smoke_test,
            })
            if valid:
                break
            retry_reason = validation_error
            source = None

        if source is None:
            self._remove_candidate_artifacts(folder)
            if request_failures == max_attempts:
                raise PhaseInformationError(
                    f"Code-generation model request failed for {path} after {max_attempts} attempts"
                )
            self._write_json(folder / "generation_record.json", {
                "path": path,
                "status": "generation_failed",
                "source_algorithm_names": [item.get("name") for item in track_sources],
                "attempts": attempts,
            })
            return None

        source.name = self._unique_candidate_name(source.name, reserved_names, f"g{generation}_{path}")
        reserved_names.add(source.name)
        digest = hashlib.sha256(source.code.encode("utf-8")).hexdigest()
        (folder / "candidate.py").write_text(source.code, encoding="utf-8")
        self._write_json(folder / "generation_record.json", {
            "path": path,
            "status": "code_validated",
            "name": source.name,
            "source_sha256": digest,
            "source_algorithm_names": [item.get("name") for item in track_sources],
            "valid_source": True,
            "attempts": attempts,
        })
        return source

    @staticmethod
    def _remove_candidate_artifacts(folder: Path) -> None:
        """Remove code and evaluation files that are not complete records."""
        for filename in ("candidate.py", "evaluation.json"):
            path = folder / filename
            if path.exists():
                path.unlink()

    @staticmethod
    def _update_generation_record(folder: Path, **updates: Any) -> None:
        """Update the compact candidate record without duplicating evaluation data."""
        path = folder / "generation_record.json"
        record: dict[str, Any] = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    record = loaded
            except (OSError, json.JSONDecodeError):
                record = {}
        record.update(updates)
        CSMEvolve._write_json(path, record)

    def _smoke_test_candidate(self, code: str) -> dict[str, Any]:
        fe_budget = min(self.CANDIDATE_SMOKE_FE_BUDGET, self.candidate_fe)
        timeout = min(
            self.CANDIDATE_SMOKE_TIMEOUT_SECONDS,
            int(self.framework_config["run_timeout_seconds"]),
        )
        summary = self.evaluator.evaluate(
            code,
            seeds=[self.search_seeds[0]],
            fe_budget=fe_budget,
            keep_traces=False,
            run_timeout_seconds=timeout,
        )
        run = summary.run_results[0]
        passed = summary.valid_runs == 1 and run.status in {"ok", "target_reached"}
        reason = ""
        if not passed:
            reason = (
                "runtime preflight failed before formal scoring: "
                f"status={run.status}; nfe={run.nfe}/{fe_budget}; error={run.error or 'no valid objective evaluation'}"
            )
        return {
            "passed": passed,
            "seed": self.search_seeds[0],
            "fe_budget": fe_budget,
            "timeout_seconds": timeout,
            "nfe": run.nfe,
            "status": run.status,
            "error": run.error,
            "reason": reason,
        }

    @staticmethod
    def _evaluation_failure_kind(evaluation: Any) -> tuple[str, dict[str, int]]:
        status_counts = dict(getattr(evaluation, "failed_run_statuses", {}) or {})
        if not status_counts:
            for run in evaluation.run_results:
                status = str(run.status)
                status_counts[status] = status_counts.get(status, 0) + 1
        invalid_statuses = [
            status for status in status_counts
            if status not in {"ok", "target_reached"}
        ]
        if invalid_statuses and all(status == "timeout" for status in invalid_statuses):
            return "timeout", status_counts
        code_error_statuses = {
            "error", "invalid_code", "no_evaluations", "below_known_optimum", "worker_error",
        }
        if any(status in code_error_statuses for status in invalid_statuses):
            return "code_error", status_counts
        return "evaluation_error", status_counts

    def _evaluate_and_update(
        self,
        path: str,
        source: CandidateSource,
        generation: int,
    ) -> dict[str, Any]:
        folder = self.run_dir / "candidate_records" / f"generation_{generation:03d}" / path
        duplicate = self.library.duplicate_name(source.code)
        if duplicate:
            reason = f"candidate code duplicates active algorithm {duplicate}"
            self._remove_candidate_artifacts(folder)
            record_path = folder / "generation_record.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record.update({"status": "duplicate_rejected", "duplicate_of": duplicate, "reason": reason})
                self._write_json(record_path, record)
            return {
                "path": path,
                "name": source.name,
                "status": "rejected",
                "best": None,
                "mean": None,
                "search_score": None,
                "valid_runs": 0,
                "requested_runs": len(self.search_seeds),
                "fe_budget": self.candidate_fe,
                "reason": reason,
            }
        try:
            evaluation = self.evaluator.evaluate_until_valid_runs(
                source.code,
                seeds=self.search_seeds,
                target_runs=len(self.search_seeds),
                fe_budget=self.candidate_fe,
                keep_traces=True,
            )
        except Exception as exc:
            self._remove_candidate_artifacts(folder)
            self._update_generation_record(
                folder,
                path=path,
                status="evaluation_error",
                name=source.name,
                reason="candidate evaluation raised an unexpected error",
                evaluation_failure_kind="evaluation_error",
            )
            logger.warning(
                "Candidate evaluation failed; continuing with next path | generation=%s path=%s error=%s",
                generation, path, type(exc).__name__,
            )
            return {
                "path": path,
                "name": source.name,
                "status": "evaluation_error",
                "best": None,
                "mean": None,
                "search_score": None,
                "valid_runs": 0,
                "requested_runs": len(self.search_seeds),
                "fe_budget": self.candidate_fe,
                "reason": "candidate evaluation raised an unexpected error",
                "regeneration_reason": "formal evaluation raised an unexpected error",
            }
        eval_payload = evaluation.to_dict()
        source_hash = hashlib.sha256(source.code.encode("utf-8")).hexdigest()
        eval_payload.update({
            "candidate_name": source.name,
            "source_sha256": source_hash,
            "path": path,
            "generation": generation,
            "seeds": [run.seed for run in evaluation.run_results],
            "timeout_seconds_per_run": int(self.framework_config["run_timeout_seconds"]),
            "score_definition": "mean CEC-recorded terminal error across complete screening runs; FEterm is retained for tie interpretation",
        })
        complete_search_evaluation = (
            evaluation.valid_runs == len(self.search_seeds)
            and evaluation.requested_runs == len(self.search_seeds)
            and evaluation.fe_budget == self.candidate_fe
        )
        acceptance, reason, replaced = (False, "candidate has no complete finite search score", "")
        if complete_search_evaluation and evaluation.mean_error is not None:
            acceptance, reason, replaced = self.library.acceptance(
                path, evaluation.mean_error, evaluation.mean_fe_term
            )
        if not complete_search_evaluation:
            failure_kind, status_counts = self._evaluation_failure_kind(evaluation)
            if failure_kind == "timeout":
                incomplete_status = "evaluation_timeout"
                failure_reason = "formal evaluation did not complete because of run timeouts"
            elif failure_kind == "code_error":
                incomplete_status = "evaluation_code_error"
                failure_reason = "formal evaluation exposed a candidate runtime or code error"
            else:
                incomplete_status = "evaluation_error"
                failure_reason = "formal evaluation did not produce the required valid sample"
            self._remove_candidate_artifacts(folder)
            self._update_generation_record(
                folder,
                path=path,
                status=incomplete_status,
                name=source.name,
                valid_runs=evaluation.valid_runs,
                requested_runs=evaluation.requested_runs,
                fe_budget=evaluation.fe_budget,
                reason=failure_reason,
                evaluation_failure_kind=failure_kind,
                run_status_counts=status_counts,
            )
            return {
                "path": path,
                "name": source.name,
                "status": incomplete_status,
                "best": None,
                "mean": None,
                "search_score": None,
                "valid_runs": evaluation.valid_runs,
                "requested_runs": evaluation.requested_runs,
                "fe_budget": evaluation.fe_budget,
                "reason": failure_reason,
                "regeneration_reason": (
                    "formal evaluation found candidate code/runtime errors"
                    if failure_kind == "code_error" else failure_reason
                ),
            }
        (folder / "evaluation.json").write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        result = {
            "path": path,
            "name": source.name,
            "status": "rejected",
            "best": evaluation.best,
            "mean": evaluation.mean,
            "search_score": evaluation.mean_error,
            "valid_runs": evaluation.valid_runs,
            "requested_runs": evaluation.requested_runs,
            "fe_budget": evaluation.fe_budget,
            "reason": reason,
        }
        self._update_generation_record(
            folder,
            status="evaluated_accepted" if acceptance else "evaluated_rejected",
            search_score=evaluation.mean_error,
            valid_runs=evaluation.valid_runs,
            requested_runs=evaluation.requested_runs,
            fe_budget=evaluation.fe_budget,
            acceptance=acceptance,
            replacement=replaced or None,
            reason=reason,
        )
        if not acceptance:
            return result

        try:
            profile = self._generate_profile(source.name, source.code, eval_payload)
            committed, commit_reason = self.library.commit_candidate(
                path=path,
                name=source.name,
                code=source.code,
                profile=profile,
                evaluation=eval_payload,
                expected_replaced=replaced,
            )
        except Exception as exc:
            self._remove_candidate_artifacts(folder)
            self._update_generation_record(
                folder,
                path=path,
                status="profile_or_library_update_failed",
                name=source.name,
                reason="candidate profile or library update failed",
            )
            logger.warning(
                "Candidate profile or library update failed; continuing with next path | generation=%s path=%s error=%s",
                generation, path, type(exc).__name__,
            )
            result["status"] = "update_failed"
            result["reason"] = "candidate profile or library update failed"
            return result
        result["status"] = "accepted" if committed else "update_failed"
        result["reason"] = commit_reason
        self._update_generation_record(
            folder,
            status="accepted" if committed else "update_failed",
            committed=committed,
            replacement=replaced or None,
            reason=commit_reason,
        )
        if committed:
            result["replaced"] = replaced or None
        return result

    def _generate_profile(self, name: str, code: str, evaluation: dict[str, Any]) -> dict[str, Any]:
        prompt = profile_prompt(name, code, self.prompt_problem)
        last_error: ValueError | None = None
        for attempt in range(2):
            if attempt:
                prompt += (
                    "\n\nOutput requirements: Return one complete compact JSON object. Do not use markdown, "
                    "include every required field, describe only source-visible behavior, "
                    f"and keep measured performance separate. Correct this validation error: {last_error}. "
                    "Match each field's string or array type to the supplied JSON template."
                )
            response = self.llm.complete(
                "profile",
                prompt,
                track=f"profile_{name}" if attempt == 0 else f"profile_{name}_retry",
            )
            try:
                profile = parse_json_object(response)
                self._validate_profile(profile, name)
            except ValueError as exc:
                last_error = exc
                if attempt == 0:
                    logger.warning("Retrying invalid algorithm profile | name=%s | reason=%s", name, exc)
                    continue
                raise
            profile["algorithm_name"] = name
            profile["problem_function_id"] = int(self.config["problem"]["function_id"])
            profile["measured_performance"] = {
                key: evaluation.get(key)
                for key in (
                    "search_score", "best_error", "worst_error", "mean_error", "std_error",
                    "median_error", "mean_fe_term", "std_fe_term", "median_fe_term",
                    "valid_runs", "requested_runs", "fe_budget",
                )
            }
            profile["profile_generated_at"] = datetime.now(timezone.utc).isoformat()
            return profile
        raise last_error or ValueError(f"Unable to generate algorithm profile for {name}")

    @staticmethod
    def _validate_profile(profile: Any, name: str) -> None:
        if not isinstance(profile, dict):
            raise ValueError(f"Algorithm description must be a JSON object for {name}.")
        missing = sorted(field for field in PROFILE_FIELDS if not profile.get(field))
        if missing:
            raise ValueError(f"Algorithm description is missing required fields for {name}: {missing}")
        malformed = sorted(
            field for field in PROFILE_ARRAY_FIELDS
            if not isinstance(profile[field], list) or any(not isinstance(item, str) for item in profile[field])
        )
        malformed.extend(
            field for field in PROFILE_FIELDS - PROFILE_ARRAY_FIELDS
            if not isinstance(profile[field], str)
        )
        if malformed:
            raise ValueError(f"Algorithm description has invalid field types for {name}: {sorted(malformed)}")

    def _final_generated_candidates(self) -> list[dict[str, Any]]:
        """Collect every valid generated candidate, including retired candidates."""
        records_root = self.run_dir / "candidate_records"
        initial_names = set(self.config["initial_algorithm_names"])
        initial_hashes: set[str] = set()
        for name in initial_names:
            try:
                code = self.library.code(name)
            except OSError:
                continue
            initial_hashes.add(hashlib.sha256(code.encode("utf-8")).hexdigest())

        expected_runs = len(self.search_seeds)
        candidates_by_hash: dict[str, dict[str, Any]] = {}
        for generation_dir in sorted(records_root.glob("generation_*")):
            try:
                generation = int(generation_dir.name.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            for candidate_dir in sorted(path for path in generation_dir.iterdir() if path.is_dir()):
                code_path = candidate_dir / "candidate.py"
                evaluation_path = candidate_dir / "evaluation.json"
                record_path = candidate_dir / "generation_record.json"
                if not (code_path.is_file() and evaluation_path.is_file() and record_path.is_file()):
                    continue
                try:
                    code = code_path.read_text(encoding="utf-8")
                    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
                    generation_record = json.loads(record_path.read_text(encoding="utf-8"))
                    name = str(generation_record.get("name") or evaluation.get("candidate_name") or "").strip()
                    requested_runs = int(evaluation["requested_runs"])
                    valid_runs = int(evaluation["valid_runs"])
                    mean_error = float(evaluation.get("mean_error", evaluation.get("search_score")))
                    mean_fe_term = float(evaluation.get("mean_fe_term", math.inf))
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue
                if (
                    not name
                    or name in initial_names
                    or generation_record.get("valid_source") is False
                    or requested_runs != expected_runs
                    or valid_runs != requested_runs
                    or not math.isfinite(mean_error)
                    or not math.isfinite(mean_fe_term)
                ):
                    continue
                source_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
                if source_sha256 in initial_hashes:
                    continue
                sort_key = (mean_error, mean_fe_term, generation, candidate_dir.name, name)
                item = {
                    "algorithm_name": name,
                    "generation": generation,
                    "path": candidate_dir.name,
                    "source_path": str(code_path),
                    "source_sha256": source_sha256,
                    "code": code,
                    "search_record": {
                        "search_score": mean_error,
                        "best": evaluation.get("best", evaluation.get("best_error")),
                        "worst": evaluation.get("worst", evaluation.get("worst_error")),
                        "mean": evaluation.get("mean", evaluation.get("mean_error")),
                        "std": evaluation.get("std", evaluation.get("std_error")),
                        "median": evaluation.get("median", evaluation.get("median_error")),
                        "mean_fe_term": mean_fe_term,
                        "std_fe_term": evaluation.get("std_fe_term"),
                        "median_fe_term": evaluation.get("median_fe_term"),
                        "valid_runs": valid_runs,
                        "requested_runs": requested_runs,
                        "fe_budget": evaluation.get("fe_budget"),
                        "score_definition": evaluation.get("score_definition"),
                    },
                    "_sort_key": sort_key,
                }
                previous = candidates_by_hash.get(source_sha256)
                if previous is None or sort_key < previous["_sort_key"]:
                    candidates_by_hash[source_sha256] = item

        candidates = sorted(candidates_by_hash.values(), key=lambda item: item["_sort_key"])
        for item in candidates:
            item.pop("_sort_key", None)
        return candidates

    def _run_final_benchmark(self) -> None:
        final_dir = self.run_dir / "final_evaluation"
        if final_dir.exists():
            if (final_dir / "final_selection.json").exists():
                raise FileExistsError("Final evaluation already exists; refusing to overwrite its 30-run results.")
            shutil.rmtree(final_dir)
        temp_dir = self.run_dir / ".final_evaluation_tmp"
        shutil.rmtree(temp_dir, ignore_errors=True)
        temp_dir.mkdir(parents=True)

        try:
            candidates = self._final_generated_candidates()
            selected_candidates = candidates[:1]
            if not selected_candidates:
                raise RuntimeError(
                    "Final comparison requires at least one valid generated candidate record."
                )

            expected_runs = int(self.final_config["runs"])
            if expected_runs != 30:
                raise ValueError("Final comparison requires exactly 30 independent runs.")
            seeds = cec2022_run_seeds(
                int(self.config["problem"]["function_id"]), expected_runs
            )
            algorithms = []
            selected_records = []
            seen_hashes: set[str] = set()
            for candidate in selected_candidates:
                name = candidate["algorithm_name"]
                code = candidate["code"]
                digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                rank = len(selected_records) + 1
                label = "CSM-generated"
                algorithms.append((label, code))
                filename = (
                    "final_best_generated_algorithm.py"
                    if rank == 1 else f"final_generated_algorithm_{rank}.py"
                )
                (temp_dir / filename).write_text(code, encoding="utf-8")
                selected_records.append({
                    "rank": rank,
                    "algorithm_name": name,
                    "comparison_label": label,
                    "generation": candidate["generation"],
                    "path": candidate["path"],
                    "source_path": candidate["source_path"],
                    "search_record": candidate["search_record"],
                    "source_sha256": digest,
                })
            if not selected_records:
                raise RuntimeError(
                    "Final comparison requires at least one unique retained CSM-generated algorithm."
                )

            def evaluate_final_algorithm(item: tuple[str, str]) -> tuple[str, Any]:
                name, code = item
                logger.info(
                    "Final CEC protocol | algorithm=%s | runs=%s | FE/run=%s",
                    name, expected_runs, self.final_config["fe_budget"],
                )
                summary = self.evaluator.evaluate(
                    code,
                    seeds=seeds,
                    fe_budget=int(self.final_config["fe_budget"]),
                    keep_traces=True,
                    run_timeout_seconds=int(self.final_config["run_timeout_seconds"]),
                )
                actual_seeds = [run.seed for run in summary.run_results]
                if (
                    summary.requested_runs != expected_runs
                    or summary.valid_runs != expected_runs
                    or len(summary.run_results) != expected_runs
                    or actual_seeds != seeds
                    or any(run.status not in {"ok", "target_reached"} for run in summary.run_results)
                ):
                    raise RuntimeError(
                        f"Final evaluation did not complete the required {expected_runs} valid official-seed runs: {name}."
                    )
                return name, summary

            summaries = {}
            with ThreadPoolExecutor(
                max_workers=min(len(algorithms), 6),
                thread_name_prefix="final-evaluation",
            ) as pool:
                futures = [pool.submit(evaluate_final_algorithm, item) for item in algorithms]
                for future in as_completed(futures):
                    name, summary = future.result()
                    summaries[name] = summary

            self._write_final_reports(temp_dir, summaries)
            self._write_json(temp_dir / "final_selection.json", {
                "selection_rule": "best valid system-generated candidate from all candidate_records, excluding initial algorithms; sort by mean terminal error, mean FEterm, generation, path, then name",
                "selected_generated_algorithms": selected_records,
                "generated_algorithm_available": True,
                "search_protocol": {
                    "fe_budget_per_run": self.candidate_fe,
                    "runs": len(self.search_seeds),
                    "seeds": self.search_seeds,
                    "score": "mean CEC-recorded terminal error; equal terminal errors are interpreted with FEterm",
                },
                "benchmark_protocol": {
                    "function": self.config["problem"],
                    "fe_budget": int(self.final_config["fe_budget"]),
                    "runs": len(seeds),
                    "seeds": seeds,
                },
            })
            temp_dir.replace(final_dir)
        except BaseException:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

    def _write_final_reports(self, final_dir: Path, summaries: dict[str, Any]) -> None:
        summary_rows, raw_rows, trace_rows = [], [], []
        for name, summary in summaries.items():
            summary_rows.append({
                "function_id": self.config["problem"]["function_id"],
                "function_name": self.config["problem"]["function_name"],
                "algorithm": name,
                "best": summary.best,
                "worst": summary.worst,
                "best_error": summary.best_error,
                "worst_error": summary.worst_error,
                "mean": summary.mean,
                "mean_error": summary.mean_error,
                "std": summary.std,
                "std_error": summary.std_error,
                "median": summary.median,
                "median_error": summary.median_error,
                "mean_fe_term": summary.mean_fe_term,
                "std_fe_term": summary.std_fe_term,
                "median_fe_term": summary.median_fe_term,
                "valid_runs": summary.valid_runs,
                "requested_runs": summary.requested_runs,
                "fe_budget_per_run": summary.fe_budget,
                "cec_rank_score": None,
            })
            for item in summary.run_results:
                raw_rows.append({
                    "function_id": self.config["problem"]["function_id"],
                    "function_name": self.config["problem"]["function_name"],
                    "algorithm": name,
                    "seed": item.seed,
                    "best": item.best,
                    "objective_error": item.objective_error,
                    "cec_terminal_error": cec2022_terminal_error(
                        item, float(self.config["problem"].get("error_tolerance", 1e-8))
                    ),
                    "nfe": item.nfe,
                    "elapsed_seconds": item.elapsed_seconds,
                    "status": item.status,
                    "error": item.error,
                })
                checkpoints = cec2022_checkpoints(summary.fe_budget)
                observed = item.trace or []
                for checkpoint in checkpoints:
                    earlier = [value for nfe, value in observed if nfe <= checkpoint]
                    if item.status == "target_reached" and checkpoint > item.nfe:
                        error_value = float(self.config["problem"].get("error_tolerance", 1e-8))
                    else:
                        error_value = earlier[-1] if earlier else None
                    trace_rows.append({
                        "function_id": self.config["problem"]["function_id"],
                        "algorithm": name,
                        "seed": item.seed,
                        "nfe": checkpoint,
                        "error": error_value,
                        "FEterm": item.nfe,
                        "status": item.status,
                    })

        self._write_csv(final_dir / "raw_runs.csv", raw_rows)
        self._write_csv(final_dir / "convergence.csv", trace_rows)
        self._write_json(final_dir / "evaluation_details.json", {name: summary.to_dict() for name, summary in summaries.items()})

        self._write_csv(final_dir / "summary.csv", summary_rows)
        if len(summaries) < 2:
            return

        cec_rank_scores = self._cec_rank_scores(
            summaries, expected_runs=int(self.final_config["runs"])
        )
        for row in summary_rows:
            row["cec_rank_score"] = cec_rank_scores.get(row["algorithm"])
        self._write_csv(final_dir / "cec_rank_scores.csv", [
            {
                "function_id": self.config["problem"]["function_id"],
                "function_name": self.config["problem"]["function_name"],
                "algorithm": name,
                "cec_rank_score": score,
                "higher_is_better": True,
                "runs_per_algorithm": int(self.final_config["runs"]),
            }
            for name, score in cec_rank_scores.items()
        ])

        tests = []
        csm_names = [name for name in summaries if name.startswith("CSM")]
        baseline_names = [name for name in summaries if name not in csm_names]
        if baseline_names:
            for csm_name in csm_names:
                csm_runs = [
                    run
                    for run in summaries[csm_name].run_results
                    if run.status in {"ok", "target_reached"}
                    and cec2022_terminal_error(
                        run, float(self.config["problem"].get("error_tolerance", 1e-8))
                    ) is not None
                ]
                csm_by_seed = {int(run.seed): run for run in csm_runs}
                for baseline_name in baseline_names:
                    baseline_runs = [
                        run
                        for run in summaries[baseline_name].run_results
                        if run.status in {"ok", "target_reached"}
                        and cec2022_terminal_error(
                            run, float(self.config["problem"].get("error_tolerance", 1e-8))
                        ) is not None
                    ]
                    expected_runs = int(self.final_config["runs"])
                    baseline_by_seed = {int(run.seed): run for run in baseline_runs}
                    shared_seeds = sorted(set(csm_by_seed) & set(baseline_by_seed))
                    if (
                        len(csm_runs) != expected_runs
                        or len(baseline_runs) != expected_runs
                        or len(shared_seeds) != expected_runs
                    ):
                        p_value = None
                        statistic = None
                        csm_errors = np.asarray([], dtype=float)
                        baseline_errors = np.asarray([], dtype=float)
                    else:
                        csm_errors = np.asarray(
                            [cec2022_terminal_error(csm_by_seed[seed]) for seed in shared_seeds],
                            dtype=float,
                        )
                        baseline_errors = np.asarray(
                            [cec2022_terminal_error(baseline_by_seed[seed]) for seed in shared_seeds],
                            dtype=float,
                        )
                        pooled = csm_runs + baseline_runs
                        pooled_ranks = self._cec_terminal_ranks(pooled)
                        csm_ranks = np.asarray(pooled_ranks[:len(csm_runs)], dtype=float)
                        baseline_ranks = np.asarray(pooled_ranks[len(csm_runs):], dtype=float)
                        try:
                            test = mannwhitneyu(
                                csm_ranks, baseline_ranks,
                                alternative="two-sided", method="auto",
                            )
                            p_value, statistic = float(test.pvalue), float(test.statistic)
                        except ValueError:
                            p_value, statistic = None, None
                    base_mean = float(np.mean(baseline_errors)) if len(baseline_errors) else None
                    csm_mean = float(np.mean(csm_errors)) if len(csm_errors) else None
                    relative = ((base_mean - csm_mean) / abs(base_mean) * 100.0) if base_mean not in (None, 0.0) and csm_mean is not None else None
                    tests.append({
                        "function_id": self.config["problem"]["function_id"],
                        "function_name": self.config["problem"]["function_name"],
                        "comparison": csm_name + " vs " + baseline_name,
                        "metric": "CEC2022 terminal axis: recorded error, then FEterm",
                        "test": "Mann-Whitney U on pooled CEC terminal ranks, two-sided",
                        "statistic": statistic,
                        "p_value": p_value,
                        "csm_runs": len(csm_runs),
                        "baseline_runs": len(baseline_runs),
                        "relative_mean_improvement_percent": relative,
                        "interpretation_for_minimization": "positive relative mean-error improvement favors the CSM algorithm",
                    })
            adjusted = self._holm_adjust([item["p_value"] for item in tests])
            for item, value in zip(tests, adjusted):
                item["holm_adjusted_p_value"] = value
        self._write_csv(final_dir / "statistical_tests.csv", tests)

    @staticmethod
    def _cec_rank_scores(
        summaries: dict[str, Any], expected_runs: int | None = None
    ) -> dict[str, float | None]:
        groups = {}
        for name, summary in summaries.items():
            values = [
                run
                for run in summary.run_results
                if run.status in {"ok", "target_reached"}
                and cec2022_terminal_error(run) is not None
            ]
            groups[name] = values
        run_counts = {len(values) for values in groups.values()}
        if (
            not groups or len(run_counts) != 1 or not next(iter(run_counts))
            or (expected_runs is not None and next(iter(run_counts)) != expected_runs)
        ):
            return {name: None for name in groups}

        names = list(groups)
        pooled = [run for name in names for run in groups[name]]
        ascending = CSMEvolve._cec_terminal_ranks(pooled)
        cec_ranks = len(pooled) + 1 - np.asarray(ascending, dtype=float)
        runs = len(groups[names[0]])
        correction = runs * (runs + 1) / 2
        scores = {}
        offset = 0
        for name in names:
            scores[name] = float(np.sum(cec_ranks[offset:offset + runs]) - correction)
            offset += runs
        return scores

    @staticmethod
    def _cec_terminal_key(run: Any) -> tuple[float, int]:
        """Rank final runs by CEC-recorded terminal error, then FEterm."""
        return (float(cec2022_terminal_error(run)), int(run.nfe))

    @staticmethod
    def _cec_terminal_ranks(runs: list[Any]) -> list[float]:
        ordered = sorted(enumerate(runs), key=lambda item: CSMEvolve._cec_terminal_key(item[1]))
        ranks = [0.0] * len(runs)
        start = 0
        while start < len(ordered):
            key = CSMEvolve._cec_terminal_key(ordered[start][1])
            end = start + 1
            while end < len(ordered) and CSMEvolve._cec_terminal_key(ordered[end][1]) == key:
                end += 1
            average_rank = ((start + 1) + end) / 2
            for position in range(start, end):
                ranks[ordered[position][0]] = average_rank
            start = end
        return ranks

    @staticmethod
    def _holm_adjust(p_values: list[float | None]) -> list[float | None]:
        valid = [(index, value) for index, value in enumerate(p_values) if value is not None]
        ordered = sorted(valid, key=lambda item: item[1])
        adjusted: list[float | None] = [None] * len(p_values)
        running = 0.0
        count = len(ordered)
        for rank, (index, value) in enumerate(ordered):
            running = max(running, min(1.0, (count - rank) * value))
            adjusted[index] = running
        return adjusted

    @staticmethod
    def _unique_candidate_name(name: str, reserved: set[str], suffix: str) -> str:
        base = sanitize_name(name)
        candidate = base
        index = 1
        while candidate in reserved:
            tag = f"_{suffix}" if index == 1 else f"_{suffix}_{index}"
            candidate = sanitize_name(base[: max(1, 48 - len(tag))] + tag)
            index += 1
        return candidate

    def _write_manifest(self) -> None:
        public_config = self._public_config()
        function_id = int(self.config["problem"]["function_id"])
        benchmark_fingerprints = self._benchmark_fingerprints(function_id)
        self._write_json(self.run_dir / "run_manifest.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "created",
            "last_completed_generation": 0,
            "state_signature": self.state_signature,
            "initial_evaluation_dir": str(self.initial_evaluation_dir) if self.initial_evaluation_dir else None,
            "config": public_config,
            **benchmark_fingerprints,
            "framework_version": "0.1.0",
        })

    def _public_config(self) -> dict[str, Any]:
        """Return the reproducibility settings that are safe to persist."""
        public_config = json.loads(json.dumps(self.config))
        public_config.pop("llm", None)
        return public_config

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
