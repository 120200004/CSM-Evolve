from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import pandas as pd

from .agents import (
    CrossoverCodeAgent,
    CrossoverStrategyAgent,
    DiagnosisAgent,
    GreedyAgent,
    ImplementationError,
    MutationCodeAgent,
    MutationStrategyAgent,
    ParentSelectionAgent,
    ProfileAgent,
    route_diagnosis,
)
from .assets import OUTPUT_ROOT
from .benchmark import RecobBenchmark
from .evaluator import EvaluationError, EvaluationTimeout, optimizer_seed, run_trial
from .library import CSMLibrary, safe_name
from .llm import LLMClient, LLMError
from .metrics import benchmark_metrics, load_official_baselines, screening_score
from .optimizer import initial_pool
from .sampling import candidate_key, sample_feasible


class RunnerError(RuntimeError):
    pass


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def framework_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _recycle_paths(paths: list[Path], root: Path) -> None:
    """Recycle exact, contained run artifacts on Windows; never follow outside links."""
    import ctypes
    from ctypes import wintypes

    targets = []
    for path in paths:
        if not path.exists():
            continue
        resolved = path.resolve()
        if resolved == root.resolve() or not resolved.is_relative_to(root.resolve()):
            raise RunnerError(f"Cleanup target is outside the task: {path}.")
        targets.append(str(resolved))
    if not targets:
        return
    print(json.dumps({"event": "recycling_incomplete_generation", "paths": targets}, ensure_ascii=False), flush=True)

    class FileOperation(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                    ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", wintypes.WORD), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    operation = FileOperation()
    operation.wFunc = 3  # FO_DELETE
    operation.pFrom = "\0".join(targets) + "\0\0"
    operation.fFlags = 0x4 | 0x10 | 0x40 | 0x400  # silent, no confirmation, recycle, no error UI
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.fAnyOperationsAborted or any(Path(path).exists() for path in targets):
        raise RunnerError(f"Recycling incomplete generation failed (Windows status {result}).")


class CSMRunner:
    PATH_ORDER = ("crossover", "mutation", "greedy")
    PROTOCOL_VERSION = 6

    def __init__(
        self,
        task_id: str,
        run_dir: str | Path,
        config: dict[str, Any],
        *,
        resume: bool = False,
        screening_trials: int | None = None,
        screening_evaluations: int | None = None,
    ):
        self.task_id = task_id
        self.framework_hash = framework_sha256()
        self.run_dir = Path(run_dir).resolve()
        try:
            self.run_dir.relative_to(OUTPUT_ROOT.resolve())
        except ValueError as exc:
            raise RunnerError("Run output must stay inside outputs/recob_csm_agent.") from exc
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and not resume:
            raise RunnerError(f"Run directory is not empty; use a new directory or resume it: {self.run_dir}")
        self.config = config
        self.benchmark_config = config["benchmark"]
        self.protocol = config["protocol"]
        self.csm_config = config["csm"]
        self.screening_trials = int(screening_trials or self.protocol["screening_trials"])
        self.screening_evaluations = int(screening_evaluations or self.protocol["sequential_evaluations"])
        if self.screening_trials < 1 or self.screening_evaluations < 1:
            raise ValueError("Screening trials and evaluations must be positive.")
        self.resume = resume
        self.run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.run_dir / "run_manifest.json"
        self.initialization_framework_hash = self.framework_hash
        self.initialization_protocol_version = self.PROTOCOL_VERSION
        if resume:
            if not manifest_path.is_file():
                raise RunnerError(f"No saved CSM run exists in {self.run_dir}.")
            saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._validate_resume_manifest(saved_manifest)
            self.initialization_framework_hash = saved_manifest.get("initialization_framework_sha256", self.framework_hash)
            self.initialization_protocol_version = saved_manifest.get("initialization_protocol_version",
                                                                      saved_manifest["harness_protocol_version"])
        self.benchmark = RecobBenchmark(task_id, include_baselines=False)
        self.library = CSMLibrary(self.run_dir, self.csm_config["library_capacity"])
        self.llm = LLMClient(config["llm"], self.run_dir / "agent_calls.jsonl")
        self.llm.task_id = task_id
        self.agents = {
            "diagnosis": DiagnosisAgent(self.llm),
            "parent": ParentSelectionAgent(self.llm),
            "crossover_strategy": CrossoverStrategyAgent(self.llm),
            "mutation_strategy": MutationStrategyAgent(self.llm),
            "crossover_code": CrossoverCodeAgent(self.llm),
            "mutation_code": MutationCodeAgent(self.llm),
            "greedy": GreedyAgent(self.llm),
            "profile": ProfileAgent(self.llm),
        }
        self.history_path = self.run_dir / "generations.json"
        self.history = json.loads(self.history_path.read_text(encoding="utf-8")) if self.history_path.is_file() else []
        if not isinstance(self.history, list) or [item.get("generation") for item in self.history] != list(
            range(1, len(self.history) + 1)
        ):
            raise RunnerError("Saved generation history is invalid or non-sequential.")
        if self.library.path.is_file():
            if not resume:
                raise RunnerError(f"Run already contains a CSM library; resume with --resume: {self.run_dir}")
            self.library.load()
            if self.library.capacity != int(self.csm_config["library_capacity"]):
                raise RunnerError("Saved CSM library capacity does not match this run configuration.")
        elif resume and self.history:
            raise RunnerError("Saved generations exist without their CSM library state.")
        else:
            self._write_manifest("created")
        self._prepare_screening_designs()

    def _validate_resume_manifest(self, saved: dict[str, Any]) -> None:
        expected = {
            "harness_protocol_version": self.PROTOCOL_VERSION,
            "framework_sha256": self.framework_hash,
            "config": self.config,
            "task_id": self.task_id,
            "benchmark_repository": self.benchmark_config["repository"],
            "benchmark_revision": self.benchmark_config["revision"],
            "model": self.config["llm"]["model"],
            "endpoint": self.config["llm"]["endpoint"],
            "python_runtime": sys.version.split()[0],
            "screening_trials": self.screening_trials,
            "screening_sequential_evaluations": self.screening_evaluations,
            "official_trials": self.protocol["formal_trials"],
            "official_initial_points": self.protocol["initial_points"],
            "official_sequential_evaluations": self.protocol["sequential_evaluations"],
            "library_capacity": int(self.csm_config["library_capacity"]),
        }
        mismatches = [key for key, value in expected.items() if saved.get(key) != value]
        if mismatches:
            raise RunnerError(f"Cannot resume with changed run settings: {', '.join(mismatches)}.")

    def _write_manifest(self, status: str, **extra: Any) -> None:
        manifest = {
            "framework_sha256": self.framework_hash,
            "initialization_framework_sha256": self.initialization_framework_hash,
            "initialization_protocol_version": self.initialization_protocol_version,
            "config": self.config,
            "task_id": self.task_id,
            "benchmark_repository": self.benchmark_config["repository"],
            "benchmark_revision": self.benchmark_config["revision"],
            "model": self.config["llm"]["model"],
            "endpoint": self.config["llm"]["endpoint"],
            "python_runtime": sys.version.split()[0],
            "status": status,
            "screening_trials": self.screening_trials,
            "screening_sequential_evaluations": self.screening_evaluations,
            "official_trials": self.protocol["formal_trials"],
            "official_initial_points": self.protocol["initial_points"],
            "official_sequential_evaluations": self.protocol["sequential_evaluations"],
            "library_capacity": int(self.csm_config["library_capacity"]),
            "harness_protocol_version": self.PROTOCOL_VERSION,
            "completed_generations": len(self.history),
            "selected_optimizer": self.library.best_name(),
            "oracle_compatibility": self.benchmark.oracle_compatibility,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        _write_json(self.run_dir / "run_manifest.json", manifest)

    def _prepare_screening_designs(self) -> None:
        path = self.run_dir / "screening_designs.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (
                saved.get("task_id") != self.task_id
                or saved.get("trials") != self.screening_trials
                or saved.get("sequential_evaluations") != self.screening_evaluations
            ):
                raise RunnerError("Saved screening designs do not match this run configuration.")
            self.screening_designs = saved["designs"]
            return
        if self.resume and self.library.names():
            raise RunnerError("Saved screening designs are missing; refusing to change the search data.")
        designs = []
        seen: set[tuple[Any, ...]] = set()
        for trial in range(self.screening_trials):
            trial_id = f"screen_{trial:02d}"
            seed = _seed(f"recob-csm-screen-v1|{self.task_id}|{trial_id}")
            points = []
            for index in range(self.protocol["initial_points"]):
                candidate = sample_feasible(
                    self.benchmark.task, seed=seed + index * 104_729,
                    existing=seen, unique=True, search_space=self.benchmark.space,
                )
                seen.add(candidate_key(candidate, self.benchmark.input_names))
                points.append(candidate)
            values = self.benchmark.evaluate_batch(points)
            designs.append({"trial_id": trial_id, "seed": seed, "x": points, "y": values})
        self.screening_designs = designs
        _write_json(path, {
            "task_id": self.task_id,
            "source": "independent feasible designs generated for internal CSM selection; never official test starts",
            "trials": self.screening_trials,
            "sequential_evaluations": self.screening_evaluations,
            "designs": designs,
        })

    def _screen(self, name: str, source: str) -> dict[str, Any]:
        trial_scores = []
        trial_records = []
        folder = self.run_dir / "screening_runs" / safe_name(name, "optimizer")
        for design in self.screening_designs:
            output = folder / f"{design['trial_id']}.json"
            result = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else run_trial(
                task_id=self.task_id,
                candidate_source=source,
                trial_id=design["trial_id"],
                initial_x=design["x"],
                initial_y=design["y"],
                sequential_evaluations=self.screening_evaluations,
                timeout_seconds=self.protocol["per_run_timeout_seconds"],
                seed=optimizer_seed(
                    self.task_id, design["trial_id"], name, screening=True,
                ),
            )
            score = self._verify_screening_trial(result, source, design)
            result["screening_score"] = score
            if not output.is_file():
                _write_json(output, result)
            trial_scores.append(score)
            trial_records.append({
                "trial_id": design["trial_id"],
                "score": score,
                "wall_time_seconds": result["wall_time_seconds"],
                "fallbacks": result["fallbacks"],
            })
        return {
            "score": mean(trial_scores),
            "score_std": stdev(trial_scores) if len(trial_scores) > 1 else 0.0,
            "trials": trial_records,
            "trial_count": len(trial_records),
            "sequential_evaluations": self.screening_evaluations,
            "score_definition": "mean negative final best utility",
        }

    def _verify_screening_trial(self, record: dict[str, Any], source: str, design: dict[str, Any]) -> float:
        history = record.get("history", [])
        total = self.protocol["initial_points"] + self.screening_evaluations
        expected = {
            "task_id": self.task_id,
            "trial_id": design["trial_id"],
            "status": "complete",
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "seed": optimizer_seed(self.task_id, design["trial_id"], "", screening=True),
            "evaluations": total,
            "sequential_evaluations": self.screening_evaluations,
        }
        if any(record.get(key) != value for key, value in expected.items()) or len(history) != total:
            raise RunnerError(f"Screening trial identity or budget mismatch: {design['trial_id']}.")
        if [row.get("evaluation_index") for row in history] != list(range(1, total + 1)):
            raise RunnerError(f"Invalid screening evaluation sequence: {design['trial_id']}.")
        for index, row in enumerate(history):
            if row.get("phase") != ("initial" if index < self.protocol["initial_points"] else "optimization"):
                raise RunnerError(f"Invalid screening phase: {design['trial_id']}.")
            if set(row["x"]) != set(self.benchmark.input_names) or set(row["y"]) != set(self.benchmark.objective_names):
                raise RunnerError(f"Screening trial fields differ from the task: {design['trial_id']}.")
            if any(not math.isfinite(float(value)) for value in row["y"].values()):
                raise RunnerError(f"Non-finite screening response: {design['trial_id']}.")
            if index < self.protocol["initial_points"] and (
                row["x"] != design["x"][index] or row["y"] != design["y"][index]
            ):
                raise RunnerError(f"Screening shared initial observations changed: {design['trial_id']}.")
        if record.get("fallbacks") != sum(bool(row["fallback"]) for row in history):
            raise RunnerError(f"Screening fallback count mismatch: {design['trial_id']}.")
        score = screening_score(history, self.benchmark.objectives)
        if not math.isfinite(score) or not math.isclose(record.get("screening_score", score), score, rel_tol=1e-12, abs_tol=1e-12):
            raise RunnerError(f"Screening score does not match raw history: {design['trial_id']}.")
        return score

    def _verified_screening_score(self, name: str, source: str, saved: dict[str, Any]) -> float:
        """Recompute a candidate's score from saved trials without running new screening."""
        expected = {design["trial_id"] for design in self.screening_designs}
        trials = saved.get("trials", [])
        if (saved.get("trial_count") != self.screening_trials or len(trials) != len(expected)
            or {item.get("trial_id") for item in trials} != expected):
            raise RunnerError(f"Screening evidence is incomplete: {name}.")
        trial_by_id = {item["trial_id"]: item for item in trials}
        scores = []
        for design in self.screening_designs:
            trial_id = design["trial_id"]
            path = self.run_dir / "screening_runs" / safe_name(name, "optimizer") / f"{trial_id}.json"
            if not path.is_file():
                raise RunnerError(f"Screening raw trial is missing: {name}/{trial_id}.")
            record = json.loads(path.read_text(encoding="utf-8"))
            score = self._verify_screening_trial(record, source, design)
            if not math.isclose(float(trial_by_id[trial_id]["score"]), score, rel_tol=1e-12, abs_tol=1e-12):
                raise RunnerError(f"Screening trial score differs from raw history: {name}/{trial_id}.")
            scores.append(score)
        measured = mean(scores)
        if not math.isclose(float(saved["score"]), measured, rel_tol=1e-12, abs_tol=1e-12):
            raise RunnerError(f"Screening mean score differs from raw trials: {name}.")
        return measured

    def verify_initialization(self) -> dict[str, int]:
        initial = json.loads((self.run_dir / "initial_library.json").read_text(encoding="utf-8"))
        optimizers = initial["optimizers"]
        expected = {item["name"]: item["source"] for item in initial_pool(self.task_id)}
        if len(optimizers) != len(expected) or {item["name"] for item in optimizers} != set(expected):
            raise RunnerError("Initial library does not contain exactly the configured initial algorithms.")
        for item in optimizers:
            source = expected[item["name"]]
            if item["source"] != source or item["source_sha256"] != hashlib.sha256(source.encode("utf-8")).hexdigest():
                raise RunnerError(f"Initial algorithm source mismatch: {item['name']}.")
            if any(not (self.run_dir / "screening_runs" / safe_name(item["name"], "optimizer") / f"{design['trial_id']}.json").is_file()
                   for design in self.screening_designs):
                raise RunnerError(f"Initial algorithm has missing raw trials: {item['name']}.")
            measured = self._screen(item["name"], source)
            saved = item["performance"]
            if saved != measured:
                raise RunnerError(f"Initial algorithm performance differs from raw trials: {item['name']}.")
        return {"initial_algorithms_verified": len(optimizers),
                "initial_trials_verified": len(optimizers) * self.screening_trials}

    def initialize(self) -> None:
        marker = self.run_dir / "initial_library.json"
        if marker.is_file():
            self.verify_initialization()
            return
        for item in initial_pool(self.task_id):
            if item["name"] in self.library.names():
                continue
            result = self._screen(item["name"], item["source"])
            self.library.add_initial(item["name"], item["source"], item["profile"], result)
            self._write_manifest("initializing", initialized_algorithms=len(self.library.names()),
                                 initial_algorithms_required=15)
        _write_json(marker, {
            "optimizers": [self.library.record(name, include_source=True) for name in self.library.names()],
            "capacity": self.library.capacity,
        })
        self.verify_initialization()
        self._write_manifest("initialized")

    def _generate_candidate(
        self,
        *,
        path: str,
        diagnosis: dict[str, Any],
        strategy: dict[str, Any],
        parents: list[dict[str, Any]],
        error_feedback: str = "",
    ) -> tuple[str, str, dict[str, Any]]:
        task = self.benchmark.problem_payload()
        if path == "crossover":
            name, source = self.agents["crossover_code"].generate(
                task, diagnosis, strategy, parents[0], parents[1],
                error_feedback,
            )
        elif path == "mutation":
            name, source = self.agents["mutation_code"].generate(
                task, diagnosis, strategy, error_feedback
            )
        else:
            best_name = self.library.best_name()
            best = self.library.record(best_name, include_source=True)
            name, source = self.agents["greedy"].improve(task, diagnosis, best, error_feedback)
        name = safe_name(f"g{len(self.history) + 1}_{path}_{name}", f"g{len(self.history) + 1}_{path}")
        record = {
            "path": path,
            "name": name,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "parents": [parent["name"] for parent in parents] if path != "greedy" else [best_name],
        }
        return name, source, record

    def _run_generation(self, generation: int) -> dict[str, Any]:
        """Diagnose, plan, then evaluate crossover/mutation/greedy in order.

        Persist validated actions and route work. Replay committed route decisions
        from the generation-start library to make interruption recovery idempotent.
        """
        if generation != len(self.history) + 1:
            raise RunnerError("Only the next unfinished generation may execute.")
        checkpoint_path = self.run_dir / "generation_checkpoints" / f"generation_{generation:03d}.json"
        generation_path = self.run_dir / "generations" / f"generation_{generation:03d}.json"
        context = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
        if context and (context.get("generation") != generation or context.get("task_id") != self.task_id):
            raise RunnerError("Generation journal identity mismatch.")
        if checkpoint_path.is_file():
            self.library.restore(json.loads(checkpoint_path.read_text(encoding="utf-8")))
            paths = context.get("paths", [])
            if [item["path"] for item in paths] != list(self.PATH_ORDER[:len(paths)]):
                raise RunnerError("Generation route journal is not sequential.")
            for record in paths:
                if record.get("status") == "failed":
                    continue
                source = self._load_candidate_source(record)
                self._verified_screening_score(record["name"], source, record["screening"])
                if record.get("profile_error"):
                    if record["accepted"] or record["replaced"]:
                        raise RunnerError("Candidate without a profile was incorrectly committed to the library.")
                    continue
                decision = self.library.accept(path=record["path"], name=record["name"], source=source,
                    profile=record["profile"], performance=record["screening"], generation=generation)
                if decision != (record["accepted"], record["decision_reason"], record["replaced"]):
                    raise RunnerError("Replayed route decision differs from saved evidence.")
            self.library.save()
        elif context:
            raise RunnerError("Generation journal has no start checkpoint.")
        else:
            _write_json(checkpoint_path, self.library.snapshot())
        context.update(task_id=self.task_id, generation=generation, status="running",
                       generation_attempt=int(context.get("generation_attempt", 0)) + 1)
        context.setdefault("started_at_utc", datetime.now(timezone.utc).isoformat())
        context.setdefault("paths", [])
        context.setdefault("completed_actions", {})
        context.setdefault("route_work", {})
        context.setdefault("action_attempts", {})
        context.setdefault("action_feedback", {})
        started = time.perf_counter()
        generation_attempt = context["generation_attempt"]

        def save_phase(phase: str, path: str | None = None, attempt: int | None = None) -> None:
            context.update(current_phase=phase, current_path=path, current_attempt=attempt)
            _write_json(generation_path, context)
            self.llm.set_context(generation_id=generation, generation_attempt=generation_attempt,
                                 phase=phase, path=path, attempt=attempt)
            self._write_manifest("searching", active_generation=generation,
                                 active_generation_attempt=generation_attempt)

        def action(phase: str, call: Any, max_attempts: int = 1) -> Any:
            if phase in context["completed_actions"]:
                return context["completed_actions"][phase]
            # The reference retries diagnosis twice, but planning only once.
            for local_attempt in range(max_attempts):
                count = context["action_attempts"].get(phase, 0) + 1
                context["action_attempts"][phase] = count
                save_phase(phase, attempt=count)
                self.llm.validation_feedback = context["action_feedback"].get(phase, "")
                try:
                    result = call()
                except (LLMError, ValueError) as exc:
                    context["action_feedback"][phase] = f"{type(exc).__name__}: {exc}"
                    _write_json(generation_path, context)
                    if local_attempt + 1 == max_attempts:
                        raise LLMError(f"{phase} failed: {exc}") from exc
                else:
                    context["completed_actions"][phase] = result
                    context["action_feedback"].pop(phase, None)
                    _write_json(generation_path, context)
                    return result
                finally:
                    self.llm.validation_feedback = ""

        try:
            task = self.benchmark.problem_payload()
            diagnosis = action("stage0_diagnosis", lambda: self.agents["diagnosis"].run(
                task, self.library.records(), self.library.E, [
                    {"generation": item["generation"], "best_score": item["best_score_after_generation"],
                     "routes": [{"path": route["path"], "accepted": route.get("accepted"),
                                 "score": route.get("screening", {}).get("score"),
                                 "error": route.get("error")}
                                for route in item["paths"]]}
                    for item in self.history[-5:]]), max_attempts=2)
            context["diagnosis"] = diagnosis
            primary = action("crossover_primary", lambda: self._select_primary(generation))
            primary_name, complementary_name, reason = action("stage1_crossover_parent_selection",
                lambda: self.agents["parent"].select(task, self.library.records(),
                    route_diagnosis(diagnosis, "crossover"), primary["name"]))
            if primary_name != primary["name"] or complementary_name == primary_name:
                raise RunnerError("Crossover parents violate the fixed primary selection.")
            # Freeze both parent implementations before any route changes the library.
            parents = action("crossover_parent_sources", lambda: [self.library.record(name, include_source=True)
                for name in (primary_name, complementary_name)])
            crossover = action("stage1_crossover_strategy", lambda: self.agents["crossover_strategy"].design(
                task, route_diagnosis(diagnosis, "crossover"), parents[0], parents[1], reason))
            mutation = action("stage1_mutation_strategy", lambda: self.agents["mutation_strategy"].design(
                task, route_diagnosis(diagnosis, "mutation"), self.library.records()))
            context.update(primary_parent=primary_name, complementary_parent=complementary_name,
                           parent_selection_reason=reason, selection_probabilities=primary["probabilities"],
                           crossover_strategy=crossover, mutation_strategy=mutation)
            for path in self.PATH_ORDER:
                if any(record["path"] == path for record in context["paths"]):
                    continue
                strategy = {"crossover": crossover, "mutation": mutation, "greedy": {}}[path]
                work = context["route_work"].setdefault(path, {"attempts": []})
                max_attempts = int(self.csm_config.get("code_retries", 1)) + 1
                while True:
                    if "record" not in work and len(work["attempts"]) >= max_attempts:
                        context["paths"].append({"path": path, "status": "failed",
                            "error": work.get("error_feedback", "Code request interrupted before a result was saved."),
                            "attempts": work["attempts"], "accepted": False})
                        del context["route_work"][path]
                        _write_json(generation_path, context)
                        break
                    attempt = len(work["attempts"]) + (0 if "record" in work else 1)
                    try:
                        if "record" not in work:
                            save_phase("stage2_code_generation", path, attempt)
                            work["attempts"].append({"attempt": attempt, "status": "running"})
                            _write_json(generation_path, context)
                            name, source, record = self._generate_candidate(path=path, diagnosis=diagnosis,
                                strategy=strategy, parents=parents if path == "crossover" else [],
                                error_feedback=work.get("error_feedback", ""))
                            name = safe_name(f"t{attempt}_{name}", name)
                            record["name"] = name
                            source_path = self.run_dir / "candidate_sources" / f"generation_{generation:03d}" / path / f"{name}.py"
                            source_path.parent.mkdir(parents=True, exist_ok=True)
                            source_path.write_bytes(source.encode("utf-8"))
                            record["source_file"] = str(source_path.relative_to(self.run_dir))
                            work["record"] = record
                            _write_json(generation_path, context)
                        record = work["record"]
                        source = self._load_candidate_source(record)
                        save_phase("screening", path, attempt)
                        if "screening" not in work:
                            work["screening"] = self._screen(record["name"], source)
                            _write_json(generation_path, context)
                        else:
                            self._verified_screening_score(record["name"], source, work["screening"])
                        performance = work["screening"]
                    except (ImplementationError, EvaluationError, LLMError) as exc:
                        failure = f"{type(exc).__name__}: {exc}"
                        failed_source = getattr(exc, "source", None)
                        if failed_source is None and "record" in work:
                            failed_source = self._load_candidate_source(work["record"])
                        kind = ("request_failed" if isinstance(exc, LLMError) else
                                "timeout" if isinstance(exc, EvaluationTimeout) else "implementation_failed")
                        work["error_feedback"] = json.dumps({"failure": failure, "kind": kind,
                            "phase": context["current_phase"], "failed_source": failed_source}, ensure_ascii=False)
                        work["attempts"][-1].update(status=kind, error=failure,
                                                   failed_phase=context["current_phase"])
                        work.pop("record", None)
                        work.pop("screening", None)
                        _write_json(generation_path, context)
                        continue
                    # The reference generates a description after valid evaluation.
                    # A description failure prevents library admission, not evaluation,
                    # and must never regenerate an already evaluated implementation.
                    if "profile" not in work:
                        save_phase("profile_generation", path, attempt)
                        if work.get("profile_requested"):
                            work["profile"] = {}
                            work["profile_error"] = "Description request interrupted before its result was saved."
                        else:
                            work["profile_requested"] = True
                            _write_json(generation_path, context)
                            try:
                                work["profile"] = self.agents["profile"].describe(task, record["name"], source)
                            except (LLMError, ValueError) as exc:
                                work["profile"] = {}
                                work["profile_error"] = f"{type(exc).__name__}: {exc}"
                        _write_json(generation_path, context)
                    accepted, decision_reason, replaced = self.library.preview_acceptance(
                        path=path, name=record["name"], performance=performance)
                    if work.get("profile_error"):
                        accepted, decision_reason, replaced = False, "Description unavailable; measured candidate retained outside active library.", ""
                        record["profile_error"] = work["profile_error"]
                    record.update(profile=work["profile"], screening=performance, accepted=accepted,
                        decision_reason=decision_reason, replaced=replaced, attempt=len(work["attempts"]),
                        attempts=work["attempts"])
                    work["attempts"][-1]["status"] = "complete"
                    # Commit the evidence first. On restart, replay it exactly once from the start snapshot.
                    context["paths"].append(record)
                    del context["route_work"][path]
                    _write_json(generation_path, context)
                    if not work.get("profile_error"):
                        self.library.accept(path=path, name=record["name"], source=source,
                            profile=work["profile"], performance=performance, generation=generation)
                    break
            context.update(status="complete", current_phase="complete", current_path=None, current_attempt=None,
                best_after_generation=self.library.best_name(),
                best_score_after_generation=self.library.P[self.library.best_name()]["score"],
                ended_at_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=context.get("elapsed_seconds", 0) + time.perf_counter() - started)
            _write_json(generation_path, context)
            self.history.append({key: context[key] for key in ("generation", "best_after_generation",
                "best_score_after_generation", "paths", "elapsed_seconds")})
            _write_json(self.history_path, self.history)
            _write_json(self.run_dir / "checkpoint.json", {"completed_generation": generation,
                "selected_optimizer": self.library.best_name(),
                "selected_score": context["best_score_after_generation"]})
            self._write_manifest("searching", active_generation=None, active_generation_attempt=None)
            checkpoint_path.unlink(missing_ok=True)
            self.llm.set_context(generation_id=None, phase="idle")
            return context
        except Exception as exc:
            context.update(status="failed", failed_phase=context.get("current_phase"),
                error_type=type(exc).__name__, error_message=str(exc),
                ended_at_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=context.get("elapsed_seconds", 0) + time.perf_counter() - started)
            _write_json(generation_path, context)
            self._write_manifest("searching", active_generation=generation,
                active_generation_attempt=generation_attempt, generation_failure_phase=context.get("current_phase"),
                generation_error_type=type(exc).__name__, generation_error_message=str(exc))
            raise

    def _load_candidate_source(self, record: dict[str, Any]) -> str:
        path = (self.run_dir / record["source_file"]).resolve()
        path.relative_to(self.run_dir)
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != record["source_sha256"]:
            raise RunnerError("Candidate source hash mismatch.")
        return source.decode("utf-8")

    def _select_primary(self, generation: int) -> dict[str, Any]:
        scores = {name: float(item["score"]) for name, item in self.library.P.items()}
        if len(scores) < 2 or not all(math.isfinite(value) for value in scores.values()):
            raise RunnerError("Parent selection requires two finite measured scores.")
        low, high = min(scores.values()), max(scores.values())
        weights = {name: (high - value) / (high - low) + 0.1 if high > low else 1.0
                   for name, value in scores.items()}
        total = sum(weights.values())
        probabilities = {name: value / total for name, value in weights.items()}
        name = random.Random(_seed(f"{self.task_id}|{generation}|primary")).choices(
            list(weights), weights=list(weights.values()), k=1)[0]
        return {"name": name, "probabilities": probabilities}

    def run_search(self, generations: int) -> Path:
        if generations < 1:
            raise ValueError("Generations must be positive.")
        if (self.run_dir / "formal_selection.json").is_file() and generations > len(self.history):
            raise RunnerError("Formal evaluation has started; continue it without adding CSM generations.")
        self.initialize()
        self._discard_incomplete_generation()
        if len(self.library.names()) < 2:
            raise RunnerError("CSM requires at least two active optimizers.")
        while len(self.history) < generations:
            self._run_generation(len(self.history) + 1)
        self._write_manifest("search_complete", configured_generations=generations)
        return self.run_dir

    def _discard_incomplete_generation(self) -> None:
        """At process restart, discard the unfinished generation and restore its start state."""
        generation = len(self.history) + 1
        journal = self.run_dir / "generations" / f"generation_{generation:03d}.json"
        checkpoint = self.run_dir / "generation_checkpoints" / journal.name
        source_dir = self.run_dir / "candidate_sources" / f"generation_{generation:03d}"
        targets = [path for file in (journal, checkpoint) for path in (file, file.with_suffix(".json.part"))]
        targets.append(source_dir)
        prefix = re.compile(rf"^t\d+_g{generation}_")
        targets.extend(path for path in (self.run_dir / "screening_runs").iterdir() if prefix.match(path.name))
        if not any(path.exists() for path in targets):
            return
        if journal.is_file():
            try:
                detail = json.loads(journal.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                detail = {}
            if detail.get("status") == "complete":
                # A complete journal may precede its history commit. Replay it normally.
                return
        if checkpoint.is_file():
            snapshot = json.loads(checkpoint.read_text(encoding="utf-8"))
        elif not self.history:
            initial = json.loads((self.run_dir / "initial_library.json").read_text(encoding="utf-8"))
            snapshot = {"capacity": initial["capacity"], "E": [],
                "P": {item["name"]: {"source": item["source"], "score": item["performance"]["score"]}
                      for item in initial["optimizers"]},
                "R": {item["name"]: {"profile": item["profile"], "performance": item["performance"]}
                      for item in initial["optimizers"]}}
        else:
            raise RunnerError("Interrupted generation has no start checkpoint; cannot safely restore its library.")
        self.library.restore(snapshot)
        calls = self.run_dir / "agent_calls.jsonl"
        kept_calls = []
        if calls.is_file():
            lines = calls.read_text(encoding="utf-8").splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if index != len(lines) - 1:
                        raise RunnerError("Agent call metadata is corrupt before the interrupted tail.")
                    continue
                if int(record.get("generation_id") or 0) < generation:
                    kept_calls.append(line)
            targets.append(calls)
        self.library.save()
        _recycle_paths(targets, self.run_dir)
        if kept_calls:
            calls.write_text("".join(kept_calls), encoding="utf-8")
        self._write_manifest("initialized" if not self.history else "searching")
        print(json.dumps({"event": "restored_complete_generation", "task_id": self.task_id,
                          "completed_generations": len(self.history), "next_generation": generation}), flush=True)

    def run_formal_evaluation(self) -> Path:
        if not self.library.names() or not self.history:
            raise RunnerError("Run at least one complete CSM generation before formal evaluation.")
        self.verify_initialization()
        initial = json.loads((self.run_dir / "initial_library.json").read_text(encoding="utf-8"))
        screened = []
        for item in initial["optimizers"]:
            if hashlib.sha256(item["source"].encode("utf-8")).hexdigest() != item["source_sha256"]:
                raise RunnerError(f"Initial source hash mismatch: {item['name']}")
            screened.append((float(item["performance"]["score"]), item["name"], item["source_sha256"], item["source"]))
        for generation in self.history:
            detail = json.loads((self.run_dir / "generations" / f"generation_{generation['generation']:03d}.json").read_text(encoding="utf-8"))
            if (detail.get("status") != "complete"
                or [item["path"] for item in detail["paths"]] != list(self.PATH_ORDER)):
                raise RunnerError("Cannot freeze a selection from an incomplete generation.")
            for item in detail["paths"]:
                if item.get("status") == "failed":
                    if ("screening" in item or item.get("accepted") is not False
                            or not item.get("error") or not item.get("attempts")):
                        raise RunnerError("Failed route has inconsistent evaluation evidence.")
                    continue
                if "screening" not in item:
                    raise RunnerError("Successful route is missing its screening evidence.")
                candidate_path = (self.run_dir / item["source_file"]).resolve()
                candidate_path.relative_to(self.run_dir)
                candidate_bytes = candidate_path.read_bytes()
                if hashlib.sha256(candidate_bytes).hexdigest() != item["source_sha256"]:
                    raise RunnerError(f"Candidate source hash mismatch: {item['name']}")
                candidate_source = candidate_bytes.decode("utf-8")
                score = self._verified_screening_score(item["name"], candidate_source, item["screening"])
                screened.append((score, item["name"], item["source_sha256"], candidate_source))
        if not screened or any(not math.isfinite(item[0]) for item in screened):
            raise RunnerError("Search evidence has missing or non-finite screening scores.")
        best_score, selected_name, source_hash, source = min(screened, key=lambda item: item[0])
        total_trials = int(self.protocol["formal_trials"])
        progress_path = self.run_dir / "formal_progress.json"
        progress: dict[str, Any] = {
            "task_id": self.task_id,
            "status": "preparing",
            "selected_optimizer": selected_name,
            "selected_source_sha256": source_hash,
            "total_trials": total_trials,
            "completed_trials": [],
            "current_trial": None,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(progress_path, progress)
        self._write_manifest(
            "formalizing",
            selected_optimizer=selected_name,
            total_formal_trials=total_trials,
            completed_formal_trials=0,
        )
        selection_path = self.run_dir / "formal_selection.json"
        if selection_path.is_file():
            previous = json.loads(selection_path.read_text(encoding="utf-8"))
            if previous.get("source_sha256") != source_hash:
                raise RunnerError("The selected optimizer changed after formal evaluation started; create a new run directory.")
        else:
            _write_json(selection_path, {
                "selected_optimizer": selected_name,
                "source_sha256": source_hash,
                "selection_rule": "minimum measured screening score across the full search including initial library",
                "screening_score": best_score,
                "completed_generations": len(self.history),
                "screened_candidates_verified": len(screened),
                "protocol": "20 official paired trials, 10 shared starts, 100 sequential evaluations",
            })
        (self.run_dir / "selected_optimizer.py").write_bytes(source.encode("utf-8"))
        try:
            benchmark = RecobBenchmark(self.task_id, include_baselines=True)
            for trial in range(total_trials):
                benchmark.verify_oracle(trial)
            baselines = load_official_baselines(benchmark)
        except Exception as exc:
            progress.update({
                "status": "failed",
                "failed_stage": "official_data_validation",
                "error_type": type(exc).__name__,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            _write_json(progress_path, progress)
            self._write_manifest(
                "formal_failed",
                selected_optimizer=selected_name,
                formal_failed_stage="official_data_validation",
                formal_error_type=type(exc).__name__,
            )
            raise
        formal_dir = self.run_dir / "formal_runs"
        run_sets = dict(baselines)
        run_sets["csm_evolve"] = {}
        progress["status"] = "running"
        progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(progress_path, progress)
        for trial in range(total_trials):
            trial_id = f"trial_{trial:02d}"
            output = formal_dir / f"{trial_id}.json"
            progress["current_trial"] = {"trial_id": trial_id, "status": "running"}
            progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _write_json(progress_path, progress)
            self._write_manifest(
                "formalizing",
                selected_optimizer=selected_name,
                total_formal_trials=total_trials,
                completed_formal_trials=len(progress["completed_trials"]),
                current_formal_trial=trial_id,
            )
            try:
                if output.is_file():
                    record = json.loads(output.read_text(encoding="utf-8"))
                else:
                    initial_x, initial_y = benchmark.official_initial_data(trial)
                    record = run_trial(
                        task_id=self.task_id,
                        candidate_source=source,
                        trial_id=trial_id,
                        initial_x=initial_x,
                        initial_y=initial_y,
                        sequential_evaluations=self.protocol["sequential_evaluations"],
                        timeout_seconds=self.protocol["per_run_timeout_seconds"],
                        seed=optimizer_seed(
                            self.task_id, trial_id, "csm_evolve",
                        ),
                    )
                    record["algorithm"] = "csm_evolve"
                    record["selected_optimizer"] = selected_name
                    _write_json(output, record)
                if record.get("status") != "complete" or record.get("evaluations") != 110:
                    raise RunnerError(f"Formal trial is incomplete: {trial_id}")
                if record.get("selected_optimizer") != selected_name:
                    raise RunnerError(f"Formal trial used a different selected optimizer: {trial_id}")
                if record.get("source_sha256") != source_hash:
                    raise RunnerError(f"Formal trial source hash mismatch: {trial_id}")
                history = record.get("history", [])
                initial_x, initial_y = benchmark.official_initial_data(trial)
                if len(history) != 110 or [row.get("evaluation_index") for row in history] != list(range(1, 111)):
                    raise RunnerError(f"Formal trial evaluation sequence is invalid: {trial_id}")
                if any(history[i]["x"] != initial_x[i] or history[i]["y"] != initial_y[i] for i in range(10)):
                    raise RunnerError(f"Formal trial initial observations changed: {trial_id}")
            except Exception:
                progress.update({
                    "status": "pending",
                    "current_trial": None,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                progress.pop("error_type", None)
                _write_json(progress_path, progress)
                self._write_manifest(
                    "formalizing",
                    selected_optimizer=selected_name,
                    total_formal_trials=total_trials,
                    completed_formal_trials=len(progress["completed_trials"]),
                )
                raise
            run_sets["csm_evolve"][trial_id] = record["history"]
            progress["completed_trials"].append({
                "trial_id": trial_id,
                "status": "complete",
                "evaluations": record["evaluations"],
                "record_file": str(output.relative_to(self.run_dir)),
                "record_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            })
            progress["current_trial"] = None
            progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _write_json(progress_path, progress)
            self._write_manifest(
                "formalizing",
                selected_optimizer=selected_name,
                total_formal_trials=total_trials,
                completed_formal_trials=len(progress["completed_trials"]),
            )
        trial_metrics, summary, metadata = benchmark_metrics(benchmark, run_sets)
        report_dir = self.run_dir / "results" / source_hash[:12]
        report_dir.mkdir(parents=True, exist_ok=True)
        trial_metrics.to_csv(report_dir / "per_trial_metrics.csv", index=False)
        summary.to_csv(report_dir / "task_summary.csv", index=False)
        _write_json(report_dir / "paired_tests.json", metadata)
        self._write_formal_history_csv(benchmark, run_sets, report_dir / "evaluation_history.csv")
        self._write_report(benchmark, summary, metadata, report_dir / "report.md", selected_name)
        progress.update({
            "status": "complete",
            "current_trial": None,
            "results_dir": str(report_dir.relative_to(self.run_dir)),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        _write_json(progress_path, progress)
        self._write_manifest(
            "formal_evaluation_complete",
            selected_optimizer=selected_name,
            total_formal_trials=total_trials,
            completed_formal_trials=len(progress["completed_trials"]),
            results_dir=str(report_dir.relative_to(self.run_dir)),
        )
        return report_dir

    @staticmethod
    def _write_formal_history_csv(
        benchmark: RecobBenchmark,
        runs: dict[str, dict[str, list[dict[str, Any]]]],
        path: Path,
    ) -> None:
        rows = []
        for trial_id, history in runs["csm_evolve"].items():
            for item in history:
                row = {
                    "trial_id": trial_id,
                    "evaluation": item["evaluation_index"],
                    "evaluation_index": item["evaluation_index"],
                    "phase": "initial" if item["phase"] == "initial" else "optimization",
                    "is_initial_design": item["phase"] == "initial",
                    "candidate_json": json.dumps(item["x"], ensure_ascii=False),
                    "suggestion_seconds": item.get("suggestion_seconds", 0.0),
                    "evaluation_seconds": item.get("evaluation_seconds", 0.0),
                    "status": "ok",
                }
                row.update(item["x"])
                row.update(item["y"])
                row["objective_value"] = item["y"][benchmark.objective_names[0]]
                rows.append(row)
        pd.DataFrame(rows).sort_values(["trial_id", "evaluation_index"]).to_csv(path, index=False)

    @staticmethod
    def _write_report(
        benchmark: RecobBenchmark,
        summary: pd.DataFrame,
        metadata: dict[str, Any],
        path: Path,
        selected_name: str,
    ) -> None:
        lines = [
            f"# RECOB CSM-Evolve 结果：{benchmark.task_id}",
            "",
            f"筛选后选用的优化器：`{selected_name}`。",
            "",
            "该优化器在全部 20 个正式配对 trial 上评测。筛选阶段使用独立设计，且与正式测试数据分开保存。",
            "",
            "## 任务对比",
            "",
            "| 算法 | 平均排名 | 主指标 | 次指标 |",
            "|---|---:|---:|---:|",
        ]
        for row in summary.to_dict(orient="records"):
            final = f"{row['anytime_score_mean']:.6g} ± {row['anytime_score_std']:.3g}"
            anytime = f"{row['final_score_mean']:.6g} ± {row['final_score_std']:.3g}"
            lines.append(f"| {row['algorithm']} | {row['mean_rank']:.3f} | {final} | {anytime} |")
        lines.extend([
            "",
            "## CSM 与全部正式基线的配对比较",
            "",
            "| 基线 | CSM − 基线均值 | 胜/平/负 | 双侧精确 p | Holm p |",
            "|---|---:|---:|---:|---:|",
        ])
        for comparison in metadata["paired_tests"]:
            lines.append(
                f"| {comparison['baseline']} | {comparison['mean_paired_difference']:+.6g} | "
                f"{comparison['wins']}/{comparison['ties']}/{comparison['losses']} | "
                f"{comparison['paired_p_value']:.4g} | {comparison['holm_p_value']:.4g} |"
            )
        lines.extend([
            "",
            "## 正式基线配对核对",
            "",
        ])
        lines.append("所有正式基线在共享初始输入上的响应均与冻结 oracle 在既定容差内一致；原始历史未被修改。")
        lines.extend([
            "",
            "主指标为 RECOB Anytime Score，次指标为 Final Score。任务排名只用于描述本任务。配对检验是探索性比较，不能单独证明套件级优势。",
            "",
            f"配对指标：`{metadata['primary_metric']}`；{metadata['statistical_test']}。归一化范围：{metadata['normalization_scope']}。",
        ])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
