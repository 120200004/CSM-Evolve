from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from statistics import mean, pstdev, stdev
from typing import Any, Callable

from scipy.stats import binomtest

from .assets import OUTPUT_ROOT
from .runner import CSMRunner, _write_json, framework_sha256


class SuiteError(RuntimeError):
    pass


class SuiteRunner:
    """Schedule isolated RECOB tasks and aggregate their official comparisons."""

    SEARCH_WORKERS = 6
    FORMAL_WORKERS = 3
    INITIALIZATION_WORKERS = 6

    def __init__(
        self,
        run_dir: str | Path,
        config: dict[str, Any],
        single_tasks: list[str],
        *,
        resume: bool = False,
    ):
        self.run_dir = Path(run_dir).resolve()
        try:
            self.run_dir.relative_to(OUTPUT_ROOT.resolve())
        except ValueError as exc:
            raise SuiteError("Suite output must stay inside outputs/recob_csm_agent.") from exc
        self.config = config
        self.generations = int(config["csm"]["generations"])
        self.categories = {task_id: "single_objective" for task_id in single_tasks}
        if not self.categories or len(self.categories) != len(single_tasks):
            raise SuiteError("The RECOB task list is empty or contains duplicate task IDs.")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", task_id) for task_id in self.categories):
            raise SuiteError("RECOB task IDs contain unsupported path characters.")
        self.task_order = list(self.categories)
        self.manifest_path = self.run_dir / "suite_manifest.json"
        if resume and not self.manifest_path.is_file():
            raise SuiteError(f"No saved suite run exists in {self.run_dir}.")
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and not resume:
            raise SuiteError(f"Suite directory is not empty; use a new directory or resume it: {self.run_dir}")
        if resume:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.manifest.setdefault("parallel_formal_limit", self.FORMAL_WORKERS)
            self._validate_manifest()
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.manifest = {
                "harness_protocol_version": CSMRunner.PROTOCOL_VERSION,
                "framework_sha256": framework_sha256(),
                "config": self.config,
                "repository": config["benchmark"]["repository"],
                "revision": config["benchmark"]["revision"],
                "model": config["llm"]["model"],
                "endpoint": config["llm"]["endpoint"],
                "generations_per_task": self.generations,
                "parallel_task_limit": self.SEARCH_WORKERS,
                "parallel_formal_limit": self.FORMAL_WORKERS,
                "task_order": self.task_order,
                "tasks": {
                    task_id: {"category": category, "status": "pending"}
                    for task_id, category in self.categories.items()
                },
                "status": "created",
            }
            self._save()

    def _validate_manifest(self) -> None:
        expected = {
            "harness_protocol_version": CSMRunner.PROTOCOL_VERSION,
            "framework_sha256": framework_sha256(),
            "config": self.config,
            "repository": self.config["benchmark"]["repository"],
            "revision": self.config["benchmark"]["revision"],
            "model": self.config["llm"]["model"],
            "endpoint": self.config["llm"]["endpoint"],
            "parallel_task_limit": self.SEARCH_WORKERS,
            "parallel_formal_limit": self.FORMAL_WORKERS,
            "task_order": self.task_order,
        }
        if any(self.manifest.get(key) != value for key, value in expected.items()):
            raise SuiteError("Saved suite settings differ from the current RECOB configuration.")
        if set(self.manifest.get("tasks", {})) != set(self.categories):
            raise SuiteError("Saved suite task state is incomplete or has unexpected tasks.")
        if self.manifest.get("generations_per_task") != self.generations:
            raise SuiteError("Cannot change generations after a suite starts; start a fresh experiment.")

    def _save(self, status: str | None = None) -> None:
        if status is not None:
            self.manifest["status"] = status
        _write_json(self.manifest_path, self.manifest)

    def _task_dir(self, task_id: str) -> Path:
        return self.run_dir / "tasks" / task_id

    def _has_incomplete_generation(self, task_id: str) -> bool:
        """Recognize unfinished journals and checkpoints without matching journals."""
        generations_dir = self._task_dir(task_id) / "generations"
        checkpoints_dir = self._task_dir(task_id) / "generation_checkpoints"
        journals: dict[int, dict[str, Any]] = {}
        for journal_path in generations_dir.glob("generation_*.json"):
            try:
                journal = json.loads(journal_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return True
            match = re.fullmatch(r"generation_(\d+)\.json", journal_path.name)
            if not match or journal.get("generation") != int(match.group(1)):
                return True
            journals[int(match.group(1))] = journal
            if journal.get("status") != "complete":
                return True
        for checkpoint_path in checkpoints_dir.glob("generation_*.json"):
            match = re.fullmatch(r"generation_(\d+)\.json", checkpoint_path.name)
            if not match:
                return True
            journal = journals.get(int(match.group(1)))
            if journal is None:
                return True
        return False

    def _resume_stage(self, task_id: str, entry: dict[str, Any]) -> str:
        status = entry.get("status")
        if status in {"formal_pending", "formalizing"} or (
            status == "failed" and entry.get("failed_stage") == "formal"
        ):
            return "formal"
        task_manifest_path = self._task_dir(task_id) / "run_manifest.json"
        if task_manifest_path.is_file():
            task_manifest = json.loads(task_manifest_path.read_text(encoding="utf-8"))
            if int(task_manifest.get("completed_generations", 0)) >= self.generations:
                return "formal"
        return "search"

    def _search_task(self, task_id: str, preflight: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
        preflight_result = preflight(task_id)
        task_dir = self._task_dir(task_id)
        task_manifest = task_dir / "run_manifest.json"
        runner = CSMRunner(task_id, task_dir, self.config, resume=task_manifest.is_file())
        runner.run_search(self.generations)
        return {
            "selected_optimizer": runner.library.best_name(),
            "completed_generations": len(runner.history),
            "preflight": preflight_result,
        }

    def _formal_task(self, task_id: str) -> dict[str, Any]:
        task_dir = self._task_dir(task_id)
        runner = CSMRunner(task_id, task_dir, self.config, resume=True)
        result_dir = runner.run_formal_evaluation()
        return {
            "selected_optimizer": json.loads((task_dir / "formal_selection.json").read_text(encoding="utf-8"))["selected_optimizer"],
            "results_dir": str(result_dir.relative_to(self.run_dir)),
        }

    def _print_event(self, event: dict[str, Any]) -> None:
        print(json.dumps(event, ensure_ascii=False), flush=True)

    def initialize(self) -> Path:
        """Initialize every task and stop; never submit search or formal work."""
        self.manifest["search_authorized"] = False
        self._save("initializing_only")

        def initialize_task(task_id: str) -> dict[str, Any]:
            task_dir = self._task_dir(task_id)
            runner = CSMRunner(task_id, task_dir, self.config,
                               resume=(task_dir / "run_manifest.json").is_file())
            if runner.history or any((task_dir / "generation_checkpoints").glob("*.json")):
                raise SuiteError(f"Initialization-only requires a task without search history: {task_id}.")
            runner.initialize()
            return runner.verify_initialization()

        failed = []
        with ThreadPoolExecutor(max_workers=self.INITIALIZATION_WORKERS, thread_name_prefix="recob-init") as pool:
            futures = {pool.submit(initialize_task, task): task for task in self.task_order}
            for future in as_completed(futures):
                task = futures[future]
                entry = self.manifest["tasks"][task]
                try:
                    entry.update(future.result())
                except Exception as exc:
                    failed.append(task)
                    entry.update(status="initialization_failed", error=f"{type(exc).__name__}: {exc}")
                else:
                    entry["status"] = "initialized_waiting_for_user"
                    entry.pop("error", None)
                self._save()
                self._print_event({"event": entry["status"], "task_id": task,
                                   "completed_tasks": sum(item["status"] == "initialized_waiting_for_user"
                                                          for item in self.manifest["tasks"].values()),
                                   "error": entry.get("error")})
        self._save("initialization_failed" if failed else "initialized_waiting_for_user")
        if failed:
            raise SuiteError("Initialization failed: " + ", ".join(failed) + ". Resume initialization only.")
        return self.run_dir

    def run(self, preflight: Callable[[str], dict[str, Any]]) -> Path:
        self.manifest["search_authorized"] = True
        pending_search: list[str] = []
        recovery_search: list[str] = []
        pending_formal: list[str] = []
        for task_id in self.task_order:
            entry = self.manifest["tasks"][task_id]
            needs_recovery = self._has_incomplete_generation(task_id)
            if entry.get("status") == "complete" and self._saved_report_exists(entry):
                continue
            stage = self._resume_stage(task_id, entry) if self._task_dir(task_id).exists() else "search"
            if stage == "search":
                (recovery_search if needs_recovery else pending_search).append(task_id)
            else:
                pending_formal.append(task_id)
            entry.update({
                "category": self.categories[task_id],
                "status": "pending" if stage == "search" else "formal_pending",
            })
            entry.pop("failed_stage", None)
            entry.pop("error", None)

        # Resume incomplete tasks before admitting later tasks.
        pending_search = recovery_search + pending_search
        # A task keeps its slot through formal evaluation. Admit the next
        # search only after a full task finishes, not when its search ends.
        in_flight = set(pending_formal)

        self._save("running")
        active: dict[Future[dict[str, Any]], tuple[str, str]] = {}
        failed_tasks: list[str] = []

        def submit(task_id: str, stage: str) -> None:
            in_flight.add(task_id)
            entry = self.manifest["tasks"][task_id]
            entry.update({"status": "searching" if stage == "search" else "formalizing"})
            self._save()
            active_search = sum(item_stage == "search" for _, item_stage in active.values()) + int(stage == "search")
            active_formal = sum(item_stage == "formal" for _, item_stage in active.values()) + int(stage == "formal")
            self._print_event({
                "event": "task_started",
                "task_id": task_id,
                "stage": stage,
                "active_search_tasks": active_search,
                "parallel_search_limit": self.SEARCH_WORKERS,
                "active_formal_tasks": active_formal,
                "parallel_formal_limit": self.FORMAL_WORKERS,
            })
            future = (
                search_executor.submit(self._search_task, task_id, preflight)
                if stage == "search"
                else formal_executor.submit(self._formal_task, task_id)
            )
            active[future] = (task_id, stage)

        with (
            ThreadPoolExecutor(max_workers=self.SEARCH_WORKERS, thread_name_prefix="recob-search") as search_executor,
            ThreadPoolExecutor(max_workers=self.FORMAL_WORKERS, thread_name_prefix="recob-formal") as formal_executor,
        ):
            while pending_search or pending_formal or active:
                active_search = sum(stage == "search" for _, stage in active.values())
                while active_search < self.SEARCH_WORKERS and pending_search:
                    if pending_search[0] not in in_flight and len(in_flight) >= self.SEARCH_WORKERS:
                        break
                    submit(pending_search.pop(0), "search")
                    active_search += 1
                active_formal = sum(stage == "formal" for _, stage in active.values())
                while active_formal < self.FORMAL_WORKERS and pending_formal:
                    submit(pending_formal.pop(0), "formal")
                    active_formal += 1
                if not active:
                    break
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    task_id, stage = active.pop(future)
                    entry = self.manifest["tasks"][task_id]
                    try:
                        result = future.result()
                    except Exception as exc:
                        entry.update({
                            "status": "failed",
                            "failed_stage": stage,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        in_flight.discard(task_id)
                        failed_tasks.append(task_id)
                        self._print_event({"event": "task_failed", "task_id": task_id, "stage": stage,
                                           "error": entry["error"]})
                    else:
                        entry.update(result)
                        entry.pop("error", None)
                        entry.pop("failed_stage", None)
                        failed_tasks[:] = [failed for failed in failed_tasks if failed != task_id]
                        if stage == "search":
                            entry["status"] = "formal_pending"
                            pending_formal.append(task_id)
                            self._print_event({
                                "event": "search_complete",
                                "task_id": task_id,
                                "completed_generations": result["completed_generations"],
                                "next_queued_search": pending_search[0] if pending_search else None,
                            })
                        else:
                            entry["status"] = "complete"
                            in_flight.discard(task_id)
                            self._print_event({"event": "task_complete", "task_id": task_id,
                                               "results_dir": result["results_dir"]})
                    self._save()

        if failed_tasks:
            self._save("partial_failed")
            raise SuiteError(
                "Some tasks failed: " + ", ".join(failed_tasks)
                + ". Their saved task directories can be resumed."
            )
        result_dir = self._aggregate()
        self.manifest["results_dir"] = str(result_dir.relative_to(self.run_dir))
        self._save("complete")
        return result_dir

    def _saved_report_exists(self, entry: dict[str, Any]) -> bool:
        relative = entry.get("results_dir")
        if not isinstance(relative, str):
            return False
        path = (self.run_dir / relative).resolve()
        try:
            path.relative_to(self.run_dir)
        except ValueError:
            return False
        task_dir = path.parent.parent
        required = ("task_summary.csv", "per_trial_metrics.csv", "paired_tests.json", "report.md")
        if not all((path / name).is_file() for name in required):
            return False
        progress_path = task_dir / "formal_progress.json"
        if not progress_path.is_file():
            return False
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        expected = {f"trial_{index:02d}" for index in range(self.config["protocol"]["formal_trials"])}
        return (
            progress.get("status") == "complete"
            and {item.get("trial_id") for item in progress.get("completed_trials", [])} == expected
            and all((task_dir / "formal_runs" / f"{trial_id}.json").is_file() for trial_id in expected)
        )

    def _audit_task_results(
        self, task_id: str, result_dir: Path, rows: list[dict[str, str]], paired: dict[str, Any],
    ) -> None:
        """Reject partial or changed formal evidence before suite reporting."""
        task_dir = self._task_dir(task_id)
        selection = json.loads((task_dir / "formal_selection.json").read_text(encoding="utf-8"))
        source_hash = selection["source_sha256"]
        if hashlib.sha256((task_dir / "selected_optimizer.py").read_bytes()).hexdigest() != source_hash:
            raise SuiteError(f"Frozen optimizer source changed: {task_id}.")
        progress = json.loads((task_dir / "formal_progress.json").read_text(encoding="utf-8"))
        expected = {f"trial_{index:02d}" for index in range(self.config["protocol"]["formal_trials"])}
        completed = progress.get("completed_trials", [])
        if (progress.get("status") != "complete" or len(completed) != len(expected)
            or {item.get("trial_id") for item in completed} != expected):
            raise SuiteError(f"Formal trial progress is incomplete: {task_id}.")
        for item in completed:
            trial_id = item["trial_id"]
            file = task_dir / "formal_runs" / f"{trial_id}.json"
            raw = file.read_bytes()
            record = json.loads(raw)
            history = record.get("history", [])
            if (hashlib.sha256(raw).hexdigest() != item.get("record_sha256")
                or record.get("trial_id") != trial_id
                or record.get("selected_optimizer") != selection["selected_optimizer"]
                or record.get("source_sha256") != source_hash
                or record.get("status") != "complete"
                or len(history) != 110
                or [step.get("evaluation_index") for step in history] != list(range(1, 111))):
                raise SuiteError(f"Formal trial evidence is incomplete or changed: {task_id}/{trial_id}.")
        with (result_dir / "per_trial_metrics.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            trial_rows = list(csv.DictReader(handle))
        metric = "anytime_score"
        metric_columns = (
            ("anytime_score", "anytime_score_mean", "anytime_score_std"),
            ("final_score", "final_score_mean", "final_score_std"),
        )
        if len({row["algorithm"] for row in rows}) != len(rows):
            raise SuiteError(f"Duplicate algorithm in task summary: {task_id}.")
        if len(trial_rows) != len(rows) * len(expected):
            raise SuiteError(f"Per-trial metric coverage is incomplete: {task_id}.")
        per_algorithm: dict[str, dict[str, float]] = {}
        for row in rows:
            records = [item for item in trial_rows if item["algorithm"] == row["algorithm"]]
            if len(records) != len(expected) or {item["trial_id"] for item in records} != expected:
                raise SuiteError(f"Per-trial metric coverage is incomplete: {task_id}/{row['algorithm']}.")
            per_algorithm[row["algorithm"]] = {item["trial_id"]: float(item[metric]) for item in records}
            for trial_metric, summary_mean, summary_std in metric_columns:
                values = [float(item[trial_metric]) for item in records]
                if (not all(math.isfinite(value) for value in values)
                    or not math.isclose(mean(values), float(row[summary_mean]), rel_tol=1e-9, abs_tol=1e-10)
                    or not math.isclose(stdev(values), float(row[summary_std]), rel_tol=1e-9, abs_tol=1e-10)):
                    raise SuiteError(f"Task summary disagrees with per-trial metrics: {task_id}/{row['algorithm']}.")
        comparisons = paired.get("paired_tests", [])
        baselines = set(per_algorithm) - {"csm_evolve"}
        expected_baselines = set(self.manifest["tasks"][task_id].get("preflight", {}).get("official_baseline_algorithms", []))
        if (paired.get("primary_metric") != metric or "csm_evolve" not in per_algorithm
            or not expected_baselines or baselines != expected_baselines
            or len(comparisons) != len(baselines)
            or {item.get("baseline") for item in comparisons} != baselines):
            raise SuiteError(f"Paired comparisons are incomplete: {task_id}.")
        tolerance = 1.0
        raw_p = []
        for item in comparisons:
            differences = [per_algorithm["csm_evolve"][trial] - per_algorithm[item["baseline"]][trial]
                           for trial in sorted(expected)]
            wins = sum(value > tolerance for value in differences)
            losses = sum(value < -tolerance for value in differences)
            ties = len(expected) - wins - losses
            p_value = float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
            if (item.get("candidate") != "csm_evolve" or item.get("metric") != metric
                or item.get("wins") != wins or item.get("losses") != losses or item.get("ties") != ties
                or not math.isclose(float(item["tie_tolerance"]), tolerance, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(float(item["paired_p_value"]), p_value, rel_tol=1e-9, abs_tol=1e-12)
                or not math.isclose(float(item["mean_paired_difference"]), mean(differences), rel_tol=1e-9, abs_tol=1e-10)):
                raise SuiteError(f"Paired comparison disagrees with per-trial metrics: {task_id}/{item['baseline']}.")
            raw_p.append(p_value)
        adjusted = 0.0
        for rank, index in enumerate(sorted(range(len(raw_p)), key=raw_p.__getitem__)):
            adjusted = max(adjusted, min(1.0, (len(raw_p) - rank) * raw_p[index]))
            if not math.isclose(float(comparisons[index]["holm_p_value"]), adjusted, rel_tol=1e-9, abs_tol=1e-12):
                raise SuiteError(f"Holm correction disagrees with paired tests: {task_id}.")

    def _aggregate(self) -> Path:
        task_rank_rows: list[dict[str, Any]] = []
        task_comparisons: list[dict[str, Any]] = []
        all_paired_tests: list[tuple[str, str, float]] = []
        task_counts = {
            category: sum(value == category for value in self.categories.values())
            for category in ("single_objective",)
        }
        for task_id, category in self.categories.items():
            entry = self.manifest["tasks"][task_id]
            if entry.get("status") != "complete" or not self._saved_report_exists(entry):
                raise SuiteError(f"Cannot aggregate incomplete task results: {task_id}.")
            task_result_dir = (self.run_dir / entry["results_dir"]).resolve()
            summary_path = task_result_dir / "task_summary.csv"
            with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
                task_rows = list(csv.DictReader(handle))
            if not task_rows:
                raise SuiteError(f"Task summary is empty: {task_id}.")
            paired_path = task_result_dir / "paired_tests.json"
            paired = json.loads(paired_path.read_text(encoding="utf-8"))
            self._audit_task_results(task_id, task_result_dir, task_rows, paired)
            all_paired_tests.extend(
                (task_id, item["baseline"], float(item["paired_p_value"]))
                for item in paired["paired_tests"]
            )
            csm_rows = [row for row in task_rows if row.get("algorithm") == "csm_evolve"]
            baseline_rows = [row for row in task_rows if row.get("algorithm") != "csm_evolve"]
            if len(csm_rows) != 1 or not baseline_rows:
                raise SuiteError(f"Task comparison is missing CSM or official baselines: {task_id}.")
            metric = "anytime_score_mean"
            std_metric = "anytime_score_std"
            # The primary comparison is the strongest available official
            # RECOB baseline on this task's primary metric.  Mean rank
            # remains a descriptive secondary measure only.
            best_baseline = sorted(
                baseline_rows,
                key=lambda row: (
                    -float(row[metric]),
                    float(row["mean_rank"]),
                    row["algorithm"],
                ),
            )[0]
            csm_row = csm_rows[0]
            csm_value = float(csm_row[metric])
            best_baseline_value = float(best_baseline[metric])
            best_baseline_std = float(best_baseline[std_metric])
            comparison = next((
                item for item in paired.get("paired_tests", [])
                if item.get("candidate") == "csm_evolve" and item.get("baseline") == best_baseline["algorithm"]
            ), None)
            holm_p = float(comparison["holm_p_value"]) if comparison else None
            best_favorable = csm_value > best_baseline_value and holm_p is not None
            report_link = Path("..") / "tasks" / task_id / Path(entry["results_dir"]).relative_to(Path("tasks") / task_id) / "report.md"
            competitor_count = len(task_rows)
            for record in task_rows:
                rank = float(record["mean_rank"])
                task_rank_rows.append({
                    "task_id": task_id,
                    "category": category,
                    "algorithm": record["algorithm"],
                    "mean_rank": rank,
                    "competitor_count": competitor_count,
                    "normalized_rank_score": (
                        1.0 if competitor_count == 1
                        else (competitor_count - rank) / (competitor_count - 1)
                    ),
                })
            task_comparisons.append({
                "task_id": task_id,
                "category": category,
                "csm_mean_rank": float(csm_row["mean_rank"]),
                "best_official_baseline": best_baseline["algorithm"],
                "baseline_mean_rank": float(best_baseline["mean_rank"]),
                "csm_metric": csm_value,
                "csm_std": float(csm_row[std_metric]),
                "baseline_metric": best_baseline_value,
                "baseline_std": best_baseline_std,
                "csm_minus_baseline": csm_value - best_baseline_value,
                "holm_p_vs_best_baseline": holm_p,
                "favorable_effect_direction": best_favorable,
                "task_report": report_link.as_posix(),
                "algorithm_results": [
                    {"algorithm": item["algorithm"], "mean": float(item[metric]), "std": float(item[std_metric])}
                    for item in task_rows
                ],
            })

        global_holm: dict[tuple[str, str], float] = {}
        previous_adjusted = 0.0
        for index, (task_id, baseline, raw_p) in enumerate(sorted(all_paired_tests, key=lambda item: item[2])):
            adjusted = min(1.0, (len(all_paired_tests) - index) * raw_p)
            previous_adjusted = max(previous_adjusted, adjusted)
            global_holm[(task_id, baseline)] = previous_adjusted
        for row in task_comparisons:
            suite_p = global_holm[(row["task_id"], row["best_official_baseline"])]
            row["global_holm_p_vs_best_baseline"] = suite_p
            row["significantly_better_than_best_baseline"] = bool(
                row["favorable_effect_direction"] and suite_p < 0.05
            )

        result_dir = self.run_dir / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        self._write_csv(result_dir / "task_ranks.csv", task_rank_rows)

        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in task_rank_rows:
            groups.setdefault((row["category"], row["algorithm"]), []).append(row)
        suite_rows = []
        for (category, algorithm), records in groups.items():
            scores = [float(record["normalized_rank_score"]) for record in records]
            suite_rows.append({
                "category": category,
                "algorithm": algorithm,
                "tasks_covered": len(records),
                "tasks_in_category": task_counts[category],
                "complete_coverage": len(records) == task_counts[category],
                "mean_normalized_rank_score": mean(scores),
                "std_normalized_rank_score": pstdev(scores) if len(scores) > 1 else 0.0,
                "mean_task_rank": mean(float(record["mean_rank"]) for record in records),
                "first_place_tasks": sum(float(record["mean_rank"]) == 1.0 for record in records),
            })
        suite_rows.sort(key=lambda row: (
            row["category"], not row["complete_coverage"],
            -row["mean_normalized_rank_score"], row["algorithm"],
        ))
        self._write_csv(result_dir / "suite_summary.csv", suite_rows)
        self._write_task_comparison_report(result_dir / "suite_report.md", task_comparisons, task_counts, len(all_paired_tests))
        return result_dir

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise SuiteError(f"Cannot write an empty suite summary: {path.name}.")
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            fieldnames = list(rows[0])
            chinese_headers = {
                "task_id": "任务ID", "category": "目标类型", "algorithm": "算法",
                "tasks_covered": "已覆盖任务数", "tasks_in_category": "该类型任务总数",
                "complete_coverage": "覆盖完整", "mean_normalized_rank_score": "平均归一化排名分数",
                "std_normalized_rank_score": "归一化排名分数标准差", "mean_task_rank": "任务平均排名",
                "first_place_tasks": "第一名任务数", "mean_rank": "平均排名",
                "competitor_count": "竞争算法数", "normalized_rank_score": "归一化排名分数",
            }
            writer = csv.DictWriter(handle, fieldnames=[chinese_headers.get(name, name) for name in fieldnames])
            writer.writeheader()
            writer.writerows([{chinese_headers.get(k, k): v for k, v in row.items()} for row in rows])

    def _write_task_comparison_report(
        self,
        path: Path,
        comparisons: list[dict[str, Any]],
        task_counts: dict[str, int],
        comparison_count: int,
    ) -> None:
        lines = [
            "# RECOB CSM-Evolve 全套件对比报告",
            "",
            f"每个任务的 CSM 代数：{self.generations}；每个任务的正式配对 trial：{self.config['protocol']['formal_trials']}；共享初始观测：{self.config['protocol']['initial_points']}；连续评估次数：{self.config['protocol']['sequential_evaluations']}。",
            "",
            "每个 CSM 结果都使用该任务的正式 RECOB trial 起点，并与该任务的全部正式算法逐一比较。预检会核对本地 oracle 与正式初始响应；CSM 筛选使用独立设计，不使用正式测试历史。主指标采用 RECOB 冻结参考值定义的 Anytime Score，越高越好。",
            "",
            f"全部固定官方基线均参与比较；汇总表中的池内最佳基线指该任务正式主指标样本均值最高者。任务报告的 Holm p 在任务内校正；汇总表的联合 Holm p 对本次所选任务的全部 {comparison_count} 项任务—基线原始 p 值一次校正。完整五任务套件为论文使用的 50 项。",
            "",
            "单目标 Anytime Score 与 Final Score 使用冻结 RECOB 任务参考值及每个 trial 的共享初始最好值计算，不截断超过 100 的分数；Final Score 为次指标。报告提供均值 ± 样本标准差及逐 trial 数据；排名汇总只用于描述，不能据此宣称普遍优势。",
            "",
            f"已完成任务：{len(comparisons)}/{sum(task_counts.values())}。",
            f"本次联合 Holm 校正项数：{comparison_count}。",
            "",
            "## 统计口径与公平性",
            "",
            "每个任务的 CSM 与固定 RECOB 版本已发布的正式基线使用相同的 20 个配对 trial、10 个初始观测和 100 次顺序评价。基线使用上游公布的冻结轨迹，并非在本机重新运行；筛选与正式评测分离。相同正式评价预算不包含 CSM 的额外搜索成本。p < 0.05 只表示本次配对比较中校正后仍有统计证据支持差异，不代表所有任务或真实实验环境中都具有优势。",
            "",
            "## 全部已有算法的任务级主指标",
            "",
            "每格为 20 个正式 trial 的均值 ± 样本标准差。论文排版时可将宽表置于补充材料。",
            "",
        ]
        for category, title, metric_name in (
            ("single_objective", "单目标", "Anytime Score"),
        ):
            subset = [row for row in comparisons if row["category"] == category]
            algorithms = ["csm_evolve", *sorted({
                result["algorithm"] for row in subset for result in row["algorithm_results"]
                if result["algorithm"] != "csm_evolve"
            })]
            lines.extend([f"### {title}：{metric_name}（越高越好）", "",
                          "| 任务 | " + " | ".join(algorithms) + " |",
                          "|---|" + "---:|" * len(algorithms)])
            for row in subset:
                results = {item["algorithm"]: item for item in row["algorithm_results"]}
                cells = [f"{results[name]['mean']:.4g} ± {results[name]['std']:.3g}" for name in algorithms]
                lines.append(f"| `{row['task_id']}` | " + " | ".join(cells) + " |")
            lines.append("")
        lines.extend([
            "## 与每项任务最强正式基线的比较",
            "",
        ])
        for category in ("single_objective",):
            lines.extend([
                "",
                f"### 单目标（{task_counts[category]} 项）",
                "",
            ])
            lines.append("| 任务 | CSM 排名 | 最佳正式基线 | CSM Anytime Score（均值 ± SD） | 基线 Anytime Score（均值 ± SD） | Δ CSM − 基线 | 联合 Holm p | 校正后显著 | 明细 |")
            lines.append("|---|---:|---|---:|---:|---:|---:|:---:|---|")
            for row in comparisons:
                if row["category"] != category:
                    continue
                suite_p_text = f"{row['global_holm_p_vs_best_baseline']:.4g}"
                lines.append(
                    f"| `{row['task_id']}` | {row['csm_mean_rank']:.3f} | `{row['best_official_baseline']}` "
                    f"(rank {row['baseline_mean_rank']:.3f}) | {row['csm_metric']:.6g} ± {row['csm_std']:.3g} | "
                    f"{row['baseline_metric']:.6g} ± {row['baseline_std']:.3g} | {row['csm_minus_baseline']:+.6g} | "
                    f"{suite_p_text} | {'是' if row['significantly_better_than_best_baseline'] else '否'} | "
                    f"[任务报告]({row['task_report']}) |"
                )
            if not any(row["category"] == category for row in comparisons):
                lines.append("| 无已完成任务 | | | | | | | | |")

        lines.extend([
            "",
            "`suite_summary.csv` 中的归一化排名分数会先把每个任务的平均排名映射到 [0, 1]（1 为最好，0 为最差），再汇总。该分数只用于描述，不能替代任务级指标或证明普遍性能优势。汇总显著性以联合 Holm p 为准。",
            "",
        ])
        path.write_text("\n".join(lines), encoding="utf-8")
