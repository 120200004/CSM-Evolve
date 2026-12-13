from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import pandas as pd

from .assets import CACHE_ROOT, CONFIG, ensure_task_assets


class BenchmarkError(RuntimeError):
    pass


class RecobBenchmark:
    def __init__(self, task_id: str, *, include_baselines: bool = False, assets_ready: bool = False):
        self.task_id = task_id
        if task_id not in CONFIG["suite_tasks"]["single_objective"]:
            raise BenchmarkError(f"Task is outside the configured RECOB experiment: {task_id}")
        if assets_ready:
            self.root = CACHE_ROOT
        else:
            self.root = ensure_task_assets(task_id, include_baselines=include_baselines)
        source = str(self.root / "src")
        if source not in sys.path:
            sys.path.insert(0, source)
        os.environ["CHEMBENCH_MODEL_DIR"] = str(self.root / "models" / "deployment")
        try:
            from chembench_surrogates import load_task

            self.task = load_task(task_id, model_root=self.root / "models" / "deployment")
        except Exception as exc:
            raise BenchmarkError(
                f"Could not initialize RECOB task {task_id}: {type(exc).__name__}: {exc}"
            ) from exc
        self.oracle_compatibility = self._prepare_frozen_models()
        self.description = self.task.describe()
        self.space = self.task.get_search_space()
        self._complete_sum_constraint_bounds()
        self.objectives = self.task.get_objectives()
        if len(self.objectives) != 1:
            raise BenchmarkError("This experiment requires one objective per task.")
        self.input_names = list(self.task.external_inputs)
        if not self.objectives or not self.input_names:
            raise BenchmarkError(f"Task {task_id} is not enabled for optimization.")

    def _complete_sum_constraint_bounds(self) -> None:
        inputs = self.space["inputs"]
        for constraint in self.space.get("constraints", []):
            if constraint.get("type") != "sum_le":
                continue
            names = list(constraint.get("columns", []))
            if not names or any(name not in inputs for name in names):
                continue
            if any(
                inputs[name].get("type") == "categorical"
                or "lower" not in inputs[name]
                for name in names
            ):
                continue
            total_limit = float(constraint["rhs"])
            for name in names:
                spec = inputs[name]
                implied_upper = total_limit - sum(
                    float(inputs[other]["lower"]) for other in names if other != name
                )
                if "upper" not in spec:
                    spec["upper"] = implied_upper
                elif float(spec["upper"]) > implied_upper:
                    spec["upper"] = implied_upper
                if float(spec["upper"]) < float(spec["lower"]):
                    raise BenchmarkError(f"Inconsistent sum constraint bounds for {name} in {self.task_id}.")

    def _prepare_frozen_models(self) -> dict[str, Any]:
        children = [self.task]

        current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
        mismatches = []
        for child in children:
            metadata_path = child.model_path / "metadata.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved_python = str(metadata.get("py_version", ""))
            if saved_python and saved_python != current_python:
                mismatches.append({"task_id": child.task_id, "model_python": saved_python})

        if mismatches:
            if not CONFIG["benchmark"].get("allow_python_version_mismatch", False):
                raise BenchmarkError(
                    f"Frozen models require Python {mismatches[0]['model_python']}; "
                    f"the current interpreter is {current_python}."
                )
            try:
                from autogluon.tabular import TabularPredictor

                for child in children:
                    child._predictor = TabularPredictor.load(
                        str(child.model_path),
                        require_version_match=True,
                        require_py_version_match=False,
                    )
            except Exception as exc:
                raise BenchmarkError(
                    f"Could not load the version-pinned frozen model with the configured Python "
                    f"compatibility setting: {type(exc).__name__}: {exc}"
                ) from exc
        return {
            "current_python": current_python,
            "model_python_mismatches": mismatches,
            "python_version_check_overridden": bool(mismatches),
            "autogluon_version_match_required": True,
            "frozen_response_check_required": True,
        }

    @property
    def objective_names(self) -> list[str]:
        return [str(item["name"]) for item in self.objectives]

    def problem_payload(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "search_space": self.space,
            "objectives": self.objectives,
            "protocol": {
                "interaction": "one suggestion followed by one evaluation",
                "initial_points": 10,
                "sequential_evaluations": 100,
            },
        }

    def official_initial_data(self, trial_id: int) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
        if not 0 <= trial_id < 20:
            raise BenchmarkError(f"RECOB trial id must be in 0..19, got {trial_id}.")
        path = (
            self.root / "experiments" / "common" / "initial_designs" / self.task_id
            / f"trial_{trial_id:02d}.csv"
        )
        if not path.is_file():
            raise BenchmarkError(f"Official shared start is missing: {path}")
        frame = pd.read_csv(path)
        y_frame = frame[[self.objective_names[0]]]

        missing = set(self.input_names) - set(frame.columns)
        missing.update(set(self.objective_names) - set(y_frame.columns))
        if missing or len(frame) != 10:
            raise BenchmarkError(
                f"Invalid official initial design {path}: rows={len(frame)}, missing={sorted(missing)}"
            )
        inputs = frame[self.input_names].to_dict(orient="records")
        targets = y_frame[self.objective_names].to_dict(orient="records")
        feasibility = self.task.check_feasibility(pd.DataFrame(inputs))
        if not feasibility["feasible"].all():
            raise BenchmarkError(f"Official initial design contains an infeasible row: {path}")
        return inputs, [
            {key: float(value) for key, value in row.items()} for row in targets
        ]

    def evaluate(self, candidate: dict[str, Any]) -> dict[str, float]:
        try:
            value = self.task.evaluate(candidate).iloc[0]
            result = {name: float(value[name]) for name in self.objective_names}
            if not all(pd.notna(item) and math.isfinite(item) for item in result.values()):
                raise ValueError("oracle returned a non-finite objective")
            return result
        except Exception as exc:
            raise BenchmarkError(
                f"RECOB rejected or failed candidate evaluation: {type(exc).__name__}: {exc}"
            ) from exc

    def evaluate_batch(self, candidates: list[dict[str, Any]]) -> list[dict[str, float]]:
        try:
            frame = self.task.evaluate(pd.DataFrame(candidates))
            results = [
                {name: float(row[name]) for name in self.objective_names}
                for _, row in frame.iterrows()
            ]
            if any(not all(math.isfinite(value) for value in row.values()) for row in results):
                raise ValueError("oracle returned a non-finite objective")
            return results
        except Exception as exc:
            raise BenchmarkError(
                f"RECOB batch evaluation failed: {type(exc).__name__}: {exc}"
            ) from exc

    def feasible(self, candidate: dict[str, Any]) -> bool:
        try:
            report = self.task.check_feasibility(candidate)
            return bool(report["feasible"].iloc[0])
        except Exception as exc:
            raise BenchmarkError(
                f"RECOB feasibility check failed: {type(exc).__name__}: {exc}"
            ) from exc

    def verify_oracle(self, trial_id: int = 0, *, atol: float = 1e-8, rtol: float = 1e-6) -> dict[str, Any]:
        candidates, expected = self.official_initial_data(trial_id)
        observed = self.evaluate_batch(candidates)
        errors = []
        for row_index, (actual, target) in enumerate(zip(observed, expected, strict=True)):
            for name in self.objective_names:
                if abs(actual[name] - target[name]) > atol + rtol * abs(target[name]):
                    errors.append({
                        "row": row_index,
                        "objective": name,
                        "expected": target[name],
                        "actual": actual[name],
                    })
        if errors:
            raise BenchmarkError(
                f"Local oracle does not reproduce official initial values ({len(errors)} mismatches)."
            )
        return {
            "task_id": self.task_id,
            "trial_id": trial_id,
            "verified_points": len(candidates),
            "oracle_compatibility": self.oracle_compatibility,
        }
