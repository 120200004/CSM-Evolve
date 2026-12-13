from __future__ import annotations

import json
import hashlib
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from .assets import CACHE_ROOT
from .benchmark import RecobBenchmark


def _utility(values: dict[str, float], objectives: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([
        float(values[item["name"]]) * (1.0 if item["direction"] == "maximize" else -1.0)
        for item in objectives
    ], dtype=float)


def _single_objective_reference(task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read the pinned RECOB scoring rule, without deriving an anchor from CSM results."""
    folder = CACHE_ROOT / "src" / "chembench" / "configs"
    config = json.loads((folder / "trajectory_scoring.json").read_text(encoding="utf-8"))
    expected = (folder / "trajectory_scoring.sha256").read_text(encoding="utf-8").split()[0]
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise ValueError("The frozen RECOB scoring reference failed its SHA-256 check.")
    protocol = config["protocol"]
    if (protocol["n_start"], protocol["n_iter"], protocol["n_trial"]) != (10, 100, 20):
        raise ValueError("The frozen RECOB scoring protocol differs from this experiment.")
    return config["tasks"][task_id], protocol


def screening_score(history: list[dict[str, Any]], objectives: list[dict[str, Any]]) -> float:
    values = [_utility(row["y"], objectives) for row in history]
    return -float(max(row[0] for row in values))


def load_official_baselines(benchmark: RecobBenchmark) -> dict[str, dict[str, list[dict[str, Any]]]]:
    root = CACHE_ROOT / "results" / "main"
    runs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    task_root = root / "single_objective" / "raw"
    pattern = re.compile(rf"^(.+)__{re.escape(benchmark.task_id)}__(trial_\d{{2}})$")
    for history_path in sorted(task_root.glob(f"*__{benchmark.task_id}__trial_*/evaluation_history.csv")):
        match = pattern.match(history_path.parent.name)
        if not match:
            continue
        algorithm, trial_id = match.groups()
        run_summary = json.loads((history_path.parent / "run_summary.json").read_text(encoding="utf-8"))
        if (run_summary.get("status") != "passed"
            or run_summary.get("task_id") != benchmark.task_id
            or run_summary.get("algorithm") != algorithm
            or run_summary.get("trial_id") != trial_id
            or run_summary.get("n_start") != 10
            or run_summary.get("n_iter") != 100
            or run_summary.get("completed_evaluations") != 110):
            raise ValueError(f"Official baseline summary is incomplete or mismatched: {history_path.parent}")
        frame = pd.read_csv(history_path)
        if len(frame) != 110:
            raise ValueError(f"Official baseline has {len(frame)} evaluations: {history_path}")
        rows = []
        for record in frame.to_dict(orient="records"):
            rows.append({
                "evaluation_index": int(record["evaluation_index"]),
                "phase": "initial" if bool(record["is_initial_design"]) else "optimization",
                "x": json.loads(record["candidate_json"]),
                "y": {benchmark.objective_names[0]: float(record["objective_value"])},
                "suggestion_seconds": float(record.get("suggestion_seconds") or 0.0),
                "evaluation_seconds": float(record.get("evaluation_seconds") or 0.0),
            })
        runs.setdefault(algorithm, {})[trial_id] = rows
    if not runs:
        raise ValueError(f"No official baseline histories were downloaded for {benchmark.task_id}.")
    _, scoring_protocol = _single_objective_reference(benchmark.task_id)
    expected_algorithms = set(scoring_protocol["baseline_algorithms"])
    if set(runs) != expected_algorithms:
        raise ValueError(f"Official baseline algorithms are incomplete or unexpected for {benchmark.task_id}.")
    expected = {f"trial_{index:02d}" for index in range(20)}
    incomplete = {name: sorted(expected - set(trials)) for name, trials in runs.items() if set(trials) != expected}
    if incomplete:
        raise ValueError(f"Incomplete official baseline trial matrix: {incomplete}")
    benchmark.baseline_pairing_audit = _verify_paired_initials(benchmark, runs)
    return runs


def _verify_paired_initials(
    benchmark: RecobBenchmark,
    runs: dict[str, dict[str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    corrections: list[dict[str, Any]] = []
    for trial_index in range(20):
        trial_id = f"trial_{trial_index:02d}"
        expected_x, expected_y = benchmark.official_initial_data(trial_index)
        for algorithm, trials in runs.items():
            history = trials[trial_id]
            if (len(history) != 110
                or [row["evaluation_index"] for row in history] != list(range(1, 111))
                or any(not math.isfinite(float(row["y"][name])) for row in history for name in benchmark.objective_names)):
                raise ValueError(f"Invalid evaluation sequence or objective values for {algorithm}, {trial_id}.")
            initial_rows = history[:len(expected_x)]
            if (
                len(initial_rows) != len(expected_x)
                or any(row["phase"] != "initial" for row in initial_rows)
                or sum(row["phase"] == "initial" for row in history) != len(expected_x)
            ):
                raise ValueError(f"Official initial-point count is invalid for {algorithm}, {trial_id}.")
            for index, (baseline, x, y) in enumerate(zip(initial_rows, expected_x, expected_y, strict=True)):
                for name in benchmark.input_names:
                    actual_x = baseline["x"][name]
                    if isinstance(x[name], str):
                        matches = actual_x == x[name]
                    else:
                        matches = math.isclose(
                            float(actual_x), float(x[name]), rel_tol=1e-10, abs_tol=1e-12
                        )
                    if not matches:
                        raise ValueError(
                            f"Official baseline initial input mismatch: {algorithm}, {trial_id}, row {index + 1}, {name}."
                        )
                for name in benchmark.objective_names:
                    actual_y = float(baseline["y"][name])
                    official_y = float(y[name])
                    if not math.isclose(actual_y, official_y, rel_tol=1e-6, abs_tol=1e-8):
                        raise ValueError(
                            f"Official baseline initial response mismatch: {algorithm}, {trial_id}, "
                            f"row {index + 1}, {name}: {actual_y} != {official_y}. "
                            "Raw baseline data was not modified; comparison is blocked."
                        )
    return corrections


def benchmark_metrics(
    benchmark: RecobBenchmark,
    run_sets: dict[str, dict[str, list[dict[str, Any]]]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    algorithms = sorted(run_sets)
    expected_trials = {f"trial_{index:02d}" for index in range(20)}
    if not algorithms or any(set(trials) != expected_trials for trials in run_sets.values()):
        raise ValueError("Formal comparison requires exactly the same twenty trials for every algorithm.")
    _verify_paired_initials(benchmark, run_sets)
    reference, official_protocol = _single_objective_reference(benchmark.task_id)
    expected_baselines = set(official_protocol["baseline_algorithms"])
    tie_tolerance = float(official_protocol["default_tie_tolerance_score_points"])
    if reference["objective_direction"] != benchmark.objectives[0]["direction"]:
        raise ValueError("The frozen RECOB objective direction differs from this task.")
    if set(algorithms) != expected_baselines | {"csm_evolve"}:
        raise ValueError("The formal comparison is missing an official baseline or the selected CSM algorithm.")
    trial_ids = [f"trial_{index:02d}" for index in range(20)]
    normalization_scope = "RECOB frozen task reference and each trial's ten shared initial observations"
    reference_utility = float(reference["reference_value"]) * (
        1.0 if benchmark.objectives[0]["direction"] == "maximize" else -1.0
    )
    trial_records = []
    for trial_id in trial_ids:
        per_trial = {}
        initial_utility = np.asarray([
            _utility(row["y"], benchmark.objectives)[0]
            for row in run_sets[algorithms[0]][trial_id][:10]
        ])
        initial_best = float(np.max(initial_utility))
        denominator = reference_utility - initial_best
        if denominator <= 1e-15:
            raise ValueError(f"The frozen RECOB reference does not improve on the initial best: {trial_id}.")
        for algorithm in algorithms:
            rows = run_sets[algorithm][trial_id]
            utility = np.asarray([_utility(row["y"], benchmark.objectives)[0] for row in rows])
            best_curve = np.maximum.accumulate(np.maximum(utility[10:], initial_best))
            progress = 100.0 * (best_curve - initial_best) / denominator
            per_trial[algorithm] = (float(np.mean(progress)), float(progress[-1]), float(best_curve[-1]))
        ranks = rankdata([-per_trial[name][0] for name in algorithms], method="average")
        for algorithm, rank in zip(algorithms, ranks, strict=True):
            anytime_score, final_score, final_best_utility = per_trial[algorithm]
            trial_records.append({
                "algorithm": algorithm,
                "trial_id": trial_id,
                "anytime_score": anytime_score,
                "final_score": final_score,
                "final_best_utility": final_best_utility,
                "rank": float(rank),
            })
    trial_frame = pd.DataFrame(trial_records)
    summary = trial_frame.groupby("algorithm", sort=False).agg(
        anytime_score_mean=("anytime_score", "mean"),
        anytime_score_std=("anytime_score", "std"),
        final_score_mean=("final_score", "mean"),
        final_score_std=("final_score", "std"),
        mean_rank=("rank", "mean"),
    ).reset_index()

    candidate_names = [name for name in algorithms if name.startswith("csm_")]
    comparisons = []
    if candidate_names:
        candidate = candidate_names[-1]
        metric = "anytime_score"
        values_a = trial_frame.loc[trial_frame.algorithm == candidate].sort_values("trial_id")[metric].to_numpy()
        for baseline in algorithms:
            if baseline == candidate:
                continue
            values_b = trial_frame.loc[trial_frame.algorithm == baseline].sort_values("trial_id")[metric].to_numpy()
            differences = values_a - values_b
            wins = int(np.count_nonzero(differences > tie_tolerance))
            losses = int(np.count_nonzero(differences < -tie_tolerance))
            ties = len(differences) - wins - losses
            pvalue = float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
            comparisons.append({
                "candidate": candidate, "baseline": baseline, "metric": metric,
                "paired_p_value": pvalue, "wins": wins, "ties": ties, "losses": losses,
                "tie_tolerance": tie_tolerance,
                "mean_paired_difference": float(np.mean(differences)),
            })
    if comparisons:
        ordered = sorted(range(len(comparisons)), key=lambda index: comparisons[index]["paired_p_value"])
        previous = 0.0
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (len(ordered) - rank) * comparisons[index]["paired_p_value"])
            adjusted = max(previous, adjusted)
            comparisons[index]["holm_p_value"] = adjusted
            previous = adjusted
    return trial_frame, summary.sort_values("mean_rank"), {
        "paired_tests": comparisons,
        "multiplicity_correction": "Holm across official baselines within this task",
        "normalization_scope": normalization_scope,
        "primary_metric": "anytime_score",
        "statistical_test": "two-sided exact paired sign test; ties excluded; Holm across official baselines within task",
        "baseline_pairing_audit": getattr(benchmark, "baseline_pairing_audit", []),
        "baseline_pairing_correction_count": len(getattr(benchmark, "baseline_pairing_audit", [])),
        "baseline_pairing_policy": (
            "Require matching initial inputs and responses; block comparison on mismatch; never rewrite raw histories."
        ),
    }
