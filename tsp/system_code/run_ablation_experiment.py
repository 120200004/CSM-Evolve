import argparse
import csv
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from config.tsp_config import (
    ABLATION_EVALUATION_RUNS,
    ABLATION_GENERATIONS,
    ABLATION_INITIAL_EVALUATION_RUNS,
    ABLATION_MAX_LIBRARY_SIZE,
    OUTPUT_ROOT,
    TSPLIB_DATA_ROOT,
    get_ablation_config,
    get_ablation_variants,
)
from framwork.csm_evolve import CSMEvolve
from utils.tsp_utils import (
    build_distance_matrix,
    create_profile_generation_client,
    initialize_algorithm_library,
    parse_tsplib_file,
    setup_logging,
    validate_phase_configs,
)


RUNS_PER_VARIANT = 5
EXPECTED_RUNS_PER_VARIANT = 5
ABLATION_DATASET = str(TSPLIB_DATA_ROOT / "tsp225.tsp")
INITIAL_STATE_FILE = "shared_initial_state.json"
STATE_FILES = (
    "algorithm_names.json",
    "algorithm_profiles.json",
    "performance_records.json",
    "algorithm_paths.json",
    "eliminated_names.json",
    "eliminated_profiles.json",
)

if ABLATION_EVALUATION_RUNS <= 0:
    raise ValueError(f"Ablation evaluation runs must be positive: {ABLATION_EVALUATION_RUNS}")
if ABLATION_MAX_LIBRARY_SIZE <= 0:
    raise ValueError(f"Ablation library capacity must be positive: {ABLATION_MAX_LIBRARY_SIZE}")


def _load_instance(config: Dict):
    path = Path(config.get("tsp_file", "tsp225.tsp"))
    cities, metadata = parse_tsplib_file(str(path))
    matrix = build_distance_matrix(cities, metadata.get("EDGE_WEIGHT_TYPE", "EUC_2D"))
    return cities, matrix, metadata


def _current_dataset_contract(output_root: Path) -> Dict[str, Any]:
    config = _apply_ablation_overrides(get_ablation_config("full_system", 1, str(output_root)))
    cities, _, metadata = _load_instance(config)
    dataset_path = Path(config.get("tsp_file", ABLATION_DATASET))
    return {
        "dataset_file": dataset_path.name,
        "dataset_name": dataset_path.stem,
        "cities": len(cities),
        "edge_weight_type": metadata.get("EDGE_WEIGHT_TYPE", "UNKNOWN"),
    }


def _copy_workspace(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite an existing algorithm-library workspace: {target}")
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "debug_profiles",
            "algorithm_library.py",
            "manager.py",
            "profile_generator.py",
        ),
    )


def _clear_state_files(path: Path) -> None:
    for filename in STATE_FILES:
        candidate = path / filename
        if candidate.exists():
            candidate.unlink()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _apply_ablation_overrides(config: Dict) -> Dict:
    updated = dict(config)
    updated["tsp_file"] = ABLATION_DATASET
    updated["generations"] = ABLATION_GENERATIONS
    updated["initial_evaluation_runs"] = ABLATION_INITIAL_EVALUATION_RUNS
    updated["evaluation_runs"] = ABLATION_EVALUATION_RUNS
    updated["max_library_size"] = ABLATION_MAX_LIBRARY_SIZE
    return updated


def _without_llm_config(value):
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            normalized = key.lower()
            if (
                normalized in {"llm_logging", "phase_configs"}
                or normalized.startswith("llm_")
                or normalized.startswith("profile_llm_")
            ):
                continue
            redacted[key] = _without_llm_config(item)
        return redacted
    if isinstance(value, list):
        return [_without_llm_config(item) for item in value]
    return value


def _prepare_shared_initialization(output_root: Path) -> Path:
    source = (Path(__file__).resolve().parent.parent / "initial_algorithm_library").resolve()
    baseline = output_root / "_shared_initial_library"
    _copy_workspace(source, baseline)
    _clear_state_files(baseline)

    config = _apply_ablation_overrides(get_ablation_config("full_system", 0, str(output_root)))
    config["save_dir"] = str(output_root / "_shared_initialization")
    config["algorithm_library_path"] = str(baseline)
    if not validate_phase_configs(config):
        raise RuntimeError("Shared initialization phase configuration is invalid")

    random.seed(20260716)
    np.random.seed(20260716)
    setup_logging(config["save_dir"], config["log_level"])
    logger = logging.getLogger("shared_initialization")
    cities, dist_matrix, metadata = _load_instance(config)
    logger.info(
        "Shared initialization started | cities=%s | edge_weight_type=%s",
        len(cities),
        metadata.get("EDGE_WEIGHT_TYPE", "UNKNOWN"),
    )

    profile_client = create_profile_generation_client(config)
    library, manager = initialize_algorithm_library(profile_client, dist_matrix, config)

    expected = list(config["initial_algorithm_names"])
    actual = library.get_algorithm_names()
    profiles = library.load_algorithm_profile()
    records = {
        name: float(manager.performance_records.get(name, float("inf")))
        for name in expected
    }
    invalid = [name for name, score in records.items() if not np.isfinite(score)]
    if actual != expected or invalid or any(name not in profiles for name in expected):
        raise RuntimeError(
            f"Shared initialization contract failed | expected={len(expected)} | "
            f"actual={len(actual)} | invalid_scores={invalid} | profiles={len(profiles)}"
        )

    state = {
        "algorithm_names": expected,
        "algorithm_profiles": profiles,
        "performance_records": records,
        "evaluation_details": getattr(manager, "evaluation_details", {}),
        "algorithm_paths": getattr(manager, "algorithm_paths", {}),
        "metadata": {
            "dataset_file": Path(config["tsp_file"]).name,
            "dataset_name": Path(config["tsp_file"]).stem,
            "cities": len(cities),
            "edge_weight_type": metadata.get("EDGE_WEIGHT_TYPE", "UNKNOWN"),
            "initial_evaluation_runs": config["initial_evaluation_runs"],
        },
    }
    _write_json(output_root / INITIAL_STATE_FILE, state)
    _write_json(baseline / "performance_records.json", records)
    _write_json(baseline / "algorithm_paths.json", state["algorithm_paths"])
    with (output_root / "shared_initialization.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["algorithm", "best_score", "path_length", "profile_present"],
        )
        writer.writeheader()
        for name in expected:
            writer.writerow(
                {
                    "algorithm": name,
                    "best_score": records[name],
                    "path_length": len(state["algorithm_paths"].get(name, [])),
                    "profile_present": name in profiles,
                }
            )
    logger.info("Shared initialization complete | algorithms=%s", len(expected))
    return baseline


def _load_shared_state(output_root: Path) -> Dict:
    with (output_root / INITIAL_STATE_FILE).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _reuse_shared_initialization(output_root: Path, source_root: Path) -> Path:
    """Reuse a completed shared snapshot without reevaluating the initial pool."""
    source_state = source_root / INITIAL_STATE_FILE
    source_baseline = source_root / "_shared_initial_library"
    if not source_state.exists() or not source_baseline.exists():
        raise FileNotFoundError(f"Shared initialization snapshot is incomplete: {source_root}")

    with source_state.open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    expected = get_ablation_config("full_system", 1, str(output_root))["initial_algorithm_names"]
    if (
        state.get("algorithm_names") != expected
        or len(state.get("algorithm_profiles", {})) != len(expected)
        or len(state.get("performance_records", {})) != len(expected)
        or len(state.get("evaluation_details", {})) != len(expected)
        or len(state.get("algorithm_paths", {})) != len(expected)
    ):
        raise RuntimeError("Shared initialization snapshot failed reuse validation")

    evaluation_details = state.get("evaluation_details", {})
    invalid_initial_runs = [
        name
        for name in expected
        if len(evaluation_details.get(name, {}).get("run_scores", []))
        != ABLATION_INITIAL_EVALUATION_RUNS
    ]
    if invalid_initial_runs:
        raise RuntimeError(
            "Shared initial state does not contain the required independent evaluations | "
            f"expected={ABLATION_INITIAL_EVALUATION_RUNS} | algorithms={invalid_initial_runs}"
        )

    state_metadata = state.get("metadata", {}) if isinstance(state.get("metadata"), dict) else {}
    current_contract = _current_dataset_contract(output_root)
    saved_dataset_file = str(state_metadata.get("dataset_file", "")).strip()
    saved_dataset_name = str(state_metadata.get("dataset_name", "")).strip()
    saved_cities = state_metadata.get("cities")
    saved_edge_type = str(state_metadata.get("edge_weight_type", "")).strip()
    saved_initial_evaluation_runs = state_metadata.get("initial_evaluation_runs")

    dataset_match = True
    if saved_dataset_file:
        dataset_match = saved_dataset_file == current_contract["dataset_file"]
    elif saved_dataset_name:
        dataset_match = saved_dataset_name == current_contract["dataset_name"]
    elif isinstance(saved_cities, int):
        dataset_match = saved_cities == current_contract["cities"]

    edge_type_match = not saved_edge_type or saved_edge_type == current_contract["edge_weight_type"]
    cities_match = not isinstance(saved_cities, int) or saved_cities == current_contract["cities"]
    evaluation_match = saved_initial_evaluation_runs == ABLATION_INITIAL_EVALUATION_RUNS

    if not dataset_match or not edge_type_match or not cities_match or not evaluation_match:
        raise RuntimeError(
            "Shared initialization snapshot does not match the requested ablation setup | "
            f"requested={current_contract} | saved_metadata={state_metadata}"
        )

    # When continuing the same experiment root, the source and destination are
    # already the same snapshot.  Copying in that case would delete the source
    # before shutil.copytree can read it.
    if source_root.resolve() == output_root.resolve():
        return output_root / "_shared_initial_library"

    baseline = output_root / "_shared_initial_library"
    _copy_workspace(source_baseline, baseline)
    _write_json(output_root / INITIAL_STATE_FILE, state)
    for filename in ("shared_initialization.csv",):
        source_file = source_root / filename
        if source_file.exists():
            shutil.copy2(source_file, output_root / filename)
    return baseline


def _write_run_config(config: Dict, run_dir: Path) -> None:
    _write_json(run_dir / "effective_config.json", _without_llm_config(config))


def _load_run_config(run_dir: Path) -> Dict:
    path = run_dir / "effective_config.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing effective config for run directory: {run_dir}")
    saved_config = _without_llm_config(_read_json(path))

    variant = run_dir.parent.name
    if variant not in get_ablation_variants():
        raise ValueError(f"Unknown ablation variant in run path: {variant}")

    saved_variant = str(saved_config.get("ablation_variant", variant)).strip()
    if saved_variant != variant:
        raise RuntimeError(
            f"Run config variant does not match its directory | saved={saved_variant} | directory={variant}"
        )

    try:
        run_index = int(run_dir.name.rsplit("_", 1)[-1])
    except (TypeError, ValueError):
        raise ValueError(f"Invalid ablation run directory name: {run_dir.name}")

    saved_run_index = saved_config.get("ablation_run_index", run_index)
    try:
        saved_run_index = int(saved_run_index)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid saved ablation run index: {saved_run_index}") from exc
    if saved_run_index != run_index:
        raise RuntimeError(
            f"Run config index does not match its directory | saved={saved_run_index} | directory={run_index}"
        )

    expected_dataset = Path(ABLATION_DATASET).name
    saved_dataset = Path(str(saved_config.get("tsp_file", ""))).name
    saved_protocol = (
        saved_dataset,
        saved_config.get("initial_evaluation_runs"),
        saved_config.get("evaluation_runs"),
        saved_config.get("max_library_size"),
    )
    expected_protocol = (
        expected_dataset,
        ABLATION_INITIAL_EVALUATION_RUNS,
        ABLATION_EVALUATION_RUNS,
        ABLATION_MAX_LIBRARY_SIZE,
    )
    if saved_protocol != expected_protocol:
        raise RuntimeError(
            "Cannot extend a run created with a different ablation protocol | "
            f"saved={saved_protocol} | expected={expected_protocol}"
        )

    return _apply_ablation_overrides(
        get_ablation_config(variant, run_index, str(run_dir.parent.parent))
    )


def _existing_run_log_file(run_dir: Path) -> str:
    log_dir = run_dir / "logs"
    logs = sorted(log_dir.glob("tsp_evolution_*.log"), key=lambda path: path.stat().st_mtime)
    return str(logs[-1]) if logs else ""


def _infer_generations(output_root: Path) -> int:
    config_path = output_root / "full_system" / "run_01" / "effective_config.json"
    if config_path.exists():
        generations = int(_read_json(config_path).get("generations", ABLATION_GENERATIONS))
        if generations <= 0:
            raise ValueError(f"Invalid generation count in {config_path}: {generations}")
        return generations
    return ABLATION_GENERATIONS


def _run_one(variant: str, run_index: int, output_root: Path, baseline: Path) -> Dict:
    if not os.environ.get("CSM_EVOLVE_API_KEY") or not os.environ.get("CSM_EVOLVE_LLM_BASE_URL"):
        raise RuntimeError(
            "Set CSM_EVOLVE_API_KEY and CSM_EVOLVE_LLM_BASE_URL before running CSM-Evolve."
        )
    config = _apply_ablation_overrides(get_ablation_config(variant, run_index, str(output_root)))
    run_dir = Path(config["save_dir"])
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing ablation run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    workspace = run_dir / "algorithm_library_workspace"
    _copy_workspace(baseline, workspace)
    config["algorithm_library_path"] = str(workspace)
    shared = _load_shared_state(output_root)
    config["_shared_initial_performance_records"] = shared["performance_records"]
    config["_shared_initial_evaluation_details"] = shared.get("evaluation_details", {})
    config["_shared_initial_algorithm_paths"] = shared.get("algorithm_paths", {})
    _write_run_config(config, run_dir)

    seed = 20260716 + list(get_ablation_variants()).index(variant) * 1000 + run_index
    random.seed(seed)
    np.random.seed(seed)
    setup_logging(str(run_dir), config["log_level"])
    logger = logging.getLogger(f"ablation.{variant}.run_{run_index:02d}")
    logger.info("Run started | variant=%s | run=%s | seed=%s", variant, run_index, seed)
    logger.info("Ablation flags | %s", config["ablation"])

    cities, matrix, _ = _load_instance(config)
    profile_client = create_profile_generation_client(config)
    library, manager = initialize_algorithm_library(profile_client, matrix, config)
    status = manager.get_library_status()
    if status.get("total_algorithms") != len(config["initial_algorithm_names"]):
        raise RuntimeError(f"Run did not start from the shared library | status={status}")

    csm_evolve = CSMEvolve(
        dist_matrix=matrix,
        cities=cities,
        algorithm_library=library,
        library_manager=manager,
        save_dir=str(run_dir),
        config=config,
        user_mutation_guide=config.get("user_guided_mutation", {}),
    )
    final_score = csm_evolve.run(
        generations=config["generations"],
        num_runs=config["evaluation_runs"],
        max_retries=config["max_retries"],
    )
    if not _is_complete_run(run_dir, config["generations"]):
        raise RuntimeError(
            f"Run finished with incomplete or inconsistent result artifacts | variant={variant} | run={run_index}"
        )
    result = {
        "variant": variant,
        "run_index": run_index,
        "save_dir": str(run_dir),
        "final_score": final_score,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _upsert_manifest_row(output_root / variant / "variant_run_manifest.csv", result)
    logger.info("Run complete | variant=%s | run=%s | final_score=%.4f", variant, run_index, final_score)
    return result


def _extend_one(variant: str, run_index: int, output_root: Path, target_generations: int) -> Dict:
    run_dir = output_root / variant / f"run_{run_index:02d}"
    if not run_dir.exists():
        raise FileNotFoundError(f"Missing run directory for extension: {run_dir}")

    existing_scores = _read_generation_scores(run_dir / "generation_summary.csv")
    if not existing_scores:
        raise RuntimeError(f"Missing generation history for extension | variant={variant} | run={run_index}")

    latest_generation = max(existing_scores)
    if latest_generation >= target_generations:
        logger = logging.getLogger(f"ablation.extend.{variant}.run_{run_index:02d}")
        logger.info(
            "Run already satisfies target generations | variant=%s | run=%s | latest=%s | target=%s",
            variant,
            run_index,
            latest_generation,
            target_generations,
        )
        final_score = existing_scores[target_generations]
        result = {
            "variant": variant,
            "run_index": run_index,
            "save_dir": str(run_dir),
            "final_score": final_score,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        _upsert_manifest_row(output_root / variant / "variant_run_manifest.csv", result)
        return result

    config = _load_run_config(run_dir)
    config["save_dir"] = str(run_dir)
    config["generations"] = int(target_generations)
    config["algorithm_library_path"] = str(run_dir / "algorithm_library_workspace")
    config["_resume_from_existing_run"] = True
    _write_run_config(config, run_dir)

    seed = 20260716 + list(get_ablation_variants()).index(variant) * 1000 + run_index
    random.seed(seed)
    np.random.seed(seed)
    setup_logging(str(run_dir), config["log_level"], log_file=_existing_run_log_file(run_dir))
    logger = logging.getLogger(f"ablation.extend.{variant}.run_{run_index:02d}")
    logger.info(
        "Run extension started | variant=%s | run=%s | from_generation=%s | target_generation=%s | seed=%s",
        variant,
        run_index,
        latest_generation,
        target_generations,
        seed,
    )

    cities, matrix, _ = _load_instance(config)
    profile_client = create_profile_generation_client(config)
    library, manager = initialize_algorithm_library(profile_client, matrix, config)

    csm_evolve = CSMEvolve(
        dist_matrix=matrix,
        cities=cities,
        algorithm_library=library,
        library_manager=manager,
        save_dir=str(run_dir),
        config=config,
        user_mutation_guide=config.get("user_guided_mutation", {}),
    )
    final_score = csm_evolve.run(
        generations=config["generations"],
        num_runs=config["evaluation_runs"],
        max_retries=config["max_retries"],
    )
    if not _is_complete_run(run_dir, config["generations"]):
        raise RuntimeError(
            f"Run extension finished with incomplete or inconsistent result artifacts | variant={variant} | run={run_index}"
        )
    result = {
        "variant": variant,
        "run_index": run_index,
        "save_dir": str(run_dir),
        "final_score": final_score,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _upsert_manifest_row(output_root / variant / "variant_run_manifest.csv", result)
    logger.info("Run extension complete | variant=%s | run=%s | final_score=%.4f", variant, run_index, final_score)
    return result


def _upsert_manifest_row(path: Path, row: Dict) -> None:
    fieldnames = ["variant", "run_index", "save_dir", "final_score", "timestamp"]
    rows: List[Dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))

    updated = False
    target_run_index = str(row["run_index"])
    for existing in rows:
        if str(existing.get("run_index", "")) == target_run_index:
            for key in fieldnames:
                existing[key] = row.get(key, "")
            updated = True
            break

    if not updated:
        rows.append({key: row.get(key, "") for key in fieldnames})

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_generation_scores(path: Path) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    if not path.exists():
        return scores
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                generation = int(row["generation"])
                score = float(row["best_score"])
            except (KeyError, TypeError, ValueError):
                continue
            if generation in scores:
                raise RuntimeError(f"Duplicate generation summary | file={path} | generation={generation}")
            scores[generation] = score
    return scores


def _series(scores: Dict[int, float], generations: int, cumulative: bool) -> List[float]:
    values = []
    best = float("inf")
    previous = float("inf")
    for generation in range(generations + 1):
        value = scores.get(generation, previous)
        previous = value
        if cumulative:
            best = min(best, value)
            value = best
        values.append(value)
    return values


def _token_totals(run_dir: Path) -> Dict[str, float]:
    path = run_dir / "llm_logs" / "llm_request_summary.csv"
    totals = {"llm_requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not path.exists():
        return totals
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            totals["llm_requests"] += 1
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                try:
                    totals[field] += int(float(row.get(field) or 0))
                except (TypeError, ValueError):
                    pass
    return totals


def _is_complete_run(run_dir: Path, generations: int) -> bool:
    scores = _read_generation_scores(run_dir / "generation_summary.csv")
    if set(scores) != set(range(generations + 1)):
        return False
    expected_final_score = min(scores.values())
    final_dir = run_dir / "final_results"
    code_files = {
        path.name.removeprefix("final_best_code_").removesuffix(".py"): path
        for path in final_dir.glob("final_best_code_*.py")
    }
    path_files = {
        path.name.removeprefix("final_best_path_").removesuffix(".json"): path
        for path in final_dir.glob("final_best_path_*.json")
    }
    matching_artifacts = sorted(set(code_files) & set(path_files), reverse=True)
    if not matching_artifacts:
        return False

    valid_final_artifact = False
    for artifact_key in matching_artifacts:
        try:
            code = code_files[artifact_key].read_text(encoding="utf-8")
            payload = _read_json(path_files[artifact_key])
            best_path = payload.get("best_path", [])
            cities_count = int(payload.get("cities_count", 0))
            final_score = float(payload.get("final_score", float("inf")))
            if (
                "def solve_tsp" in code
                and isinstance(best_path, list)
                and cities_count > 0
                and len(best_path) == cities_count
                and len(set(best_path)) == cities_count
                and all(
                    isinstance(node, int) and not isinstance(node, bool) and 0 <= node < cities_count
                    for node in best_path
                )
                and np.isfinite(final_score)
                and np.isclose(final_score, expected_final_score, rtol=1e-9, atol=1e-6)
                and artifact_key.startswith(f"score{final_score:.4f}_")
            ):
                valid_final_artifact = True
                break
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if not valid_final_artifact:
        return False

    return np.isfinite(scores.get(0, float("inf")))


def _included_runs(records: List[Dict[str, Any]], variant: str) -> set[int]:
    run_indices = {int(record["run_index"]) for record in records}
    if len(records) != RUNS_PER_VARIANT or len(run_indices) != RUNS_PER_VARIANT:
        raise RuntimeError(
            f"Expected exactly {RUNS_PER_VARIANT} independent runs | "
            f"variant={variant} | records={len(records)} | unique_runs={len(run_indices)}"
        )
    return run_indices


def _summarize(output_root: Path) -> None:
    variants = get_ablation_variants()
    generations = _infer_generations(output_root)
    rows = {"generation_best": [], "convergence": []}
    final_rows = []
    for variant, meta in variants.items():
        records = []
        run_scores = {}
        for run_index in range(1, RUNS_PER_VARIANT + 1):
            run_dir = output_root / variant / f"run_{run_index:02d}"
            if not _is_complete_run(run_dir, generations):
                raise RuntimeError(
                    f"Incomplete run cannot be summarized | variant={variant} | run={run_index}"
                )
            scores = _read_generation_scores(run_dir / "generation_summary.csv")
            convergence_curve = _series(scores, generations, cumulative=True)
            if not np.all(np.isfinite(convergence_curve)):
                raise RuntimeError(f"Non-finite final result | variant={variant} | run={run_index}")
            run_scores[run_index] = scores
            records.append({
                "variant": variant,
                "label": meta["label"],
                "run_index": run_index,
                "final_best_score": convergence_curve[-1],
                "save_dir": str(run_dir),
                "selection_rule": "all_five_independent_runs",
                **_token_totals(run_dir),
            })

        included_indices = _included_runs(records, variant)
        for record in records:
            record["included_in_curve"] = int(record["run_index"]) in included_indices
            final_rows.append(record)

        generation_curves = []
        convergence_curves = []
        for run_index in sorted(included_indices):
            scores = run_scores[run_index]
            expected_generations = set(range(generations + 1))
            if set(scores) != expected_generations:
                raise RuntimeError(
                    f"Incomplete generation series | variant={variant} | run={run_index} | "
                    f"expected={sorted(expected_generations)} | actual={sorted(scores)}"
                )
            generation_curve = _series(scores, generations, cumulative=False)
            convergence_curve = _series(scores, generations, cumulative=True)
            if not np.all(np.isfinite(generation_curve)) or not np.all(np.isfinite(convergence_curve)):
                raise RuntimeError(f"Non-finite generation result | variant={variant} | run={run_index}")
            generation_curves.append(generation_curve)
            convergence_curves.append(convergence_curve)
        if len(generation_curves) != EXPECTED_RUNS_PER_VARIANT:
            raise RuntimeError(
                f"Incomplete independent runs | variant={variant} | "
                f"expected={EXPECTED_RUNS_PER_VARIANT} runs | actual={len(generation_curves)}"
            )
        if not generation_curves:
            continue
        for name, curves, mean_key, std_key in (
            ("generation_best", generation_curves, "mean_generation_best", "std_generation_best"),
            ("convergence", convergence_curves, "mean_convergence", "std_convergence"),
        ):
            array = np.asarray(curves, dtype=float)
            mean = np.mean(array, axis=0)
            std = np.std(array, axis=0)
            for generation, (mean_value, std_value) in enumerate(zip(mean, std)):
                rows[name].append({
                    "variant": variant,
                    "label": meta["label"],
                    "iteration": generation,
                    mean_key: mean_value,
                    std_key: std_value,
                    "num_runs": len(curves),
                })

    _write_summary_csv(output_root / "ablation_generation_best_mean_std.csv", rows["generation_best"], "generation_best")
    _write_summary_csv(output_root / "ablation_convergence_mean_std.csv", rows["convergence"], "convergence")
    _write_final_csv(output_root / "ablation_run_final_summary.csv", final_rows)
    _plot(output_root / "ablation_best_path_mean_std.png", rows["generation_best"], variants, "mean_generation_best", "std_generation_best", "Best path length average")
    _plot(output_root / "ablation_convergence_mean_std.png", rows["convergence"], variants, "mean_convergence", "std_convergence", "Convergence curve average")


def _write_summary_csv(path: Path, rows: List[Dict], kind: str) -> None:
    fields = ["variant", "label", "iteration", f"mean_{kind}", f"std_{kind}", "num_runs"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_final_csv(path: Path, rows: List[Dict]) -> None:
    fields = [
        "variant",
        "label",
        "run_index",
        "final_best_score",
        "included_in_curve",
        "save_dir",
        "llm_requests",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, rows: List[Dict], variants: Dict, mean_key: str, std_key: str, ylabel: str) -> None:
    palette = {
        "full_system": "#1f77b4",
        "no_phase0": "#ff7f0e",
        "no_phase1": "#2ca02c",
        "no_crossover": "#d62728",
        "no_mutation": "#9467bd",
        "no_greedy": "#8c564b",
    }
    with plt.rc_context(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
        for variant, meta in variants.items():
            selected = sorted((row for row in rows if row["variant"] == variant), key=lambda row: row["iteration"])
            if not selected:
                continue
            x = np.asarray([row["iteration"] for row in selected], dtype=float)
            mean = np.asarray([row[mean_key] for row in selected], dtype=float)
            std = np.asarray([row[std_key] for row in selected], dtype=float)
            color = palette.get(variant, None)
            linewidth = 2.8 if variant == "full_system" else 2.3
            ax.plot(
                x,
                mean,
                meta["line_style"],
                color=color,
                linewidth=linewidth,
                label=meta["label"],
                solid_capstyle="round",
                dash_capstyle="round",
                zorder=3,
            )
            ax.fill_between(
                x,
                mean - std,
                mean + std,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlim(min(row["iteration"] for row in rows), max(row["iteration"] for row in rows))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.tick_params(axis="both", which="major", labelsize=10, direction="in", top=True, right=True, length=4, width=0.9)
        for spine in ax.spines.values():
            spine.set_linewidth(0.95)
            spine.set_color("#222222")
        ax.legend(frameon=False, fontsize=10, loc="upper right", handlelength=2.8, labelspacing=0.45)

        fig.savefig(path, bbox_inches="tight", facecolor="white")
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _worker(variant: str, output_root: str, baseline: str) -> int:
    root = Path(output_root)
    generations = _infer_generations(root)
    for run_index in range(1, RUNS_PER_VARIANT + 1):
        run_dir = root / variant / f"run_{run_index:02d}"
        if _is_complete_run(run_dir, generations):
            logging.getLogger(f"ablation.{variant}").info(
                "Skipping existing complete run | variant=%s | run=%s", variant, run_index
            )
            continue
        _run_one(variant, run_index, root, Path(baseline))
    return 0


def _extend_worker(variant: str, output_root: str, target_generations: int) -> int:
    for run_index in range(1, RUNS_PER_VARIANT + 1):
        _extend_one(variant, run_index, Path(output_root), target_generations)
    return 0


def _minimum_completed_generation(output_root: Path) -> int:
    completed = []
    for variant in get_ablation_variants():
        for run_index in range(1, RUNS_PER_VARIANT + 1):
            run_dir = output_root / variant / f"run_{run_index:02d}"
            scores = _read_generation_scores(run_dir / "generation_summary.csv")
            if not scores:
                raise RuntimeError(f"Missing generation history | variant={variant} | run={run_index}")
            completed.append(max(scores))
    return min(completed)


def _run_batch(output_root: Path, reuse_initialization_root: str = "") -> None:
    baseline = (
        _reuse_shared_initialization(output_root, Path(reuse_initialization_root))
        if reuse_initialization_root
        else _prepare_shared_initialization(output_root)
    )
    processes = []
    for variant in get_ablation_variants():
        variant_dir = output_root / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        stdout = (variant_dir / "variant_stdout.log").open("w", encoding="utf-8")
        stderr = (variant_dir / "variant_stderr.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, "-u", __file__, "--worker", variant, "--output-root", str(output_root), "--baseline", str(baseline)],
            stdout=stdout,
            stderr=stderr,
        )
        processes.append((variant, process, stdout, stderr))

    active = {variant: (process, stdout, stderr) for variant, process, stdout, stderr in processes}
    failures = []
    while active:
        completed = []
        for variant, (process, stdout, stderr) in active.items():
            code = process.poll()
            if code is None:
                continue
            stdout.close()
            stderr.close()
            completed.append((variant, code))
        for variant, code in completed:
            del active[variant]
            if code != 0:
                failures.append((variant, code))
        time.sleep(2)
    if failures:
        raise RuntimeError(f"Ablation workers failed: {failures}")
    _summarize(output_root)


def _extend_batch(output_root: Path, target_generations: int) -> None:
    completed_generation = _minimum_completed_generation(output_root)
    if target_generations <= completed_generation:
        raise ValueError(
            f"Target generations must be greater than the completed total | current={completed_generation} | "
            f"target={target_generations}"
        )

    processes = []
    for variant in get_ablation_variants():
        variant_dir = output_root / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        stdout = (variant_dir / "variant_stdout.log").open("a", encoding="utf-8")
        stderr = (variant_dir / "variant_stderr.log").open("a", encoding="utf-8")
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                __file__,
                "--extend-worker",
                variant,
                "--output-root",
                str(output_root),
                "--target-generations",
                str(target_generations),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        processes.append((variant, process, stdout, stderr))

    active = {variant: (process, stdout, stderr) for variant, process, stdout, stderr in processes}
    failures = []
    while active:
        completed = []
        for variant, (process, stdout, stderr) in active.items():
            code = process.poll()
            if code is None:
                continue
            stdout.close()
            stderr.close()
            completed.append((variant, code))
        for variant, code in completed:
            del active[variant]
            if code != 0:
                failures.append((variant, code))
        time.sleep(2)
    if failures:
        raise RuntimeError(f"Ablation extension workers failed: {failures}")
    _summarize(output_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--extend-worker")
    parser.add_argument("--output-root")
    parser.add_argument("--baseline")
    parser.add_argument("--reuse-initialization-root")
    parser.add_argument("--extend-existing-root")
    parser.add_argument("--target-generations", type=int)
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.output_root, args.baseline)
        return
    if args.extend_worker:
        _extend_worker(args.extend_worker, args.output_root, int(args.target_generations))
        return
    if args.extend_existing_root:
        if not args.target_generations:
            raise ValueError("--target-generations is required when using --extend-existing-root")
        output_root = Path(args.extend_existing_root)
        _extend_batch(output_root, int(args.target_generations))
        print(output_root.resolve())
        return
    output_root = (
        Path(args.output_root)
        if args.output_root
        else OUTPUT_ROOT / "ablation" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_root.mkdir(parents=True, exist_ok=True)
    _run_batch(output_root, args.reuse_initialization_root or "")
    print(output_root.resolve())


if __name__ == "__main__":
    main()
