from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty

for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "1"

import numpy as np
import numba
from numba import njit


ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = ROOT.parents[1]
DATA_DIR = Path(os.environ.get("TSPLIB_DATA_ROOT", RELEASE_ROOT / "data/raw/tsplib"))
ALGORITHM_DIR = ROOT / "algorithms"
RESULTS_DIR = RELEASE_ROOT / "outputs/tsp/generated_algorithm_10run"
SAVED_RESULTS = RELEASE_ROOT / "data/raw/tsp/generated_algorithm_10run/results"
OPTIMAL_VALUES_PATH = ROOT / "optimal_tour_lengths.json"
ALGORITHMS = [f"algorithm_{index:02d}" for index in range(1, 8)]
SEEDS = list(range(20261001, 20261011))
OUTER_ITERATIONS = 1000
WORKERS = len(ALGORITHMS)
_SOLVER_CACHE: dict[str, tuple[object, str, dict[str, object]]] = {}


@njit
def calculate_path_length_numba(path, dist_matrix):
    n = len(path)
    total = 0
    for i in range(n):
        total += dist_matrix[path[i]][path[(i + 1) % n]]
    return total


class IterationTracker:
    def __init__(self) -> None:
        self.completed = 0

    def iterations(self, values):
        for value in values:
            yield value
            self.completed += 1


def fast_path_length(path, dist_matrix) -> int:
    path_array = np.asarray(path, dtype=np.int64)
    return int(calculate_path_length_numba(path_array, dist_matrix))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_optimal_values(dataset_names: list[str]) -> tuple[dict[str, int], str]:
    data = json.loads(OPTIMAL_VALUES_PATH.read_text(encoding="utf-8"))
    values = data["values"]
    missing = sorted(set(dataset_names) - values.keys())
    if missing:
        raise ValueError(f"No verified optimal tour length for: {', '.join(missing)}")
    if data.get("edge_weight_type") != "EUC_2D":
        raise ValueError("Optimal tour lengths must use EUC_2D scoring")
    return {name: int(values[name]) for name in dataset_names}, str(data["source"])


def read_tsplib_instance(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    metadata: dict[str, str] = {}
    coordinates: dict[int, tuple[float, float]] = {}
    in_coordinates = False

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.upper() == "NODE_COORD_SECTION":
            in_coordinates = True
            continue
        if line.upper() == "EOF":
            break

        if not in_coordinates:
            if ":" in line:
                key, value = line.split(":", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                key, value = parts
            metadata[key.strip().upper()] = value.strip()
            continue

        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Invalid coordinate at {path.name}:{line_number}")
        node_id = int(parts[0])
        if node_id in coordinates:
            raise ValueError(f"Duplicate node ID {node_id} in {path.name}")
        coordinates[node_id] = (float(parts[1]), float(parts[2]))

    dimension = int(metadata["DIMENSION"])
    if metadata.get("TYPE", "").upper() != "TSP":
        raise ValueError(f"{path.name} is not a TSP instance")
    if metadata.get("EDGE_WEIGHT_TYPE", "").upper() != "EUC_2D":
        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE in {path.name}")
    if sorted(coordinates) != list(range(1, dimension + 1)):
        raise ValueError(f"Coordinate IDs or DIMENSION do not match in {path.name}")

    cities = np.asarray([coordinates[node_id] for node_id in range(1, dimension + 1)], dtype=np.float64)
    if not np.isfinite(cities).all():
        raise ValueError(f"Non-finite coordinates in {path.name}")
    delta = cities[:, None, :] - cities[None, :, :]
    distances = np.floor(np.hypot(delta[:, :, 0], delta[:, :, 1]) + 0.5).astype(np.int64)
    np.fill_diagonal(distances, 0)
    return distances, metadata


def load_solver(algorithm: str, tracker: IterationTracker) -> tuple[object, str]:
    if algorithm in _SOLVER_CACHE:
        solver, source_hash, namespace = _SOLVER_CACHE[algorithm]
        namespace["_iteration_tracker"] = tracker
        return solver, source_hash

    source = ALGORITHM_DIR / f"{algorithm}.py"
    source_text = source.read_text(encoding="utf-8-sig")
    namespace = {
        "__file__": str(source),
        "__name__": f"supplied_{algorithm}",
        "Path": Path,
        "WARM_START_TOUR": "__warm_start_not_provided__.tour",
        "_iteration_tracker": tracker,
        "_fast_path_length": fast_path_length,
    }
    exec(compile(source_text, str(source), "exec"), namespace)
    solver = namespace.get("solve_tsp")
    if not callable(solver):
        raise TypeError(f"{source.name} does not define callable solve_tsp")

    value = (solver, sha256_file(source), namespace)
    _SOLVER_CACHE[algorithm] = value
    return solver, value[1]


def execute_trial(algorithm: str, dataset_name: str, seed: int) -> dict[str, object]:
    dataset_path = DATA_DIR / dataset_name
    source_path = ALGORITHM_DIR / f"{algorithm}.py"
    started = time.perf_counter()
    record: dict[str, object] = {
        "algorithm": algorithm,
        "dataset": dataset_name,
        "seed": seed,
        "dataset_sha256": sha256_file(dataset_path),
        "source_sha256": sha256_file(source_path),
    }
    output = io.StringIO()
    tracker = IterationTracker()

    try:
        dist_matrix, metadata = read_tsplib_instance(dataset_path)
        solver, source_hash = load_solver(algorithm, tracker)
        record["source_sha256"] = source_hash
        random.seed(seed)
        np.random.seed(seed)

        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = solver(dist_matrix.copy())

        if isinstance(result, tuple):
            result = result[0]
        path = np.asarray(result)
        if path.ndim != 1 or path.size != dist_matrix.shape[0]:
            raise ValueError("Solver returned a tour with the wrong shape or length")
        if not np.issubdtype(path.dtype, np.integer):
            if not np.isfinite(path).all() or not np.equal(path, np.floor(path)).all():
                raise ValueError("Solver returned non-integer city indices")
        path = path.astype(np.int64)
        if np.any(path < 0) or np.any(path >= dist_matrix.shape[0]):
            raise ValueError("Solver returned an out-of-range city index")
        if np.unique(path).size != dist_matrix.shape[0]:
            raise ValueError("Solver returned a tour with duplicate city indices")

        score = int(calculate_path_length_numba(path, dist_matrix))
        record.update(
            {
                "status": "ok",
                "score": score,
                "tour": path.tolist(),
                "dimension": int(metadata["DIMENSION"]),
                "completed_outer_iterations": tracker.completed,
            }
        )
        if tracker.completed != OUTER_ITERATIONS:
            record.update(
                {
                    "status": "error",
                    "score": None,
                    "error": (
                        f"Expected {OUTER_ITERATIONS} completed outer iterations; "
                        f"observed {tracker.completed}"
                    ),
                }
            )
    except Exception as exc:
        record.update(
            {
                "status": "error",
                "score": None,
                "tour": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=12),
            }
        )
    finally:
        record["completed_outer_iterations"] = tracker.completed
        record["runtime_seconds"] = round(time.perf_counter() - started, 6)
        record["captured_output"] = output.getvalue()[-2000:]
    return record


def read_existing_successes() -> dict[tuple[str, str, int], dict[str, object]]:
    completed: dict[tuple[str, str, int], dict[str, object]] = {}
    source_hashes = {
        algorithm: sha256_file(ALGORITHM_DIR / f"{algorithm}.py")
        for algorithm in ALGORITHMS
    }
    dataset_hashes = {
        path.name: sha256_file(path)
        for path in DATA_DIR.glob("*.tsp")
    }
    for algorithm in ALGORITHMS:
        latest: dict[tuple[str, int], dict[str, object]] = {}
        for results_root in (SAVED_RESULTS, RESULTS_DIR):
            records_file = results_root / algorithm / "runs.jsonl"
            if not records_file.exists():
                continue
            with records_file.open("r", encoding="utf-8") as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    dataset = str(record.get("dataset", ""))
                    seed = record.get("seed")
                    if dataset and seed in SEEDS:
                        latest[(dataset, int(seed))] = record
        for (dataset, seed), record in latest.items():
            if (
                record.get("status") == "ok"
                and record.get("completed_outer_iterations") == OUTER_ITERATIONS
                and record.get("source_sha256") == source_hashes[algorithm]
                and record.get("dataset_sha256") == dataset_hashes.get(dataset)
            ):
                completed[(algorithm, dataset, seed)] = record
    return completed


def get_optimal_stop_info(
    records: dict[tuple[str, str, int], dict[str, object]],
    dataset: str,
    optimal_value: int,
) -> dict[str, object] | None:
    achieved_by = []
    for algorithm in ALGORITHMS:
        runs = [records.get((algorithm, dataset, seed)) for seed in SEEDS]
        if all(run is not None for run in runs):
            scores = [int(run["score"]) for run in runs if run is not None]
            if min(scores) >= optimal_value and sum(scores) == optimal_value * len(SEEDS):
                achieved_by.append(algorithm)
    if not achieved_by:
        return None
    return {
        "optimal_value": optimal_value,
        "mean": optimal_value,
        "runs": len(SEEDS),
        "achieved_by": achieved_by,
    }


def build_optimal_skip_state(
    records: dict[tuple[str, str, int], dict[str, object]],
    dataset_names: list[str],
    optimal_values: dict[str, int],
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, dict[str, object]]]]:
    optimal_stops: dict[str, dict[str, object]] = {}
    skipped_algorithms: dict[str, dict[str, dict[str, object]]] = {
        algorithm: {} for algorithm in ALGORITHMS
    }
    for dataset in dataset_names:
        info = get_optimal_stop_info(records, dataset, optimal_values[dataset])
        if info is None:
            continue
        optimal_stops[dataset] = info
        for algorithm in ALGORITHMS:
            completed_count = sum(
                (algorithm, dataset, seed) in records for seed in SEEDS
            )
            if algorithm not in info["achieved_by"] and completed_count < len(SEEDS):
                skipped_algorithms[algorithm][dataset] = info
    return optimal_stops, skipped_algorithms


def write_json(path: Path, value: object) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)


def summarize_results(
    dataset_names: list[str],
    records: dict[tuple[str, str, int], dict[str, object]],
    skipped_algorithms: dict[str, dict[str, dict[str, object]]],
    optimal_values: dict[str, int],
) -> None:
    grouped: dict[str, dict[str, list[dict[str, object]]]] = {name: {} for name in ALGORITHMS}
    selected_datasets = set(dataset_names)
    for (algorithm, dataset, _), record in records.items():
        if dataset in selected_datasets:
            grouped[algorithm].setdefault(dataset, []).append(record)

    means: dict[str, dict[str, float]] = {dataset: {} for dataset in dataset_names}
    summary_fields = [
        "algorithm",
        "dataset",
        "evaluation_status",
        "successful_runs",
        "mean",
        "sample_sd",
        "observed_partial_mean",
        "minimum",
        "maximum",
        "known_optimum",
        "skipped_due_to_optimum_by",
    ]

    for algorithm in ALGORITHMS:
        output_dir = RESULTS_DIR / algorithm
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary_fields)
            writer.writeheader()
            for dataset in dataset_names:
                scores = [int(row["score"]) for row in grouped[algorithm].get(dataset, [])]
                complete = len(scores) == len(SEEDS)
                mean = statistics.mean(scores) if complete else ""
                sample_sd = statistics.stdev(scores) if complete else ""
                partial_mean = statistics.mean(scores) if scores and not complete else ""
                skip_info = skipped_algorithms[algorithm].get(dataset)
                evaluation_status = (
                    "complete"
                    if complete
                    else "skipped_after_optimal"
                    if skip_info
                    else "incomplete"
                )
                if complete:
                    means[dataset][algorithm] = mean
                writer.writerow(
                    {
                        "algorithm": algorithm,
                        "dataset": dataset,
                        "evaluation_status": evaluation_status,
                        "successful_runs": len(scores),
                        "mean": mean,
                        "sample_sd": sample_sd,
                        "observed_partial_mean": partial_mean,
                        "minimum": min(scores) if scores else "",
                        "maximum": max(scores) if scores else "",
                        "known_optimum": optimal_values[dataset],
                        "skipped_due_to_optimum_by": (
                            ";".join(skip_info["achieved_by"]) if skip_info else ""
                        ),
                    }
                )

    selected_path = RESULTS_DIR / "selected_by_dataset.csv"
    selected_fields = [
        "dataset",
        "framework_candidate_source",
        "successful_runs",
        "mean",
        "sample_sd",
        "known_optimum",
        "selection_basis",
    ]
    with selected_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected_fields)
        writer.writeheader()
        for dataset in dataset_names:
            candidates = means[dataset]
            if not candidates:
                continue
            winner = min(candidates, key=lambda name: (candidates[name], ALGORITHMS.index(name)))
            rows = grouped[winner][dataset]
            scores = [int(row["score"]) for row in rows]
            writer.writerow(
                {
                    "dataset": dataset,
                    "framework_candidate_source": winner,
                    "successful_runs": len(scores),
                    "mean": statistics.mean(scores),
                    "sample_sd": statistics.stdev(scores),
                    "known_optimum": optimal_values[dataset],
                    "selection_basis": (
                        "proven_optimum"
                        if sum(scores) == optimal_values[dataset] * len(SEEDS)
                        else "lowest_complete_mean"
                    ),
                }
            )

def resolve_datasets(requested: list[str] | None) -> list[str]:
    available_paths = sorted(
        DATA_DIR.glob("*.tsp"),
        key=lambda path: (int(read_tsplib_instance(path)[1]["DIMENSION"]), path.name.lower()),
    )
    if not available_paths:
        raise FileNotFoundError(f"No TSPLIB instances found in {DATA_DIR}")
    available = {path.stem.lower(): path.name for path in available_paths}
    if requested is None:
        return [path.name for path in available_paths]
    requested_names = set()
    for item in requested:
        key = Path(item).stem.lower()
        if key not in available:
            raise ValueError(f"Unknown dataset: {item}")
        requested_names.add(available[key])
    return [path.name for path in available_paths if path.name in requested_names]


def plan_only(dataset_names: list[str]) -> None:
    optimal_values, optimal_values_source = load_optimal_values(dataset_names)
    for name in dataset_names:
        path = DATA_DIR / name
        read_tsplib_instance(path)
    for algorithm in ALGORITHMS:
        source = ALGORITHM_DIR / f"{algorithm}.py"
        compile(source.read_text(encoding="utf-8-sig"), str(source), "exec")
    existing = read_existing_successes()
    optimal_stops, skipped_algorithms = build_optimal_skip_state(
        existing, dataset_names, optimal_values
    )
    pending_solver_runs = 0
    pre_skipped_runs = 0
    for algorithm in ALGORITHMS:
        for dataset in dataset_names:
            for seed in SEEDS:
                if (algorithm, dataset, seed) in existing:
                    continue
                if dataset in optimal_stops and dataset in skipped_algorithms[algorithm]:
                    pre_skipped_runs += 1
                else:
                    pending_solver_runs += 1
    print(
        json.dumps(
            {
                "dataset_count": len(dataset_names),
                "datasets": dataset_names,
                "unique_algorithm_count": len(ALGORITHMS),
                "runs_per_algorithm_per_dataset": len(SEEDS),
                "workers_default": WORKERS,
                "dataset_order": "ascending DIMENSION, then case-insensitive filename",
                "first_dataset_runs_per_algorithm": len(SEEDS),
                "outer_iterations_required": OUTER_ITERATIONS,
                "maximum_solver_invocations": len(dataset_names) * len(ALGORITHMS) * len(SEEDS),
                "currently_pending_solver_invocations": pending_solver_runs,
                "currently_skipped_runs_from_known_optima": pre_skipped_runs,
                "known_optimal_datasets": optimal_stops,
                "optimal_values_source": optimal_values_source,
                "solver_invocations_started": 0,
            },
            indent=2,
        )
    )


def append_result(path: Path, record: dict[str, object]) -> None:
    append_results(path, [record])


def append_results(path: Path, records: list[dict[str, object]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def algorithm_worker(
    algorithm: str,
    jobs: list[tuple[str, str, int]],
    result_queue,
    ack_queue,
    skip_events,
) -> None:
    for _, dataset_name, seed in jobs:
        if skip_events[dataset_name].is_set():
            record = {"status": "skipped"}
        else:
            record = execute_trial(algorithm, dataset_name, seed)
        result_queue.put((algorithm, dataset_name, seed, record))
        if ack_queue.get() != (dataset_name, seed):
            raise RuntimeError(f"Result acknowledgement mismatch for {algorithm} {dataset_name} seed={seed}")


def run_selected(dataset_names: list[str]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    optimal_values, optimal_values_source = load_optimal_values(dataset_names)
    completed = read_existing_successes()
    optimal_stops, skipped_algorithms = build_optimal_skip_state(
        completed, dataset_names, optimal_values
    )
    manifest_path = RESULTS_DIR / "run_manifest.json"
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        history_path = RESULTS_DIR / "run_manifest_history.jsonl"
        append_result(
            history_path,
            {
                "archived_utc": datetime.now(timezone.utc).isoformat(),
                "manifest": previous_manifest,
            },
        )
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "runner_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(ROOT / "experiment_protocol.json"),
        "optimal_values_sha256": sha256_file(OPTIMAL_VALUES_PATH),
        "python": sys.version,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "workers": WORKERS,
        "worker_model": "one dedicated process per algorithm",
        "dataset_order": "ascending DIMENSION, then case-insensitive filename",
        "runs_per_dataset": len(SEEDS),
        "outer_iterations_required": OUTER_ITERATIONS,
        "optimal_values_source": optimal_values_source,
        "optimal_values": optimal_values,
        "optimal_skip_rule": (
            "After any algorithm completes all 10 valid fixed-seed runs for a dataset "
            "with arithmetic mean equal to the proven TSPLIB optimum, other algorithms "
            "skip remaining not-yet-started runs for that dataset. An already-running "
            "trial is allowed to finish and is retained."
        ),
        "maximum_solver_invocations": len(dataset_names) * len(ALGORITHMS) * len(SEEDS),
        "seeds": SEEDS,
        "datasets": {name: sha256_file(DATA_DIR / name) for name in dataset_names},
        "algorithms": {
            name: sha256_file(ALGORITHM_DIR / f"{name}.py") for name in ALGORITHMS
        },
        "datasets_reaching_proven_optimum": optimal_stops,
        "skipped_algorithm_datasets": skipped_algorithms,
        "previous_manifest_history": "run_manifest_history.jsonl",
    }
    write_json(manifest_path, manifest)
    jobs_by_algorithm = {
        algorithm: [
            (algorithm, dataset, seed)
            for dataset in dataset_names
            for seed in SEEDS
            if (algorithm, dataset, seed) not in completed
            and dataset not in skipped_algorithms[algorithm]
        ]
        for algorithm in ALGORITHMS
    }
    skipped_path = RESULTS_DIR / "skipped_runs.jsonl"
    existing_skip_keys = set()
    if skipped_path.exists():
        with skipped_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                existing_skip_keys.add(
                    (
                        record.get("algorithm"),
                        record.get("dataset"),
                        record.get("seed"),
                        record.get("source_sha256"),
                        record.get("dataset_sha256"),
                    )
                )
    initial_skip_records = []
    for algorithm in ALGORITHMS:
        for dataset, info in skipped_algorithms[algorithm].items():
            for seed in SEEDS:
                key = (
                    algorithm,
                    dataset,
                    seed,
                    manifest["algorithms"][algorithm],
                    manifest["datasets"][dataset],
                )
                if (algorithm, dataset, seed) in completed or key in existing_skip_keys:
                    continue
                initial_skip_records.append(
                    {
                        "algorithm": algorithm,
                        "dataset": dataset,
                        "seed": seed,
                        "source_sha256": manifest["algorithms"][algorithm],
                        "dataset_sha256": manifest["datasets"][dataset],
                        "status": "skipped",
                        "completed_outer_iterations": 0,
                        "reason": "another algorithm already reached the proven optimum",
                        "known_optimum": info["optimal_value"],
                        "optimal_mean": info["mean"],
                        "optimal_achieved_by": info["achieved_by"],
                        "recorded_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                existing_skip_keys.add(key)
    append_results(skipped_path, initial_skip_records)
    initial_skip_count = len(initial_skip_records)
    manifest["trials_skipped_before_start"] = initial_skip_count
    write_json(manifest_path, manifest)
    for algorithm in ALGORITHMS:
        output_dir = RESULTS_DIR / algorithm
        output_dir.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    ack_queues = {algorithm: context.Queue() for algorithm in ALGORITHMS}
    skip_events = {
        dataset: context.Event() for dataset in dataset_names
    }
    for dataset in optimal_stops:
        skip_events[dataset].set()
    processes = [
        context.Process(
            target=algorithm_worker,
            args=(
                algorithm,
                jobs_by_algorithm[algorithm],
                result_queue,
                ack_queues[algorithm],
                skip_events,
            ),
            name=f"tsp-{algorithm}",
        )
        for algorithm in ALGORITHMS
    ]
    total = sum(len(jobs) for jobs in jobs_by_algorithm.values())
    processed_count = 0
    successful_count = 0
    errors = 0
    skipped_count = initial_skip_count
    started_processes = []
    try:
        for process in processes:
            process.start()
            started_processes.append(process)
        print(
            f"Started {len(started_processes)} dedicated algorithm processes; "
            f"first dataset: {dataset_names[0] if dataset_names else 'none'}",
            flush=True,
        )
        while processed_count < total:
            try:
                algorithm, dataset, seed, record = result_queue.get(timeout=1)
            except Empty:
                failed = [process for process in started_processes if process.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(
                        "Algorithm worker exited unexpectedly: "
                        + ", ".join(f"{process.name}={process.exitcode}" for process in failed)
                    )
                if all(not process.is_alive() for process in started_processes):
                    break
                continue
            if record.get("status") == "skipped":
                info = optimal_stops.get(dataset)
                if info is None:
                    raise RuntimeError(
                        f"{algorithm} received a skip without a proven optimum for {dataset}"
                    )
                record = {
                    "algorithm": algorithm,
                    "dataset": dataset,
                    "seed": seed,
                    "dataset_sha256": manifest["datasets"][dataset],
                    "source_sha256": manifest["algorithms"][algorithm],
                    "status": "skipped",
                    "completed_outer_iterations": 0,
                    "reason": "another algorithm reached the proven optimum over all 10 runs",
                    "known_optimum": info["optimal_value"],
                    "optimal_mean": info["mean"],
                    "optimal_achieved_by": info["achieved_by"],
                }
                record["recorded_utc"] = datetime.now(timezone.utc).isoformat()
                append_result(skipped_path, record)
                skipped_count += 1
                print(
                    f"SKIP {algorithm} {dataset} seed={seed}: "
                    f"proven optimum {record['known_optimum']} reached by "
                    f"{', '.join(record['optimal_achieved_by'])}",
                    flush=True,
                )
            else:
                result_path = RESULTS_DIR / algorithm / "runs.jsonl"
                append_result(result_path, record)
            if record.get("status") == "ok":
                successful_count += 1
                completed[(algorithm, dataset, seed)] = record
                previous_optimal_datasets = set(optimal_stops)
                optimal_stops, skipped_algorithms = build_optimal_skip_state(
                    completed, dataset_names, optimal_values
                )
                newly_optimal = set(optimal_stops) - previous_optimal_datasets
                if newly_optimal:
                    for optimal_dataset in newly_optimal:
                        skip_events[optimal_dataset].set()
                    manifest["datasets_reaching_proven_optimum"] = optimal_stops
                    manifest["skipped_algorithm_datasets"] = skipped_algorithms
                    write_json(manifest_path, manifest)
            elif record.get("status") == "error":
                errors += 1
                print(
                    f"ERROR {algorithm} {dataset} seed={seed}: {record.get('error')}",
                    flush=True,
                )
            ack_queues[algorithm].put((dataset, seed))
            processed_count += 1
            if processed_count % 10 == 0 or processed_count == total:
                print(
                    f"Processed {processed_count}/{total} pending slots "
                    f"(runs={successful_count}, skipped={skipped_count}, errors={errors})",
                    flush=True,
                )

        for process in started_processes:
            process.join()
        failed = [process for process in started_processes if process.exitcode != 0]
        if failed:
            raise RuntimeError(
                "Algorithm worker failed: "
                + ", ".join(f"{process.name}={process.exitcode}" for process in failed)
            )
        if processed_count != total:
            raise RuntimeError(f"Processed {processed_count} of {total} expected trial slots")
    except BaseException:
        for process in started_processes:
            if process.is_alive():
                process.terminate()
        for process in started_processes:
            process.join()
        raise
    finally:
        result_queue.close()
        result_queue.join_thread()
        for ack_queue in ack_queues.values():
            ack_queue.close()
            ack_queue.join_thread()
    completed = read_existing_successes()
    optimal_stops, skipped_algorithms = build_optimal_skip_state(
        completed, dataset_names, optimal_values
    )
    summarize_results(dataset_names, completed, skipped_algorithms, optimal_values)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["processed_slots_this_run"] = processed_count
    manifest["completed_records_this_run"] = successful_count
    manifest["error_records_this_run"] = errors
    manifest["skipped_trials_this_run"] = skipped_count
    manifest["datasets_reaching_proven_optimum"] = optimal_stops
    manifest["skipped_algorithm_datasets"] = skipped_algorithms
    write_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the prepared 10-seed TSP evaluation.")
    parser.add_argument("--plan", action="store_true", help="Validate inputs and print the run count without solving.")
    parser.add_argument("--datasets", nargs="+", help="Dataset names or .tsp filenames; defaults to all available instances.")
    parser.add_argument("--summarize-only", action="store_true", help="Validate saved records and rebuild summaries without solver calls.")
    parser.add_argument("--demo", action="store_true", help="Use the bundled ch150 instance.")
    parser.add_argument("--seed", type=int, help="Run one seed for a named algorithm and instance.")
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    args = parser.parse_args()
    if args.summarize_only and (args.plan or args.demo or args.seed is not None or args.algorithm is not None):
        parser.error("--summarize-only cannot be combined with --plan, --demo, --seed or --algorithm")
    if args.demo:
        global DATA_DIR
        DATA_DIR = RELEASE_ROOT / "data/demo"
        if not args.plan and args.seed is None:
            parser.error("--demo requires --plan or --seed")
    if args.seed is not None or args.algorithm is not None:
        names = resolve_datasets(args.datasets or (["ch150"] if args.demo else None))
        if args.seed is None or args.algorithm is None or len(names) != 1 or args.plan:
            parser.error("specify --seed, --algorithm and one dataset for a single trial")
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be in 0..4294967295")
        record = execute_trial(args.algorithm, names[0], args.seed)
        print(json.dumps(record))
        if record["status"] != "ok":
            raise SystemExit(1)
        return
    if args.summarize_only:
        existing = read_existing_successes()
        dataset_names = resolve_datasets(args.datasets)
        optimal_values, _ = load_optimal_values(dataset_names)
        _, skipped_algorithms = build_optimal_skip_state(existing, dataset_names, optimal_values)
        summarize_results(dataset_names, existing, skipped_algorithms, optimal_values)
        print(f"Summaries rebuilt from saved records: {RESULTS_DIR}")
        return
    dataset_names = resolve_datasets(args.datasets)
    if args.plan:
        plan_only(dataset_names)
    else:
        run_selected(dataset_names)


if __name__ == "__main__":
    main()
