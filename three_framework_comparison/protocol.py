"""Shared, read-only TSPLIB and candidate-evaluation protocol."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from numba import njit


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TSPLIB_DATA_ROOT", str(ROOT.parent / "data/raw/tsplib"))).resolve()
TEMP_DIR = Path(os.environ.get("COMPARISON_OUTPUT_ROOT", str(ROOT.parent / "outputs/three_framework_comparison"))).resolve() / "tmp"
INSTANCES = tuple(sorted(path.stem for path in DATA_DIR.glob("*.tsp")))
if len(INSTANCES) != 39:
    raise RuntimeError(f"Expected the 39 paper TSP instances, found {len(INSTANCES)}")
SEEDS = (20261001, 20261002, 20261003)
FINAL_SEEDS = tuple(range(20261001, 20261011))
SEARCH_ITERATIONS = 30
SOLVER_ITERATIONS = 1000
SOLVER_TIMEOUT_SECONDS = 600


@njit
def tour_length(tour: np.ndarray, distances: np.ndarray) -> int:
    total = 0
    for i in range(tour.size):
        total += distances[tour[i], tour[(i + 1) % tour.size]]
    return total


def read_instance(name: str) -> np.ndarray:
    if name not in INSTANCES:
        raise ValueError(f"Instance is outside the protocol: {name}")
    metadata: dict[str, str] = {}
    coordinates: dict[int, tuple[float, float]] = {}
    in_coordinates = False
    for line in (DATA_DIR / f"{name}.tsp").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line == "NODE_COORD_SECTION":
            in_coordinates = True
            continue
        if line == "EOF":
            break
        if not line:
            continue
        if in_coordinates:
            parts = line.split()
            coordinates[int(parts[0])] = (float(parts[1]), float(parts[2]))
        else:
            parts = line.split(":", 1) if ":" in line else line.split(None, 1)
            if len(parts) == 2:
                metadata[parts[0].strip().upper()] = parts[1].strip()
    dimension = int(metadata["DIMENSION"])
    if metadata.get("TYPE") != "TSP" or metadata.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError("Only symmetric EUC_2D TSP is supported")
    if sorted(coordinates) != list(range(1, dimension + 1)):
        raise ValueError("Coordinate IDs do not match the declared dimension")
    cities = np.asarray([coordinates[i] for i in range(1, dimension + 1)])
    delta = cities[:, None, :] - cities[None, :, :]
    distances = np.floor(np.hypot(delta[:, :, 0], delta[:, :, 1]) + 0.5).astype(np.int64)
    np.fill_diagonal(distances, 0)
    return distances


def validate_tour(tour: object, dimension: int) -> np.ndarray:
    result = np.asarray(tour)
    if result.shape != (dimension,) or result.dtype.kind not in "iu":
        raise ValueError("Candidate did not return an integer tour of the correct length")
    if not np.array_equal(np.sort(result), np.arange(dimension)):
        raise ValueError("Candidate did not return a permutation")
    return result.astype(np.int64)


def score_candidate(
    code_path: Path, instance: str, *, framework: str = "solver", final: bool = False
) -> list[dict[str, object]]:
    """Execute an untrusted candidate in a separate process for each fixed seed.

    Solver contract: solve_tsp(distances, iterations) returns a tour.
    ReEvo contract: heuristics(distance_matrix)
    returns an edge-prior matrix, then the adapted ACO runs 1000 iterations.
    Failures are retained and never silently replaced or omitted.
    """
    if not code_path.is_file():
        raise FileNotFoundError(code_path)
    if framework not in {"solver", "csm", "reevo"}:
        raise ValueError(f"Unknown framework adapter: {framework}")
    distances = read_instance(instance)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    source_hash = hashlib.sha256(code_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="candidate_", dir=TEMP_DIR) as temp_name:
        temp_path = Path(temp_name)
        np.save(temp_path / "distances.npy", distances)
        runner_name = "reevo_worker.py" if framework == "reevo" else "candidate_worker.py"
        runner = Path(__file__).with_name(runner_name)
        for seed in FINAL_SEEDS if final else SEEDS:
            started = time.perf_counter()
            record: dict[str, object] = {
                "instance": instance,
                "seed": seed,
                "source_sha256": source_hash,
                "framework_adapter": framework,
                "evaluation_stage": "final" if final else "search",
                "status": "error",
            }
            try:
                completed = subprocess.run(
                    [sys.executable, "-B", str(runner), str(code_path.resolve()), str(seed), framework],
                    cwd=temp_path,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=SOLVER_TIMEOUT_SECONDS,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                if completed.returncode:
                    raise RuntimeError((completed.stderr or completed.stdout or "worker failed")[-500:])
                payload = json.loads(completed.stdout)
                tour = validate_tour(payload["tour"], distances.shape[0])
                record.update(status="ok", tour_length=int(tour_length(tour, distances)),
                              tour=tour.tolist())
            except (subprocess.TimeoutExpired, ValueError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
                record["error"] = str(exc)[:500]
            record["elapsed_seconds"] = time.perf_counter() - started
            records.append(record)
            if record["status"] != "ok":
                break
    return records


def summarize_records(records: list[dict[str, object]], expected_runs: int = len(SEEDS)) -> dict[str, object]:
    """Return sample mean, sample SD and best only for a complete seed set."""
    values = [int(item["tour_length"]) for item in records if item["status"] == "ok"]
    if len(values) != expected_runs or len(records) != expected_runs:
        raise ValueError("Cannot summarize an incomplete or failed evaluation")
    return {
        "runs": len(values),
        "mean": float(np.mean(values)),
        "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "best": min(values),
    }
