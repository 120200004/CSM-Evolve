from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from algorithms.common import check_tour, parse_tsplib, tour_length
from algorithms.methods import run_acoav, run_hsdaco, run_idcsa

ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = ROOT.parents[1]
DATA_DIR = Path(os.environ.get("TSPLIB_DATA_ROOT", RELEASE_ROOT / "data/raw/tsplib"))
RESULTS = RELEASE_ROOT / "outputs/tsp/baseline_reproduction_39dataset_10run"
SOLVERS = {"acoav": run_acoav, "hsdaco": run_hsdaco, "idcsa3opt": run_idcsa}
SEEDS = tuple(range(20261001, 20261011))
ITERATIONS = 1000
SOURCES = (ROOT / "algorithms" / "common.py", ROOT / "algorithms" / "methods.py",
           ROOT / "algorithms" / "hsdaco_cc.py")
ARCHIVED_SOURCE_HASHES = {'methods.py': {'650ef68c027efd97914fe599f2e89c828839e8bafb269dae63b061e378077b67', 'fc32d528db69676aa4c2b2bca4611f46353a7f50a7095423a95508b263bcac5a'}, 'hsdaco_cc.py': {'cc037bbc872c4ebd2065044e81d491b2b64d143de562cfc1a4f912ca3e6a5c71'}}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid(record: dict, algorithm: str, dataset: str, seed: int,
          distances: np.ndarray, data_hash: str, source_hashes: dict[str, str]) -> bool:
    saved_hashes = record.get("algorithm_source_sha256", {})
    source_ok = all(
        saved_hashes.get(name) in ARCHIVED_SOURCE_HASHES.get(name, set()) | {value}
        for name, value in source_hashes.items()
    )
    if (record.get("algorithm") != algorithm or record.get("dataset") != dataset
            or record.get("seed") != seed or record.get("status") != "ok"
            or record.get("iterations") != ITERATIONS
            or record.get("completed_outer_iterations") != ITERATIONS
            or record.get("dataset_sha256") != data_hash or not source_ok):
        return False
    try:
        tour = np.asarray(record["tour"], dtype=np.int64)
        check_tour(tour, len(distances))
        return tour_length(tour, distances) == int(record["score"])
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=SOLVERS, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument("--job-list", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Select one seed of the fixed protocol.")
    args = parser.parse_args()
    out = args.output_dir if args.output_dir else RESULTS / f"independent_{args.algorithm}_{args.shard}"
    if not args.plan:
        out.mkdir(parents=True, exist_ok=True)
    path = out / "runs.jsonl"
    source_hashes = {source.name: digest(source) for source in SOURCES}
    legacy = {}
    saved = {}
    for records_path in (RESULTS / args.algorithm / "runs.jsonl", path):
        if records_path.exists():
            for line in records_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                key = (record.get("dataset"), record.get("seed"))
                if records_path != path:
                    legacy[key] = record
                saved[key] = record
    protocol = json.loads((ROOT / "experiment_protocol.json").read_text(encoding="utf-8"))
    datasets = protocol["datasets"]
    matrices = {dataset: parse_tsplib(DATA_DIR / dataset)[0] for dataset in datasets}
    data_hashes = {dataset: digest(DATA_DIR / dataset) for dataset in datasets}
    baseline_pending = [(dataset, seed) for dataset in datasets for seed in SEEDS
                        if not valid(legacy.get((dataset, seed), {}), args.algorithm, dataset, seed,
                                     matrices[dataset], data_hashes[dataset], source_hashes)]
    assigned = [(dataset, seed) for dataset, seed in baseline_pending[args.shard::4]
                if not valid(saved.get((dataset, seed), {}), args.algorithm, dataset, seed,
                             matrices[dataset], data_hashes[dataset], source_hashes)]
    if args.shard == 1:
        assigned.reverse()
    if args.job_list:
        assigned = [tuple(item) for item in json.loads(args.job_list.read_text(encoding="utf-8"))]
        assigned = [(dataset, int(seed)) for dataset, seed in assigned
                    if not valid(saved.get((dataset, seed), {}), args.algorithm, dataset, seed,
                                 matrices[dataset], data_hashes[dataset], source_hashes)]
    if args.seed is not None:
        assigned = [(dataset, seed) for dataset, seed in assigned if seed == args.seed]
    if args.plan:
        print(json.dumps({"algorithm": args.algorithm, "shard": args.shard,
                          "assigned": len(assigned), "first": assigned[0] if assigned else None,
                          "last": assigned[-1] if assigned else None}))
        return
    progress = out / "progress.json"
    for index, (dataset, seed) in enumerate(assigned, 1):
        started = time.perf_counter()
        distances = matrices[dataset]
        np.random.seed(seed)
        tour, score = SOLVERS[args.algorithm](distances, seed, ITERATIONS)
        tour = np.asarray(tour, dtype=np.int64)
        check_tour(tour, len(distances))
        measured = tour_length(tour, distances)
        if int(score) != measured:
            raise ValueError("solver score does not match recomputed score")
        record = {"algorithm": args.algorithm, "dataset": dataset, "seed": seed,
                  "iterations": ITERATIONS, "completed_outer_iterations": ITERATIONS,
                  "dataset_sha256": data_hashes[dataset],
                  "algorithm_source_sha256": source_hashes,
                  "status": "ok", "score": measured, "tour": tour.tolist(),
                  "edge_weight_type": "EUC_2D",
                  "elapsed_seconds": round(time.perf_counter() - started, 6)}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
        progress.write_text(json.dumps({"status": "running", "algorithm": args.algorithm,
                                        "shard": args.shard, "completed": index,
                                        "total": len(assigned),
                                        "last": {"dataset": dataset, "seed": seed,
                                                 "score": measured}}, indent=2), encoding="utf-8")
    progress.write_text(json.dumps({"status": "complete", "algorithm": args.algorithm,
                                    "shard": args.shard, "completed": len(assigned),
                                    "total": len(assigned)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
