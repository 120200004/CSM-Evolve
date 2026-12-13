"""Check the code package, optionally including local external data."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt" and not str(ROOT).startswith("\\\\?\\"):
    ROOT = Path("\\\\?\\" + str(ROOT))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def payload_files(directory):
    for path in directory.iterdir():
        if path.name in {".git", "outputs"} or path == ROOT / "data/raw":
            continue
        if path.is_dir():
            yield from payload_files(path)
        elif path.is_file():
            yield path

def verify_figure4():
    runs = ("ch150", "ch150_run2", "ch150_run3")
    evidence = ROOT / "data/raw/three_framework_comparison/evidence/search"
    csm, llamea, reevo = [], [], []
    for run in runs:
        with (evidence / f"csm_evolve/{run}/search_run/generation_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["generation"]) for row in rows] != list(range(31)):
            raise ValueError(f"Figure 4 CSM generations: {run}")
        csm.append([(float(row["best_score"]), float(row["mean_score"])) for row in rows])

        checkpoint = json.loads((evidence / f"llamea/{run}/search_checkpoint.json").read_text(encoding="utf-8"))
        llamea_run = []
        for generation in range(31):
            candidates = [item for item in checkpoint["history"]
                          if int(item["generation"]) <= generation
                          and item.get("fitness") is not None
                          and math.isfinite(float(item["fitness"]))]
            if not candidates:
                raise ValueError(f"Figure 4 LLaMEA history: {run}/{generation}")
            best = min(candidates, key=lambda item: float(item["fitness"]))
            llamea_run.append((float(best["fitness"]), float(best["metadata"]["mean_score"])))
        llamea.append(llamea_run)

        checkpoint = json.loads((evidence / f"reevo/{run}/search_checkpoint.json").read_text(encoding="utf-8"))
        log = (evidence / f"reevo/{run}/run.log").read_text(encoding="utf-8")
        initial = re.search(r"Iteration 1: Elitist: ([0-9]+(?:\.[0-9]+)?)", log)
        if initial is None:
            raise ValueError(f"Figure 4 ReEvo initialization: {run}")
        initial_score = float(initial.group(1))
        metrics = checkpoint["generation_metrics"]
        if [int(item["generation"]) for item in metrics] != list(range(1, 31)):
            raise ValueError(f"Figure 4 ReEvo generations: {run}")
        reevo.append([(initial_score, initial_score)] + [
            (float(item["best_score"]), float(item["mean_score"])) for item in metrics
        ])

    figure = ROOT / "three_framework_comparison/figures/fig4_ch150.dat"
    lines = [line.split() for line in figure.read_text(encoding="utf-8").splitlines() if line.strip()]
    columns = ("g", "cb", "cs", "cm", "cms", "lb", "ls", "lm", "lms", "rb", "rs", "rm", "rms")
    if tuple(lines[0]) != columns or len(lines) != 32:
        raise ValueError("Figure 4 data shape or columns")
    for generation, fields in enumerate(lines[1:]):
        if len(fields) != len(columns) or int(fields[0]) != generation:
            raise ValueError(f"Figure 4 row: {generation}")
        expected = []
        for framework in (csm, llamea, reevo):
            for metric in (0, 1):
                values = [run[generation][metric] for run in framework]
                expected.extend((statistics.mean(values), statistics.stdev(values)))
        if any(abs(float(saved) - value) > 0.00011 for saved, value in zip(fields[1:], expected, strict=True)):
            raise ValueError(f"Figure 4 values differ from saved searches: {generation}")
    print("PASS: Figure 4's 31 generations and 372 values match saved three-framework searches.")

def verify_figure5():
    variants = ("full_system", "no_phase0", "no_phase1", "no_crossover", "no_mutation", "no_greedy")
    source = ROOT / "data/raw/tsp/evidence/tsp225_ablation_historical/full_experiment_20260730/ablation_reference_final5_curves.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 96:
        raise ValueError("Figure 5 source row count")
    for variant in variants:
        saved = [row for row in records if row["variant"] == variant]
        figure = ROOT / f"tsp/figures/fig5_{variant}.dat"
        lines = [line.split() for line in figure.read_text(encoding="utf-8").splitlines() if line.strip()]
        if (len(saved) != 16 or len(lines) != 17
                or lines[0] != ["iteration", "mean_gap_pct", "std_gap_pct"]):
            raise ValueError(f"Figure 5 shape: {variant}")
        for generation, (row, fields) in enumerate(zip(saved, lines[1:], strict=True)):
            if len(fields) != 3 or int(row["iteration"]) != generation or int(fields[0]) != generation:
                raise ValueError(f"Figure 5 row: {variant}/{generation}")
            gaps = [float(value) for value in row["selected_run_gaps"].split("|")]
            if len(gaps) != 5:
                raise ValueError(f"Figure 5 runs: {variant}/{generation}")
            for actual, expected in ((statistics.mean(gaps), float(row["mean_gap_pct"])),
                                     (statistics.pstdev(gaps), float(row["std_gap_pct"])),
                                     (float(fields[1]), float(row["mean_gap_pct"])),
                                     (float(fields[2]), float(row["std_gap_pct"]))):
                if abs(actual - expected) > 0.00000001:
                    raise ValueError(f"Figure 5 values: {variant}/{generation}")
    print("PASS: Figure 5's 96 points match five-run ablation records.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true", help="also verify locally provisioned data and saved record counts")
    args = parser.parse_args()
    source_rows = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))["files"]
    seen = set()
    for row in source_rows:
        relative = row["path"]
        path = ROOT / relative
        if relative in seen or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid or duplicate source path: {relative}")
        seen.add(relative)
        if not path.is_file() or digest(path) != row["sha256"] or path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Source hash/size mismatch: {relative}")
    token = re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})")
    python_count = 0
    for path in payload_files(ROOT):
        relative = path.relative_to(ROOT)
        if any(part in {"__pycache__", "vendor", "numba_cache", "tmp", "cache", "results", "runs", "run_results"} for part in relative.parts):
            raise ValueError(f"Runtime file in code package: {relative}")
        if path.name.startswith(".env") or path.stat().st_size > 50 * 1024 * 1024:
            raise ValueError(f"Excluded file in code package: {relative}")
        text = path.read_text(encoding="utf-8-sig")
        if token.search(text):
            raise ValueError(f"Credential-shaped token in: {relative}")
        if path.suffix == ".py":
            ast.parse(text, filename=str(relative))
            python_count += 1
        elif path.suffix == ".json":
            json.loads(text)
    task_root = ROOT / "frameworks/CSM-Evolve/task_sources"
    task_count = 0
    algorithm_count = 0
    for task in task_root.iterdir():
        if not task.is_dir():
            continue
        if not (task / "system_code/main.py").is_file():
            raise ValueError(f"Task entry missing: {task.name}")
        library = task / "initial_algorithm_library"
        library_manifest = json.loads((library / "algorithm_sources.json").read_text(encoding="utf-8"))
        sections = [library_manifest] if "algorithms" in library_manifest else [value for value in library_manifest.values() if isinstance(value, dict) and "algorithms" in value]
        for section in sections:
            algorithms = section["algorithms"]
            if isinstance(algorithms, dict):
                algorithms = algorithms["algorithms"]
            names = [entry["file"] if isinstance(entry, dict) else entry for entry in algorithms]
            names = [name for name in names if name not in section.get("excluded", [])] + section.get("additions", [])
            for name in names:
                if not (library / name).is_file() and len(list(library.rglob(Path(name).name))) != 1:
                    raise ValueError(f"Initial algorithm missing or ambiguous: {task.name}/{name}")
            algorithm_count += len(names)
        task_count += 1
    if task_count != 9 or algorithm_count != 135:
        raise ValueError("Nine-task initial library inventory mismatch")
    print(f"PASS: {task_count} task entries and {algorithm_count} initial algorithm references.")
    manifest = json.loads((ROOT / "data/MANIFEST.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        path = ROOT / row["path"]
        if digest(path) != row["sha256"] or path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Demo hash/size mismatch: {row['path']}")
    demo = (ROOT / "data/demo/ch150.tsp").read_text(encoding="utf-8-sig")
    if not re.search(r"^DIMENSION\s*:\s*150\s*$", demo, flags=re.MULTILINE):
        raise ValueError("Demo dimension mismatch")
    print(f"PASS: {len(source_rows)} source hashes, {python_count} Python files, JSON syntax, demo and package exclusions.")
    if args.with_data:
        raw_root = ROOT / "data/raw"
        if not raw_root.is_dir():
            raise SystemExit(
                "data/raw is not present. This submission package contains the source code, "
                "configurations, demonstration inputs, and the manifest only. The run-level "
                "archives (about 1.07 GB) are not included; see UNPACK_DATA.txt for how to "
                "obtain and restore them. Re-run without --with-data to check the code package."
            )
        entries = manifest["external_files"]
        paths = set()
        for row in entries:
            path = ROOT / row["path"]
            if row["path"] in paths or not path.resolve().is_relative_to(ROOT / "data/raw"):
                raise ValueError(f"Invalid or duplicate data path: {row['path']}")
            paths.add(row["path"])
            if not path.is_file():
                raise SystemExit(
                    f"Data file missing: {row['path']}. The full run-level archive is not part "
                    "of this package; see UNPACK_DATA.txt."
                )
            if digest(path) != row["sha256"] or path.stat().st_size != row["size_bytes"]:
                raise ValueError(f"External data hash/size mismatch: {row['path']}")
        raw_root = ROOT / "data/raw"
        actual = {p.relative_to(ROOT).as_posix() for p in raw_root.rglob("*")
                  if p.is_file() and not (p.parent == raw_root and p.suffix.lower() == ".zip")}
        if paths != actual:
            raise ValueError("External data inventory does not match local files")
        for i in range(1, 13):
            path = ROOT / f"data/raw/cec2022/evidence/F{i:02d}/f{i}_csm_results.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                if len(list(csv.DictReader(stream))) != 30:
                    raise ValueError(f"F{i}: expected 30 final rows")
        histories = sorted((ROOT / "data/raw/frameworks/search_history").rglob("*.json"))
        if len(histories) != 36:
            raise ValueError("Expected nine tasks by four framework histories")
        run_count = 0
        for history in histories:
            document = json.loads(history.read_text(encoding="utf-8"))
            evaluator = document["evaluator"]
            for code_key, hash_key in (("source_code", "sha256"), ("framework_source_code", "framework_sha256")):
                if hashlib.sha256(evaluator[code_key].encode("utf-8")).hexdigest() != evaluator[hash_key]:
                    raise ValueError(f"Embedded evaluator hash mismatch: {history}")
            if set(document["runs"]) != {"run_01", "run_02", "run_03"}:
                raise ValueError(f"Invalid run identifiers: {history}")
            for path_key, hash_key in (("source", "sha256"), ("framework_source", "framework_sha256")):
                evaluator_path = ROOT / "frameworks" / evaluator[path_key]
                if hashlib.sha256(evaluator_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != evaluator[hash_key]:
                    raise ValueError(f"Packaged evaluator differs from saved experiment: {evaluator_path}")
            for run in document["runs"].values():
                latest = run["latest_complete_generation"]
                generations = run["generations"]
                if [item["generation"] for item in generations[:latest + 1]] != list(range(latest + 1)):
                    raise ValueError(f"Noncontiguous history: {history}")
                program = run["final_best_program"]
                if hashlib.sha256(program["code"].encode("utf-8")).hexdigest() != program["sha256"]:
                    raise ValueError(f"Embedded final program hash mismatch: {history}")
                for relative, expected_hash in run["evidence_sha256"].items():
                    native = ROOT / "data/raw/frameworks/native" / relative
                    if not native.resolve().is_relative_to(ROOT / "data/raw/frameworks/native") or not native.is_file():
                        raise ValueError(f"Missing native evidence: {relative}")
                    if digest(native) != expected_hash:
                        normalized = hashlib.sha256(native.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                        if normalized != expected_hash:
                            raise ValueError(f"Native evidence hash mismatch: {relative}")
                run_count += 1
        print(f"PASS: {run_count} framework runs across {len(histories)} histories, embedded evaluators and final programs.")
        verify_figure4()
        verify_figure5()
        print(f"PASS: {len(entries)} external data hashes and saved record counts.")
    print("Full experiments, fresh-environment reproduction and remote CI are separate checks.")

if __name__ == "__main__":
    main()
