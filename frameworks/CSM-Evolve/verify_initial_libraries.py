"""Run every initial algorithm through its task evaluator without calling an LLM."""

import importlib.util
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "task_sources"
WORK = ROOT / "verification_temp"
WORK.mkdir(exist_ok=True)
os.environ["TEMP"] = str(WORK)
os.environ["TMP"] = str(WORK)
os.environ["PYTHONIOENCODING"] = "utf-8"
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_sources(library_dir: Path, instance: str = None):
    manifest = json.loads((library_dir / "algorithm_sources.json").read_text(encoding="utf-8"))
    if instance is None and "n21" in manifest:
        instance = "n21"
    entries = manifest[instance]["algorithms"] if instance else manifest["algorithms"]
    if isinstance(entries, dict):
        entries = entries["algorithms"]
    names = [entry["file"] if isinstance(entry, dict) else entry for entry in entries]
    if instance and instance in manifest:
        names = [name for name in names if name not in manifest[instance].get("excluded", [])]
        names += manifest[instance].get("additions", [])
    sources = []
    for name in names:
        source = library_dir / name
        if not source.is_file():
            matches = list(library_dir.rglob(Path(name).name))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one source for {name}, found {len(matches)}")
            source = matches[0]
        sources.append(source)
    return sources


def circle_candidate(source: Path, n: int):
    target = WORK / f"circle_n{n}_{source.name}"
    code = source.read_text(encoding="utf-8")
    code = re.sub(r"\bn_circles\s*=\s*21\b", f"n_circles = {n}", code)
    code = code.replace("def run_packing():", "def _source_run_packing():", 1)
    wrapper = f'''\n\nimport numpy as np

def run_packing():
    packing = _source_run_packing()
    if len(packing) not in (3, 4):
        raise ValueError("invalid circle-packing return count")
    centers, radii = packing[:2]
    width = float(packing[3]) if len(packing) == 4 else 1.0
    if {n} != 21 and len(packing) != 3:
        raise ValueError("square instances require three values")
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if centers.shape != ({n}, 2) or radii.shape != ({n},):
        raise ValueError("invalid circle-packing shape")
    result = (centers, radii, float(radii.sum()))
    return (*result, width) if {n} == 21 else result
'''
    target.write_text(code + wrapper, encoding="utf-8")
    return target


def is_success(result):
    return float(result.get("validity", 0.0)) >= 1.0 and all(
        key not in result for key in ("error_type", "error_detail", "traceback")
    )


def evaluate(label, evaluator, candidate, **kwargs):
    started = time.time()
    try:
        result = evaluator.evaluate(str(candidate), **kwargs)
    except Exception as exc:
        result = {"validity": 0.0, "error_type": type(exc).__name__, "error_detail": str(exc)}
    result.pop("sequence", None)
    result.pop("points", None)
    return {
        "label": label,
        "candidate": str(candidate),
        "success": is_success(result),
        "elapsed_seconds": round(time.time() - started, 3),
        "result": result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", nargs="*", help="Recheck selected labels in an existing report")
    labels = parser.parse_args().labels or []
    selected = set(labels)
    if len(selected) != len(labels):
        parser.error("--labels contains a duplicate label")
    jobs = []
    valid_labels = set()
    circle_tasks = (
        (21, "CirclePacking"),
        (26, "CirclePacking26"),
        (32, "CirclePacking32"),
    )
    for n, task_name in circle_tasks:
        circle_eval = load_module(TASKS / task_name / "system_code/core/evaluator.py", f"circle_{n}_eval")
        library = TASKS / task_name / "initial_algorithm_library"
        for source in active_sources(library):
            label = f"circle_n{n}/{source.name}"
            valid_labels.add(label)
            if selected and label not in selected:
                continue
            candidate = circle_candidate(source, n)
            jobs.append((label, circle_eval, candidate, {"num_circles": n}))

    for n, task_name in ((11, "HexagonPacking11"), (12, "HexagonPacking12")):
        hex_eval = load_module(TASKS / task_name / "system_code/core/evaluator.py", f"hex_{n}_eval")
        for source in active_sources(TASKS / task_name / "initial_algorithm_library"):
            label = f"hexagon_n{n}/{source.name}"
            valid_labels.add(label)
            if selected and label not in selected:
                continue
            candidate = WORK / f"hex_n{n}_{source.name}"
            code = source.read_text(encoding="utf-8")
            code = re.sub(r"\bnum_units\s*=\s*(?:11|12)\b", f"num_units = {n}", code)
            code = re.sub(r"\bn\s*=\s*(?:11|12)\b", f"n = {n}", code)
            candidate.write_text(code, encoding="utf-8")
            jobs.append((label, hex_eval, candidate, {"num_units": n}))

    c1_eval = load_module(TASKS / "FirstAutocorrIneq/evaluators/evaluator.py", "c1_eval")
    for source in active_sources(TASKS / "FirstAutocorrIneq/initial_algorithm_library"):
        jobs.append((f"first_autocorr/{source.name}", c1_eval, source, {}))

    c2_eval = load_module(TASKS / "SecondAutocorrIneq/system_code/core/evaluator.py", "c2_eval")
    for source in active_sources(TASKS / "SecondAutocorrIneq/initial_algorithm_library"):
        jobs.append((f"second_autocorr/{source.name}", c2_eval, source, {}))

    for task, evaluator_file, library in (
        ("n14_d3", TASKS / "MinimizeMaxMinDist14_3/system_code/core/evaluator.py", TASKS / "MinimizeMaxMinDist14_3/initial_algorithm_library"),
        ("n16_d2", TASKS / "MinimizeMaxMinDist16_2/system_code/core/evaluator.py", TASKS / "MinimizeMaxMinDist16_2/initial_algorithm_library"),
    ):
        evaluator = load_module(evaluator_file, f"{task}_eval")
        for source in active_sources(library):
            jobs.append((f"{task}/{source.name}", evaluator, source, {}))

    report_path = WORK / "initial_library_evaluation.json"
    valid_labels.update(label for label, *_ in jobs)
    total = len(valid_labels)
    results_by_label = {}
    if selected:
        unknown = selected - valid_labels
        if unknown:
            parser.error("unknown verification labels: " + ", ".join(sorted(unknown)))
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        results_by_label = {row["label"]: row for row in previous["results"]
                            if row["label"] in valid_labels and row["label"] not in selected}
        jobs = [job for job in jobs if job[0] in selected]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(evaluate, label, evaluator, candidate, **kwargs)
                   for label, evaluator, candidate, kwargs in jobs]
        for future in as_completed(futures):
            row = future.result()
            results_by_label[row["label"]] = row
            results = list(results_by_label.values())
            report = {
                "total": total,
                "completed": len(results),
                "passed": sum(item["success"] for item in results),
                "failed": sum(not item["success"] for item in results),
                "results": results,
            }
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{len(results)}/{total} {'PASS' if row['success'] else 'FAIL'} {row['label']} {row['elapsed_seconds']:.1f}s", flush=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(json.dumps({key: report[key] for key in ("total", "completed", "passed", "failed")}))
    if report["failed"]:
        for row in report["results"]:
            if not row["success"]:
                print(f"FAIL {row['label']}: {row['result'].get('error_type', 'invalid_result')}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
