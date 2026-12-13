"""Update one completed task's evidence-linked convergence history.

Reads native experiment records and never executes candidate programs.
"""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "science-codeevolve/src"))
OUTPUT = ROOT / "experiment_logs" / "search_history"
TASKS = {
    "circle21": ("circle_packing_rect_21", "max", "radii_sum", "packing_problems/circle_packing_rect"),
    "circle26": ("circle_packing_square_26", "max", "radii_sum", "packing_problems/circle_packing_square/26"),
    "circle32": ("circle_packing_square_32", "max", "radii_sum", "packing_problems/circle_packing_square/32"),
    "point14": ("minimizing_max_min_dist_14_3", "min", "(d_max/d_min)^2", "minimizing_max_min_dist/3"),
    "point16": ("minimizing_max_min_dist_16_2", "min", "(d_max/d_min)^2", "minimizing_max_min_dist/2"),
    "hex11": ("hexagon_packing_11", "min", "outer_hexagon_side_length", "packing_problems/hexagon_packing/11"),
    "hex12": ("hexagon_packing_12", "min", "outer_hexagon_side_length", "packing_problems/hexagon_packing/12"),
    "first_autocorr_ineq": ("first_autocorr_ineq", "min", "c1", "autocorrelation_problems/first_autocorr_ineq"),
    "second_autocorr_ineq": ("second_autocorr_ineq", "max", "c2", "autocorrelation_problems/second_autocorr_ineq"),
}
CSM = {
    "circle21": ("CirclePacking", "circle_results/n21", "json"),
    "circle26": ("CirclePacking26", "circle_results/n26", "json"),
    "circle32": ("CirclePacking32", "circle_results/n32", "json"),
    "point14": ("MinimizeMaxMinDist14_3", "point_results", "pkl"),
    "point16": ("MinimizeMaxMinDist16_2", "point_results", "pkl"),
    "hex11": ("HexagonPacking11", "hexagon_results/n11", "pkl"),
    "hex12": ("HexagonPacking12", "hexagon_results/n12", "pkl"),
    "first_autocorr_ineq": ("FirstAutocorrIneq", "c1_results", "pkl"),
    "second_autocorr_ineq": ("SecondAutocorrIneq", "c2_results", "pkl"),
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A writer may be appending its current line.
    return rows


def digest(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def benchmark(task):
    subpath = TASKS[task][3]
    source = (ROOT / "science-codeevolve/problems/alphaevolve_math_problems"
              / subpath / "input/evaluate.py")
    match = re.search(r"^BENCHMARK(?:\s*:\s*float)?\s*=\s*(.+)$", source.read_text(encoding="utf-8"), re.M)
    if not match:
        raise ValueError(f"Missing evaluator BENCHMARK: {source}")
    expression = match.group(1).strip()
    if not re.fullmatch(r"[0-9.eE+\-*/ ()]+", expression):
        raise ValueError(f"Unexpected BENCHMARK expression: {source}")
    return float(eval(expression, {"__builtins__": {}}, {}))


def original_from_ratio(task, ratio):
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Missing or invalid benchmark ratio")
    if task == "first_autocorr_ineq":
        value = benchmark(task) / ratio
    else:
        value = ratio * benchmark(task) if TASKS[task][1] == "max" else 1 / (ratio * benchmark(task))
    if not math.isfinite(value):
        raise ValueError("Nonfinite objective")
    return value


def record(generation, value, evidence, code_sha256=None):
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"Missing or nonfinite original value at generation {generation}")
    entry = {"generation": generation, "best_original_value": float(value),
             "evidence": [relative(path) for path in evidence]}
    if code_sha256:
        entry["best_code_sha256"] = code_sha256
    return entry


def carry_forward_best(history, direction):
    for index, entry in enumerate(history):
        entry["best_source_generation"] = entry["generation"]
        if index == 0:
            continue
        previous = history[index - 1]
        not_improved = (entry["best_original_value"] <= previous["best_original_value"]
                 if direction == "max" else
                 entry["best_original_value"] >= previous["best_original_value"])
        if not_improved:
            entry["best_original_value"] = previous["best_original_value"]
            entry["best_source_generation"] = previous["best_source_generation"]
            if "best_code_sha256" in previous:
                entry["best_code_sha256"] = previous["best_code_sha256"]
            entry["evidence"].extend(history[entry["best_source_generation"]]["evidence"])
    return history


def attach_best_evaluations(framework, task, run, history):
    """Attach evaluations of the *historical best program*, never of the new candidate."""
    task_name = TASKS[task][0]
    source_cache = {}
    if framework == "EoH":
        base = ROOT / "EoH/runs/formal" / task_name / run
        initial = ROOT / "EoH/runs/initialization" / task_name
        if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
            initial /= run
        logs = [base / "candidate_evaluations.jsonl", initial / "candidate_evaluations.jsonl"]
    elif framework == "OpenEvolve":
        base = ROOT / "openevolve/runs/formal" / task_name / run
        initial = ROOT / "openevolve/runs/initialization" / task_name
        if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
            initial /= run
        logs = [base / "candidate_evaluations.jsonl", initial / "candidate_evaluations.jsonl"]
    elif framework == "Science-CodeEvolve":
        base = ROOT / "science-codeevolve/runs/formal" / task_name / run
        initial = ROOT / "science-codeevolve/runs/initialization" / task_name
        if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
            initial /= run
        logs = [base / "candidate_evaluations.jsonl", initial / "candidate_evaluations.jsonl"]
    else:
        logs = []
    by_hash = {}
    for path in logs:
        for row in jsonl(path):
            by_hash.setdefault(row.get("code_sha256"), []).append((row, path))
    for entry in history:
        source = entry["best_source_generation"]
        if source not in source_cache:
            original = history[source]
            value = original["best_original_value"]
            code_hash = original.get("best_code_sha256")
            if framework == "Science-CodeEvolve":
                code_hash = final_program(framework, task, run, original)["sha256"]
            matches = by_hash.get(code_hash, []) if code_hash else []
            valid = []
            for row, path in matches:
                scores = row.get("objective_scores")
                if not isinstance(scores, list):
                    ratios = row.get("scores")
                    if not isinstance(ratios, list):
                        continue
                    scores = [original_from_ratio(task, x) if isinstance(x, (int, float))
                              and math.isfinite(x) and x > 0 else None for x in ratios]
                finite = [x for x in scores if isinstance(x, (int, float)) and math.isfinite(x)]
                if not finite:
                    continue
                best = (max if TASKS[task][1] == "max" else min)(finite)
                if math.isclose(best, value, rel_tol=1e-8, abs_tol=1e-8):
                    valid.append((row, path, scores, finite))
            valid = list({tuple(item[2]): item for item in valid}.values())
            if len(valid) == 1:
                row, path, scores, finite = valid[0]
                source_cache[source] = {"status": "verified", "code_sha256": code_hash,
                                        "scores_original": scores,
                                        "best_original": value,
                                        "mean_original": sum(finite) / len(finite),
                                        "evaluation_log": relative(path)}
            elif framework == "CSM-Evolve":
                checkpoint = next((ROOT / p for p in original["evidence"]
                                   if p.endswith(("state.json", "state.pkl"))), None)
                state = (read_json(checkpoint) if checkpoint.suffix == ".json"
                         else pickle.loads(checkpoint.read_bytes())) if checkpoint else None
                stats = [s for s in state.get("generation_stats", [])
                         if s.get("generation") == source] if state else []
                scores = stats[-1].get("run_scores") if stats else None
                finite = [x for x in scores if isinstance(x, (int, float)) and math.isfinite(x)] if isinstance(scores, list) else []
                if finite and len(finite) == len(scores) and math.isclose(
                        (max if TASKS[task][1] == "max" else min)(finite), value,
                        rel_tol=1e-8, abs_tol=1e-8):
                    source_cache[source] = {"status": "verified", "code_sha256": code_hash,
                                            "scores_original": scores, "best_original": value,
                                            "mean_original": sum(finite) / len(finite),
                                            "evaluation_log": relative(checkpoint)}
            if source not in source_cache:
                source_cache[source] = {"status": "unverified", "code_sha256": code_hash,
                                        "scores_original": None, "best_original": value,
                                        "mean_original": None, "evaluation_log": None}
        entry["historical_best_evaluations"] = dict(source_cache[source])
        evaluation_log = source_cache[source]["evaluation_log"]
        if evaluation_log and evaluation_log not in entry["evidence"]:
            entry["evidence"].append(evaluation_log)
    return history


def csm_best_program(state, checkpoint, value):
    """Match code to a scored library entry; history indices may include retries."""
    preferred = state.get("current_code")
    matched = None
    for name, score in state.get("performance_records", {}).items():
        if not isinstance(score, (int, float)) or not math.isclose(score, value, rel_tol=1e-12, abs_tol=1e-12):
            continue
        filename = re.sub(r'[\\/*?:"<>|]', '_', name)
        filename = re.sub(r'[\s_]+', '_', filename).strip('_')
        if len(filename) > 100:
            filename = filename[:91] + '_' + hashlib.md5(name.encode('utf-8')).hexdigest()[:8]
        path = checkpoint.parent / "algorithm_library/algorithms" / (filename + ".py")
        if path.is_file():
            code = path.read_text(encoding="utf-8")
            if code == preferred:
                return code, path
            matched = code, path
    if matched is not None:
        return matched
    points = state.get("best_points_history")
    codes = state.get("best_codes_history", [])
    if points and codes and codes[-1] == preferred:
        import numpy as np
        from scipy.spatial.distance import pdist
        coordinates = np.asarray(points[-1], dtype=float)
        expected_shape = (14, 3) if "MinimizeMaxMinDist14_3" in str(checkpoint) else (16, 2)
        if coordinates.shape == expected_shape and np.isfinite(coordinates).all():
            distances = pdist(coordinates)
            computed = float((distances.max() / distances.min()) ** 2)
            if math.isclose(computed, value, rel_tol=1e-12, abs_tol=1e-12):
                return preferred, checkpoint
    # The program database also stores code with its evaluated original score.
    for item in state.get("programs", []):
        if len(item) >= 2 and isinstance(item[1], (int, float)) and math.isclose(item[1], value, rel_tol=1e-12, abs_tol=1e-12):
            return item[0], checkpoint
    raise ValueError(f"Cannot link original best to evaluated code: {checkpoint}")


def csm_history(task, run):
    source, result_subpath, extension = CSM[task]
    base = ROOT / "CSM-Evolve/task_sources" / source / result_subpath / run
    history = []
    for generation in range(31):
        checkpoint = base / f"checkpoint_{generation:03d}" / f"state.{extension}"
        if not checkpoint.is_file():
            break
        state = (read_json(checkpoint) if extension == "json"
                 else pickle.loads(checkpoint.read_bytes()))
        if int(state["generation"]) != generation:
            break
        random_state = state.get("random_state")
        if isinstance(random_state, str):
            random_state = pickle.loads(base64.b64decode(random_state, validate=True))
        if not isinstance(random_state, tuple) or len(random_state) != 2:
            raise ValueError(f"Missing checkpoint random state: {checkpoint}")
        import numpy as np
        random.Random().setstate(random_state[0])
        np.random.RandomState().set_state(random_state[1])
        library = checkpoint.parent / "algorithm_library"
        if not all((library / name).is_file() for name in ("algorithm_names.json", "algorithm_profiles.json")):
            break
        scores = [item["best_score"] for item in state["generation_stats"]
                  if item["generation"] <= generation]
        codes = state.get("best_codes_history", [])
        if not scores or len(codes) <= generation or not codes[generation]:
            break
        value = (max if TASKS[task][1] == "max" else min)(scores)
        code, code_path = csm_best_program(state, checkpoint, value)
        history.append(record(generation, value, list(dict.fromkeys([checkpoint, code_path])), digest(code)))
    return history


def eoh_history(task, run):
    task_name = TASKS[task][0]
    formal = ROOT / "EoH/runs/formal" / task_name / run
    initial = ROOT / "EoH/runs/initialization" / task_name
    if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
        initial /= run
    base = formal if (formal / "results/pops/population_generation_0.json").is_file() else initial
    evaluations_path = base / "candidate_evaluations.jsonl"
    evaluation_logs = [evaluations_path]
    if base == formal:
        evaluation_logs.append(initial / "candidate_evaluations.jsonl")
    by_hash = {}
    for log_path in evaluation_logs:
        for item in jsonl(log_path):
            by_hash.setdefault(item.get("code_sha256"), []).append((item, log_path))
    metrics = jsonl(formal / "generation_metrics.jsonl")
    history = []
    for generation in range(31):
        population_path = base / "results/pops" / f"population_generation_{generation}.json"
        if not population_path.is_file():
            break
        if generation and not any(item.get("generation") == generation for item in metrics):
            break
        population = read_json(population_path)
        if not population or any(item.get("objective") is None or not item.get("code") for item in population):
            break
        selected = min(population, key=lambda item: item["objective"])
        code_hash = digest(selected["code"])
        candidates = by_hash.get(code_hash, [])
        candidates = [(item, path) for item, path in candidates
                      if isinstance(item.get("best"), (int, float))
                      and abs(item["best"] + selected["objective"]) < 0.00006]
        if not candidates:
            break
        item, candidate_log = min(candidates, key=lambda pair: abs(pair[0]["best"] + selected["objective"]))
        if task.startswith("point"):
            if item.get("objective_name") != "original_score":
                break
            value = item.get("objective_best")
        elif task.startswith("circle"):
            if item.get("objective_name") != "radii_sum":
                break
            value = item.get("objective_best")
        elif task in ("first_autocorr_ineq", "second_autocorr_ineq"):
            if item.get("objective_name") != TASKS[task][2]:
                break
            value = item.get("objective_best")
            if not isinstance(value, (int, float)) or abs(value - original_from_ratio(task, item["best"])) > 1e-7:
                break
        else:
            value = original_from_ratio(task, item["best"])
        evidence = [population_path, candidate_log]
        if generation:
            evidence.append(formal / "generation_metrics.jsonl")
        history.append(record(generation, value, evidence, code_hash))
    return history


def openevolve_history(task, run):
    task_name = TASKS[task][0]
    formal = ROOT / "openevolve/runs/formal" / task_name / run
    initial = ROOT / "openevolve/runs/initialization" / task_name
    if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
        initial /= run
    base = formal if (formal / "checkpoints/checkpoint_0/metadata.json").is_file() else initial
    log = base / "candidate_evaluations.jsonl"
    evaluations = jsonl(log)
    history = []
    for generation in range(31):
        cp = base / "checkpoints" / f"checkpoint_{generation}"
        metadata_path = cp / "metadata.json"
        info_path = cp / "best_program_info.json"
        code_path = cp / "best_program.py"
        metrics_path = cp / "generation_metrics.json"
        if not all(path.is_file() for path in (metadata_path, info_path, code_path)):
            break
        if generation and not metrics_path.is_file():
            break
        metadata, info = read_json(metadata_path), read_json(info_path)
        if int(metadata.get("last_iteration", -1)) != generation:
            break
        entity_path = cp / "programs" / f"{metadata.get('best_program_id')}.json"
        if not entity_path.is_file():
            break
        entity = read_json(entity_path)
        if entity.get("code") != code_path.read_text(encoding="utf-8") or entity.get("metrics") != info.get("metrics"):
            raise ValueError(f"Best program/entity mismatch: {cp}")
        code_hash = digest(code_path.read_text(encoding="utf-8"))
        ratio = info.get("metrics", {}).get("benchmark_ratio")
        if not isinstance(ratio, (int, float)) or ratio <= 0:
            break
        value = original_from_ratio(task, ratio)
        evidence = [metadata_path, info_path, code_path, entity_path]
        if generation:
            evidence.append(metrics_path)
        matches = [item for item in evaluations if item.get("code_sha256") == code_hash
                   and isinstance(item.get("best"), (int, float))
                   and abs(item["best"] - ratio) < 1e-10]
        expected = ("original_score" if task.startswith("point") else
                    "outer_hexagon_side_length" if task.startswith("hex") else
                    TASKS[task][2])
        if matches:
            valid_raw = [item for item in matches if item.get("objective_name") == expected]
            if valid_raw:
                raw = valid_raw[-1].get("objective_best")
                if not isinstance(raw, (int, float)) or abs(raw - value) > 1e-7:
                    break
                value = raw
            evidence.append(log)
            if not valid_raw or task.startswith("hex"):
                evidence.append(ROOT / "science-codeevolve/problems/alphaevolve_math_problems"
                                / TASKS[task][3] / "input/evaluate.py")
        else:
            evidence.append(ROOT / "science-codeevolve/problems/alphaevolve_math_problems"
                            / TASKS[task][3] / "input/evaluate.py")
        history.append(record(generation, value, evidence, code_hash))
    return history


def science_history(task, run):
    task_name = TASKS[task][0]
    formal = ROOT / "science-codeevolve/runs/formal" / task_name / run
    initial = ROOT / "science-codeevolve/runs/initialization" / task_name
    if task in ("point16", "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq"):
        initial /= run
    base = formal if (formal / "run_metadata.json").is_file() else initial
    metadata_path = base / "run_metadata.json"
    if not metadata_path.is_file():
        return []
    metadata = read_json(metadata_path)
    history = []
    for generation in range(31):
        state = metadata.get(str(generation))
        if not state or not state.get("best_sol"):
            break
        checkpoints = [base / f"island_{island}/ckpt/ckpt_{generation}.pkl"
                       for island in range(10)]
        if not all(path.is_file() for path in checkpoints):
            break
        for path in checkpoints:
            native = pickle.loads(path.read_bytes())
            native["sol_db"].random_state.getstate()
            native["prompt_db"].random_state.getstate()
        best = state["best_sol"]
        metrics = best.get("eval_metrics", {})
        ratio = metrics.get("benchmark_ratio")
        if not isinstance(ratio, (int, float)) or ratio <= 0:
            break
        if task.startswith("circle"):
            value = metrics.get("radii_sum")
        elif task.startswith("point"):
            value = metrics.get("original_score")
            if value is None and metrics.get("min_max_ratio"):
                value = 1 / metrics["min_max_ratio"]
        elif task in ("first_autocorr_ineq", "second_autocorr_ineq"):
            value = metrics.get(TASKS[task][2])
            if value is None and task == "first_autocorr_ineq":
                inverse = metrics.get("inv_c1")
                value = 1 / inverse if isinstance(inverse, (int, float)) and inverse > 0 else None
        else:
            inverse = metrics.get("inv_outer_hex_side_length")
            value = 1 / inverse if inverse else None
        if value is None or abs(value - original_from_ratio(task, ratio)) > 1e-6:
            break
        history.append(record(generation, value, [metadata_path, *checkpoints]))
    return history


READERS = {"CSM-Evolve": csm_history, "EoH": eoh_history,
           "OpenEvolve": openevolve_history, "Science-CodeEvolve": science_history}


def final_program(framework, task, run, entry):
    """Archive the exact evaluated best, without executing stochastic candidate code."""
    evidence = [ROOT / path for path in entry["evidence"]]
    expected_hash = entry.get("best_code_sha256")
    for path in evidence:
        if path.suffix == ".py":
            code = path.read_text(encoding="utf-8")
            if digest(code) == expected_hash:
                return {"code": code, "sha256": expected_hash, "source": relative(path)}
    if framework == "CSM-Evolve":
        for path in evidence:
            if path.name not in ("state.json", "state.pkl"):
                continue
            state = read_json(path) if path.suffix == ".json" else pickle.loads(path.read_bytes())
            code, code_path = csm_best_program(state, path, entry["best_original_value"])
            if digest(code) == expected_hash:
                return {"code": code, "sha256": expected_hash, "source": relative(code_path)}
    elif framework == "EoH":
        for path in evidence:
            if path.name.startswith("population_generation_"):
                for program in read_json(path):
                    code = program.get("code", "")
                    if digest(code) == expected_hash:
                        return {"code": code, "sha256": expected_hash, "source": relative(path)}
    elif framework == "Science-CodeEvolve":
        value = entry["best_original_value"]
        metadata_path = next((path for path in evidence if path.name == "run_metadata.json"), None)
        selected = (read_json(metadata_path).get(str(entry["best_source_generation"]), {}).get("best_sol", {})
                    if metadata_path else {})
        for path in evidence:
            if path.suffix != ".pkl":
                continue
            native = pickle.loads(path.read_bytes())
            for program in native["sol_db"].programs.values():
                ratio = program.eval_metrics.get("benchmark_ratio")
                if isinstance(ratio, (int, float)) and ratio > 0 and math.isclose(
                        original_from_ratio(task, ratio), value, rel_tol=1e-12, abs_tol=1e-12) and (
                        not selected or (program.iteration_found == selected.get("iteration_found")
                                         and program.island_found == selected.get("island_found"))):
                    code = program.code
                    return {"code": code, "sha256": digest(code), "source": relative(path)}
    raise ValueError(f"Final evaluated best program is missing: {framework}/{task}/{run}")


def validate_export(data):
    """Validate the portable numeric archive without depending on local log files."""
    if set(data["runs"]) != {"run_01", "run_02", "run_03"}:
        raise ValueError("Exactly three completed runs are required")
    direction = data["direction"]
    for run, saved in data["runs"].items():
        history = saved["generations"]
        if saved["latest_complete_generation"] != 30 or [x["generation"] for x in history] != list(range(31)):
            raise ValueError(f"Incomplete or duplicate generation sequence: {run}")
        for index, entry in enumerate(history):
            value = entry["best_original_value"]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid original objective: {run}/{index}")
            source = entry["best_source_generation"]
            if not 0 <= source <= index or history[source]["best_original_value"] != value:
                raise ValueError(f"Invalid historical best provenance: {run}/{index}")
            if index:
                previous = history[index - 1]["best_original_value"]
                if (value < previous if direction == "max" else value > previous):
                    raise ValueError(f"Historical best regressed: {run}/{index}")
            evaluation = entry.get("historical_best_evaluations")
            if not isinstance(evaluation, dict) or evaluation.get("best_original") != value:
                raise ValueError(f"Missing or mismatched historical best evaluations: {run}/{index}")
            if evaluation.get("status") == "verified":
                scores = evaluation.get("scores_original")
                finite = [x for x in scores if isinstance(x, (int, float)) and math.isfinite(x)] if isinstance(scores, list) else []
                if not finite or not math.isclose(sum(finite) / len(finite), evaluation["mean_original"], rel_tol=1e-12):
                    raise ValueError(f"Invalid historical best mean: {run}/{index}")
                if not math.isclose((max if direction == "max" else min)(finite), value, rel_tol=1e-8, abs_tol=1e-8):
                    raise ValueError(f"Historical best evaluation mismatch: {run}/{index}")
            elif evaluation.get("status") != "unverified" or evaluation.get("mean_original") is not None:
                raise ValueError(f"Invalid evaluation status: {run}/{index}")
        best = saved["final_best_program"]
        if digest(best["code"]) != best["sha256"]:
            raise ValueError(f"Final program hash mismatch: {run}")
        if saved["final_best_original_value"] != history[-1]["best_original_value"]:
            raise ValueError(f"Final objective mismatch: {run}")
    evaluator = data["evaluator"]
    if digest(evaluator["source_code"]) != evaluator["sha256"]:
        raise ValueError("Evaluator hash mismatch")
    if digest(evaluator["framework_source_code"]) != evaluator["framework_sha256"]:
        raise ValueError("Framework evaluator hash mismatch")


def update_task(framework, task):
    reader = READERS[framework]
    runs = {}
    for index in range(1, 4):
        key = f"run_{index:02d}"
        history = attach_best_evaluations(framework, task, key,
                                          carry_forward_best(reader(task, key), TASKS[task][1]))
        if not history or history[-1]["generation"] != 30:
            raise ValueError(f"Run has not completed 30 verified generations: {framework}/{task}/{key}")
        best_program = final_program(framework, task, key, history[-1])
        evidence_paths = sorted({path for entry in history for path in entry["evidence"]})
        evidence_hashes = {}
        for path in evidence_paths:
            source = ROOT / path
            if not source.is_file():
                raise ValueError(f"Missing evidence: {source}")
            evidence_hashes[path] = hashlib.sha256(source.read_bytes()).hexdigest()
        runs[key] = {"latest_complete_generation": 30, "generations": history,
                     "final_best_original_value": history[-1]["best_original_value"],
                     "final_best_program": best_program,
                     "evidence_sha256": evidence_hashes}
    evaluator_path = (ROOT / "science-codeevolve/problems/alphaevolve_math_problems"
                      / TASKS[task][3] / "input/evaluate.py")
    evaluator_code = evaluator_path.read_text(encoding="utf-8")
    framework_evaluator = (ROOT / "CSM-Evolve/task_sources" / CSM[task][0] / "system_code/core/evaluator.py"
                           if framework == "CSM-Evolve" else evaluator_path)
    framework_code = framework_evaluator.read_text(encoding="utf-8")
    data = {"schema_version": 4, "completion_status": "complete", "framework": framework, "task": task,
            "metric": TASKS[task][2], "direction": TASKS[task][1],
            "formal_generation_target": 30,
            "value_kind": "original_objective_not_benchmark_ratio",
            "generation_zero_is_initialization": True,
            "history_kind": "best_so_far_from_contiguous_complete_checkpoints",
            "evaluator": {"source": relative(evaluator_path), "source_code": evaluator_code,
                          "sha256": digest(evaluator_code), "benchmark": benchmark(task),
                          "framework_source": relative(framework_evaluator),
                          "framework_source_code": framework_code,
                          "framework_sha256": digest(framework_code),
                          "ratio_to_original": ("benchmark / benchmark_ratio" if task == "first_autocorr_ineq"
                             else "benchmark_ratio * benchmark" if TASKS[task][1] == "max"
                             else "1 / (benchmark_ratio * benchmark)")},
            "verification": {"native_records_cross_checked": True,
                             "candidate_programs_rerun_for_export": False,
                             "historical_best_evaluations_complete": all(
                                 entry["historical_best_evaluations"]["status"] == "verified"
                                 for saved in runs.values() for entry in saved["generations"])},
            "runs": runs}
    validate_export(data)
    folder = OUTPUT / framework
    target = folder / f"{task}.json"
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if target.is_file() and target.read_text(encoding="utf-8") == payload:
        return
    folder.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    validate_export(read_json(temporary))
    os.replace(temporary, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("framework", choices=READERS)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    update_task(args.framework, args.task)
