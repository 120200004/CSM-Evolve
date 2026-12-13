"""Run the adapted LLaMEA search for one TSPLIB instance when authorized."""

import argparse
import json
import logging
import math
import os
import random
import sys
import uuid
from pathlib import Path
import base64
import pickle

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.environ.get("COMPARISON_OUTPUT_ROOT", str(ROOT.parent / "outputs/three_framework_comparison"))).resolve()
SEARCH_INSTANCE = "ch150"
TASK_PROMPT = (
    "Generate a Python solver for a symmetric traveling-salesman problem "
    "represented by TSPLIB EUC_2D distances. Find a short closed tour "
    "that visits every city exactly once. "
    "Write a top-level function solve_tsp(distances). The integer distance "
    "matrix is symmetric and contains TSPLIB-rounded edge lengths. Use a "
    "maximum of 1000 outer search iterations and return the best valid tour; "
    "early stopping is allowed when useful search is exhausted. The tour is a zero-based permutation "
    "of all cities; its closing edge is included when comparing lengths. "
    "Use only Python standard library and NumPy. Complete each evaluation within "
    "600 seconds. Bound local search work, including 2-opt passes and neighborhood scans, "
    "so each seeded evaluation finishes within this limit. "
    "Keep intermediate scores finite; do not convert infinity to integer types. "
    "All randomness is controlled by the evaluator's fixed seed. "
    "Include '# Description:' on one line."
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def seed_csm_checkpoint(run_dir: Path, repeat: int, task_prompt: str):
    checkpoint = run_dir / "search_checkpoint.json"
    if checkpoint.exists():
        return
    import numpy as np

    from llamea.solution import Solution
    from protocol import SEEDS

    library = OUTPUT_ROOT / "search" / "csm_evolve" / "ch150" / "search_run" / "algorithm_library_workspace"
    names = json.loads((library / "algorithm_names.json").read_text(encoding="utf-8"))
    scores = json.loads((library / "performance_records.json").read_text(encoding="utf-8"))
    details = json.loads((library / "evaluation_details.json").read_text(encoding="utf-8"))
    protocol = json.loads((library / "evaluation_protocol.json").read_text(encoding="utf-8"))
    if protocol["evaluation_seeds"] != list(SEEDS) or protocol["initial_evaluation_runs"] != 1 or protocol["selection_metric"] != "best_score":
        raise RuntimeError("CSM initialization used a different search protocol")
    initial = [name for name in names if name.startswith(("orig_", "src_"))]
    if len(initial) != 15 or set(initial) != set(scores).intersection(initial):
        raise RuntimeError("CSM initial library does not contain exactly 15 scored algorithms")
    ranked = sorted(initial, key=lambda name: (scores[name], name))
    groups = [[], [], []]
    for index, name in enumerate(ranked):
        group = index % 6 if index % 6 < 3 else 5 - index % 6
        groups[group].append(name)
    parents = []
    for name in groups[repeat - 1]:
        record = details[name]
        score = scores[name]
        if math.isfinite(score):
            runs = record["run_scores"]
            if len(runs) != 1 or not math.isclose(runs[0], score):
                raise RuntimeError(f"CSM initial score mismatch: {name}")
            feedback = f"Best closed-tour length: {score}; mean: {sum(runs) / len(runs)}"
        else:
            if not record["error_msg"]:
                raise RuntimeError(f"CSM initial failure has no record: {name}")
            feedback = "Candidate failed fixed-seed evaluation; see the saved CSM initialization record."
        code = (library / "algorithms" / f"{name}.py").read_text(encoding="utf-8")
        candidate = Solution(code=code, name="solve_tsp", description=name,
                             generation=0, task_prompt=task_prompt)
        candidate.set_scores(score, feedback)
        if math.isfinite(score):
            candidate.add_metadata("mean_score", sum(runs) / len(runs))
        parents.append(candidate.to_dict())
    if len(parents) != 5:
        raise RuntimeError("Expected five distinct CSM parents per LLaMEA run")
    valid = [item for item in parents if math.isfinite(item["fitness"])]
    if not valid:
        raise RuntimeError("No valid parent in the selected CSM group")
    state = {
        "search_seeds": list(SEEDS), "generation": 1,
        "population": parents, "history": parents,
        "interrupted_attempts": [],
        "best": min(valid, key=lambda item: item["fitness"]),
        "python_rng": base64.b64encode(pickle.dumps(random.getstate())).decode("ascii"),
        "numpy_rng": base64.b64encode(pickle.dumps(np.random.get_state())).decode("ascii"),
        "reused_initialization_from": str(library),
    }
    checkpoint.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(2, 3))
    args = parser.parse_args()
    instance = SEARCH_INSTANCE
    if args.dry_run:
        print(json.dumps({"framework": "llamea", "instance": instance,
                          "search_generations": 30,
                          "search_seeds": 3,
                          "solver_iterations": 1000}))
        return
    sys.path.insert(0, str(ROOT / "llamea" / "LLaMEA-main"))
    from llamea import LLaMEA, OpenAI_LLM
    from protocol import SEEDS, score_candidate

    run_dir = OUTPUT_ROOT / "search" / "llamea" / instance
    if args.repeat:
        run_dir = run_dir.parent / f"{instance}_run{args.repeat}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_csm_checkpoint(run_dir, args.repeat or 1, TASK_PROMPT)
    if not os.environ.get("TAIGW_API_KEY") or not os.environ.get("COMPARISON_MODEL"):
        raise RuntimeError("API credentials and model selection are required")
    log_file = (run_dir / "run.log").open("a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    logging.getLogger().handlers = [logging.StreamHandler(sys.stderr)]
    os.chdir(run_dir)
    os.environ["COMPARISON_LOG_DIR"] = str(run_dir)
    os.environ["COMPARISON_CHECKPOINT"] = str(run_dir / "search_checkpoint.json")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(OUTPUT_ROOT / "numba_cache")
    os.environ["TEMP"] = str(OUTPUT_ROOT / "tmp")
    os.environ["TMP"] = str(OUTPUT_ROOT / "tmp")
    os.environ["XDG_CACHE_HOME"] = str(OUTPUT_ROOT / "cache")
    os.environ["MPLCONFIGDIR"] = str(OUTPUT_ROOT / "cache" / "matplotlib")
    (OUTPUT_ROOT / "tmp").mkdir(exist_ok=True)

    def evaluate(solution, explogger=None):
        path = run_dir / "candidate_sources" / f"{uuid.uuid4().hex}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(solution.code, encoding="utf-8")
        records = score_candidate(path, instance, framework="csm")
        record_path = path.with_suffix(".evaluation.json")
        record_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        valid = [r["tour_length"] for r in records if r["status"] == "ok"]
        if len(valid) != len(SEEDS):
            solution.set_scores(float("inf"), "Candidate failed fixed-seed evaluation; see the saved evaluation record.")
        else:
            score = min(valid)
            solution.add_metadata("mean_score", sum(valid) / len(valid))
            solution.set_scores(score, f"Best closed-tour length: {score}; mean: {sum(valid) / len(valid)}")
        return solution

    llm = OpenAI_LLM(api_key=os.environ["TAIGW_API_KEY"], model=os.environ["COMPARISON_MODEL"],
                     temperature=0.20, top_p=0.75, max_tokens=16384,
                     base_url="https://ai.ctaigw.cn/v1")
    search = LLaMEA(evaluate, llm=llm, n_parents=5, n_offspring=1,
                    task_prompt=TASK_PROMPT, experiment_name="general-tsp",
                    elitism=True, HPO=False, budget=6 if args.smoke else 35, max_workers=1,
                    minimization=True, eval_timeout=3600)
    search.restore_comparison_checkpoint()
    best = search.run()
    best_solution = best[0] if isinstance(best, tuple) else best
    if not hasattr(best_solution, "code"):
        best_solution = search.best_so_far
    if not best_solution.code or not math.isfinite(best_solution.fitness):
        raise RuntimeError("No valid candidate after the requested generation")
    best_path = run_dir / "best_candidate.py"
    best_path.write_text(best_solution.code, encoding="utf-8")


if __name__ == "__main__":
    main()
