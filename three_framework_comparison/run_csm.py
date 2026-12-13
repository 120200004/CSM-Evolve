"""Run the adapted CSM-Evolve search for one instance when authorized."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.environ.get("COMPARISON_OUTPUT_ROOT", str(ROOT.parent / "outputs/three_framework_comparison"))).resolve()
DATA_ROOT = Path(os.environ.get("TSPLIB_DATA_ROOT", str(ROOT.parent / "data/raw/tsplib"))).resolve()
CSM_ROOT = ROOT / "csm_evolve" / "system_code"
SEARCH_INSTANCE = "ch150"


def seed_repeat_initialization(run_dir: Path, first_run: Path) -> None:
    target = run_dir / "search_run"
    if target.exists():
        return
    source = first_run / "search_run"
    initial = ROOT / "csm_evolve" / "initial_algorithm_library"
    names = json.loads((initial / "algorithm_names.json").read_text(encoding="utf-8"))
    with (source / "generation_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        baseline = next(csv.DictReader(handle))
    if int(baseline["generation"]) != 0:
        raise RuntimeError("The first CSM run has no generation-zero baseline")
    current = source / "algorithm_library_workspace"
    def load(name):
        return json.loads((current / name).read_text(encoding="utf-8"))
    scores = load("performance_records.json")
    details = load("evaluation_details.json")
    paths = load("algorithm_paths.json")
    original_scores = {name: scores[name] for name in names if name in scores}
    original_details = {name: details[name] for name in names if name in details}
    original_paths = {name: paths[name] for name in names if name in paths}
    if len(original_scores) != len(names) or len(original_details) != len(names) or len(original_paths) != len(names):
        raise RuntimeError("The first CSM run no longer contains the initial library scores")
    run_scores = [float(value) for value in baseline["run_scores"].split("|")]
    if len(run_scores) != 1 or abs(run_scores[0] - float(baseline["mean_score"])) > 1e-6:
        raise RuntimeError("Generation-zero seed scores do not match the baseline")
    if min(float(score) for score in original_scores.values()) != float(baseline["best_score"]):
        raise RuntimeError("Generation-zero best does not match the initial library")
    target.mkdir(parents=True)
    shutil.copytree(initial, target / "algorithm_library_workspace")
    shutil.copytree(source / "generation_000", target / "generation_000")
    with (target / "generation_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(baseline))
        writer.writeheader()
        writer.writerow(baseline)
    workspace = target / "algorithm_library_workspace"
    for filename, payload in (
        ("performance_records.json", original_scores),
        ("evaluation_details.json", original_details),
        ("algorithm_paths.json", {name: str((workspace / "algorithms" / f"{name}.py").resolve()) for name in names}),
        ("evaluation_protocol.json", load("evaluation_protocol.json")),
    ):
        (workspace / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(2, 3))
    args = parser.parse_args()
    instance = SEARCH_INSTANCE
    if args.dry_run:
        print(json.dumps({"framework": "csm_evolve_adapted", "instance": instance,
                          "search_generations": 30,
                          "initial_seeds": 1, "search_seeds": 3,
                          "solver_iterations": 1000}))
        return
    if not os.environ.get("TAIGW_API_KEY") or not os.environ.get("COMPARISON_MODEL"):
        raise RuntimeError("API credentials and model selection are required")
    run_dir = OUTPUT_ROOT / "search" / "csm_evolve" / instance
    if args.repeat:
        run_dir = run_dir.parent / f"{instance}_run{args.repeat}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.repeat:
        seed_repeat_initialization(run_dir, run_dir.parent / instance)
    env = os.environ.copy()
    env["CSM_EVOLVE_TSP_FILE"] = str(DATA_ROOT / f"{instance}.tsp")
    env["COMPARISON_LOG_DIR"] = str(run_dir)
    env["COMPARISON_SEARCH_ONLY"] = "1"
    if args.init_only:
        env["CSM_EVOLVE_INIT_ONLY"] = "1"
    if args.smoke:
        env["COMPARISON_SMOKE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(CSM_ROOT), env.get("PYTHONPATH", "")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NUMBA_CACHE_DIR"] = str(OUTPUT_ROOT / "numba_cache")
    env["TEMP"] = str(OUTPUT_ROOT / "tmp")
    env["TMP"] = str(OUTPUT_ROOT / "tmp")
    env["XDG_CACHE_HOME"] = str(OUTPUT_ROOT / "cache")
    env["MPLCONFIGDIR"] = str(OUTPUT_ROOT / "cache" / "matplotlib")
    (OUTPUT_ROOT / "tmp").mkdir(exist_ok=True)
    with (run_dir / "launcher.log").open("a", encoding="utf-8") as log:
        completed = subprocess.run([sys.executable, "-B", str(CSM_ROOT / "main.py")],
                                   cwd=CSM_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"CSM-Evolve run failed; inspect {run_dir / 'launcher.log'}")


if __name__ == "__main__":
    main()
