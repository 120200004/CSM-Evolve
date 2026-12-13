"""Run three serial circle-packing trials for one framework."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TASK = "circle_packing_rect_21"
SOURCE = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking" / "initial_algorithm_library" / "n21_algorithms"
SEEDS = {
    1: "initial_14_genetic_slsqp_refinement.py",
    2: "initial_15_hexagonal_local_search.py",
    3: "initial_17_projection_annealing.py",
}
RUNNERS = {
    "EoH": ROOT / "EoH" / "examples" / "continuous_optimization" / "run.py",
    "openevolve": ROOT / "openevolve" / "run_benchmark.py",
    "science-codeevolve": ROOT / "science-codeevolve" / "run_benchmark.py",
}
WRAPPER = '''

def circle_packing21() -> np.ndarray:
    centers, radii, *_ = run_packing()
    circles = np.column_stack((np.asarray(centers, dtype=float),
                               np.asarray(radii, dtype=float)))
    if circles.shape != (21, 3) or not np.isfinite(circles).all():
        raise ValueError("Expected 21 finite circles with x, y, radius")
    return circles
'''


def seed_path(number: int) -> Path:
    source = (SOURCE / SEEDS[number]).read_text(encoding="utf-8")
    if "def run_packing():" not in source:
        raise ValueError(f"Invalid source algorithm: {SEEDS[number]}")
    source = source.replace("# EVOLVE-BLOCK-START", "").replace("# EVOLVE-BLOCK-END", "")
    code = "# EVOLVE-BLOCK-START\n" + source.rstrip() + WRAPPER + "\n# EVOLVE-BLOCK-END\n"
    path = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking" / "circle21_seed_programs" / f"run_{number:02d}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != code:
        raise ValueError(f"Seed differs from source: {path}")
    if not path.exists():
        path.write_text(code, encoding="utf-8")
    return path


def completed(framework: str, output: Path) -> bool:
    if framework == "EoH":
        path = output / "results" / "pops" / "population_generation_0.json"
        return path.is_file() and any(item.get("code") and item.get("objective") is not None
                                      for item in json.loads(path.read_text(encoding="utf-8")))
    if framework == "openevolve":
        return (output / "checkpoints" / "checkpoint_0" / "metadata.json").is_file()
    return all((output / f"island_{island}" / "ckpt" / "ckpt_0.pkl").is_file()
               for island in range(10))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("framework", choices=(*RUNNERS, "CSM-Evolve"))
    args = parser.parse_args()
    key = os.environ.get("TAIGW_API_KEY")
    if not key:
        parser.error("TAIGW_API_KEY is required")
    env = {**os.environ, "CSM_EVOLVE_API_KEY": key,
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    if args.framework == "CSM-Evolve":
        runner = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking" / "system_code" / "main.py"
        for number in (1, 2, 3):
            print(f"CSM-Evolve run_{number:02d}", flush=True)
            env["CSM_EVOLVE_RUN"] = str(number)
            subprocess.run([sys.executable, "-B", str(runner)], cwd=runner.parent, env=env, check=True)
            checkpoint = (runner.parent.parent / "circle_results" / "n21" /
                          f"run_{number:02d}" / "checkpoint_030" / "state.json")
            if not checkpoint.is_file():
                raise RuntimeError(f"CSM-Evolve run_{number:02d} has no complete generation 30 checkpoint")
        return
    runner = RUNNERS[args.framework]
    for number in (1, 2, 3):
        seed = seed_path(number)
        output = ROOT / args.framework / "runs" / "formal" / TASK / f"run_{number:02d}"
        common = [sys.executable, "-B", str(runner), TASK, "--run", str(number),
                  "--output", str(output), "--initial-program", str(seed)]
        if not completed(args.framework, output):
            print(f"{args.framework} run_{number:02d} initialization: {SEEDS[number]}", flush=True)
            subprocess.run([*common, "--init-only"], cwd=runner.parent, env=env, check=True)
            if not completed(args.framework, output):
                raise RuntimeError(f"Incomplete initialization: {output}")
        print(f"{args.framework} run_{number:02d} search", flush=True)
        subprocess.run(common, cwd=runner.parent, env=env, check=True)


if __name__ == "__main__":
    main()
