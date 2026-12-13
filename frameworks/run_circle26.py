"""Initialize or run three serial n=26 square-packing trials per framework."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TASK = "circle_packing_square_26"
SOURCE = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking26" / "initial_algorithm_library" / "n26_algorithms"
SEEDS = {
    1: "initial_13_boundary_hex_refinement.py",
    2: "initial_14_adaptive_relaxation.py",
    3: "initial_15_corner_seed_search.py",
}
RUNNERS = {
    "EoH": ROOT / "EoH" / "examples" / "continuous_optimization" / "run.py",
    "openevolve": ROOT / "openevolve" / "run_benchmark.py",
    "science-codeevolve": ROOT / "science-codeevolve" / "run_benchmark.py",
}
WRAPPER = '''

def circle_packing26() -> np.ndarray:
    centers, radii, *_ = run_packing()
    circles = np.column_stack((np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)))
    if circles.shape != (26, 3) or not np.isfinite(circles).all():
        raise ValueError("Expected 26 finite circles with x, y, radius")
    return circles
'''


def seed_path(number: int) -> Path:
    source = (SOURCE / SEEDS[number]).read_text(encoding="utf-8")
    if "def run_packing():" not in source:
        raise ValueError(f"Invalid source algorithm: {SEEDS[number]}")
    code = "# EVOLVE-BLOCK-START\n" + source.rstrip() + WRAPPER + "\n# EVOLVE-BLOCK-END\n"
    path = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking26" / "circle26_seed_programs" / f"run_{number:02d}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != code:
        raise ValueError(f"Seed differs from source: {path}")
    if not path.exists():
        path.write_text(code, encoding="utf-8")
    return path


def initialized(framework: str, output: Path) -> bool:
    if framework == "EoH":
        path = output / "results" / "pops" / "population_generation_0.json"
        if not path.is_file():
            return False
        population = json.loads(path.read_text(encoding="utf-8"))
        return any(item.get("code") and item.get("objective") is not None for item in population)
    if framework == "openevolve":
        path = output / "checkpoints" / "checkpoint_0" / "metadata.json"
        if not path.is_file():
            return False
        metadata = json.loads(path.read_text(encoding="utf-8"))
        return int(metadata.get("last_iteration", -1)) == 0
    return all((output / f"island_{island}" / "ckpt" / "ckpt_0.pkl").is_file()
               for island in range(10))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("framework", choices=(*RUNNERS, "CSM-Evolve"))
    parser.add_argument("--search", action="store_true", help="Run formal 30-generation searches after initialization")
    args = parser.parse_args()
    key = os.environ.get("TAIGW_API_KEY") or os.environ.get("ALPHAEVOLVE_API_KEY")
    if args.search and not key:
        parser.error("A local model API credential is required for formal search")
    env = {**os.environ, "TAIGW_API_KEY": key or "", "CSM_EVOLVE_API_KEY": key or "", "CSM_EVOLVE_CIRCLE_N": "26",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    if args.framework == "CSM-Evolve":
        runner = ROOT / "CSM-Evolve" / "task_sources" / "CirclePacking26" / "system_code" / "main.py"
        for number in (1, 2, 3):
            env["CSM_EVOLVE_RUN"] = str(number)
            if not args.search:
                if number > 1:
                    break
                env["CSM_EVOLVE_INIT_ONLY"] = "1"
            else:
                env.pop("CSM_EVOLVE_INIT_ONLY", None)
            subprocess.run([sys.executable, "-B", str(runner)], cwd=runner.parent, env=env, check=True)
        return
    runner = RUNNERS[args.framework]
    for number in (1, 2, 3):
        seed = seed_path(number)
        output = ROOT / args.framework / "runs" / "formal" / TASK / f"run_{number:02d}"
        command = [sys.executable, "-B", str(runner), TASK, "--run", str(number),
                   "--output", str(output), "--initial-program", str(seed)]
        if not initialized(args.framework, output):
            subprocess.run([*command, "--init-only"], cwd=runner.parent, env=env, check=True)
            if not initialized(args.framework, output):
                raise RuntimeError(f"Incomplete initialization: {output}")
        if args.search:
            subprocess.run(command, cwd=runner.parent, env=env, check=True)


if __name__ == "__main__":
    main()
