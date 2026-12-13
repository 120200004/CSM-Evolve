"""Run or resume one of the nine benchmark tasks with OpenEvolve."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

from benchmark_evaluator import TASKS

ROOT = Path(__file__).resolve().parent
SCIENCE = ROOT.parent / "science-codeevolve" / "problems" / "alphaevolve_math_problems"
CONFIGS = {
    "circle_packing_rect_21": "circle_packing_rect",
    "circle_packing_square_26": "circle_packing_square/26",
    "circle_packing_square_32": "circle_packing_square/32",
    "hexagon_packing_11": "hexagon_packing/11",
    "hexagon_packing_12": "hexagon_packing/12",
    "minimizing_max_min_dist_14_3": "minimizing_max_min_dist/3",
    "minimizing_max_min_dist_16_2": "minimizing_max_min_dist/2",
    "first_autocorr_ineq": "first_autocorr_ineq",
    "second_autocorr_ineq": "second_autocorr_ineq",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--run", type=int, choices=(1, 2, 3))
    parser.add_argument("--initial-program", type=Path)
    args = parser.parse_args()
    if args.task in ("first_autocorr_ineq", "second_autocorr_ineq") and args.run is None:
        parser.error("Autocorrelation tasks require --run 1, 2, or 3 for initialization and search")
    seed_dir = {
        "circle_packing_square_32": ROOT.parent / "CSM-Evolve" / "task_sources" / "CirclePacking32" / "circle32_seed_programs",
        "minimizing_max_min_dist_14_3": ROOT.parent / "CSM-Evolve" / "task_sources" / "MinimizeMaxMinDist14_3" / "point_seed_programs",
    }.get(args.task)
    if seed_dir is None and args.task in ("minimizing_max_min_dist_16_2", "hexagon_packing_11", "hexagon_packing_12", "first_autocorr_ineq", "second_autocorr_ineq"):
        seed_dir = ROOT.parent / "comparison_seeds" / args.task
    independent_seed = seed_dir is not None
    seed = seed_dir / f"run_{args.run:02d}.py" if independent_seed and args.run else None
    if not 1 <= args.iterations <= 30:
        parser.error("iterations must be between 1 and 30")
    if args.iterations == 30 and not args.init_only and args.run is None:
        parser.error("formal 30-iteration search requires --run 1, 2, or 3")
    key = os.environ.get("TAIGW_API_KEY")
    if not key and not args.init_only:
        parser.error("TAIGW_API_KEY is required")
    if args.init_only:
        key = key or "initialization-only"
    initial_root = ROOT / "runs" / "initialization" / args.task
    initial_run = (initial_root / f"run_{args.run:02d}"
                   if independent_seed and args.run else initial_root)
    default_output = (
        initial_run if args.init_only else
        ROOT / "runs" / "formal" / args.task / f"run_{args.run:02d}" if args.run is not None else
        ROOT / "runs" / "validation" / args.task
    )
    output = args.output or default_output
    output = output.resolve()
    if not output.is_relative_to((ROOT / "runs").resolve()):
        parser.error("output must stay inside the framework runs directory")
    if args.run is not None and not args.init_only and not output.exists():
        if not (initial_run / "checkpoints" / "checkpoint_0" / "metadata.json").is_file():
            parser.error("initialize this task with --init-only before formal runs")
        output.mkdir(parents=True)
        shutil.copy2(initial_run / "benchmark_config.yaml", output / "benchmark_config.yaml")
        shutil.copytree(initial_run / "checkpoints" / "checkpoint_0",
                        output / "checkpoints" / "checkpoint_0")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(
        (p for p in (output / "checkpoints").glob("checkpoint_*")
         if p.is_dir() and (p / "metadata.json").is_file() and p.name.rsplit("_", 1)[-1].isdigit()),
        key=lambda p: int(p.name.rsplit("_", 1)[1]),
    ) if (output / "checkpoints").is_dir() else []
    checkpoint = None
    for candidate in reversed(checkpoints):
        try:
            metadata = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
            generation = int(candidate.name.rsplit("_", 1)[1])
            if (int(metadata["last_iteration"]) == generation and
                    (generation == 0 or (candidate / "generation_metrics.json").is_file()) and
                    (candidate / "programs" / f"{metadata['best_program_id']}.json").is_file()):
                checkpoint = candidate
                break
        except (OSError, ValueError, KeyError):
            continue
    completed = int(checkpoint.name.rsplit("_", 1)[1]) if checkpoint else 0
    if completed >= args.iterations and not args.init_only:
        return
    initial = args.initial_program or seed or SCIENCE / TASKS[args.task] / "input" / "src" / "init_program.py"
    template = ROOT / "examples" / "alphaevolve_math_problems" / CONFIGS[args.task] / "config.yaml"
    if not initial.is_file() or not template.is_file():
        parser.error("task input or config is missing")
    config = output / "benchmark_config.yaml"
    if not config.exists():
        data = yaml.safe_load(template.read_text(encoding="utf-8"))
        data["max_iterations"] = args.iterations
        if args.task in ("circle_packing_rect_21", "minimizing_max_min_dist_14_3", "hexagon_packing_11"):
            data["max_code_length"] = 30000
        data["checkpoint_interval"] = 1
        data["evaluator"]["timeout"] = 1850
        data["evaluator"]["cascade_evaluation"] = False
        data["llm"]["api_base"] = "https://ai.ctaigw.cn/v1"
        data["llm"]["models"] = [{"name": "deepseek-v4-flash", "weight": 1.0}]
        data["llm"]["temperature"] = 0.7
        data["llm"]["top_p"] = 1.0
        data["llm"]["max_tokens"] = 8192
        data["prompt"]["system_message"] = (
            f"Optimize the supplied Python program for {args.task}. Preserve its callable interface and output contract. "
            +
            ("Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity) for a nonnegative sequence. "
             "Prioritize valid, high-quality results; benchmark_ratio is only the internal ranking metric. "
             if args.task == "second_autocorr_ineq" else
             "Maximize benchmark_ratio as computed by the shared task evaluator. ")
            + "Each evaluation is limited to 600 seconds. "
            "Return only exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE edits against the supplied program.\n"
            + (SCIENCE / TASKS[args.task] / "README.md").read_text(encoding="utf-8")
        )
        if args.task == "circle_packing_rect_21":
            data["prompt"]["system_message"] = (
                "Optimize circle_packing21() to return 21 non-overlapping circles as a NumPy "
                "array of shape (21, 3), each row (x, y, radius). Maximize the sum of radii. "
                "The enclosing rectangle must have width + height <= 2. Every radius must fit "
                "inside it, and each pairwise center distance must be at least the sum of radii. "
                "Improve the supplied feasible initial layout while preserving all constraints. "
                "Return exactly one <<<<<<< SEARCH / ======= / >>>>>>> REPLACE patch matching "
                "the current program. Output no reasoning, markdown fences, or complete program."
            )
        config.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    else:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        data["max_iterations"] = args.iterations
        if args.task in ("circle_packing_rect_21", "minimizing_max_min_dist_14_3", "hexagon_packing_11"):
            data["max_code_length"] = 30000
        data["evaluator"]["timeout"] = 1850
        if args.run is not None:
            data["random_seed"] = 4200 + args.run
        config.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    env = {**os.environ, "OPENAI_API_KEY": key, "COMPARISON_TASK": args.task,
           "COMPARISON_OUTPUT": str(output),
           "COMPARISON_LLM_LOG": str(output / "llm.jsonl"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
           "TMP": str(output), "TEMP": str(output)}
    dependencies = ROOT / "runs" / "dependencies"
    if dependencies.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(dependencies), env.get("PYTHONPATH", "")])
        )
    if args.init_only:
        if checkpoint is not None:
            parser.error("initialization requires a fresh output directory")
        env["COMPARISON_INIT_ONLY"] = "1"
    command = [sys.executable, str(ROOT / "openevolve-run.py"), str(initial),
               str(ROOT / "benchmark_evaluator.py"), "--config", str(config),
               "--output", str(output), "--iterations", str(args.iterations - completed)]
    if checkpoint:
        command.extend(["--checkpoint", str(checkpoint)])
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()

