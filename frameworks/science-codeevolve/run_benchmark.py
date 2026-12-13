"""Run or resume one of the nine benchmark tasks with CodeEvolve."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
TASKS = {
    "circle_packing_rect_21": "packing_problems/circle_packing_rect",
    "circle_packing_square_26": "packing_problems/circle_packing_square/26",
    "circle_packing_square_32": "packing_problems/circle_packing_square/32",
    "hexagon_packing_11": "packing_problems/hexagon_packing/11",
    "hexagon_packing_12": "packing_problems/hexagon_packing/12",
    "minimizing_max_min_dist_14_3": "minimizing_max_min_dist/3",
    "minimizing_max_min_dist_16_2": "minimizing_max_min_dist/2",
    "first_autocorr_ineq": "autocorrelation_problems/first_autocorr_ineq",
    "second_autocorr_ineq": "autocorrelation_problems/second_autocorr_ineq",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--run", type=int, choices=(1, 2, 3))
    parser.add_argument("--initial-program", type=Path)
    args = parser.parse_args()
    if args.task in ("first_autocorr_ineq", "second_autocorr_ineq") and args.run is None:
        parser.error("Autocorrelation tasks require --run 1, 2, or 3 for initialization and search")
    initial_program = args.initial_program
    seed_dir = {
        "circle_packing_square_32": ROOT.parent / "CSM-Evolve" / "task_sources" / "CirclePacking32" / "circle32_seed_programs",
        "minimizing_max_min_dist_14_3": ROOT.parent / "CSM-Evolve" / "task_sources" / "MinimizeMaxMinDist14_3" / "point_seed_programs",
    }.get(args.task)
    if seed_dir is None and args.task in ("minimizing_max_min_dist_16_2", "hexagon_packing_11", "hexagon_packing_12", "first_autocorr_ineq", "second_autocorr_ineq"):
        seed_dir = ROOT.parent / "comparison_seeds" / args.task
    independent_seed = seed_dir is not None
    if initial_program is None and independent_seed and args.run:
        initial_program = seed_dir / f"run_{args.run:02d}.py"
    if not 1 <= args.generations <= 30:
        parser.error("generations must be between 1 and 30")
    if args.generations == 30 and not args.init_only and args.run is None:
        parser.error("formal 30-generation search requires --run 1, 2, or 3")
    key = os.environ.get("TAIGW_API_KEY")
    if not key and not args.init_only:
        parser.error("TAIGW_API_KEY is required")
    if args.init_only:
        key = key or "initialization-only"

    task_dir = ROOT / "problems" / "alphaevolve_math_problems" / TASKS[args.task]
    input_dir = task_dir / "input"
    if not (input_dir / "evaluate.py").is_file() or not (input_dir / "src" / "init_program.py").is_file():
        parser.error("task input or evaluator is missing")
    initial_root = ROOT / "runs" / "initialization" / args.task
    initial = (initial_root / f"run_{args.run:02d}"
               if independent_seed and args.run else initial_root)
    default_output = (
        initial if args.init_only else
        ROOT / "runs" / "formal" / args.task / f"run_{args.run:02d}" if args.run is not None else
        ROOT / "runs" / "validation" / args.task
    )
    output = args.output or default_output
    output = output.resolve()
    if not output.is_relative_to((ROOT / "runs").resolve()):
        parser.error("output must stay inside the framework runs directory")
    if not args.init_only and all(
        (output / f"island_{island}" / "ckpt" / f"ckpt_{args.generations}.pkl").is_file()
        for island in range(10)
    ):
        return
    if args.run is not None and not args.init_only and not output.exists():
        if not all((initial / f"island_{i}" / "ckpt" / "ckpt_0.pkl").is_file()
                   for i in range(10)):
            parser.error("initialize this task with --init-only before formal runs")
        output.mkdir(parents=True)
        shutil.copy2(initial / "benchmark_config.yaml", output / "benchmark_config.yaml")
        shutil.copy2(initial / "run_metadata.json", output / "run_metadata.json")
        for island in range(10):
            checkpoint_dir = output / f"island_{island}" / "ckpt"
            checkpoint_dir.mkdir(parents=True)
            shutil.copy2(initial / f"island_{island}" / "ckpt" / "ckpt_0.pkl",
                         checkpoint_dir / "ckpt_0.pkl")
    output.mkdir(parents=True, exist_ok=True)
    if initial_program:
        if not initial_program.is_file():
            parser.error(f"initial program is missing: {initial_program}")
        input_dir = output / "seed_input"
        (input_dir / "src").mkdir(parents=True, exist_ok=True)
        for source, target in (
            (task_dir / "input" / "evaluate.py", input_dir / "evaluate.py"),
            (initial_program, input_dir / "src" / "init_program.py"),
        ):
            if target.exists():
                if target.read_bytes() != source.read_bytes():
                    parser.error(f"seed input differs from existing run: {target}")
            else:
                shutil.copy2(source, target)
    config_path = output / "benchmark_config.yaml"
    if not config_path.exists():
        config = yaml.safe_load((ROOT / "configs" / "templates" / "config_qwen.yaml").read_text(encoding="utf-8"))
        config["SYS_MSG"] = (
            "# PROMPT-BLOCK-START\n"
            f"Optimize the supplied Python program for {args.task}. Preserve its callable interface and return contract. "
            + ("Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity) for a nonnegative sequence. "
               "Prioritize valid, high-quality results; benchmark_ratio is only the internal ranking metric. "
               if args.task == "second_autocorr_ineq" else
               "Maximize benchmark_ratio reported by evaluate.py. ")
            + "Respect the task constraints and the 600-second single-evaluation limit.\n"
            + (task_dir / "README.md").read_text(encoding="utf-8")
            + "\n# PROMPT-BLOCK-END"
        )
        config["EVOLVE_CONFIG"]["num_epochs"] = args.generations
        config["EVOLVE_CONFIG"]["ckpt"] = 1
        config["BUDGET_CONFIG"]["eval_timeout"] = 600
        config["BUDGET_CONFIG"]["max_mem_bytes"] = None
        for field in ("EXPLORATION_ENSEMBLE", "EXPLOITATION_ENSEMBLE"):
            config[field][0]["max_tok"] = 8192
        config["SAMPLER_AUX_LM"]["max_tok"] = 8192
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    else:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["EVOLVE_CONFIG"]["num_epochs"] = args.generations
        if args.run is not None:
            config["SEED"] = 4200 + args.run
    if args.task == "circle_packing_rect_21":
        config["SYS_MSG"] = (
            "# PROMPT-BLOCK-START\n"
            "Optimize circle_packing21() to return 21 non-overlapping circles as a NumPy "
            "array of shape (21, 3), each row (x, y, radius). Maximize the sum of radii. "
            "The enclosing rectangle must have width + height <= 2. Every radius must fit "
            "inside it, and each pairwise center distance must be at least the sum of radii. "
            "Improve the supplied feasible initial layout while preserving all constraints. "
            "Return only a valid SEARCH/REPLACE patch against the supplied program, with no "
            "reasoning, markdown fences, or complete program.\n"
            "# PROMPT-BLOCK-END"
        )
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    env = {**os.environ, "API_BASE": "https://ai.ctaigw.cn/v1", "API_KEY": key,
           "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONUTF8": "1",
           "TMP": str(output), "TEMP": str(output),
           "COMPARISON_LLM_LOG": str(output / "llm.jsonl")}
    env["COMPARISON_EVALUATION_RUNS"] = "3"
    env["COMPARISON_TASK"] = args.task
    env["COMPARISON_EVALUATION_LOG"] = str(output / "candidate_evaluations.jsonl")
    if args.run is not None:
        env["COMPARISON_RUN"] = str(args.run)
    if args.init_only:
        if any(output.glob("island_*/ckpt/ckpt_*.pkl")):
            parser.error("initialization requires a fresh output directory")
        env["COMPARISON_INIT_ONLY"] = "1"
    command = [sys.executable, "-B", "-m", "codeevolve.cli", "--inpt_dir", str(input_dir),
               "--out_dir", str(output), "--y"]
    islands = config["EVOLVE_CONFIG"]["num_islands"]
    common = None
    for island in range(islands):
        saved = {f.name for f in (output / f"island_{island}" / "ckpt").glob("ckpt_*.pkl")}
        common = saved if common is None else common & saved
    if common:
        command.extend(["--load_ckpt", "-1"])
    else:
        command.extend(["--cfg_path", str(config_path)])
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        print(result.stderr[-4000:], file=sys.stderr)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

