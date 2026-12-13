"""Run the nine continuous-optimization tasks with EoH's native search loop."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORKS = ROOT.parent
SCIENCE = FRAMEWORKS / "science-codeevolve" / "problems" / "alphaevolve_math_problems"
sys.path.insert(0, str(ROOT / "eoh" / "src"))
from eoh import BaseProblem, EoH, LLMConfig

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


class BenchmarkProblem(BaseProblem):
    def __init__(self, task: str, output_dir: Path, evaluation_runs: int = 3,
                 initial_program: Path | None = None):
        super().__init__(timeout=1850)
        self.task = task
        self.output_dir = output_dir
        self.evaluation_runs = evaluation_runs
        task_dir = SCIENCE / TASKS[task] / "input"
        self.initial_program = initial_program or task_dir / "src" / "init_program.py"
        self.evaluator = task_dir / "evaluate.py"
        self.template_program = self.initial_program.read_text(encoding="utf-8")
        if not self.evaluator.is_file():
            raise FileNotFoundError(self.evaluator)
        task_spec = (task_dir.parent / "README.md").read_text(encoding="utf-8") if task != "circle_packing_rect_21" else ""
        objective_instruction = (
            "Minimize the original objective (d_max/d_min)^2 for the specified point count and dimension. "
            "The evaluator uses benchmark_ratio only for internal ranking; it is not the result to report. "
            if task in ("minimizing_max_min_dist_14_3", "minimizing_max_min_dist_16_2") else
            "Minimize C1 = 2*n*max(a*a)/(sum(a))**2 for the returned nonnegative sequence; prioritize validity and solution quality over speed. "
            if task == "first_autocorr_ineq" else
            "Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity) for the returned nonnegative sequence; prioritize validity and achieved C2 over runtime. "
            if task == "second_autocorr_ineq" else
            "Maximize benchmark_ratio as computed by the task evaluator. "
        )
        self.task_description = (
            f"Optimize {task}. " + objective_instruction +
            "Preserve the callable interface and return contract in the provided Python program. "
            "Return one brief algorithm description in braces followed by one complete Python code block. "
            "Do not include analysis, alternatives, partial code, or unverified benchmark claims. "
            "Each evaluation has a 600-second limit.\n"
            + task_spec
        )
        if task == "circle_packing_rect_21":
            self.task_description += (
                "\nFor every returned circle, verify that its radius fits inside the chosen rectangle "
                "and that every pairwise center distance is at least the sum of radii. "
                "A simple feasible positive-radius grid is preferable to an unverified high-scoring layout."
            )

    def evaluate(self, code_string: str):
        return self.evaluate_program(code_string, None)

    def evaluate_program(self, program_str: str, callable_func):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        scores = []
        attempts = []
        objective_scores = []
        point_task = self.task in ("minimizing_max_min_dist_14_3", "minimizing_max_min_dist_16_2")
        hex_task = self.task in ("hexagon_packing_11", "hexagon_packing_12")
        first_autocorr = self.task == "first_autocorr_ineq"
        second_autocorr = self.task == "second_autocorr_ineq"
        objective_name = "c2" if second_autocorr else "c1" if first_autocorr else "original_score" if point_task else "outer_side" if hex_task else "radii_sum"
        for _ in range(self.evaluation_runs):
            with tempfile.TemporaryDirectory(dir=self.output_dir) as tmp:
                program = Path(tmp) / "candidate.py"
                result = Path(tmp) / "result.json"
                program.write_text(program_str, encoding="utf-8")
                try:
                    subprocess.run(
                        [sys.executable, str(self.evaluator), str(program), str(result)],
                        cwd=str(SCIENCE.parent.parent), timeout=600, check=True,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMP": tmp, "TEMP": tmp},
                    )
                    metrics = json.loads(result.read_text(encoding="utf-8"))
                    score = float(metrics["benchmark_ratio"])
                    if second_autocorr:
                        c2 = float(metrics["c2"])
                        if (not math.isfinite(c2) or c2 <= 0 or
                                not math.isclose(score, c2 / 0.962, rel_tol=1e-9)):
                            raise ValueError("invalid SecondAutocorrIneq objective")
                    if first_autocorr:
                        inv_c1 = float(metrics["inv_c1"])
                        if (not math.isfinite(inv_c1) or inv_c1 <= 0 or
                                not math.isclose(score, 1.5031 * inv_c1, rel_tol=1e-9)):
                            raise ValueError("invalid FirstAutocorrIneq objective")
                    if math.isfinite(score) and score >= 0 and (
                        not point_task or
                        float(metrics["min_max_ratio"]) > 0):
                        scores.append(score)
                        attempts.append(score)
                        objective_scores.append(
                            c2 if second_autocorr else 1.0 / inv_c1 if first_autocorr else
                            1.0 / float(metrics["min_max_ratio"])
                             if point_task else
                             1.0 / float(metrics["inv_outer_hex_side_length"])
                             if hex_task else metrics.get(objective_name, score))
                    else:
                        attempts.append(None)
                        objective_scores.append(None)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                    attempts.append(None)
                    objective_scores.append(None)
        with (self.output_dir / "candidate_evaluations.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"code_sha256": hashlib.sha256(program_str.encode("utf-8")).hexdigest(),
                                  "scores": attempts, "best": max(scores) if scores else None,
                                  "mean": sum(scores) / len(scores) if scores else None,
                                  "objective_name": objective_name,
                                  "objective_scores": objective_scores,
                                   "objective_best": (min if point_task or hex_task or first_autocorr else max)(
                                      (x for x in objective_scores if x is not None), default=None),
                                  "objective_mean": (sum(x for x in objective_scores if x is not None) /
                                                     sum(x is not None for x in objective_scores)) if any(x is not None for x in objective_scores) else None}) + "\n")
        return -max(scores) if scores else None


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
    if args.run is not None and not args.init_only and not output.exists():
        initial_population = initial / "results" / "pops" / "population_generation_0.json"
        if not initial_population.is_file():
            parser.error("initialize this task with --init-only before formal runs")
        population_dir = output / "results" / "pops"
        population_dir.mkdir(parents=True)
        shutil.copy2(initial_population, population_dir / initial_population.name)
        if args.task == "second_autocorr_ineq":
            shutil.copy2(initial / "candidate_evaluations.jsonl", output / "candidate_evaluations.jsonl")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["EOH_LLM_LOG"] = str(output / "llm.jsonl")
    os.environ["EOH_TEMPERATURE"] = "0.7"
    if args.run is not None:
        os.environ["EOH_RUN_SEED"] = str(4200 + args.run)
    checkpoints = sorted((output / "results" / "pops").glob("population_generation_*.json"),
                         key=lambda p: int(re.search(r"_(\d+)\.json$", p.name).group(1))) if (output / "results" / "pops").is_dir() else []
    latest = None
    for path in reversed(checkpoints):
        try:
            population = json.loads(path.read_text(encoding="utf-8"))
            if population and all(item.get("objective") is not None and item.get("code") for item in population):
                latest = path
                break
        except (OSError, ValueError, TypeError):
            continue
    generation = int(re.search(r"_(\d+)\.json$", latest.name).group(1)) if latest else 0
    if generation >= args.generations:
        return
    problem = BenchmarkProblem(args.task, output, evaluation_runs=1 if args.init_only else 3,
                               initial_program=initial_program)
    seed_path = output / "initial_seed.json"
    if args.init_only:
        if latest is not None:
            parser.error("initialization requires a fresh output directory")
        objective = problem.evaluate(problem.template_program)
        if objective is None:
            parser.error("initial program evaluation failed")
        population_dir = output / "results" / "pops"
        population_dir.mkdir(parents=True, exist_ok=True)
        population_dir.joinpath("population_generation_0.json").write_text(
            json.dumps([{
                "algorithm": "Shared initial benchmark program",
                "code": problem.template_program,
                "objective": objective,
                "other_inf": None,
            }], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return
    if latest is None:
        seed_path.write_text(json.dumps([{
            "algorithm": "Shared initial benchmark program",
            "code": problem.template_program,
        }], ensure_ascii=False), encoding="utf-8")
    EoH(
        llm=LLMConfig(api_endpoint="ai.ctaigw.cn", api_key=key,
                      model="deepseek-v4-flash", timeout=180),
        problem=problem, pop_size=3 if args.task == "circle_packing_rect_21" else 5,
        n_pop=args.generations, num_samplers=1, num_evaluators=1,
        use_seed=latest is None, seed_path=str(seed_path),
        output_dir=str(output), use_continue=latest is not None,
        continue_path=str(latest) if latest else "", continue_id=generation,
    ).run()


if __name__ == "__main__":
    main()
