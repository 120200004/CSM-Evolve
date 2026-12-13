"""Run the adapted ReEvo search for one TSPLIB instance when authorized."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.environ.get("COMPARISON_OUTPUT_ROOT", str(ROOT.parent / "outputs/three_framework_comparison"))).resolve()
REEVO_ROOT = ROOT / "reevo" / "reevo-main"
SEARCH_INSTANCE = "ch150"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(2, 3))
    args = parser.parse_args()
    instance = SEARCH_INSTANCE
    if args.dry_run:
        print(json.dumps({"framework": "reevo_adapted", "instance": instance,
                          "search_generations": 30,
                          "search_seeds": 3,
                          "solver_iterations": 1000}))
        return
    if not os.environ.get("TAIGW_API_KEY") or not os.environ.get("COMPARISON_MODEL"):
        raise RuntimeError("API credentials and model selection are required")
    from protocol import read_instance

    problem_size = len(read_instance(instance))
    run_dir = OUTPUT_ROOT / "search" / "reevo" / instance
    if args.repeat:
        run_dir = run_dir.parent / f"{instance}_run{args.repeat}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["COMPARISON_INSTANCE"] = instance
    env["COMPARISON_LOG_DIR"] = str(run_dir)
    env["COMPARISON_SEARCH_ONLY"] = "1"
    if args.smoke:
        env["COMPARISON_SMOKE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(REEVO_ROOT), env.get("PYTHONPATH", "")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TEMP"] = str(OUTPUT_ROOT / "tmp")
    env["TMP"] = str(OUTPUT_ROOT / "tmp")
    env["XDG_CACHE_HOME"] = str(OUTPUT_ROOT / "cache")
    env["MPLCONFIGDIR"] = str(OUTPUT_ROOT / "cache" / "matplotlib")
    (OUTPUT_ROOT / "tmp").mkdir(exist_ok=True)
    with (run_dir / "run.log").open("a", encoding="utf-8") as log:
        overrides = [f"problem.problem_size={problem_size}",
                     "hydra.run.dir=."]
        if args.smoke:
            overrides += ["search_generations=1"]
        completed = subprocess.run([sys.executable, "-B", str(REEVO_ROOT / "main.py"), *overrides],
                                   cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"ReEvo run failed; inspect {run_dir / 'run.log'}")


if __name__ == "__main__":
    main()
