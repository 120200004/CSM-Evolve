"""Evaluate each requested function using its own retained optimizer."""
from __future__ import annotations
import argparse
from pathlib import Path
from csm_evolve.paths import OUTPUT_ROOT, PUBLIC_ROOT
from tools.selected_evaluation import _run_function

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--function-id", type=int, choices=range(1, 13))
    selection.add_argument("--all-functions", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "retained")
    args = parser.parse_args()
    ids = range(1, 13) if args.all_functions else [args.function_id]
    output = args.output_dir.resolve()
    for function_id in ids:
        folder = output / f"F{function_id:02d}"
        if folder.exists() and any(folder.iterdir()):
            parser.error(f"Output directory must be empty: {folder}")
        code_path = ROOT / "generated_algorithms" / f"F{function_id:02d}.py"
        if not code_path.is_file():
            parser.error(f"Retained algorithm missing: {code_path}")
    for function_id in ids:
        folder = output / f"F{function_id:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        code = (ROOT / "generated_algorithms" / f"F{function_id:02d}.py").read_text(encoding="utf-8")
        _run_function(function_id, code, folder,
                      PUBLIC_ROOT / "cec2022_d10_public_baseline_runs.csv",
                      600, "CSM-generated", "Function-specific retained CSM algorithm")

if __name__ == "__main__":
    main()
