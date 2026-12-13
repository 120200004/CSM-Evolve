"""Reproduce the paper figure and final statistics from archived searches."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/bbob_cognitive_state_ablation/cache"
for key in ("TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
    os.environ[key] = str(CACHE)
sys.dont_write_bytecode = True


def main():
    import argparse
    import csv
    import json
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/bbob_cognitive_state_ablation/runs/bbob_five_cases")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/bbob_cognitive_state_ablation")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT):
        raise ValueError("Outputs must stay inside the release package")
    CACHE.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    cases = [(7, "Step Ellipsoidal"), (12, "Bent Cigar"), (15, "Rastrigin"), (21, "Gallagher Gaussian 101-me Peaks")]
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.16, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, hspace=.10, wspace=.07)
    curve_rows, summary = [], []

    for index, (fid, landscape) in enumerate(cases):
        sub = grid[index // 2, index % 2].subgridspec(2, 1, height_ratios=[2.4, 1], hspace=.04)
        upper = fig.add_subplot(sub[0])
        lower = fig.add_subplot(sub[1], sharex=upper)
        for variant, label, color, style in (
            ("full", "Full CSM", "#0072B2", "-"),
            ("no_state", "Without cognitive-state guidance", "#D55E00", (0, (5, 2))),
        ):
            errors, evaluations = [], []
            for repeat in range(1, 11):
                folder = args.archive / f"f{fid:03d}" / variant / f"repeat_{repeat:02d}"
                state = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
                identity = state["identity"]
                if (identity["function_id"], identity["variant"], identity["repeat"]) != (fid, variant, repeat):
                    raise ValueError(f"Search identity mismatch: {folder}")
                points = [state["baseline"]] + state["history"]
                if [point["generation"] for point in points] != list(range(31)) or state.get("pending"):
                    raise ValueError(f"Incomplete search: {folder}")
                errors.append([max(1e-8, -point["best_score"]) for point in points])
                evaluations.append(points[-1]["best_mean_feterm"])

            values = np.asarray(errors)
            mean = values.mean(axis=0)
            sd = values.std(axis=0, ddof=1)
            upper.plot(range(31), mean, color=color, linestyle=style, linewidth=1.2, label=label)
            lower.plot(range(31), sd, color=color, linestyle=style, linewidth=1.2)
            curve_rows.extend(
                dict(landscape=landscape, variant=variant, generation=generation,
                     mean_error=mean[generation], sample_sd=sd[generation])
                for generation in range(31)
            )
            summary.append(dict(landscape=landscape, variant=variant, searches=10,
                                final_mean_error=mean[-1], final_sample_sd=sd[-1],
                                mean_evaluations=float(np.mean(evaluations))))

        upper.set_title(f"({chr(97 + index)}) {landscape}", fontsize=9, pad=5)
        upper.set_yscale("log")
        upper.set_ylabel("Mean error")
        upper.tick_params(labelbottom=False)
        lower.set_ylabel("Std. dev.")
        lower.set_xlabel("Search generation")
        for axis in (upper, lower):
            axis.set_xlim(0, 30)
            axis.set_xticks([0, 10, 20, 30])
            axis.grid(color="#dddddd", linewidth=.4)
            axis.tick_params(labelsize=8)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    for extension in ("pdf", "png"):
        fig.savefig(args.output / f"cognitive_state_comparison.{extension}", dpi=300)
    plt.close(fig)

    for filename, rows in (("convergence.csv", curve_rows), ("final_results.csv", summary)):
        with (args.output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
