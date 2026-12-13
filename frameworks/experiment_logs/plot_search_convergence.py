"""Plot the best independent run per framework from search-history JSON."""

import json
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullLocator
import numpy as np



ROOT = Path(__file__).resolve().parents[1]
HISTORIES = Path(os.environ.get("FRAMEWORK_HISTORY_ROOT", str(ROOT.parent / "data/raw/frameworks/search_history"))).resolve()
OUTPUT = Path(os.environ.get("FRAMEWORK_FIGURE_ROOT", str(ROOT.parent / "outputs/frameworks/convergence_curves"))).resolve()
FRAMEWORKS = ("CSM-Evolve", "EoH", "OpenEvolve", "Science-CodeEvolve")
TASKS = (
    "circle21", "circle26", "circle32", "point14", "point16",
    "hex11", "hex12", "first_autocorr_ineq", "second_autocorr_ineq",
)
COLORS = ("#005A9C", "#D55E00", "#00856A", "#79388C")
STYLES = ("-", (0, (7, 3)), (0, (7, 2, 1.5, 2)), (0, (1.5, 2.5)))



def series(document):
    runs = []
    for run_name in ("run_01", "run_02", "run_03"):
        run = document["runs"][run_name]
        latest = min(30, run["latest_complete_generation"])
        entries = run["generations"]
        if len(entries) <= latest or [entry["generation"] for entry in entries[:latest + 1]] != list(range(latest + 1)):
            raise ValueError(f"Non-contiguous history: {document['framework']}/{document['task']}/{run_name}")
        values = np.array([entry["best_original_value"] for entry in entries[:latest + 1]], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Missing Best: {document['framework']}/{document['task']}/{run_name}")
        runs.append((values, run_name))
    # Rank unrounded original outcomes; exact ties use the lowest run number.
    choose = min if document["direction"] == "min" else max
    return choose(runs, key=lambda item: item[0][-1])


def plot_task(task):
    documents = {
        framework: json.loads((HISTORIES / framework / f"{task}.json").read_text(encoding="utf-8"))
        for framework in FRAMEWORKS
    }
    direction = documents[FRAMEWORKS[0]]["direction"]
    if any(doc["direction"] != direction or doc["schema_version"] != 4 for doc in documents.values()):
        raise ValueError(f"Inconsistent task metadata: {task}")
    if direction not in ("min", "max"):
        raise ValueError(f"Invalid direction: {task}")
    plotted = [(name, color, style, *series(documents[name]))
               for name, color, style in zip(FRAMEWORKS, COLORS, STYLES)]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12})
    fig, axis = plt.subplots(figsize=(8.4, 5.8))
    selected = {}
    for framework, color, style, values, run_name in plotted:
        latest = len(values) - 1
        selected[framework] = {"run": run_name, "latest_complete_generation": latest,
                               "best_original_value": float(values[-1])}
        generations = np.arange(latest + 1)
        suffix = f", g0–{latest}" if latest < 30 else ""
        display_values = np.array([float(Decimal(str(v)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)) for v in values])
        label = f"{framework} ({run_name}{suffix}): {display_values[-1]:.6f}"
        axis.plot(generations, display_values, color=color, linestyle=style,
                  linewidth=1.7, solid_capstyle="round", dash_capstyle="round",
                  label=label, zorder=3)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.6f}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.margins(y=0.055)
    axis.set_xlabel("Generation")
    preference = "lower is better" if direction == "min" else "higher is better"
    axis.set_ylabel(f"Objective value ({preference})")
    axis.set_xlim(0, 30)
    axis.set_xticks([0, 5, 10, 15, 20, 25, 30])
    axis.grid(alpha=0.12)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.075),
                   ncol=2, frameon=False)
    axis.set_title("Convergence comparison: " + task.replace("_", " "))
    note = "Best current run; all objective values rounded to 6 decimals."
    fig.text(0.5, 0.012, note,
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    destination = OUTPUT / f"{task}_best.png"
    fig.savefig(destination, dpi=600)
    plt.close(fig)
    return selected


def main():
    if not os.environ.get("MPLCONFIGDIR"):
        raise RuntimeError("Set MPLCONFIGDIR to a local output/cache directory before plotting")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps({task: plot_task(task) for task in TASKS}, ensure_ascii=False))


if __name__ == "__main__":
    main()
