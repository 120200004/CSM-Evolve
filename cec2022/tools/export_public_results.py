"""Export the four author-published CEC2022 D=10 result sets as one CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from csm_evolve.paths import OUTPUT_ROOT


TARGET_ERROR = 1e-8
MAX_FES = 200_000
RUNS = 30
SOURCE_URL = "https://staff.elka.pw.edu.pl/~rbiedrzy/publ/data.html"

ALGORITHMS = (
    ("EA4eig", "EA4eig_corr_on_CEC2022", "CEC2022_EA4eig_CORRECTED_{function_id}_10.txt"),
    ("NL-SHADE-LBC", "NL-SHADE-LBC_on_CEC2022", "default_{function_id}_10.txt"),
    ("NL-SHADE-RSP-MID", "NL-SHADE-RSP-MID_on_CEC2022", "default_{function_id}_10.txt"),
    ("S-LSHADE-DP", "S-LSHADE-DP_on_CEC2022", "default_{function_id}_10.txt"),
)


def parse_matrix(path: Path) -> list[list[float]]:
    rows = [[float(value) for value in line.split()] for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 17 or any(len(row) != RUNS for row in rows):
        raise ValueError(f"{path}: expected a 17 x {RUNS} public result matrix")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError(f"{path}: result matrix contains a non-finite value")
    return rows


RUN_FIELDS = (
    "问题编号",
    "问题",
    "算法",
    "运行编号",
    "维度",
    "最大函数评估次数",
    "目标误差",
    "终点误差",
    "FEterm",
    "来源文件",
)

SUMMARY_FIELDS = (
    "问题编号",
    "问题",
    "算法",
    "维度",
    "最大函数评估次数",
    "目标误差",
    "运行次数",
    "终点误差最小值",
    "终点误差最大值",
    "终点误差中位数",
    "终点误差平均值",
    "终点误差样本标准差",
    "首次达标函数评估次数均值（FEterm）",
    "首次达标函数评估次数样本标准差（FEterm）",
    "来源文件",
)


def _method_rows(kind: str) -> list[tuple[str, str]]:
    common = [
        ("统一协议", "CEC2022，D=10，12 个问题，每个算法每个问题 30 次独立运行，单次最多 200000 次函数评估，目标误差为 1e-8。"),
        ("数据来源", f"四个基线算法的作者公开结果文件，来源网址：{SOURCE_URL}。"),
        ("随机种子", "公开结果按其原始正式运行协议提供，本文件不重复保存种子字段。"),
    ]
    if kind == "runs":
        return [
            ("文件用途", "保存四个公开基线算法在 CEC2022 F1-F12、D=10 下的逐次运行结果，作为按技术报告第2.3节计算比较得分的公开输入数据。"),
            ("问题编号", "CEC2022 问题编号 F1-F12。"),
            ("问题", "问题名称。"),
            ("算法", "公开基线算法名称。"),
            ("运行编号", "同一问题、同一算法的第 1 至第 30 次运行。"),
            ("维度", "搜索维度，本文件均为 10。"),
            ("最大函数评估次数", "单次运行允许的函数评估上限，本文件均为 200000。"),
            ("目标误差", "CEC2022 终点判定阈值，本文件均为 1e-8。"),
            ("终点误差", "该次运行按 CEC2022 口径记录的终点误差。"),
            ("FEterm", "该次运行首次达到目标误差的函数评估次数，未达到时为 200000。"),
            ("来源文件", "对应作者公开结果文件的相对路径，用于追溯原始数据。"),
            ("终点误差规则", "达到 1e-8 的运行按 1e-8 记录；未达到时记录 200000 次函数评估结束时的误差。"),
            ("FEterm规则", "首次达到 1e-8 时记录实际函数评估次数；未达到时记为 200000。"),
            *common,
        ]
    return [
        ("文件用途", "汇总四个公开基线算法在 CEC2022 F1-F12、D=10 下的终点统计和 FEterm 统计，用于与 CSM 结果进行同口径比较。"),
        ("问题编号", "CEC2022 问题编号 F1-F12。"),
        ("问题", "问题名称。"),
        ("算法", "公开基线算法名称。"),
        ("维度", "搜索维度，本文件均为 10。"),
        ("最大函数评估次数", "单次运行允许的函数评估上限，本文件均为 200000。"),
        ("目标误差", "CEC2022 终点判定阈值，本文件均为 1e-8。"),
        ("运行次数", "用于计算本行统计量的独立运行次数，本文件均为 30。"),
        ("终点误差最小值", "30 次终点误差中的最小值，数值越小越好。"),
        ("终点误差最大值", "30 次终点误差中的最大值，数值越小越好。"),
        ("终点误差中位数", "30 次终点误差的中位数。"),
        ("终点误差平均值", "30 次终点误差的算术平均值。"),
        ("终点误差样本标准差", "30 次终点误差的样本标准差，使用 ddof=1，表示结果波动。"),
        ("首次达标函数评估次数均值（FEterm）", "30 次首次达到目标误差的函数评估次数的算术平均值；未达标运行按最大函数评估次数记录。"),
        ("首次达标函数评估次数样本标准差（FEterm）", "上述次数的样本标准差，使用 ddof=1，表示收敛速度波动。"),
        ("来源文件", "对应作者公开结果文件的相对路径，用于追溯原始数据。"),
        ("终点误差规则", "达到 1e-8 的运行按 1e-8 记录；未达到时记录 200000 次函数评估结束时的误差。"),
        ("FEterm规则", "首次达到 1e-8 时记录实际函数评估次数；未达到时记为 200000。"),
        *common,
    ]


def _write_notes(writer: csv.writer, field_count: int, rows: list[tuple[str, str]]) -> None:
    padding = [""] * (field_count - 2)
    writer.writerow([""] * field_count)
    writer.writerow(["说明项", "说明内容", *padding])
    for label, description in rows:
        writer.writerow([label, description, *padding])


def summarize_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["function_id"]), str(row["algorithm"]))
        grouped.setdefault(key, []).append(row)

    summaries: list[dict[str, object]] = []
    for (function_id, algorithm), group in sorted(grouped.items()):
        if len(group) != RUNS:
            raise ValueError(
                f"function {function_id}, algorithm {algorithm}: "
                f"expected {RUNS} runs, got {len(group)}"
            )
        errors = [float(row["terminal_error"]) for row in group]
        feterms = [float(row["feterm"]) for row in group]
        summaries.append(
            {
                "function_id": function_id,
                "function_name": group[0]["function_name"],
                "algorithm": algorithm,
                "dimension": int(group[0]["dimension"]),
                "max_fes": MAX_FES,
                "target_error": TARGET_ERROR,
                "runs": len(group),
                "best_terminal_error": min(errors),
                "worst_terminal_error": max(errors),
                "median_terminal_error": statistics.median(errors),
                "mean_terminal_error": statistics.fmean(errors),
                "std_terminal_error_sample": statistics.stdev(errors),
                "mean_feterm": statistics.fmean(feterms),
                "std_feterm_sample": statistics.stdev(feterms),
                "source_file": group[0]["source_file"],
            }
        )
    return summaries


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    summaries = summarize_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_FIELDS)
        writer.writerows(
            [
                [
                    row["function_id"], row["function_name"], row["algorithm"],
                    row["dimension"], row["max_fes"], row["target_error"], row["runs"],
                    row["best_terminal_error"], row["worst_terminal_error"],
                    row["median_terminal_error"],
                    row["mean_terminal_error"], row["std_terminal_error_sample"],
                    row["mean_feterm"], row["std_feterm_sample"], row["source_file"],
                ]
                for row in summaries
            ]
        )
        _write_notes(writer, len(SUMMARY_FIELDS), _method_rows("summary"))


def write_runs(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RUN_FIELDS)
        writer.writerows(
            [
                [
                    row["function_id"], row["function_name"], row["algorithm"],
                    row["run_id"], row["dimension"], row["max_fes"], row["target_error"],
                    row["terminal_error"], row["feterm"], row["source_file"],
                ]
                for row in rows
            ]
        )
        _write_notes(writer, len(RUN_FIELDS), _method_rows("runs"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="directory containing the downloaded author result matrices",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_ROOT / "public_results/cec2022_d10_public_baseline_runs.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=OUTPUT_ROOT / "public_results/cec2022_d10_public_baseline_summary.csv",
    )
    parser.add_argument(
        "--input-runs",
        type=Path,
        help="build the summary from an existing run-level CSV instead of source matrices",
    )
    args = parser.parse_args()

    if args.input_runs:
        with args.input_runs.open(encoding="utf-8-sig", newline="") as handle:
            input_rows = list(csv.DictReader(handle))
        rows = []
        for input_row in input_rows:
            input_row.pop("seed", None)
            input_row.pop("seed_status", None)
            if "问题编号" in input_row:
                if not input_row["问题编号"].isdigit():
                    continue
                row = {
                    "function_id": input_row["问题编号"],
                    "function_name": input_row["问题"],
                    "algorithm": input_row["算法"],
                    "run_id": input_row["运行编号"],
                    "dimension": input_row["维度"],
                    "max_fes": input_row["最大函数评估次数"],
                    "target_error": input_row["目标误差"],
                    "terminal_error": input_row["终点误差"],
                    "feterm": input_row["FEterm"],
                    "source_file": input_row["来源文件"],
                }
            else:
                row = input_row
            rows.append(row)
        write_runs(args.output, rows)
        write_summary(args.summary_output, rows)
        print(f"wrote {len(rows)} run rows to {args.output}")
        print(f"wrote {len(summarize_rows(rows))} summary rows to {args.summary_output}")
        return
    if not args.source_dir:
        parser.error("--source-dir is required when --input-runs is not used")

    problems = json.loads(Path("config/experiment.json").read_text(encoding="utf-8"))["problems"]
    if len(problems) != 12 or [item["function_id"] for item in problems] != list(range(1, 13)):
        raise ValueError("config/experiment.json must define CEC2022 F1-F12 in order")

    output_rows: list[dict[str, object]] = []
    for algorithm, source_dir_name, filename_template in ALGORITHMS:
        algorithm_dir = args.source_dir / source_dir_name
        for problem in problems:
            function_id = int(problem["function_id"])
            source_path = algorithm_dir / filename_template.format(function_id=function_id)
            matrix = parse_matrix(source_path)
            relative_source = f"{source_dir_name}/{source_path.name}"
            for run_index, (raw_error, feterm) in enumerate(zip(matrix[15], matrix[16]), start=1):
                if not 0 <= feterm <= MAX_FES:
                    raise ValueError(f"{source_path}: FEterm out of range: {feterm}")
                terminal_error = TARGET_ERROR if raw_error <= TARGET_ERROR else raw_error
                output_rows.append(
                    {
                        "function_id": function_id,
                        "function_name": problem["function_name"],
                        "algorithm": algorithm,
                        "run_id": run_index,
                        "dimension": int(problem["dimension"]),
                        "max_fes": MAX_FES,
                        "target_error": TARGET_ERROR,
                        "terminal_error": terminal_error,
                        "feterm": int(round(feterm)),
                        "source_file": relative_source,
                    }
                )

    expected_rows = len(ALGORITHMS) * len(problems) * RUNS
    if len(output_rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {len(output_rows)}")

    write_runs(args.output, output_rows)
    write_summary(args.summary_output, output_rows)
    print(f"wrote {len(output_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
