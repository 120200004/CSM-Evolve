"""Evaluate a selected CSM algorithm on chosen CEC2022 functions and compare each result."""

from __future__ import annotations

import csv
import os
import statistics
from pathlib import Path

from csm_evolve.benchmark import (
    CEC2022_D10_MAX_FES,
    FUNCTION_NAMES,
    cec2022_run_seeds,
)
from csm_evolve.evaluation import EvaluationService, cec2022_terminal_error


RUNS = 30
TARGET_ERROR = 1e-8
MAX_ATTEMPTS_PER_SEED = 3
BASELINE_ALGORITHMS = ("EA4eig", "NL-SHADE-LBC", "NL-SHADE-RSP-MID", "S-LSHADE-DP")
RAW_FIELDS = (
    "function_id", "function_name", "algorithm", "seed", "best", "objective_error",
    "cec_terminal_error", "nfe", "elapsed_seconds", "status", "error",
)
COMPARISON_FIELDS = (
    "CEC问题", "算法", "数据来源", "有效运行次数", "终点误差最小值", "终点误差最大值",
    "终点误差中位数", "终点误差平均值", "终点误差样本标准差",
    "首次达标函数评估次数均值（FEterm）", "首次达标函数评估次数样本标准差（FEterm）",
    "本函数五算法比较秩总和", "本函数五算法比较得分", "本函数五算法比较内位置",
)


def _append_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    first = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        if first:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _read_csm_rows(path: Path, function_id: int, algorithm_label: str) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows
        if row.get("function_id") == str(function_id)
        and row.get("algorithm") == algorithm_label
        and row.get("status") in {"ok", "target_reached"}
    ]
    for row in selected:
        if row["status"] == "ok" and int(row["nfe"]) != CEC2022_D10_MAX_FES:
            raise ValueError(f"F{function_id} contains a non-target run that did not reach MaxFES")
    return selected


def _rank(records: list[dict[str, object]]) -> list[float]:
    ordered = sorted(
        enumerate(records),
        key=lambda item: (float(item[1]["terminal_error"]), int(item[1]["feterm"])),
    )
    ranks = [0.0] * len(records)
    start = 0
    while start < len(ordered):
        key = (float(ordered[start][1]["terminal_error"]), int(ordered[start][1]["feterm"]))
        end = start + 1
        while end < len(ordered):
            item = ordered[end][1]
            if (float(item["terminal_error"]), int(item["feterm"])) != key:
                break
            end += 1
        average = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[ordered[position][0]] = average
        start = end
    return ranks


def _build_comparison(
    function_id: int,
    raw_path: Path,
    public_path: Path,
    output_path: Path,
    algorithm_label: str,
    algorithm_source: str,
) -> None:
    csm_rows = _read_csm_rows(raw_path, function_id, algorithm_label)
    if len(csm_rows) != RUNS or len({row["seed"] for row in csm_rows}) != RUNS:
        raise ValueError(f"F{function_id} does not contain 30 unique valid CSM runs")

    with public_path.open(encoding="utf-8-sig", newline="") as handle:
        public_rows = [
            row for row in csv.DictReader(handle)
            if row.get("问题编号") == str(function_id)
            and row.get("算法") in BASELINE_ALGORITHMS
        ]
    for name in BASELINE_ALGORITHMS:
        selected = [row for row in public_rows if row["算法"] == name]
        if len(selected) != RUNS:
            raise ValueError(f"Public results for F{function_id} do not contain 30 runs for {name}")

    records: list[dict[str, object]] = []
    for row in public_rows:
        records.append({
            "algorithm": row["算法"],
            "terminal_error": float(row["终点误差"]),
            "feterm": int(row["FEterm"]),
            "source": "作者公开的 CEC2022 结果",
        })
    for row in csm_rows:
        records.append({
            "algorithm": algorithm_label,
            "terminal_error": float(row["cec_terminal_error"]),
            "feterm": int(row["nfe"]),
            "source": algorithm_source,
        })

    ranks = _rank(records)
    correction = RUNS * (RUNS + 1) // 2
    rows: list[list[object]] = []
    result_rows = []
    for algorithm in (*BASELINE_ALGORITHMS, algorithm_label):
        own = [
            (record, rank) for record, rank in zip(records, ranks)
            if record["algorithm"] == algorithm
        ]
        errors = [float(record["terminal_error"]) for record, _ in own]
        feterms = [float(record["feterm"]) for record, _ in own]
        official_ranks = [len(records) + 1 - rank for _, rank in own]
        rank_sum = sum(official_ranks)
        score = rank_sum - correction
        result_rows.append({"algorithm": algorithm, "score": score})
        rows.append([
            f"F{function_id} {FUNCTION_NAMES[function_id]}", algorithm,
            own[0][0]["source"], RUNS, min(errors), max(errors), statistics.median(errors),
            statistics.fmean(errors),
            statistics.stdev(errors), statistics.fmean(feterms), statistics.stdev(feterms),
            rank_sum, score, None,
        ])

    scores = {item["algorithm"]: item["score"] for item in result_rows}
    positions = {
        name: 1 + sum(other_score > score for other_name, other_score in scores.items() if other_name != name)
        for name, score in scores.items()
    }
    for row in rows:
        row[-1] = positions[row[1]]

    method_rows = [
        ("文件用途", f"F{function_id} {FUNCTION_NAMES[function_id]} 的 CSM 算法与 4 个公开基线算法比较。"),
        ("统一协议", "CEC2022 D=10，单次最多 200000 次函数评估，目标误差 1e-8，30 次独立运行。"),
        ("终点误差统计", "30 次运行报告最小值、最大值、中位数、平均值和样本标准差；达到 1e-8 的运行按 1e-8 记录。"),
        ("首次达标函数评估次数统计", "30 次运行的 FEterm 平均值和样本标准差；首次达到 1e-8 时记录实际函数评估次数，未达到时为 200000。"),
        ("规则与适用范围", "按 CEC2022 技术报告第2.3节计算单函数得分，但仅纳入本文件的5种方法各30次运行；结果不是完整竞赛总分或竞赛名次，也不是显著性检验。"),
        ("逐次排序与并列", "将150次运行按终点坐标排序：记录终点误差优先，其次为终止所用函数评估次数（FEterm）；终点坐标完全相同的运行取平均秩。"),
        ("秩总和", "每种方法汇总其30次运行的反向秩；本比较最佳秩为150，最差秩为1。"),
        ("单函数比较得分", "每种方法的反向秩总和减去30×31/2=465。此常数是CEC2022第2.3节校正项；本文件只计算一个函数和所列五种方法。"),
        ("比较内位置", "按本函数比较得分降序；得分相同者并列。该位置只适用于本文件的五种方法。"),
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COMPARISON_FIELDS)
        writer.writerows(rows)
        padding = [""] * (len(COMPARISON_FIELDS) - 2)
        writer.writerow([""] * len(COMPARISON_FIELDS))
        writer.writerow(["说明项", "说明内容", *padding])
        for label, description in method_rows:
            writer.writerow([label, description, *padding])


def _run_function(
    function_id: int,
    code: str,
    output_dir: Path,
    public_path: Path,
    timeout: int,
    algorithm_label: str,
    algorithm_source: str,
) -> str:
    raw_path = output_dir / f"f{function_id}_csm_results.csv"
    existing = {row["seed"] for row in _read_csm_rows(raw_path, function_id, algorithm_label)}
    seeds = cec2022_run_seeds(function_id, RUNS)
    evaluator = EvaluationService(run_timeout_seconds=timeout, function_id=function_id)

    for index, seed in enumerate(seeds, 1):
        if str(seed) in existing:
            continue
        success = False
        for attempt in range(1, MAX_ATTEMPTS_PER_SEED + 1):
            summary = evaluator.evaluate(
                code, seeds=[seed], fe_budget=CEC2022_D10_MAX_FES,
                keep_traces=False, run_timeout_seconds=timeout,
            )
            run = summary.run_results[0]
            valid_run = (
                run.status in {"ok", "target_reached"}
                and run.best is not None
                and (run.status == "target_reached" or run.nfe == CEC2022_D10_MAX_FES)
            )
            if valid_run:
                _append_row(raw_path, {
                    "function_id": function_id,
                    "function_name": FUNCTION_NAMES[function_id],
                    "algorithm": algorithm_label,
                    "seed": run.seed,
                    "best": run.best,
                    "objective_error": run.objective_error,
                    "cec_terminal_error": cec2022_terminal_error(run, TARGET_ERROR),
                    "nfe": run.nfe,
                    "elapsed_seconds": run.elapsed_seconds,
                    "status": run.status,
                    "error": run.error,
                })
                existing.add(str(seed))
                print(f"F{function_id}: {index}/{RUNS} saved", flush=True)
                success = True
                break
            print(f"F{function_id}: seed {seed} failed ({attempt}/{MAX_ATTEMPTS_PER_SEED}) - {run.status}", flush=True)
        if not success:
            raise RuntimeError(f"F{function_id} seed {seed} failed after retries")

    _build_comparison(
        function_id,
        raw_path,
        public_path,
        output_dir / f"f{function_id}_csm_vs_public_baselines.csv",
        algorithm_label,
        algorithm_source,
    )
    print(f"F{function_id}: 30 runs and comparison completed", flush=True)
    return f"F{function_id} complete"
