from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .assets import OUTPUT_ROOT, ROOT, list_task_ids
from .benchmark import RecobBenchmark
from .metrics import load_official_baselines
from .runner import CSMRunner, _write_json
from .suite import SuiteRunner


def _config() -> dict[str, Any]:
    return json.loads((ROOT / "config" / "experiment.json").read_text(encoding="utf-8"))


def _suite_task_ids(config: dict[str, Any]) -> list[str]:
    available = set(list_task_ids())
    single = list(config.get("suite_tasks", {}).get("single_objective", []))
    if not single or len(set(single)) != len(single):
        raise ValueError("suite_tasks must select distinct single-objective tasks.")
    invalid = sorted(set(single) - available)
    if invalid:
        raise ValueError(f"suite_tasks contains unsupported tasks: {', '.join(invalid)}.")
    return single


@contextmanager
def _suite_lock():
    """Hold an OS lock for the lifetime of the single project-wide suite."""
    import msvcrt

    path = OUTPUT_ROOT / ".cache" / "suite.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A suite is already running for this project.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _default_run_dir(task_id: str, prefix: str = "run") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return OUTPUT_ROOT / f"{prefix}_{task_id}_{stamp}"


def _resolve_run_dir(value: str | None, task_id: str, prefix: str) -> Path:
    path = Path(value) if value else _default_run_dir(task_id, prefix)
    if not path.is_absolute():
        path = OUTPUT_ROOT / path
    path = path.resolve()
    try:
        path.relative_to(OUTPUT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("Run output must be inside outputs/recob_csm_agent.") from exc
    return path


def _preflight(
    task_id: str,
    *,
    include_baselines: bool = True,
    verify_all_trials: bool = False,
) -> dict[str, Any]:
    config = _config()
    if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
        raise RuntimeError("This harness requires Python 3.10-3.13.")
    try:
        import autogluon.tabular
    except Exception as exc:
        raise RuntimeError(f"AutoGluon could not be imported: {type(exc).__name__}") from exc
    if autogluon.tabular.__version__ != config["benchmark"]["oracle_version"]:
        raise RuntimeError(
            f"Expected AutoGluon {config['benchmark']['oracle_version']}, got {autogluon.tabular.__version__}."
        )
    benchmark = RecobBenchmark(task_id, include_baselines=include_baselines)
    trial_ids = range(config["protocol"]["formal_trials"]) if verify_all_trials else (0,)
    oracle_checks = [benchmark.verify_oracle(trial_id) for trial_id in trial_ids]
    baselines = load_official_baselines(benchmark) if include_baselines else {}
    baseline_pairing_audit = getattr(benchmark, "baseline_pairing_audit", [])
    return {
        "status": "ready",
        "task_id": task_id,
        "python": sys.version.split()[0],
        "python_in_upstream_support_range": sys.version_info < (3, 13),
        "autogluon": autogluon.tabular.__version__,
        "objective_count": len(benchmark.objectives),
        "official_baseline_algorithms": sorted(baselines),
        "official_trials_per_baseline": config["protocol"]["formal_trials"] if baselines else None,
        "official_baseline_trial_histories_checked": len(baselines) * config["protocol"]["formal_trials"],
        "official_baseline_histories_checked": bool(baselines),
        "official_baseline_pairing_correction_count": len(baseline_pairing_audit),
        "official_baseline_pairing_audit": baseline_pairing_audit,
        "official_baseline_pairing_policy": (
            "Require matching initial inputs and responses; block comparison on mismatch; never rewrite raw histories."
            if baselines else None
        ),
        "oracle_trials_verified": len(oracle_checks),
        "oracle_points_verified": sum(item["verified_points"] for item in oracle_checks),
        "oracle_checks": oracle_checks,
        "oracle_compatibility": benchmark.oracle_compatibility,
        "writable_project_root": str(OUTPUT_ROOT),
        "cache_root": str(OUTPUT_ROOT / ".cache"),
    }


def _prepare() -> tuple[dict[str, Any], int]:
    path = OUTPUT_ROOT / "preflight" / "readiness.json"
    config = _config()
    protocol = {
        "harness_protocol_version": CSMRunner.PROTOCOL_VERSION,
        "formal_trials": config["protocol"]["formal_trials"],
        "initial_points": config["protocol"]["initial_points"],
        "sequential_evaluations": config["protocol"]["sequential_evaluations"],
    }
    previous: dict[str, Any] = {}
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    try:
        single = _suite_task_ids(config)
    except Exception as exc:
        report = previous or {
            "repository": config["benchmark"]["repository"],
            "revision": config["benchmark"]["revision"],
            "python": sys.version.split()[0],
            "protocol": protocol,
            "task_count": 0,
            "ready_task_count": 0,
            "tasks": [],
        }
        report.update({
            "status": "failed",
            "failed_stage": "task_registry",
            "error": f"{type(exc).__name__}: {exc}",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        _write_json(path, report)
        return report, 2

    expected_tasks = [
        {"task_id": task_id, "category": "single_objective"}
        for task_id in single
    ]
    previous_tasks = {item.get("task_id"): item for item in previous.get("tasks", [])}
    can_resume = (
        previous.get("repository") == config["benchmark"]["repository"]
        and previous.get("revision") == config["benchmark"]["revision"]
        and previous.get("python") == sys.version.split()[0]
        and previous.get("protocol") == protocol
        and [
            {"task_id": item.get("task_id"), "category": item.get("category")}
            for item in previous.get("tasks", [])
        ] == expected_tasks
    )
    tasks = []
    reused_task_count = 0
    for expected in expected_tasks:
        old = previous_tasks.get(expected["task_id"], {}) if can_resume else {}
        old_readiness = old.get("readiness", {})
        if (
            old.get("status") == "ready"
            and old_readiness.get("status") == "ready"
            and old_readiness.get("oracle_trials_verified") == protocol["formal_trials"]
            and old_readiness.get("official_baseline_histories_checked")
        ):
            entry = dict(old)
            readiness = dict(old_readiness)
            readiness.setdefault("official_baseline_pairing_audit", [])
            readiness.setdefault("official_baseline_pairing_correction_count", 0)
            readiness.setdefault(
                "official_baseline_pairing_policy",
                "Prior successful preflight required exact shared initial response matches.",
            )
            entry["readiness"] = readiness
            entry["reused_from_previous_preflight"] = True
            entry.setdefault("verified_at_utc", previous.get("updated_at_utc"))
            reused_task_count += 1
        else:
            entry = {**expected, "status": "pending"}
        tasks.append(entry)

    report: dict[str, Any] = {
        "repository": config["benchmark"]["repository"],
        "revision": config["benchmark"]["revision"],
        "python": sys.version.split()[0],
        "protocol": protocol,
        "task_count": len(tasks),
        "ready_task_count": reused_task_count,
        "reused_task_count": reused_task_count,
        "status": "preparing",
        "tasks": tasks,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(path, report)

    for entry in tasks:
        if entry["status"] == "ready":
            continue
        task_id = entry["task_id"]
        entry["status"] = "checking"
        report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(path, report)
        try:
            entry["readiness"] = _preflight(task_id, verify_all_trials=True)
            entry["status"] = "ready"
            entry["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
            entry.pop("error", None)
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["ready_task_count"] = sum(item["status"] == "ready" for item in tasks)
        report["status"] = "ready" if report["ready_task_count"] == len(tasks) else "preparing"
        report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(path, report)

    if report["ready_task_count"] != len(tasks):
        report["status"] = "failed"
        report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(path, report)
        return report, 2
    report["status"] = "ready"
    report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(path, report)
    return report, 0


def _demo(seed: int | None) -> None:
    path = ROOT.parent / "data" / "demo" / "recob_csm_agent" / "agnp_trial_00.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    source = (ROOT / "generated_algorithms" / "agnp_reaction_rate.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != data["source_sha256"]:
        raise ValueError("Demo optimizer does not match its frozen source hash.")
    namespace = {"__name__": "recob_demo_optimizer"}
    exec(compile(source, "<frozen AgNP optimizer>", "exec"), namespace)
    selected = namespace["suggest"](data["problem"], data["observations"],
                                    data["seed"] if seed is None else seed)
    if selected not in data["problem"]["candidate_pool"]:
        raise ValueError("Demo suggestion is outside the saved feasible candidate pool.")
    print(json.dumps({"task_id": data["problem"]["task_id"], "suggestion": selected,
                      "scope": "one suggestion from saved inputs; no oracle evaluation"},
                     ensure_ascii=False, allow_nan=False, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recob-csm", description="CSM-Evolve harness for RECOB")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="make one frozen AgNP suggestion using only bundled demo data")
    demo.add_argument("--seed", type=int, help="override the saved demo random seed")
    commands.add_parser("tasks", help="list RECOB optimization tasks")
    commands.add_parser("prepare", help="download and verify all RECOB evaluation assets without running CSM")
    suite = commands.add_parser("suite", help="run all RECOB tasks and aggregate results")
    suite.add_argument("--run-dir")
    suite.add_argument("--resume", action="store_true")
    suite.add_argument("--tasks", nargs="+", help="run only these configured task IDs")
    suite.add_argument("--initialize-only", action="store_true", help="initialize all tasks, then stop before CSM search")
    for command in ("preflight", "pilot", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--task", required=True)
        if command in {"pilot", "run"}:
            sub.add_argument("--run-dir")
            sub.add_argument("--resume", action="store_true")
        if command == "run":
            sub.add_argument("--generations", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = _config()
    try:
        if args.command == "demo":
            _demo(args.seed)
            return 0
        if args.command == "tasks":
            single = _suite_task_ids(config)
            print("Single objective")
            for task in single:
                print(f"  {task}")
            return 0
        if args.command == "prepare":
            report, exit_code = _prepare()
            print(json.dumps({
                "status": report["status"],
                "ready_tasks": f"{report['ready_task_count']}/{report['task_count']}",
                "readiness_file": str(OUTPUT_ROOT / "preflight" / "readiness.json"),
            }, ensure_ascii=False, indent=2))
            return exit_code
        if args.command == "preflight":
            print(json.dumps(_preflight(args.task), ensure_ascii=False, indent=2))
            return 0
        if args.command == "suite":
            if args.resume and not args.run_dir:
                raise ValueError("--resume requires --run-dir.")
            with _suite_lock():
                single = _suite_task_ids(config)
                if args.tasks:
                    selected = set(args.tasks)
                    if len(selected) != len(args.tasks) or not selected <= set(single):
                        raise ValueError("--tasks must contain distinct configured task IDs.")
                    single = [task for task in single if task in selected]
                run_dir = _resolve_run_dir(args.run_dir, "all", "suite")
                runner = SuiteRunner(run_dir, config, single, resume=args.resume)
                result_dir = runner.initialize() if args.initialize_only else runner.run(lambda task_id: _preflight(task_id))
            print(json.dumps({
                "status": "initialized_waiting_for_user" if args.initialize_only else "suite_complete",
                "task_count": len(single),
                "generations_per_task": config["csm"]["generations"],
                "run_dir": str(run_dir),
                "results_dir": None if args.initialize_only else str(result_dir),
            }, ensure_ascii=False, indent=2))
            return 0
        if args.command == "pilot":
            settings = config["pilot"]
            if args.resume and not args.run_dir:
                raise ValueError("--resume requires --run-dir.")
            _preflight(args.task, include_baselines=False)
            run_dir = _resolve_run_dir(args.run_dir, args.task, "pilot")
            runner = CSMRunner(
                args.task,
                run_dir,
                config,
                resume=args.resume,
                screening_trials=settings["screening_trials"],
                screening_evaluations=settings["sequential_evaluations"],
            )
            runner.run_search(settings["generations"])
            runner._write_manifest("pilot_complete", formal_evaluation=False)
            print(json.dumps({
                "status": "pilot_complete",
                "task_id": args.task,
                "run_dir": str(run_dir),
                "selected_screened_optimizer": runner.library.best_name(),
                "official_performance_claim": False,
            }, ensure_ascii=False, indent=2))
            return 0
        if args.command == "run":
            if args.resume and not args.run_dir:
                raise ValueError("--resume requires --run-dir.")
            _preflight(args.task)
            run_dir = _resolve_run_dir(args.run_dir, args.task, "run")
            runner = CSMRunner(args.task, run_dir, config, resume=args.resume)
            runner.run_search(args.generations or config["csm"]["generations"])
            result_dir = runner.run_formal_evaluation()
            print(json.dumps({
                "status": "formal_evaluation_complete",
                "task_id": args.task,
                "run_dir": str(run_dir),
                "results_dir": str(result_dir),
                "selected_optimizer": json.loads((run_dir / "formal_selection.json").read_text(encoding="utf-8"))["selected_optimizer"],
            }, ensure_ascii=False, indent=2))
            return 0
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 2
