from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _quantize(value: float, spec: dict[str, Any], *, downward: bool = False) -> float:
    lower, upper = float(spec["lower"]), float(spec["upper"])
    if "step" in spec:
        step = float(spec["step"])
        position = (value - lower) / step
        value = lower + (np.floor(position) if downward else round(position)) * step
    return float(min(upper, max(lower, value)))


def _base_candidate(space: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    candidate: dict[str, Any] = {}
    inputs = space["inputs"]
    constraints = space.get("constraints", [])
    handled: set[str] = set()

    for constraint in constraints:
        kind = constraint.get("type")
        names = list(constraint.get("columns", []))
        if not names or any(name not in inputs or name in handled for name in names):
            continue
        if kind == "sum_equal":
            rhs = float(constraint["rhs"])
            for name in names[:-1]:
                spec = inputs[name]
                if spec["type"] == "categorical":
                    break
                candidate[name] = _quantize(
                    rng.uniform(float(spec["lower"]), float(spec["upper"])), spec
                )
            if len(candidate.keys() & set(names)) == len(names) - 1:
                last = names[-1]
                spec = inputs[last]
                if spec["type"] != "categorical":
                    candidate[last] = _quantize(rhs - sum(float(candidate[name]) for name in names[:-1]), spec)
                    handled.update(names)
        elif kind == "sum_le":
            numeric = [name for name in names if inputs[name]["type"] != "categorical"]
            if len(numeric) == len(names):
                lower_total = sum(float(inputs[name]["lower"]) for name in names)
                remainder = max(0.0, float(constraint["rhs"]) - lower_total)
                shares = rng.dirichlet(np.ones(len(names) + 1))[:-1]
                for name, share in zip(names, shares, strict=True):
                    spec = inputs[name]
                    candidate[name] = _quantize(
                        float(spec["lower"]) + remainder * float(share), spec, downward=True
                    )
                handled.update(names)

    for name, spec in inputs.items():
        if name in candidate:
            continue
        if spec["type"] == "categorical":
            candidate[name] = str(rng.choice(spec["allowed_values"]))
        else:
            candidate[name] = _quantize(
                rng.uniform(float(spec["lower"]), float(spec["upper"])), spec
            )
    return candidate


def sample_feasible(
    task: Any,
    *,
    seed: int,
    existing: set[tuple[Any, ...]] | None = None,
    unique: bool = False,
    search_space: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    space = search_space if search_space is not None else task.get_search_space()
    names = list(task.external_inputs)
    existing = existing or set()
    # Keep the original seeded proposal sequence and first-feasible selection,
    # but validate rejected proposals in batches instead of constructing one
    # pandas frame per rejection (particularly costly on mixture constraints).
    for offset in range(0, 100_000, 128):
        proposals = [_base_candidate(space, rng) for _ in range(min(128, 100_000 - offset))]
        candidates = [point for point in proposals if not unique or candidate_key(point, names) not in existing]
        if not candidates:
            continue
        feasible = task.check_feasibility(pd.DataFrame(candidates))["feasible"].to_numpy()
        for candidate, valid in zip(candidates, feasible, strict=True):
            if valid:
                return candidate
    raise RuntimeError("Could not sample a feasible, non-duplicate candidate after 100000 attempts.")


def build_candidate_pool(
    task: Any,
    observations: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    *,
    seed: int,
    count: int = 32,
    search_space: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    space = search_space if search_space is not None else task.get_search_space()
    names = list(task.external_inputs)
    pool: list[dict[str, Any]] = []
    used = {candidate_key(row["x"], names) for row in observations}

    if observations:
        scores = []
        columns = []
        for objective in objectives:
            sign = 1.0 if objective["direction"] == "maximize" else -1.0
            columns.append([sign * float(row["y"][objective["name"]]) for row in observations])
        bounds = [(min(column), max(column)) for column in columns]
        for row in observations:
            scores.append(sum(
                (utility - lower) / max(upper - lower, 1e-12)
                for utility, (lower, upper) in zip(
                    [
                        float(row["y"][objective["name"]])
                        * (1.0 if objective["direction"] == "maximize" else -1.0)
                        for objective in objectives
                    ], bounds, strict=True,
                )
            ) / len(objectives))
        center = observations[int(np.argmax(scores))]["x"]
    else:
        center = None

    global_count = count if center is None else count // 2
    for index in range(global_count):
        point = sample_feasible(
            task,
            seed=seed + index * 65_537,
            existing=used,
            unique=True,
            search_space=space,
        )
        pool.append(point)
        used.add(candidate_key(point, names))

    if center is not None:
        constraints = space.get("constraints", [])
        for index in range(count - global_count):
            accepted = None
            for attempt in range(256):
                point = {}
                for name, spec in space["inputs"].items():
                    if spec["type"] == "categorical":
                        levels = spec["allowed_values"]
                        point[name] = center[name] if rng.random() < 0.9 else str(rng.choice(levels))
                    else:
                        lower, upper = float(spec["lower"]), float(spec["upper"])
                        sigma = (upper - lower) * float(rng.uniform(0.04, 0.2))
                        point[name] = _quantize(
                            rng.normal(float(center[name]), sigma), spec
                        )
                for constraint in constraints:
                    names_in_constraint = list(constraint.get("columns", []))
                    if constraint.get("type") == "sum_equal" and names_in_constraint:
                        last = names_in_constraint[-1]
                        point[last] = _quantize(
                            float(constraint["rhs"])
                            - sum(float(point[name]) for name in names_in_constraint[:-1]),
                            space["inputs"][last],
                        )
                    elif constraint.get("type") == "sum_le" and names_in_constraint:
                        excess = sum(float(point[name]) for name in names_in_constraint) - float(constraint["rhs"])
                        for name in names_in_constraint:
                            if excess <= 0:
                                break
                            spec = space["inputs"][name]
                            lower = float(spec["lower"])
                            reduction = min(excess, float(point[name]) - lower)
                            point[name] = _quantize(float(point[name]) - reduction, spec, downward=True)
                            excess = sum(float(point[item]) for item in names_in_constraint) - float(constraint["rhs"])
                key = candidate_key(point, names)
                if key not in used and bool(task.check_feasibility(point)["feasible"].iloc[0]):
                    accepted = point
                    break
            if accepted is None:
                accepted = sample_feasible(
                    task, seed=seed + 1_000_003 + index * 32_771,
                    existing=used, unique=True, search_space=space,
                )
            pool.append(accepted)
            used.add(candidate_key(accepted, names))

    order = rng.permutation(len(pool))
    return [pool[int(index)] for index in order]


def candidate_key(candidate: dict[str, Any], names: list[str]) -> tuple[Any, ...]:
    return tuple(
        candidate[name] if isinstance(candidate[name], str)
        else round(float(candidate[name]), 12)
        for name in names
    )
