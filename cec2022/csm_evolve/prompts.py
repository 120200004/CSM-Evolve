from __future__ import annotations

import json
from typing import Any


CEC2022_TASK_CONTEXT = {
    1: (
        "CEC2022 F1 is a smooth, single-basin shifted and rotated Zakharov problem, "
        "with rotation coupling the coordinates. Treat this as task context, not as an "
        "explanation for measured scores."
    ),
    2: (
        "CEC2022 F2 is a shifted and rotated Rosenbrock problem with a narrow, curved "
        "valley. Treat valley tracking, scale control, and coordinate coupling as task "
        "characteristics, not as explanations for measured scores."
    ),
    3: (
        "CEC2022 F3 is a shifted and rotated Schaffer F7 problem with nonseparable, "
        "oscillatory multimodal structure. Treat local basin structure and coupled "
        "variation as task characteristics, not as explanations for measured scores."
    ),
    4: (
        "CEC2022 F4 is a shifted and rotated Step Rastrigin problem with multimodal and "
        "step-like landscape behavior. Treat discontinuity sensitivity, periodicity, and "
        "basin exploration as task characteristics, not as explanations for measured scores."
    ),
    5: (
        "CEC2022 F5 is a shifted and rotated Levy problem with a broad valley and "
        "multimodal local structure. Treat scale changes and basin transitions as task "
        "characteristics, not as explanations for measured scores."
    ),
    6: (
        "CEC2022 F6 is a shifted, rotated, and shuffled hybrid problem that combines "
        "different subproblem behaviors across variables. Treat heterogeneous variable "
        "roles and shuffled coordinate groups as task characteristics, not as explanations "
        "for measured scores."
    ),
    7: (
        "CEC2022 F7 is a shifted, rotated, and shuffled hybrid problem with heterogeneous "
        "subproblem behaviors and mixed search scales. Treat mixed variable roles and "
        "coordinate coupling as task characteristics, not as explanations for measured scores."
    ),
    8: (
        "CEC2022 F8 is a shifted, rotated, and shuffled hybrid problem with heterogeneous "
        "subproblem behaviors. Treat changing local structure and shuffled variable roles "
        "as task characteristics, not as explanations for measured scores."
    ),
    9: (
        "CEC2022 F9 is a shifted and rotated composition problem that blends multiple "
        "component landscapes and basins. Treat basin selection and component transitions "
        "as task characteristics, not as explanations for measured scores."
    ),
    10: (
        "CEC2022 F10 is a shifted and rotated composition problem that blends multiple "
        "component landscapes with different local behaviors. Treat multimodality, basin "
        "transitions, and scale changes as task characteristics, not as explanations for measured scores."
    ),
    11: (
        "CEC2022 F11 is a shifted and rotated composition problem with blended component "
        "landscapes and competing basins. Treat component transitions and robustness across "
        "scales as task characteristics, not as explanations for measured scores."
    ),
    12: (
        "CEC2022 F12 is a shifted and rotated composition problem with blended component "
        "landscapes and heterogeneous basin structure. Treat basin identification and "
        "cross-scale search as task characteristics, not as explanations for measured scores."
    ),
}

PROFILE_FIELDS = {
    "algorithm_type", "core_idea", "characteristics", "advantages", "disadvantages",
    "time_complexity", "space_complexity", "implementation_complexity", "combination_potential",
    "exploration_exploitation_balance", "parameter_sensitivity", "convergence_behavior",
    "suitable_problem_scales", "task_fit_for_problem", "code_evidence",
}
PROFILE_ARRAY_FIELDS = {
    "characteristics", "advantages", "disadvantages", "combination_potential", "code_evidence",
}

REFINEMENT_TASK_IDS = frozenset({2, 4, 6, 7, 8, 9, 10})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def problem_description_for_prompt(problem: dict[str, Any]) -> dict[str, Any]:
    description = {
        key: value for key, value in problem.items()
        if key not in {"global_optimum", "error_tolerance"}
    }
    context = CEC2022_TASK_CONTEXT.get(int(problem.get("function_id", 0)))
    if context:
        description["task_specific_context"] = context
    return description


def _task_description(problem: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in problem.items()
        if key not in {"global_optimum", "error_tolerance", "screening_protocol"}
    }


def _task_boundary() -> str:
    return (
        "The objective formula, hidden shift/rotation data, optimum location, target tolerance, "
        "and benchmark files are unavailable. Do not inspect, infer, reconstruct, or hard-code "
        "them, and do not borrow properties from another CEC function."
    )


def _black_box_runtime_contract(*, refinement: bool = False) -> str:
    if not refinement:
        return """Runtime and interface contract:
- Use only the supplied bounds, dimension, remaining budget, random seed, and objective values returned by `problem.evaluate`.
- Check `problem.remaining` before every evaluation and stop when it is zero; do not maintain a competing FE budget.
- Use one coherent outer search loop. Do not add an inner optimizer, nested local search, repeated full-budget pass, or unbounded repair/restart loop.
- Keep work between objective calls bounded. Full-population statistics or matrix factorizations, if needed, update at a fixed interval rather than for every candidate.
- Keep every point in bounds and all arithmetic finite. Use vectorized clipping or a fixed small repair pass; never use an unbounded repair loop. If an optional update is invalid, retain the last valid state and continue with a simple valid proposal.
- Evaluate a candidate once unless the assigned design explicitly requires otherwise; never evaluate through any interface other than `problem.evaluate`.
""".strip()
    return """Runtime and interface contract:
- Use only the supplied bounds, dimension, remaining budget, random seed, and objective values returned by `problem.evaluate`.
- Check `problem.remaining` before every evaluation and stop when it is zero; do not maintain a competing FE budget.
- Continue evaluating until `problem.remaining` is zero; stagnation alone must not end a run before the evaluator's termination condition.
- `problem.evaluate` accepts one length-D point or a row-wise batch and returns a scalar or same-length array respectively. Entries not evaluated because the evaluator stopped are infinity; exclude those entries from updates.
- Keep the execution flow coherent and all computation finite; subordinate phases or refinement steps are acceptable when they serve the assigned design and respect the remaining FE budget.
- Keep points in bounds and arithmetic finite. Use vectorized clipping or bounded repair; if an optional update is invalid, retain the last valid state and continue with a valid proposal.
- Prioritize a correct, robust implementation of the assigned design. Consider efficiency without dropping necessary algorithm behavior or solution quality.
- Evaluate a candidate once unless the assigned design explicitly requires otherwise; never evaluate through any interface other than `problem.evaluate`.
""".strip()


def _strings(value: Any) -> list[str]:
    values = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return [text for item in values if (text := str(item)).strip()]


def _compact_profile(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        return {}
    fields = (
        "algorithm_type", "core_idea", "characteristics", "advantages", "disadvantages",
        "time_complexity", "implementation_complexity", "combination_potential",
        "exploration_exploitation_balance", "parameter_sensitivity", "convergence_behavior",
        "task_fit_for_problem",
    )
    result: dict[str, Any] = {}
    for field in fields:
        value = profile.get(field)
        if isinstance(value, str) and value.strip():
            result[field] = value
        elif isinstance(value, list):
            items = _strings(value)
            if items:
                result[field] = items
    return result


def _compact_performance(performance: Any) -> dict[str, Any]:
    if not isinstance(performance, dict):
        return {}
    values = {
        "mean_terminal_error": performance.get("search_score", performance.get("mean_error")),
        "std_terminal_error": performance.get("std_error"),
        "median_terminal_error": performance.get("median_error"),
        "best_terminal_error": performance.get("best_error"),
        "worst_terminal_error": performance.get("worst_error"),
        "mean_fe_term": performance.get("mean_fe_term"),
        "median_fe_term": performance.get("median_fe_term"),
        "valid_runs": performance.get("valid_runs"),
        "requested_runs": performance.get("requested_runs"),
        "fe_budget": performance.get("fe_budget"),
    }
    return {key: value for key, value in values.items() if value is not None}


def _compact_diagnosis_records(records: Any, *, refinement: bool = False) -> list[dict[str, Any]]:
    """Pass the evidence used by the task's diagnostic analysis."""
    if not isinstance(records, list):
        return []
    compact = []
    for record in records:
        if not isinstance(record, dict):
            continue
        profile = record.get("profile") if isinstance(record.get("profile"), dict) else {}
        if refinement:
            selected = {key: profile[key] for key in sorted(PROFILE_FIELDS) if key in profile}
        else:
            selected = {}
            for field in ("algorithm_type", "core_idea", "advantages", "disadvantages", "parameter_sensitivity"):
                value = profile.get(field)
                if isinstance(value, str) and value.strip():
                    selected[field] = value
                elif isinstance(value, list):
                    items = _strings(value)[:1]
                    if items:
                        selected[field] = items
        compact.append({
            "name": str(record.get("name", "")),
            "profile": selected,
            "performance": _compact_performance(record.get("performance")),
        })
    return compact


def _compact_eliminated_records(records: Any, *, refinement: bool = False) -> dict[str, Any]:
    if not isinstance(records, dict):
        return {"records": []}
    compact = []
    for name, value in records.items():
        if not isinstance(value, dict):
            continue
        fields = sorted(PROFILE_FIELDS) if refinement else (
            "algorithm_type", "core_idea", "characteristics", "disadvantages",
            "time_complexity", "implementation_complexity", "parameter_sensitivity", "convergence_behavior",
        )
        profile = {}
        for key in fields:
            entry = value.get(key)
            if isinstance(entry, str) and entry.strip():
                profile[key] = entry
            elif isinstance(entry, list):
                entries = _strings(entry)
                if entries:
                    profile[key] = entries
        item: dict[str, Any] = {"name": str(name), "profile": profile}
        old_performance = value.get("old_performance_record", value.get("old_performance")) if refinement else value.get("old_performance")
        if isinstance(old_performance, dict):
            item["performance"] = _compact_performance(old_performance)
        elif old_performance is not None:
            item["old_mean_terminal_error"] = old_performance
        for key in ("elimination_reason", "replaced_by"):
            if value.get(key) is not None:
                item[key] = value[key]
        compact.append(item)
    return {"records": compact}


def _compact_history(history: Any) -> list[dict[str, Any]]:
    if not isinstance(history, list):
        return []
    output = []
    for record in reversed(history[-5:]):
        if not isinstance(record, dict):
            continue
        item = {
            key: record[key]
            for key in ("generation", "primary_parent", "recommended_parent", "best_after_iteration")
            if key in record
        }
        score = record.get(
            "best_search_score_after_iteration",
            record.get("best_terminal_error_after_iteration",
                       record.get("best_mean_signed_error_after_iteration")),
        )
        if score is not None:
            item["best_terminal_error_after_iteration"] = score
        paths = []
        for path in record.get("paths", []):
            if not isinstance(path, dict):
                continue
            entry = {
                key: path[key]
                for key in ("path", "name", "status", "valid_runs", "requested_runs", "fe_budget", "reason")
                if key in path
            }
            score = path.get("search_score", path.get("mean_error"))
            if score is not None:
                entry["mean_terminal_error"] = score
            if path.get("std_error") is not None:
                entry["std_terminal_error"] = path["std_error"]
            if path.get("mean_fe_term") is not None:
                entry["mean_fe_term"] = path["mean_fe_term"]
            paths.append(entry)
        if paths:
            item["paths"] = paths
        output.append(item)
    return output


def _crossover_parent_summary(record: dict[str, Any]) -> dict[str, Any]:
    profile = record.get("profile") if isinstance(record.get("profile"), dict) else {}
    performance = _compact_performance(record.get("performance"))
    return {
        "name": str(record.get("name", "")),
        "profile": {key: profile[key] for key in ("algorithm_type", "core_idea", "combination_potential") if key in profile},
        "performance": {key: performance[key] for key in (
            "mean_terminal_error", "std_terminal_error", "mean_fe_term", "valid_runs", "requested_runs",
        ) if key in performance},
    }


def _crossover_diagnosis_context(diagnosis: dict[str, Any]) -> dict[str, Any]:
    value = diagnosis.get("crossover", {}) if isinstance(diagnosis, dict) else {}
    return value if isinstance(value, dict) else {}


def _mutation_diagnosis_context(diagnosis: dict[str, Any]) -> dict[str, Any]:
    value = diagnosis.get("mutation", {}) if isinstance(diagnosis, dict) else {}
    return value if isinstance(value, dict) else {}


def _current_best(active: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [
        record for record in active
        if isinstance(record.get("performance"), dict)
        and isinstance(record["performance"].get("mean_terminal_error"), (int, float))
    ]
    if not measured:
        return {}
    best = min(measured, key=lambda record: (
        record["performance"]["mean_terminal_error"],
        record["performance"].get("mean_fe_term", float("inf")),
    ))
    return {"name": best["name"], "performance": best["performance"]}


def diagnosis_prompt(
    problem: dict,
    active_descriptions: list[dict],
    eliminated_descriptions: dict,
    history: list[dict],
) -> str:
    refinement = int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS
    active = _compact_diagnosis_records(active_descriptions, refinement=refinement)
    if refinement:
        guidance = """Use the supplied active and eliminated descriptions, performance records, replacement reasons, and history to summarize useful experience and weaknesses to avoid for this task. Profiles are descriptions, not source code. Distinguish observations from hypotheses; elimination alone does not establish a component's failure. When eliminated evidence is missing, state that limitation rather than inventing a lesson. Seek lower terminal error first and earlier FEterm when errors tie. Prioritize algorithm performance, correctness, and quality; consider efficiency within the evaluation limits. All proposed improvements are hypotheses until evaluated.

Return exactly one JSON object with:
- `crossover.direction`: evidence-based fusion and coordination advice, including when and how complementary algorithm behaviors may work together for this task. Exploration and exploitation are examples, not mandatory components. Include relevant eliminated weaknesses and how to avoid them; do not choose parents or design a full strategy.
- `mutation.opportunity`: evidence-supported bottlenecks and promising new structures or ideas to address them for this task. Exploration, exploitation, parameters, flow, branches, and their cost are examples, not an exhaustive list. Do not design the full optimizer.
- `greedy.target_hypothesis`: actionable advice for improving the current best, using successful experience and weaknesses to avoid. Identify what should be verified in its implementation before applying the advice.
For each path, put the actionable advice and applicable avoidance lessons in its direction/opportunity/target field, cite supporting records in evidence, and state uncertainty and risks in risk. Do not write code or claim source-code access."""
    else:
        guidance = """Use only the supplied scores, variability, profiles, elimination evidence, and recent history. Profiles are descriptions, not source code. Separate observations from hypotheses; do not infer causes from association. Treat task properties only as compatibility context. If the evidence is insufficient, say so. All proposed effects are hypotheses until evaluated.

Return exactly one JSON object with:
- `crossover.direction`: a complementary behavior worth checking between algorithms; do not choose parents or design a fusion.
- `mutation.opportunity`: a supported capability gap for an independent optimizer; do not design the optimizer.
- `greedy.target_hypothesis`: a profile-level current-best hotspot to verify against its source code.
Give one direction, opportunity, or target per path, with evidence tied to the supplied records and one material risk. Do not choose parents, prescribe operators or parameters, design a strategy, or write code."""
    return f"""
{"Analyze algorithm evidence and improvement opportunities." if refinement else "Stage 0 | Diagnosis only"}

{"" if refinement else "Purpose: identify one useful, evidence-based signal for each CSM path. Measured results establish performance; task context only describes compatibility."}
Task: {_json(_task_description(problem))}
Task boundary: {_task_boundary()}
Evaluation protocol: {_json(problem.get("screening_protocol", {}))}
Screening score: mean CEC-recorded terminal error across complete screening runs; lower is better. A target-reached run contributes the configured target threshold, while a run that reaches the FE ceiling contributes its measured terminal error. `FEterm` records speed and is used to break equal terminal-error cases.{"" if refinement else " This 10-run score is an internal CSM screening measure; the final comparison uses 30 runs and pooled CEC ranks."}
Current best measured record: {_json(_current_best(active))}
Active algorithm descriptions and measurements:
{_json(active)}
Eliminated algorithm descriptions and reasons:
{_json(_compact_eliminated_records(eliminated_descriptions, refinement=refinement))}
Completed iteration history, newest first:
{_json(_compact_history(history))}

{guidance}

JSON schema:
{{
  "crossover": {{"direction": "...", "evidence": "...", "risk": "..."}},
  "mutation": {{"opportunity": "...", "evidence": "...", "risk": "..."}},
  "greedy": {{"target_hypothesis": "...", "evidence": "...", "risk": "..."}}
}}
""".strip()


def crossover_parent_prompt(
    problem: dict,
    primary_record: dict[str, Any],
    eligible_records: list[dict[str, Any]],
) -> str:
    refinement = int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS
    primary = _crossover_parent_summary(primary_record)
    alternatives = [
        _crossover_parent_summary(record)
        for record in eligible_records
        if record.get("name") != primary_record.get("name")
    ]
    return f"""
{"Select a complementary algorithm." if refinement else "Stage 1 | Crossover parent selection"}

Task: {_json(_task_description(problem))}
Task boundary: {_task_boundary()}
Fixed primary algorithm: {_json(primary)}
Eligible complementary algorithms: {_json(alternatives)}

{"Choose one eligible algorithm whose described mechanism complements the fixed primary for this task and offers a plausible improvement in solution quality. Use the supplied measured mean terminal error and variability as evidence. The primary is fixed. Do not design the fusion or write code." if refinement else "Choose one eligible algorithm whose described mechanism complements the fixed primary. Use the supplied measured mean terminal error and variability only as internal screening evidence; final CEC comparison is based on pooled terminal ranks. The primary is fixed. Do not design the fusion or write code."}

Return exactly one JSON object: `recommended_parent` must exactly match one eligible name; `selection_reason` must briefly cite the complementary mechanism and relevant evidence.
""".strip()


def crossover_strategy_prompt(
    problem: dict,
    diagnosis: dict,
    primary_record: dict[str, Any],
    complementary_record: dict[str, Any],
    selection_reason: str,
) -> str:
    refinement = int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS
    parents = [
        {
            **_crossover_parent_summary(record),
            **({"profile": {key: record.get("profile", {})[key] for key in sorted(PROFILE_FIELDS) if key in record.get("profile", {})},
                "performance": _compact_performance(record.get("performance"))} if refinement else {}),
            "source_code": record.get("code", ""),
        }
        for record in (primary_record, complementary_record)
    ]
    design = (
        "Design a task-specific fusion intended to lower terminal error. Use the supplied diagnostic findings and both selected parents' code, descriptions, and measurements to determine compatible components, their data, activation timing, coordination, and update order. Incorporate relevant avoidance lessons into the design. Do not force a component count or an algorithm family. Specify a self-contained, implementable strategy, including initialization, state, complete update rules, parameters, bounds, FE handling, fallback, and runtime risks. Describe the source-visible behavior itself, not just parent names or references to their code. Prioritize correctness, robustness, and solution quality; efficiency is secondary within the limits. Do not reselect parents or write code."
        if refinement else
        "Design one coherent fusion. Keep the primary as the backbone and transfer exactly one complementary behavior that is present in the supplied source. State the insertion point, required data, activation rule, budget handling, validity handling, fallback, and bounded runtime cost. Do not choose different parents, add an unrelated mechanism, or write code."
    )
    return f"""
{"Design a fusion of the selected algorithms." if refinement else "Stage 1 | Crossover strategy"}

Task: {_json(_task_description(problem))}
Task boundary: {_task_boundary()}
Evaluation limits: {_json(problem.get("screening_protocol", {}))}
Diagnosis signal: {_json(_crossover_diagnosis_context(diagnosis))}
Selected algorithms and source code: {_json(parents)}
Parent selection evidence: {_json(selection_reason)}

Fixed JSON contract: `source_algorithms.primary` must be exactly {_json(primary_record.get("name", ""))}; `source_algorithms.adapted` must be exactly [{_json(complementary_record.get("name", ""))}]. Do not swap these names and do not select any other algorithm.

{design}

Return exactly one JSON object. Use this structure:
{{
  "source_algorithms": {{"primary": "<fixed primary name>", "adapted": ["<selected complementary name>"], "selection_reason": "<supplied evidence>"}},
  "strategy_name": "<snake_case name>",
  "primary_backbone": "<{"primary-parent contributions and how they are adapted" if refinement else "primary search flow to preserve"}>",
  "transferred_component": "<{"source-visible behaviors and their coordination" if refinement else "one source-visible mechanism"}>",
  "integration": {{
    "data_used": "<{"state and data shared or kept separate between components" if refinement else "data required by the transfer"}>",
    "insertion_point": "<{"how components from both parents are connected in the complete flow" if refinement else "where the transfer enters the primary flow"}>",
    "activation_condition": "<{"when and why each selected component is activated" if refinement else "when the transfer is applied"}>"
  }},
  "execution_flow": ["<ordered algorithm steps>"],
  "parameters": {{"<parameter>": "<value or update rule>"}},
  "bounds_and_fe_handling": "<validity and remaining-budget behavior>",
  "fallback_rule": "<{"valid behavior when a selected component cannot run" if refinement else "safe behavior if transfer cannot run"}>",
  "runtime_risk": "<material cost and its control>"
}}
""".strip()


def mutation_strategy_prompt(
    problem: dict,
    diagnosis: dict,
    user_guidance: dict | None = None,
) -> str:
    refinement = int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS
    design = (
        "Design one complete, independent black-box optimizer for the supplied task that addresses the supplied diagnostic findings. Use the summarized observations, measurements, and avoidance lessons together with this task's properties. The bottleneck may involve exploration, exploitation, parameter control, execution order, branching, or another aspect supported by the evidence; it is not limited to examples. Propose an internally consistent design with a testable reason to lower terminal error; do not force an algorithm family or component count. It is not a parent fusion and must not simply copy the current best. Specify state, initialization, complete updates, parameters, FE and bounds handling, fallback, stopping, and runtime as a self-contained, implementable strategy. Explain how the design avoids the identified weaknesses. Prioritize correctness, robustness, and solution quality; efficiency is secondary within the limits. Respect relevant user guidance. Do not write code."
        if refinement else
        "Design one complete, independent black-box optimizer for the diagnosed opportunity. It is not a parent fusion and must not copy the current best. Use task properties only where relevant; do not force an algorithm family. Choose one evidence-grounded structural mechanism and specify only the state, initialization, ordered updates, parameters, budget and bounds handling, finite-arithmetic fallback, stopping behavior, and runtime control needed to implement it. Keep the design internally consistent. Do not add an inner optimizer, unbounded repair/restart, repeated full-population work for every candidate, or a second innovation. Respect relevant user guidance. Do not write code."
    )
    return f"""
{"Design an independent optimizer." if refinement else "Stage 1 | Mutation strategy"}

Task: {_json(_task_description(problem))}
Task boundary: {_task_boundary()}
Evaluation limits: {_json(problem.get("screening_protocol", {}))}
Diagnosis signal: {_json(_mutation_diagnosis_context(diagnosis))}
User guidance: {_json(user_guidance or {})}

{design}

{_black_box_runtime_contract(refinement=refinement)}

Return exactly one JSON object:
{{
  "innovation_name": "<snake_case name>",
  "diagnostic_basis": "<opportunity and evidence used>",
  "core_mechanism": "<{"mechanism and coordinated components addressing the bottleneck" if refinement else "one structural innovation"}>",
  "main_state": {{"<state variable>": "<meaning and initialization>"}},
  "operator_flow": ["<ordered steps, including necessary updates>"],
  "parameters": {{"<parameter>": "<value or update rule>"}},
  "bounds_and_fe_handling": "<validity and stopping behavior>",
  "fallback_rule": "<safe behavior when an operation is unavailable>",
  "runtime_contract": "<bounded work per iteration and any fixed update interval>"
}}
""".strip()


def generation_prompt(
    *,
    path: str,
    problem: dict,
    diagnosis: dict,
    strategy: dict | None,
    source_algorithms: list[dict],
) -> str:
    safe_problem = problem_description_for_prompt(problem)
    refinement = int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS
    if path == "greedy":
        guidance = diagnosis.get("greedy", {}) if isinstance(diagnosis, dict) else {}
        sources = [
            {
                "name": record.get("name", ""),
                "profile": ({key: record.get("profile", {})[key] for key in sorted(PROFILE_FIELDS)
                             if key in record.get("profile", {})} if refinement else _compact_profile(record.get("profile"))),
                "performance": _compact_performance(record.get("performance")),
                "source_code": record.get("code", ""),
            }
            for record in source_algorithms if isinstance(record, dict)
        ]
        implementation = (
            "Improve the supplied current-best algorithm for this task using its code, description, measurements, and the diagnostic advice. Check the advice against this exact implementation; if it does not apply, use the supplied evidence to identify a relevant improvement. Implement supported refinements and avoid the summarized weaknesses; do not invent evidence when it is missing. Preserve the algorithm's identity while correcting or strengthening the relevant mechanisms. Prioritize correctness, robustness, and lower terminal error; efficiency is secondary within the limits."
            if refinement else
            "Check whether the target maps to a concrete part of the supplied source. If it does, make one bounded refinement while preserving the algorithm's main search flow. If it does not, preserve the valid baseline behavior. Do not create a new architecture or add unrelated mechanisms."
        )
        assigned_design = f"""
Diagnosis target: {_json(guidance)}
Current-best algorithm and source: {_json(sources)}

{implementation}
""".strip()
    elif path == "crossover":
        implementation = (
            "Implement the assigned fusion strategy faithfully, including the selected behaviors, integration points, activation conditions, data and state updates, parameters, fallback, and avoidance lessons. Resolve implementation details consistently with the strategy; do not reselect parents or substitute an unrelated design. Prioritize correctness, robustness, and solution quality; efficiency is secondary within the limits."
            if refinement else
            "Implement this fusion as specified. Preserve the named primary backbone and the one named transfer. Do not reselect parents, diagnose again, redesign it, or add an extra mechanism."
        )
        assigned_design = f"""
Assigned design: {_json(strategy or {})}

{implementation}
""".strip()
    elif path == "mutation":
        implementation = (
            "Implement the assigned task-specific independent optimizer faithfully, including its mechanism, initialization, ordered updates, parameters, fallback, stopping behavior, and avoidance lessons. Resolve implementation details consistently with the strategy; do not turn it into a parent fusion or substitute an unrelated design. Prioritize correctness, robustness, and solution quality; efficiency is secondary within the limits."
            if refinement else
            "Implement this independent optimizer as specified. Do not turn it into a parent fusion, copy the current best, redesign it, or add mechanisms that are absent from the assigned design."
        )
        assigned_design = f"""
Assigned design: {_json(strategy or {})}

{implementation}
""".strip()
    else:
        raise ValueError(f"unknown candidate-generation path: {path}")

    return f"""
{f"Implement the {path} optimizer." if refinement else f"Stage 2 | {path.capitalize()} implementation"}

Task and evaluator interface:
{_json(safe_problem)}
Task boundary: {_task_boundary()}

{assigned_design}

Implementation contract:
{_black_box_runtime_contract(refinement=refinement)}
- Define exactly `def optimize(problem, seed):`.
- `problem.dimension`, `problem.max_evals`, and `problem.remaining` are scalar values. `problem.lower` and `problem.upper` are length-D NumPy arrays.
- Use scalar conditions for scalar values and explicit NumPy reductions for vector conditions. Seed stochastic behavior from `seed`.
- Use only NumPy, `math`, and `random`; do not use files, network access, subprocesses, dynamic execution, or external state.

Return exactly:
Algorithm name: <short snake_case identifier>
```python
<complete code defining optimize(problem, seed)>
```
""".strip()


def profile_prompt(name: str, code: str, problem: dict) -> str:
    return f"""
{"Describe the supplied algorithm." if int(problem.get("function_id", 0)) in REFINEMENT_TASK_IDS else "Create an algorithm description for CSM's description library."}

Task: {_json(_task_description(problem))}
Task boundary: {_task_boundary()}
Algorithm name: {name}
Source code:
```python
{code}
```

Describe only mechanisms and behavior supported by the source. Measured performance is stored separately. Treat task fit as an inference from the implementation and supplied task properties. Keep fields concise and non-redundant; do not invent performance, causes, or guarantees.

Return one JSON object using exactly these field types. Replace each placeholder with source-supported content; preserve the string versus array type for every field:
{_json({field: ["description"] if field in PROFILE_ARRAY_FIELDS else "description" for field in sorted(PROFILE_FIELDS)})}
""".strip()
