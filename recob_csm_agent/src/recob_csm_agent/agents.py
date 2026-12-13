from __future__ import annotations

import json
import re
from typing import Any

from .llm import LLMClient, LLMError, parse_json_object
from .optimizer import validate_candidate_source

RUNTIME_CONTRACT = (
    "Interface: suggest(problem, observations, seed) returns one candidate dictionary, not a score, batch or tuple. "
    "problem has task_id, description, search_space, objectives, protocol and candidate_pool. "
    "problem['search_space']['inputs'] is a dictionary mapping exact input names to specs. "
    "Numeric specs contain type, lower, upper and optionally step; categorical specs contain type='categorical' "
    "and allowed_values. Constraints are in search_space['constraints']. "
    "problem['objectives'] is a LIST of objects with name and direction ('maximize' or 'minimize'), not a dictionary. "
    "observations is a LIST of {'x': input_dict, 'y': objective_dict}; read y by the objective name. "
    "Ten finite initial observations are supplied, then one observation is appended per evaluation. "
    "candidate_pool contains 32 feasible, distinct, unobserved input dictionaries from global and local samples. "
    "Returning dict(candidate_pool[index]) preserves feasibility. You may also construct a custom point if it "
    "satisfies all bounds, steps, categories and coupled constraints. Return exactly the keys of search_space['inputs']. "
    "Only the harness evaluates the hidden oracle. No objective callable or extra observations are available. "
    "Use observations for adaptive statistics; any in-memory state is confined to one trial. "
    "Use the supplied seed for reproducible randomness. Optimize the task's stated objective directions; "
    "the lower-is-better screening score is a separate evaluation summary, not the raw objective direction. "
    "Use installed numerical libraries as needed within the evaluation time budget. "
    "Do not access files, networks, hidden oracle data or external processes, or bypass evaluation."
)

CODE_CONTRACT = (
    "The executable source must be complete Python, without Markdown fences. "
    "Define exactly one suggest(problem, observations, seed); helper functions are allowed. "
    "Ordinary Python helpers, classes, constants, default parameters, decorators and type annotations are allowed. "
    "Check every variable is defined on every reachable branch. Encode categories before numerical operations; "
    "keep matrix/vector dimensions consistent, handle constant outputs, zero scales, singular systems and nonfinite "
    "intermediate values without silently replacing the intended mechanism. Use only real APIs of the imported modules. "
    "For a numerical failure, use a justified stable computation or a feasible pool fallback. "
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


# Task context accompanies every independent request; measured results remain authoritative.
TASK_FOCUS = {
    "agnp_reaction_rate": "Maximize silver-nanoparticle reaction rate. Design suggestions over the five reagent flow rates and their coupled ratio constraints. Analyze interactions between feed rates using measured evidence; do not substitute particle size, shape, or speed of computation for reaction rate.",
    "opv_degradation": "Minimize the OPV degradation response. Jointly choose the second-component material category and four mass fractions on the sum-to-one composition domain. Consider category-dependent composition effects and boundary/interior behavior when supported by observations. Do not optimize photovoltaic efficiency or assume a composition is superior without evidence.",
    "mobile_hydrogen": "Maximize hydrogen evolution in micromoles. Jointly choose the solid amount and nine liquid amounts on their allowed grids, respecting the five-millilitre total non-water-liquid limit and the derived water balance. Use evidence about ingredient interactions and useful zero/nonzero amounts; do not optimize oxygen output or robot motion.",
    "n_benzylation_impurity": "Minimize impurity percentage in continuous-flow N-benzylation. Jointly optimize amine flow rate, benzyl-bromide/amine ratio, solvent/amine ratio, and reactor temperature within the supplied domain. Investigate observed interactions, scale sensitivity, and promising regions without assuming hotter, slower, or more reagent is always better. Yield and throughput are not supplied optimization objectives.",
    "p3ht_cnt_conductivity": "Maximize electrical conductivity in S/cm. Optimize the P3HT fraction and the four carbon-nanotube fractions jointly under their individual bounds and total-composition constraint. Use measured composition interactions and possible boundary behavior; do not assume increasing any one nanotube fraction always improves conductivity or invent a physical mechanism as fact.",
}


def _task_context(task: dict[str, Any]) -> str:
    focus = TASK_FOCUS.get(task.get("task_id"), "Optimize the explicitly supplied objective names and directions within the supplied feasible domain.")
    scoring = ("Screening minimizes the mean over three fixed trials of the final best raw objective for a "
               "minimize task, or its negative for a maximize task. Improvements must concern this objective, "
               "not source-code style or execution speed.")
    return (_dump(task) + "\nTask-specific optimization goal:\n" + focus + "\nMeasured selection criterion:\n" + scoring
            + "\nGround every proposed mechanism in these variables, constraints, objectives and the supplied measured records. "
              "State why the proposed change could improve this task's measured objective; label uncertain explanations as hypotheses. "
              "Correct executable code and faithful implementation are necessary for evaluation; generic code quality, novelty, or computational speed is not the optimization objective. "
              "Choose any suitable mechanism rather than mechanically following example methods. "
              "Respect the existing evaluation budget; do not change the objectives or claim unmeasured gains.")


def _has_content(value: Any) -> bool:
    return bool(value.strip()) if isinstance(value, str) else isinstance(value, (dict, list)) and bool(value)


def route_diagnosis(diagnosis: dict[str, Any], path: str) -> dict[str, Any]:
    """Pass shared measured experience and route guidance as explicit JSON."""
    return {
        "reusable_experience": diagnosis.get("reusable_experience", ""),
        "route_guidance": diagnosis["diagnostic_guidance"][path],
    }


class ImplementationError(ValueError):
    def __init__(self, message: str, source: str):
        super().__init__(message)
        self.source = source


class DiagnosisAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, task: dict[str, Any], records: list[dict[str, Any]], retired: list[dict[str, Any]], history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        system = (
            "Analyze the supplied optimization task, "
            "active optimizer descriptions, measured screening records, and retired optimizer evidence. "
            "Separate measured facts, hypotheses, and actionable recommendations. Return one JSON object."
        )
        user = (
            "Task and feasible-domain description:\n" + _task_context(task)
            + "\nRuntime contract:\n" + RUNTIME_CONTRACT
            + "\nActive optimizer profiles and measured screening results:\n" + _dump(records)
            + "\nRetired optimizer profiles, measured screening results, and replacement reasons:\n" + _dump(retired)
            + "\nRecent measured search history:\n" + _dump(history or [])
            + "\nReturn reusable_experience (a concise string) and diagnostic_guidance containing "
            + "greedy, crossover, and mutation objects. Each "
            + "object must connect its advice to the actual task objective, variable structure and feasible domain, "
            + "and explain a testable reason for improvement rather than generic quality advice. "
            + "Each object must contain measured_evidence, bottlenecks, recommendations, risks, and validation_plan. "
            + "Screening score is minimized; compare matching trial records and distinguish consistent gains from "
            + "isolated outcomes. For greedy, identify the lowest-score active optimizer by name and recommend "
            + "concrete improvements using its description and measured record. Make the advice directly useful "
            + "for improving that optimizer, while distinguishing transferable lessons from implementation-specific hypotheses. For crossover, explain "
            + "how complementary parents and their components could cooperate, for example how to "
            + "coordinate exploration and exploitation when relevant. Examples are not a required template. "
            + "For mutation, identify evidence-supported task-specific bottlenecks and recommend promising "
            + "directions for new mechanisms or flows, considering components, "
            + "parameters, constraints, and failure branches. Do not choose parents, design a final strategy, write "
            + "code, or claim causation from a small screening set. All route fields must be concise strings. "
            + "For each route, use relevant active and retired evidence to explain useful experience and pitfalls "
            + "to avoid. If evidence is insufficient, state what is unknown and label proposed explanations as hypotheses; "
            + "do not invent a bottleneck or failure lesson. Explain lessons from displaced optimizers "
            + "without assuming every component of a weak "
            + "optimizer is itself weak. Recommend changes expected to improve the stated task objectives; implementation correctness and evaluation-budget compliance must support that goal. "
            + "If no numeric target is supplied, optimize the supplied objective directions; never invent a target."
        )
        result = parse_json_object(self.llm.complete("diagnosis", system, user))
        if not isinstance(result.get("reusable_experience"), str) or not result["reusable_experience"].strip():
            raise ValueError("DiagnosisAgent returned invalid reusable_experience.")
        guidance = result.get("diagnostic_guidance")
        required = {"crossover", "greedy", "mutation"}
        if not isinstance(guidance, dict):
            raise ValueError("DiagnosisAgent omitted diagnostic_guidance.")
        for path in required:
            if not isinstance(guidance.get(path), dict) or not all(
                isinstance(guidance[path].get(field), str) and guidance[path][field].strip()
                for field in ("measured_evidence", "bottlenecks", "recommendations", "risks", "validation_plan")
            ):
                raise ValueError(f"DiagnosisAgent returned invalid {path} guidance.")
        fields = ("measured_evidence", "bottlenecks", "recommendations", "risks", "validation_plan")
        return {"reusable_experience": result["reusable_experience"],
                "diagnostic_guidance": {path: {field: guidance[path][field] for field in fields}
                                        for path in ("greedy", "crossover", "mutation")}}


class ParentSelectionAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def select(self, task: dict[str, Any], library: list[dict[str, Any]], diagnosis: dict[str, Any], primary: str) -> tuple[str, str, str]:
        allowed = [item["name"] for item in library]
        result = parse_json_object(self.llm.complete(
            "crossover_parent_selection",
            "Select one complementary optimizer for the fixed primary whose actual mechanisms can usefully combine for this task. Justify the choice from the supplied evidence. Return JSON only.",
            "Task:\n" + _task_context(task) + "\nEligible optimizer library:\n" + _dump(library)
            + "\nFixed primary:\n" + primary + "\nCrossover diagnosis:\n" + _dump(diagnosis)
            + "\nReturn {\"primary\": exact eligible name, \"complementary\": another exact eligible name, "
              "\"reason\": concise evidence-based reason}.",
        ))
        selected_primary, complementary, reason = result.get("primary"), result.get("complementary"), result.get("reason")
        if (
            selected_primary != primary or primary not in allowed or complementary not in allowed or primary == complementary
            or not isinstance(reason, str) or not reason.strip()
        ):
            raise ValueError("ParentSelectionAgent selected invalid parents or omitted its reason.")
        return primary, complementary, reason


class CrossoverStrategyAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def design(self, task: dict[str, Any], diagnosis: dict[str, Any], primary: dict[str, Any], complementary: dict[str, Any], reason: str) -> dict[str, Any]:
        result = parse_json_object(self.llm.complete(
            "crossover_strategy",
            "Design a task-specific algorithm that integrates the two selected optimizers' useful mechanisms. Do not write code. Return JSON only.",
            "Task:\n" + _task_context(task) + "\nDiagnosis:\n" + _dump(diagnosis)
            + "\nRuntime contract:\n" + RUNTIME_CONTRACT
            + "\nPrimary optimizer:\n" + _dump(primary)
            + "\nComplementary optimizer:\n" + _dump(complementary)
            + "\nParent selection reason:\n" + reason
            + "\nReturn keys: mechanism, component_roles, integration_steps, expected_effect, failure_fallback, "
            + "validation_checks. Use clear strings, lists, or objects as appropriate. Explain how the parents' "
            + "actual components cooperate. A task-justified adaptive mixture, shared representation, or "
            + "deeper component fusion may be appropriate; do not mandate a particular integration style. "
            + "Use the supplied diagnosis and measured weaknesses. Specify objective handling, variable encoding, "
            + "computable statistics, component triggers and a complete decision sequence for one suggestion. "
            + "Use available libraries and observed data; no oracle gradients or extra oracle evaluations are supplied. "
            + "Explain how constraints, duplicates, constant observed values, and no-improvement cases are handled. Keep the plan "
            + "compatible with one bounded suggestion per ask-evaluate-tell step. Explain why this integration could improve the stated task objectives relative to its parents, with computable rules and correct implementation within the evaluation budget.",
        ))
        for field in ("mechanism", "component_roles", "integration_steps", "expected_effect", "failure_fallback", "validation_checks"):
            if not _has_content(result.get(field)):
                raise ValueError(f"CrossoverStrategyAgent returned empty or invalid {field}.")
        return result


class MutationStrategyAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def design(self, task: dict[str, Any], diagnosis: dict[str, Any], library: list[dict[str, Any]]) -> dict[str, Any]:
        result = parse_json_object(self.llm.complete(
            "mutation_strategy",
            "Design one task-specific algorithm with a new mechanism that addresses a diagnosed bottleneck. Do not write code. Return JSON only.",
            "Task:\n" + _task_context(task) + "\nMutation diagnosis:\n" + _dump(diagnosis)
            + "\nRuntime contract:\n" + RUNTIME_CONTRACT
            + "\nActive library summary:\n" + _dump(library)
            + "\nReturn keys: bottleneck, mechanism, state_or_statistics (a JSON object), update_rule, expected_effect, "
            + "failure_fallback, validation_checks. Address a supported weakness in the supplied library or retired "
            + "evidence; if its cause is uncertain, state the hypothesis and how screening could test it. "
            + "Design a useful mechanism rather than simply copying an active optimizer. "
            + "Consider any supported bottleneck, including but not limited to exploration, exploitation, parameters, "
            + "control flow, or constraint handling. Ground the design in this task's actual inputs, objectives and "
            + "runtime budget. Use strings, lists, or objects as appropriate; state_or_statistics may be "
            + "an empty object if no additional state is needed. Specify how the needed statistics are computed, "
            + "how input categories and each objective direction are handled, and how a single feasible suggestion "
            + "is chosen. Any state must initialize from the supplied observations within each trial; "
            + "do not require extra oracle calls or unavailable packages. Novelty alone is not a reason to add complexity."
            + " Use only finite numeric values; represent an unknown or uninitialized value as null."
            + " Explain why the proposed mechanism could improve the stated task objectives relative to the measured library; keep its implementation correct and within the evaluation budget."
        ))
        for field in ("bottleneck", "mechanism", "update_rule", "expected_effect", "failure_fallback", "validation_checks"):
            if not _has_content(result.get(field)):
                raise ValueError(f"MutationStrategyAgent omitted {field}.")
        state = result.get("state_or_statistics")
        if not isinstance(state, dict):
            raise ValueError("MutationStrategyAgent omitted structured state_or_statistics.")
        return result


class _CodeAgent:
    role = "code_generation"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def _generate(
        self,
        task: dict[str, Any],
        diagnosis: dict[str, Any],
        strategy: dict[str, Any],
        parents: list[dict[str, Any]],
        path: str,
        error_feedback: str = "",
    ) -> tuple[str, str]:
        assignment = {
            "crossover": "Implement the supplied integration strategy using both selected optimizers' actual mechanisms.",
            "mutation": "Implement the supplied new mechanism for this task and its diagnosed bottleneck.",
            "greedy": "Improve the supplied current best optimizer's code using its description, measured evidence and recommendations; preserve useful behavior and adapt advice to the actual code.",
        }[path]
        system = (
            assignment + " Generate one optimizer proposal policy to improve the explicitly stated task objectives. "
            "Implement the supplied mechanism faithfully and correctly within the evaluation budget. "
            "Return JSON with name and code. The code must define suggest(problem, observations, seed) "
            "and return one candidate dictionary."
        )
        contract = RUNTIME_CONTRACT + "\n" + CODE_CONTRACT
        user = (
            "Task:\n" + _task_context(task)
            + "\nMeasured experience and route diagnosis:\n" + _dump(route_diagnosis(diagnosis, path))
            + ("\nIntegration or mutation strategy:\n" + _dump(strategy) if path != "greedy" else "")
            + ("\nSource optimizers:\n" + _dump(parents) if parents else "")
            + "\nRuntime contract:\n" + contract
            + ("\nImplementation repair evidence (failure and failed source when available):\n" + error_feedback if error_feedback else "")
            + ("\nAddress the recorded failure without changing the supplied strategy or discarding useful mechanisms. "
               "A request/JSON failure is not evidence of an algorithm defect. A timeout means the evaluation "
               "budget was exceeded; it does not by itself identify a logic error. "
               if error_feedback else "")
            + "\nCheck the actual input schema, all reachable branches and numerical edge cases before returning. "
            + "Trace one suggestion using the supplied task's input names and objective directions. "
            + "Check array shapes from observation encoding through prediction and candidate selection; "
            + "ensure every branch returns a feasible dictionary with exactly the required input keys. "
            + "Keep the implementation focused and complete within the output limit. "
            + "Do not invent performance measurements or claim superiority before screening."
            + "\nReturn JSON: {\"name\": short name, \"code\": complete Python source}. "
            + "Encode the complete source as one JSON string with escaped newlines; no extra output."
        )
        result = parse_json_object(self.llm.complete(self.role, system, user))
        raw_name, source = result.get("name"), result.get("code")
        if not isinstance(raw_name, str) or not raw_name.strip() or not isinstance(source, str):
            raise LLMError(f"{self.role} requires nonempty name and code strings.")
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_-")[:48]
        if not name:
            raise LLMError(f"{self.role} requires a name containing letters, digits, underscores or hyphens.")
        valid, reason = validate_candidate_source(source)
        if not valid:
            raise ImplementationError(f"{self.role} produced invalid code: {reason}", source)
        return name, source


class CrossoverCodeAgent(_CodeAgent):
    role = "crossover_code"

    def generate(
        self,
        task: dict[str, Any],
        diagnosis: dict[str, Any],
        strategy: dict[str, Any],
        primary: dict[str, Any],
        complementary: dict[str, Any],
        error_feedback: str = "",
    ) -> tuple[str, str]:
        return self._generate(
            task, diagnosis, strategy, [primary, complementary], "crossover", error_feedback
        )


class MutationCodeAgent(_CodeAgent):
    role = "mutation_code"

    def generate(
        self,
        task: dict[str, Any],
        diagnosis: dict[str, Any],
        strategy: dict[str, Any],
        error_feedback: str = "",
    ) -> tuple[str, str]:
        return self._generate(task, diagnosis, strategy, [], "mutation", error_feedback)


class GreedyAgent(_CodeAgent):
    role = "greedy_code"

    def improve(
        self,
        task: dict[str, Any],
        diagnosis: dict[str, Any],
        best: dict[str, Any],
        error_feedback: str = "",
    ) -> tuple[str, str]:
        return self._generate(task, diagnosis, {}, [best], "greedy", error_feedback)


class ProfileAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def describe(self, task: dict[str, Any], name: str, source: str) -> dict[str, Any]:
        profile = parse_json_object(self.llm.complete(
            "profile",
            "Describe the actual algorithm in the supplied source for this optimization task. "
            "Identify its mechanisms, relevant limitations and opportunities for combination from the code. "
            "Do not infer measured performance, causal claims or implementation details absent from the source.",
            f"Name: {name}\nTask:\n" + _dump(task)
            + "\nRuntime contract:\n" + RUNTIME_CONTRACT
            + "\nPython source:\n" + source
            + "\nReturn JSON keys: algorithm_type, core_idea, mechanisms, risks, combination_potential. "
            + "risks and combination_potential may be empty lists when no supported concern or opportunity exists."
            + " Every claim about code must be supported by the source.",
        ))
        required = ("algorithm_type", "core_idea", "mechanisms", "risks", "combination_potential")
        if (not all(_has_content(profile.get(key)) for key in ("algorithm_type", "core_idea", "mechanisms"))
            or any(not isinstance(profile.get(key), (str, list, dict)) for key in required)):
            raise LLMError("ProfileAgent omitted required profile fields.")
        return {key: profile[key] for key in required}
