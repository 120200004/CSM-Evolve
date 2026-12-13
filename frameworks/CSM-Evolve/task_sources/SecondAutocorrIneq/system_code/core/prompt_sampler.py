import json
import logging
import math
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

_SEQ_HELPER_CODE = '''
# ===== Sequence autocorrelation helpers =====
import numpy as np
from scipy.signal import fftconvolve

def compute_c2(sequence):
    """C2 from the original evaluator's zero-boundary linear integral."""
    x = np.asarray(sequence, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or np.any(x < -1e-6):
        return 0.0
    g = fftconvolve(np.maximum(x, 0.0), np.maximum(x, 0.0), mode="full")
    norm_1 = float(np.abs(g).sum() / (g.size + 1))
    norm_inf = float(np.abs(g).max())
    denominator = norm_1 * norm_inf
    if denominator < 1e-12:
        return 0.0
    integral = (g[0]**2 + g[-1]**2 +
                np.sum(g[:-1]**2 + g[:-1]*g[1:] + g[1:]**2)) / (3.0 * (g.size + 1))
    return float(integral / denominator)

def is_valid_sequence(sequence):
    """Validate that a sequence is nonnegative, nonempty, and finite."""
    if not isinstance(sequence, list):
        return False
    if len(sequence) < 2:
        return False
    for x in sequence:
        if not isinstance(x, (int, float)) or np.isnan(x) or np.isinf(x) or x < 0:
            return False
    return sum(sequence) >= 1e-12
# ===== End of sequence autocorrelation helpers =====
'''

class PromptSampler:
    def __init__(self, algorithm_library,
                 library_manager=None, user_mutation_guide=None):
        self.algorithm_library = algorithm_library
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.csm_evolve_ref = None
        self.library_manager = library_manager
        self.user_mutation_guide = user_mutation_guide or {}
        self.algorithm_scorer = None
        self.selected_crossover_parents = []

    def set_algorithm_scorer(self, scorer):
        self.algorithm_scorer = scorer

    def set_csm_evolve_reference(self, csm_evolve_instance):
        self.csm_evolve_ref = csm_evolve_instance
        logger.info("CSM-Evolve references have been set.")


    def _select_algorithms_with_probability_model(self, diagnosis: Dict) -> Tuple[str, List[str]]:
        """Select one base by the existing C2 probability rule, then one partner."""
        names = [name for name in self.algorithm_library.get_algorithm_names()
                 if self.algorithm_library.algorithm_exists(name)]
        if len(names) < 2:
            raise ValueError("Crossover requires two distinct library algorithms")
        self._force_sync_performance_records()
        base = ""
        if self.algorithm_scorer:
            probabilities = self.algorithm_scorer.score_algorithms()
            base = self.algorithm_scorer.select_algorithm_by_probability(probabilities)
        if base not in names:
            base = max(names, key=lambda name: self._get_algorithm_accurate_score(name) or 0.0)
        partners = self._get_crossover_adapted_algorithms(base, diagnosis)
        if len(partners) != 1:
            raise ValueError("No evidence-based complementary parent was selected")
        return base, partners

    def _get_crossover_adapted_algorithms(self, base_algorithm: str, diagnosis: Dict) -> List[str]:
        available = [name for name in self.algorithm_library.get_algorithm_names()
                     if name != base_algorithm and self.algorithm_library.algorithm_exists(name)]
        data = {name: {"measured_c2": self._get_algorithm_accurate_score(name),
                        "profile": self._profile_summary(self.algorithm_profiles.get(name, {}))} for name in available}
        prompt = f"""Choose exactly one complementary parent for SecondAutocorrIneq.
    The objective is to maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity).
    The base parent is already selected:
    {self._get_algorithm_complete_info(base_algorithm)}

    Available partner profiles and measured C2 (null means unavailable, never a measured zero):
    {json.dumps(data, ensure_ascii=False, indent=2)}

    Diagnostic evidence and fusion guidance:
    {json.dumps(diagnosis, ensure_ascii=False, indent=2)}

    Choose a partner whose actual components can cooperate with the base to improve C2.
    Explain component compatibility, relevant failure lessons, and why the fusion is plausible.
    These are design hypotheses, not measured outcomes. Use an exact available name.
    Return only JSON: {{"adapted_algorithms": ["one exact partner name"], "selection_reason": "task-specific rationale"}}.
    """
        try:
            from utils.c2_utils import ResponseParser
            response = self._get_phase_client_unified("1_selection").generate_code(prompt, stream=False)
            result = ResponseParser.extract_json_from_response_three_phase(response or "")
            selected = result.get("adapted_algorithms", []) if isinstance(result, dict) else []
            if isinstance(selected, list) and len(selected) == 1 and selected[0] in available:
                return selected
            logger.warning("Partner selection was incomplete; crossover design will be skipped")
        except Exception as exc:
            logger.warning("Partner selection failed; crossover design will be skipped: %s", exc)
        return []

    def _force_sync_performance_records(self):
        """The library manager owns measured records; the scorer mirrors them."""
        if self.library_manager and self.algorithm_scorer:
            names = set(self.algorithm_library.get_algorithm_names())
            self.algorithm_scorer.performance_records = {
                name: score for name, score in self.library_manager.performance_records.items()
                if name in names and self._is_valid_score(score)
            }

    def _is_valid_score(self, score: float) -> bool:
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0.0 < score <= 1.0)

    def _get_phase_client_unified(self, phase_name: str):
        if self.csm_evolve_ref is None:
            raise RuntimeError("A phase-specific client is required for partner selection")
        return self.csm_evolve_ref._get_phase_client(
            phase_name, generation=self.csm_evolve_ref._current_generation, attempt=0)

    # ========== Phase 0: Problem diagnosis ==========
    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        current_best_score = performance_indicators.get('current_best_score', 'Unknown')
        target_c2 = getattr(self.library_manager, 'target_value', 0.962)
        prompt = f"""
    Analyze the recorded SecondAutocorrIneq algorithms and propose concrete ways to obtain a larger valid C2.

    Task: construct a nonnegative step function f on [-1/4, 1/4].
    Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity).
    Current best C2: {current_best_score}; reference target: {target_c2}.
    Aim to approach or surpass the reference through a better valid algorithm.
    Correctness, achieved C2, and algorithm quality take priority; runtime remains a practical constraint.

    Recorded evolution statistics:
    {json.dumps(history_stats, ensure_ascii=False)}

    Retained algorithm descriptions and measured C2:
    {self._get_all_algorithms_complete_data()['analysis']}

    Eliminated descriptions, measured C2, and reasons:
    {self._get_elimination_algorithms_complete_data()['analysis']}

    Compare the descriptions with measured performance. Separate observations from proposed explanations.
    Missing scores, convergence curves, or sensitivity studies are unavailable, not evidence of failure.
    Do not infer performance from method names or change the evaluator's scoring convention.

    Give distinct, actionable recommendations:
    - Greedy: identify limitations of the current best library algorithm and changes likely to raise its C2.
      Use successful experience and evidenced eliminated-algorithm weaknesses to explain what to preserve or avoid.
    - Crossover: identify complementary ideas or components, compatible representations and interfaces,
      and when and how they could cooperate. Explain plausible improvement and recorded pitfalls.
    - Mutation: identify actual bottlenecks and propose task-feasible redesigns or replacements.
      Exploration, refinement, parameters, representations, and execution flow are examples, not a fixed checklist.
      Choose the mechanism supported by the records; avoid novelty without a useful purpose.

    Return only this JSON object. Keep recommendations concrete and avoid repeating them across fields.
    {{
        "performance_insights": {{
            "top_performers_analysis": "Measured strengths and relevant algorithm names",
            "underperformers_analysis": "Measured weaknesses and clearly labeled possible causes",
            "algorithm_type_performance": "Comparison supported by recorded C2"
        }},
        "technical_effectiveness": {{
            "effective_strategies": ["Recorded implementation component associated with a measured result"],
            "adaptive_mechanisms": "Evidence for adaptation, or unavailable"
        }},
        "parameter_patterns": {{
            "effective_ranges": "Recorded values and justified recommendations, or unavailable",
            "adaptive_parameters": "Evidence for adjustment, or fixed settings may suffice"
        }},
        "experience_patterns": {{
            "success_patterns": ["Observed successful mechanism and evidence"],
            "failure_patterns": ["Recorded weakness, its evidence, and how to avoid it"]
        }},
        "design_guidance": {{
            "greedy_directions": ["Best-algorithm limitation, direct improvement, and pitfall to avoid"],
            "crossover_directions": ["Complementary components, cooperation, and pitfall to avoid"],
            "mutation_opportunities": ["Evidenced bottleneck, feasible redesign, and pitfall to avoid"]
        }}
    }}
    """
        return prompt

    # ========== Phase 1: Crossover strategy ==========
    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        base, partners = self._select_algorithms_with_probability_model(phase0_diagnosis)
        self.selected_crossover_parents = [base, *partners]
        info = self._get_selected_algorithms_complete_info(base, partners)
        schema = {
            "strategy_name": "A specific name for this two-parent fusion",
            "parent_algorithms": self.selected_crossover_parents,
            "architecture": {
                "main_framework": "Roles of the two parent procedures and their retained components",
                "integration_method": "Exact component interfaces, state/representation conversion, and cooperation",
                "execution_flow": "Ordered implementable steps, activation conditions, budgets, and incumbent preservation"
            },
            "techniques": {
                "initialization": "Concrete initialization and valid parameter bounds",
                "optimization": "How selected exploration/refinement components interact to raise C2",
                "post_processing": "Task-relevant refinement when justified; otherwise state none",
                "adaptive_mechanism": "Trigger and update rules when justified; otherwise state none"
            },
            "experience_application": {
                "applied_success_patterns": "Relevant measured experience and its specific use",
                "avoided_failures": "Relevant eliminated-library weaknesses and how the design avoids them",
                "diversity_maintenance": "Any justified diversity mechanism and its role",
                "exploration_exploitation_balance": "When each component runs and how results are passed"
            },
            "design_reference": {
                "followed_directions": "Which diagnostic suggestions apply, and which need adaptation",
                "performance_basis": "Measured parent results, with proposed improvement explicitly unverified",
                "technical_basis": "Why the two actual implementations can cooperate on this task"
            }
        }
        return f"""Design a practical two-parent fusion algorithm for SecondAutocorrIneq.
    Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity) for a nonnegative step function on [-1/4, 1/4].
    The reference is {getattr(self.library_manager, 'target_value', 0.962)}; seek a higher verified value, approaching or surpassing it.

    Two parent implementations and descriptions (preserve these exact names):
    {info}

    Diagnostic evidence, suggestions, and eliminated-algorithm lessons:
    {json.dumps(phase0_diagnosis, ensure_ascii=False, indent=2)}

    Design how the two parents' ideas and components fit together, rather than simply concatenating them.
    Specify representations, compatible component interfaces, exploration/refinement timing, acceptance rules,
    and preservation of the best valid sequence. Use only components relevant to these implementations;
    do not add every example mechanism mechanically. Adapt suggestions to the actual parent code.
    Prioritize correctness, achieved C2, and algorithm quality; efficiency is secondary within the 600-second evaluation limit.
    The solver must be self-contained and provide construct_function() returning a finite nonnegative nonzero list of at least two floats.
    Return only this JSON strategy, filling each applicable field with concrete implementable details:
    {json.dumps(schema, ensure_ascii=False, indent=2)}
    """

    # ========== Phase 1: Mutation strategy ==========
    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        schema = {
            "innovation_name": "Task-specific algorithm name",
            "problem_focus": {
                "targeted_bottlenecks": "Evidence-backed bottleneck(s), not a fixed example checklist",
                "technical_breakthroughs": "Concrete new design addressing the bottleneck; improvement remains a hypothesis",
                "performance_targets": "Raise verified C2 toward or beyond the reference"
            },
            "core_innovations": {
                "novel_initialization": "Initialization appropriate to the representation",
                "novel_optimization": "Search structure and candidate/acceptance operations",
                "advanced_adaptation": "Any justified control mechanism, or none",
                "theoretical_basis": "Task-grounded rationale; distinguish explanation from empirical proof"
            },
            "parameter_system": {
                "robust_design": "Actual representation, bounds, and numerically safe objective evaluation",
                "intelligent_adaptation": "Concrete update rules if needed, or none",
                "convergence_innovation": "Budget/termination rule preserving the best valid sequence"
            },
            "execution_flow": "Ordered complete algorithm from initialization through returned best sequence",
            "design_reference": {
                "followed_opportunities": "Specific diagnosed opportunities addressed by the new design",
                "avoided_failures": "Which recorded weaknesses are avoided and how"
            }
        }
        return f"""Design an implementable algorithm for SecondAutocorrIneq from the diagnosed bottlenecks.
    Maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity) for a nonnegative step function on [-1/4, 1/4].
    The reference is {getattr(self.library_manager, 'target_value', 0.962)}; seek a higher verified value toward or beyond it.

    Recorded diagnostic evidence and recommendations:
    {json.dumps(phase0_diagnosis, ensure_ascii=False, indent=2)}

    {self._get_user_innovation_focus()}

    Identify the bottleneck that matters in this evidence, then design a task-feasible mechanism or structure to address it.
    Exploration, local refinement, parameters, representations, execution flow, and branch logic are examples,
    not exhaustive categories or compulsory ingredients. A parameter-centered fix is appropriate if that is the actual bottleneck.
    Design a complete solver that addresses the evidenced bottleneck.
    Reuse relevant ideas where useful, but do not force novelty or needless complexity.
    Explain how the proposed choices should improve C2 and how recorded failure lessons affect the design.
    Prioritize validity, achieved C2, and algorithm quality; efficiency is secondary within the 600-second evaluation limit.
    The solver must be self-contained and provide construct_function() returning a finite nonnegative nonzero list of at least two floats.
    Return only the following JSON strategy, with concrete implementation details and no invented measured improvements:
    {json.dumps(schema, ensure_ascii=False, indent=2)}
    """

    # ========== Phase 2: Code generation ==========
    def phase2_code_generation(self, phase1_strategy: Dict, target_line: str,
                               phase0_diagnosis: Optional[Dict[str, Any]] = None) -> str:
        if target_line == "crossover":
            crossover_strategy = phase1_strategy.get('crossover_strategy', {})
            return self._build_crossover_prompt(crossover_strategy)
        elif target_line == "mutation":
            mutation_strategy = phase1_strategy.get('mutation_strategy', {})
            return self._build_mutation_prompt(mutation_strategy)
        elif target_line == "greedy":
            best_library_algo_info = self._get_best_library_algorithm_info()
            return self._build_greedy_prompt(best_library_algo_info, phase0_diagnosis)
        else:
            raise ValueError(f"Unknown evolution-line type: {target_line}")

    # ========== Three Phase 2 code-generation prompt builders ==========
    def _build_crossover_prompt(self, crossover_strategy: Dict) -> str:
        parents = crossover_strategy.get('parent_algorithms', [])
        if (not isinstance(parents, list) or len(parents) != 2 or len(set(parents)) != 2
                or parents != self.selected_crossover_parents):
            raise ValueError("Crossover strategy must preserve the two selected parents")
        info = self._get_selected_algorithms_complete_info(parents[0], parents[1:])
        return self._build_code_prompt("Crossover", f"""Implement this two-parent fusion strategy faithfully.
    The parent code and complete descriptions are implementation references:
    {info}

    Complete design strategy, including avoided failures and execution flow:
    {json.dumps(crossover_strategy, ensure_ascii=False, indent=2)}

    Make the components cooperate as designed. Preserve the objective and valid incumbent during conversion or refinement.
    """)

    def _build_code_prompt(self, line: str, design: str) -> str:
        return f"""Implement a complete Python solver for SecondAutocorrIneq.
    Objective: maximize C2 = ||f*f||2^2 / (||f*f||1 * ||f*f||infinity).
    The returned list represents nonnegative step heights on [-1/4, 1/4]; length is chosen by the algorithm.
    Reference C2: {getattr(self.library_manager, 'target_value', 0.962)}. Seek better achieved C2 toward or beyond it.

    {design}

    Implementation requirements:
    - Performance quality and correctness come first. Efficiency is secondary within the evaluator's 600-second limit.
    - Implement the supplied strategy as closely as feasible. If a numerical or validity issue requires a small correction,
      state it in the algorithm description and preserve the design intent; do not silently substitute an unrelated method.
    - Provide construct_function() with no required arguments, returning a list of finite nonnegative floats,
      length at least two, and positive total mass. Include every import and helper; use no external run files or network.
    - Score candidates with the original C2 convention below. Keep the best valid candidate;
      never replace it merely because a refinement routine reports success or stops early.
    - Validate the final list. Avoid undefined names, shape mismatches, invalid bounds, zero denominators, and nonfinite values.
    - Copy the task helpers once as needed; no duplicate definitions, placeholders, TODOs, or pseudocode.

    Original objective and validity helpers:
    {_SEQ_HELPER_CODE}

    Return only this complete format:
    === {line}-line algorithm ===
    Algorithm name: [specific camel-case name]
    Algorithm description: [actual implementation and any necessary strategy correction]
    # EVOLVE-BLOCK-START
    [all imports, helpers, and complete construct_function() implementation]
    # EVOLVE-BLOCK-END
    """

    def _build_mutation_prompt(self, mutation_strategy: Dict) -> str:
        return self._build_code_prompt("Mutation", f"""Implement the following complete algorithm design for this task.
    Use its diagnosed bottlenecks, execution flow, parameter choices, and failure-avoidance lessons.
    Follow the supplied strategy and its task-specific design choices.
    {json.dumps(mutation_strategy, ensure_ascii=False, indent=2)}
    """)

    def _build_greedy_prompt(self, best_library_algo_info: str,
                             phase0_diagnosis: Optional[Dict[str, Any]] = None) -> str:
        return self._build_code_prompt("Greedy", f"""Improve the current best library algorithm directly from the diagnostic experience.
    Preserve useful behavior and make justified, coordinated changes to raise its achieved C2.

    Current best algorithm, complete description, measured score, and code:
    {best_library_algo_info}

    Complete diagnostic experience, including greedy directions, successes, and eliminated-algorithm weaknesses to avoid:
    {json.dumps(phase0_diagnosis or {}, ensure_ascii=False, indent=2)}

    Use relevant recommendations flexibly; do not impose a fixed number or type of modifications.
    """)

    # ========== Helper methods ==========
    def _get_user_innovation_focus(self) -> str:
        if not self.user_mutation_guide or not self.user_mutation_guide.get('enabled', False):
            return ""
        focus_areas = self.user_mutation_guide.get('innovation_focus_areas', [])
        specific_ideas = self.user_mutation_guide.get('specific_ideas', [])
        implementation_constraints = self.user_mutation_guide.get('implementation_constraints', [])
        performance_targets = self.user_mutation_guide.get('performance_targets', {})
        lines = ["## User-provided innovation points (mutation-line guidance)"]
        if focus_areas:
            lines.append(f"- **Focus areas**: {focus_areas}")
        if specific_ideas:
            lines.append(f"- **Specific ideas**: {specific_ideas}")
        if implementation_constraints:
            lines.append(f"- **Implementation constraints**: {implementation_constraints}")
        if performance_targets:
            target_str = ', '.join(f"{k}: {v}" for k, v in performance_targets.items())
            lines.append(f"- **Performance targets**: {target_str}")
        lines.append("\n**Design constraints:** prioritize the specified focus areas, consider the supplied ideas, and follow the stated constraints.")
        return "\n".join(lines)

    def _get_selected_algorithms_complete_info(self, base_algorithm: str,
                                               other_algorithms: List[str]) -> str:
        if not base_algorithm and not other_algorithms:
            return "The algorithm library is empty; no stored parent algorithms are available."
        detailed_info = []
        base_info = self._get_algorithm_complete_info(base_algorithm)
        detailed_info.append(f"## Base algorithm: {base_algorithm}")
        detailed_info.append(base_info)
        for i, algorithm in enumerate(other_algorithms):
            algo_info = self._get_algorithm_complete_info(algorithm)
            detailed_info.append(f"## Supporting algorithm {i + 1}: {algorithm}")
            detailed_info.append(algo_info)
        code_references = self._get_selected_algorithms_code_references(
            base_algorithm, other_algorithms)
        if code_references:
            detailed_info.append("## Algorithm-code references")
            detailed_info.append(code_references)
        return "\n".join(detailed_info)

    def _get_algorithm_complete_info(self, algorithm_name: str) -> str:
        return json.dumps({
            "algorithm_name": algorithm_name,
            "measured_c2": self._get_algorithm_accurate_score(algorithm_name),
            "profile": self.algorithm_profiles.get(algorithm_name, {})
        }, ensure_ascii=False, indent=2)

    @staticmethod
    def _profile_summary(profile: Dict) -> Dict:
        """Keep the recorded evidence needed to diagnose mechanisms and bottlenecks."""
        fields = ("profile_quality", "algorithm_type", "core_idea", "characteristics",
                  "advantages", "disadvantages", "combination_potential",
                  "exploration_exploitation_balance", "time_complexity", "space_complexity",
                  "implementation_complexity", "parameter_sensitivity", "convergence_behavior",
                  "suitable_problem_scales", "note")
        summary = {key: profile[key] for key in fields if profile.get(key)}
        summary["hyperparameters"] = profile.get("hyperparameters") or []
        return summary

    def _get_selected_algorithms_code_references(self, base_algorithm: str,
                                                 other_algorithms: List[str]) -> str:
        code_references = []
        all_algos = [base_algorithm] + other_algorithms
        for algo_name in all_algos:
            try:
                code = self.algorithm_library.get_algorithm_code(algo_name)
                if code:
                    code_references.append(f"### Code for {algo_name}")
                    code_references.append("```python")
                    code_references.append(code)
                    code_references.append("```")
            except Exception as e:
                logger.debug(f"Failed to retrieve code reference for {algo_name}: {e}")
        return "\n".join(code_references) if code_references else "Algorithm-code references are unavailable."

    def _get_best_library_algorithm_info(self) -> str:
        self.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        if not self.library_manager:
            raise ValueError("Greedy requires the current library's measured records")
        status = self.library_manager.get_library_status()
        name = status.get("best_algorithm")
        if not name or name == "None" or not self.algorithm_library.get_algorithm_code(name):
            raise ValueError("No measured best library algorithm is available")
        return self._get_selected_algorithms_complete_info(name, [])

    def _get_all_algorithms_complete_data(self) -> Dict:
        self.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        algorithms = [
            {"name": name, "measured_c2": self._get_algorithm_accurate_score(name),
             "profile": self._profile_summary(self.algorithm_profiles.get(name, {}))}
            for name in self.algorithm_library.get_algorithm_names()
        ]
        algorithms.sort(key=lambda item: item["measured_c2"] or 0.0, reverse=True)
        return {"algorithms": algorithms, "analysis": json.dumps(algorithms, ensure_ascii=False, separators=(",", ":"))}

    def _get_elimination_algorithms_complete_data(self) -> Dict:
        profiles = self.algorithm_library.load_eliminated_profiles()
        if not profiles:
            return {"count": 0, "analysis": "No eliminated-algorithm records are available; do not invent failure experience."}
        records = []
        for name, profile in profiles.items():
            score = profile.get("old_performance")
            records.append({"name": name, "measured_c2": score if self._is_valid_score(score) else None,
                            "elimination_reason": profile.get("elimination_reason", "Not recorded"),
                            "replaced_by": profile.get("replaced_by", "Not recorded"),
                            "profile": self._profile_summary(profile)})
        return {"count": len(records), "analysis": json.dumps(records, ensure_ascii=False, separators=(",", ":"))}

    def _get_algorithm_accurate_score(self, algorithm_name: str) -> Optional[float]:
        if self.library_manager:
            score = self.library_manager.performance_records.get(algorithm_name)
            if self._is_valid_score(score):
                return float(score)
        return None
