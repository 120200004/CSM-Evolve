import json
import logging
import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from core.algorithm_scorer import AlgorithmScorer
from utils.tsp_utils import ResponseParser

logger = logging.getLogger(__name__)

PHASE1_IMPLEMENTABILITY_RULE = (
    "Keep the strategy directly implementable: every proposed state, helper, formula, and branch must have "
    "complete behavior, safe small-n boundaries, and finite real-valued arithmetic; omit anything not required "
    "by the mechanism."
)


def _prompt_text(value: Any) -> str:
    text = str(value or "")
    # Keep profile content intact. The profile store contains UTF-8 text; dropping
    # non-ASCII characters silently removes most of the original evidence.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _infer_algorithm_family(name: str, code: str = "") -> str:
    key = f"{name} {code}".lower()
    if "anneal" in key:
        return "simulated_annealing"
    if "genetic" in key or "population" in key or "crossover" in key:
        return "genetic_metaheuristic"
    if "tabu" in key:
        return "tabu_search"
    if "ant" in key or "pheromone" in key:
        return "ant_colony"
    if "particle" in key or "swarm" in key:
        return "particle_swarm"
    if "insert" in key or "nearest" in key or "greedy" in key:
        return "constructive_greedy"
    if "2-opt" in key or "two_opt" in key or "local search" in key:
        return "local_search"
    return "heuristic"


def _sanitize_code_for_prompt(code: str) -> str:
    sanitized_lines: List[str] = []
    in_triple_quote: Optional[str] = None

    for raw_line in (code or "").splitlines():
        ascii_line = raw_line.encode("ascii", "ignore").decode("ascii")
        stripped = ascii_line.strip()

        if in_triple_quote:
            if in_triple_quote in stripped:
                in_triple_quote = None
            continue

        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith('"""') or stripped.startswith("'''"):
            token = '"""' if stripped.startswith('"""') else "'''"
            if stripped.count(token) < 2:
                in_triple_quote = token
            continue

        if '"""' in stripped or "'''" in stripped:
            token = '"""' if '"""' in stripped else "'''"
            if stripped.count(token) % 2 == 1:
                in_triple_quote = token
            continue

        sanitized_lines.append(ascii_line.rstrip())

    return "\n".join(sanitized_lines).strip()


def _prompt_scalar_or_list(value: Any) -> str:
    if isinstance(value, list):
        cleaned = [_prompt_text(item) for item in value if _prompt_text(item)]
        return "; ".join(cleaned)
    return _prompt_text(value)


class PromptSampler:
    _SUPPORTED_VARIANTS = frozenset({
        "full_system",
        "no_phase0",
        "no_phase1",
        "no_crossover",
        "no_mutation",
        "no_greedy",
    })

    def __init__(self, algorithm_library, library_manager=None, user_mutation_guide=None):
        self.algorithm_library = algorithm_library
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.library_manager = library_manager
        self.user_mutation_guide = user_mutation_guide or {}
        self.csm_evolve_ref = None
        self._latest_diagnosis = None
        self._last_crossover_sources: Dict[str, Any] = {}
        self._ablation_variant = "full_system"

        if library_manager:
            self.algorithm_scorer = AlgorithmScorer(library_manager)
            self._validate_algorithm_profiles_lightweight()
        else:
            self.algorithm_scorer = None

    def has_enabled_user_mutation_guide(self) -> bool:
        return bool(self.user_mutation_guide and self.user_mutation_guide.get("enabled", False))

    def set_ablation_variant(self, variant: str):
        normalized = str(variant or "full_system").strip() or "full_system"
        if normalized not in self._SUPPORTED_VARIANTS:
            raise ValueError(f"Unsupported ablation variant: {normalized}")
        self._ablation_variant = normalized

    def _get_ablation_variant(self) -> str:
        variant = self._ablation_variant or "full_system"
        if variant not in self._SUPPORTED_VARIANTS:
            raise ValueError(f"Unsupported ablation variant: {variant}")
        return variant

    def set_csm_evolve_reference(self, csm_evolve_instance):
        self.csm_evolve_ref = csm_evolve_instance
        logger.info("CSM-Evolve reference attached to PromptSampler")

    def refresh_algorithm_profiles(self):
        self.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        logger.info("Algorithm-profile cache refreshed | count=%s", len(self.algorithm_profiles))

    def _get_latest_algorithm_profile(self, algorithm_name: str) -> Dict[str, Any]:
        try:
            if not algorithm_name:
                return {}
            profile = self.algorithm_library.get_algorithm_profile(algorithm_name)
            if isinstance(profile, dict) and profile:
                cached = dict(self.algorithm_profiles or {})
                cached[algorithm_name] = profile
                self.algorithm_profiles = cached
                return profile
        except Exception as e:
            logger.warning("Latest algorithm-profile read failed | algorithm=%s | error=%s", algorithm_name, e)
        return self.algorithm_profiles.get(algorithm_name, {}) or {}

    def update_problem_diagnosis(self, diagnosis_data: dict):
        self._latest_diagnosis = diagnosis_data or {}
        logger.info("Phase0 diagnosis synchronized to PromptSampler")

    def _validate_algorithm_profiles_lightweight(self):
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            missing_count = sum(1 for name in algorithm_names if name not in self.algorithm_profiles)
            if missing_count > 0:
                logger.warning("Algorithm profiles missing | count=%s", missing_count)
        except Exception:
            pass

    def _force_sync_performance_records(self):
        try:
            if not (self.library_manager and self.algorithm_scorer):
                return

            library_records = getattr(self.library_manager, "performance_records", {}) or {}
            scorer_records = self.algorithm_scorer.performance_records
            algorithm_names = {
                str(name).strip()
                for name in self.algorithm_library.get_algorithm_names()
                if str(name).strip()
            }

            for key in list(library_records.keys()):
                if str(key).strip() not in algorithm_names:
                    del library_records[key]
            for key in list(scorer_records.keys()):
                if str(key).strip() not in algorithm_names:
                    del scorer_records[key]

            for algo_name in algorithm_names:
                library_score = library_records.get(algo_name)
                scorer_score = scorer_records.get(algo_name)
                if self._is_valid_tsp_score(library_score) and self._is_valid_tsp_score(scorer_score):
                    best_score = min(library_score, scorer_score)
                    library_records[algo_name] = best_score
                    scorer_records[algo_name] = best_score
                elif self._is_valid_tsp_score(library_score):
                    scorer_records[algo_name] = library_score
                elif self._is_valid_tsp_score(scorer_score):
                    library_records[algo_name] = scorer_score
        except Exception as e:
            logger.warning("Performance-record sync failed in PromptSampler: %s", e)

    def _is_valid_tsp_score(self, score: float) -> bool:
        return (
            isinstance(score, (int, float))
            and score != float("inf")
            and not math.isnan(score)
            and 10 <= score <= 500000
        )

    def _get_phase_client_unified(self, phase_name: str):
        phase_mapping = {
            "0_diagnosis": "phase0_diagnosis",
            "1_strategy": "phase1_strategy",
            "2_generation": "phase2_generation",
        }
        normalized_phase = phase_mapping.get(phase_name, phase_name)

        if not self.csm_evolve_ref:
            raise RuntimeError("CSM-Evolve reference is unavailable")
        client = self.csm_evolve_ref._get_phase_client(
            normalized_phase,
            generation=self.csm_evolve_ref._current_generation,
        )
        return client

    def _select_algorithms_with_probability_model(self) -> Tuple[str, List[str]]:
        scorer = self.algorithm_scorer
        if not scorer:
            raise RuntimeError("Algorithm scorer is unavailable")

        try:
            self._force_sync_performance_records()
            probability_weights = scorer.score_algorithms()
            if not probability_weights:
                raise RuntimeError("No real performance probabilities are available")

            real_scores = scorer.get_real_scores()
            valid_probability_weights = {
                name: weight
                for name, weight in probability_weights.items()
                if weight > 0 and self.algorithm_library.algorithm_exists(name)
            }
            if not valid_probability_weights:
                raise RuntimeError("No active algorithms have valid measured scores")

            base_algorithm = scorer.select_algorithm_by_probability(valid_probability_weights)
            if not base_algorithm or not self.algorithm_library.algorithm_exists(base_algorithm):
                raise RuntimeError("Probability selection did not return a valid active algorithm")

            logger.info("Crossover source selection | primary=%s", base_algorithm)
            other_algorithms = self._get_crossover_adapted_algorithms(base_algorithm, real_scores)

            valid_other_algos = []
            for algo in other_algorithms:
                algo_str = str(algo).strip()
                if (
                    algo_str != base_algorithm
                    and self.algorithm_library.algorithm_exists(algo_str)
                    and algo_str not in valid_other_algos
                ):
                    valid_other_algos.append(algo_str)

            if len(valid_other_algos) != 1:
                raise RuntimeError("LLM did not select exactly one valid adapted algorithm")

            logger.info("Crossover source selection complete | primary=%s | adapted=%s", base_algorithm, valid_other_algos)
            selection_reason = _prompt_text((self._last_crossover_sources or {}).get("selection_reason", ""))
            self._last_crossover_sources = {
                "primary": base_algorithm,
                "adapted": list(valid_other_algos),
                "selection_reason": selection_reason,
            }
            return base_algorithm, valid_other_algos
        except Exception as e:
            logger.error("Probability-model algorithm selection failed: %s", e)
            raise

    def _build_profile_snapshot(self, algorithm_name: str, score: Optional[float] = None) -> Dict[str, Any]:
        profile = self._get_latest_algorithm_profile(algorithm_name)

        if score is None:
            score = self._get_algorithm_accurate_score(algorithm_name)

        family = _prompt_text(profile.get("algorithm_type", "")) or _infer_algorithm_family(algorithm_name)
        core_summary = _prompt_text(profile.get("core_idea", "")) or family

        def profile_items(key: str) -> List[str]:
            value = profile.get(key, [])
            if isinstance(value, list):
                return [_prompt_text(item) for item in value if _prompt_text(item)]
            text = _prompt_text(value)
            return [text] if text else []

        profile_evidence = {
            "characteristics": profile_items("characteristics"),
            "advantages": profile_items("advantages"),
            "disadvantages": profile_items("disadvantages"),
            "time_complexity": _prompt_text(profile.get("time_complexity", "")),
            "implementation_complexity": _prompt_text(profile.get("implementation_complexity", "")),
            "combination_potential": _prompt_text(profile.get("combination_potential", "")),
            "exploration_exploitation_balance": _prompt_text(profile.get("exploration_exploitation_balance", "")),
            "convergence_behavior": _prompt_text(profile.get("convergence_behavior", "")),
        }

        return {
            "name": algorithm_name,
            "score_lower_is_better": round(float(score), 4) if isinstance(score, (int, float)) and math.isfinite(score) else None,
            "family": family,
            "core_summary": core_summary,
            "profile_evidence": profile_evidence,
        }

    def _build_phase0_active_success_evidence(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        def profile_items(key: str) -> List[str]:
            value = profile.get(key, [])
            if isinstance(value, list):
                return [_prompt_text(item) for item in value if _prompt_text(item)]
            text = _prompt_text(value)
            return [text] if text else []

        return {
            "algorithm_type": _prompt_text(profile.get("algorithm_type", "")) or "not recorded",
            "core_idea": _prompt_text(profile.get("core_idea", "")) or "not recorded",
            "characteristics": profile_items("characteristics"),
            "advantages": profile_items("advantages"),
            "time_complexity": _prompt_text(profile.get("time_complexity", "")) or "not recorded",
            "implementation_complexity": _prompt_text(profile.get("implementation_complexity", "")) or "not recorded",
            "combination_potential": _prompt_text(profile.get("combination_potential", "")) or "not recorded",
            "exploration_exploitation_balance": _prompt_text(
                profile.get("exploration_exploitation_balance", "")
            ) or "not recorded",
            "parameter_sensitivity": _prompt_text(profile.get("parameter_sensitivity", "")) or "not recorded",
            "convergence_behavior": _prompt_text(profile.get("convergence_behavior", "")) or "not recorded",
        }

    def _build_phase0_eliminated_failure_evidence(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        def profile_items(key: str) -> List[str]:
            value = profile.get(key, [])
            if isinstance(value, list):
                return [_prompt_text(item) for item in value if _prompt_text(item)]
            text = _prompt_text(value)
            return [text] if text else []

        return {
            "algorithm_type": _prompt_text(profile.get("algorithm_type", "")) or "not recorded",
            "core_idea": _prompt_text(profile.get("core_idea", "")) or "not recorded",
            "characteristics": profile_items("characteristics"),
            "disadvantages": profile_items("disadvantages"),
            "time_complexity": _prompt_text(profile.get("time_complexity", "")) or "not recorded",
            "implementation_complexity": _prompt_text(profile.get("implementation_complexity", "")) or "not recorded",
            "parameter_sensitivity": _prompt_text(profile.get("parameter_sensitivity", "")) or "not recorded",
            "convergence_behavior": _prompt_text(profile.get("convergence_behavior", "")) or "not recorded",
        }

    def _build_phase0_active_profile_record(self, algorithm_name: str) -> Dict[str, Any]:
        profile = self._get_latest_algorithm_profile(algorithm_name)
        score = self._get_algorithm_accurate_score(algorithm_name)
        return {
            "algorithm_name": algorithm_name,
            "score_lower_is_better": round(float(score), 4) if self._is_valid_tsp_score(score) else None,
            **self._build_phase0_active_success_evidence(profile),
        }

    def _build_algorithm_selector_payload(self, base_algorithm: str, real_scores: Dict[str, float]) -> str:
        try:
            base_snapshot = self._build_profile_snapshot(
                base_algorithm,
                real_scores.get(base_algorithm, self._get_algorithm_accurate_score(base_algorithm)),
            )
            candidates = []
            for algorithm_name in self.algorithm_library.get_algorithm_names():
                if algorithm_name == base_algorithm or algorithm_name not in real_scores:
                    continue
                candidates.append(self._build_profile_snapshot(algorithm_name, real_scores[algorithm_name]))

            return json.dumps(
                {
                    "primary_algorithm": base_snapshot,
                    "candidate_algorithms": candidates,
                },
                ensure_ascii=False,
                indent=2,
            )
        except Exception as e:
            logger.warning("Failed to build algorithm-selector payload: %s", e)
            return json.dumps(
                {"primary_algorithm": {"name": base_algorithm}, "candidate_algorithms": []},
                ensure_ascii=False,
                indent=2,
            )

    def _get_crossover_adapted_algorithms(self, base_algorithm: str, valid_scores: Dict[str, float]) -> List[str]:
        try:
            phase_client = self._get_phase_client_unified("1_strategy")
            if not phase_client:
                return []

            prompt = f"""
You select one source algorithm for the crossover/fusion track.
Return exactly one algorithm that best complements the locally selected primary algorithm.

Selection priorities:
- Prefer complementary weaknesses/strengths over simply choosing the numerically strongest candidate.
- Prefer candidates that contribute a distinct bounded operator, control rule, or search bias that can be transplanted without rewriting the primary backbone.
- Prefer candidates whose bounded transplant is plausible to preserve the primary backbone's baseline quality while offering upside.
- Avoid near-duplicate selections that only repeat the same search pattern as the primary algorithm.
- Avoid selecting a candidate only because it already looks like a polished final solver.

## Compact Evidence
{self._build_algorithm_selector_payload(base_algorithm, valid_scores)}

Return exactly one JSON object. No markdown. No explanations.
{{
  "adapted_algorithms": ["algorithm_1"],
  "selection_reason": "short evidence-based reason"
}}
"""
            llm_response = phase_client.generate_code(prompt, stream=False)
            if not llm_response:
                return []

            selection_data = ResponseParser.extract_json_from_response(llm_response)
            if not selection_data:
                return []

            available_algorithms = [
                algo for algo in self.algorithm_library.get_algorithm_names() if algo != base_algorithm
            ]
            valid_algos = []
            for algo in selection_data.get("adapted_algorithms", []):
                algo_str = str(algo).strip()
                if algo_str in available_algorithms and algo_str not in valid_algos:
                    valid_algos.append(algo_str)
            selection_reason = _prompt_text(selection_data.get("selection_reason", ""))
            if valid_algos:
                self._last_crossover_sources = {
                    "primary": base_algorithm,
                    "adapted": list(valid_algos),
                    "selection_reason": selection_reason,
                }
            return valid_algos
        except Exception as e:
            logger.error("Crossover adapted-algorithm selection failed: %s", e)
            return []

    def _get_all_algorithms_complete_data(self) -> Dict:
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            if not algorithm_names:
                return {"analysis": "Algorithm library is empty"}

            records = [self._build_phase0_active_profile_record(name) for name in algorithm_names]
            records.sort(
                key=lambda item: item["score_lower_is_better"]
                if isinstance(item.get("score_lower_is_better"), (int, float))
                else float("inf")
            )
            return {
                "analysis": json.dumps(
                    {"active_algorithm_records": records},
                    ensure_ascii=False,
                    indent=2,
                )
            }
        except Exception as e:
            return {"analysis": f"Failed to collect library data: {e}"}

    def _get_elimination_algorithms_complete_data(self) -> Dict:
        try:
            eliminated_profiles = self.algorithm_library.load_eliminated_profiles()
            if not eliminated_profiles:
                return {"count": 0, "analysis": "No eliminated-algorithm records"}

            records = []
            for algorithm_name, profile in eliminated_profiles.items():
                if not isinstance(profile, dict):
                    continue
                records.append(
                    {
                        "algorithm_name": algorithm_name,
                        "old_performance": profile.get("old_performance"),
                        **self._build_phase0_eliminated_failure_evidence(profile),
                        "elimination_reason": _prompt_text(profile.get("elimination_reason", "")) or "not recorded",
                    }
                )

            records.sort(
                key=lambda item: item["old_performance"]
                if isinstance(item.get("old_performance"), (int, float))
                else float("inf")
            )
            return {
                "count": len(records),
                "analysis": json.dumps(
                    {"eliminated_algorithm_records": records},
                    ensure_ascii=False,
                    indent=2,
                ),
            }
        except Exception as e:
            return {"count": 0, "analysis": f"Failed to analyze eliminated algorithms: {e}"}

    def _get_algorithm_accurate_score(self, algorithm_name: str) -> float:
        try:
            if self.algorithm_scorer:
                score = self.algorithm_scorer.get_real_scores().get(algorithm_name)
                if score is not None and self._is_valid_tsp_score(score):
                    return float(score)
        except Exception:
            pass
        return float("inf")

    def _get_algorithm_semantic_profile_info(self, algorithm_name: str) -> str:
        try:
            profile = self._get_latest_algorithm_profile(algorithm_name)
            score = self._get_algorithm_accurate_score(algorithm_name)

            def profile_items(key: str) -> List[str]:
                value = profile.get(key, [])
                if isinstance(value, list):
                    return [_prompt_text(item) for item in value if _prompt_text(item)]
                text = _prompt_text(value)
                return [text] if text else []

            hyperparameters = profile.get("hyperparameters", [])
            if not isinstance(hyperparameters, list):
                hyperparameters = []

            return "\n".join(
                [
                    f"- name: {algorithm_name}",
                    f"- score_lower_is_better: {round(float(score), 4) if self._is_valid_tsp_score(score) else 'unknown'}",
                    f"- algorithm_type: {_prompt_text(profile.get('algorithm_type', '')) or 'not recorded'}",
                    f"- core_idea: {_prompt_text(profile.get('core_idea', '')) or 'not recorded'}",
                    f"- characteristics: {profile_items('characteristics')}",
                    f"- advantages: {profile_items('advantages')}",
                    f"- disadvantages: {profile_items('disadvantages')}",
                    f"- time_complexity: {_prompt_text(profile.get('time_complexity', '')) or 'not recorded'}",
                    f"- implementation_complexity: {_prompt_text(profile.get('implementation_complexity', '')) or 'not recorded'}",
                    f"- combination_potential: {_prompt_text(profile.get('combination_potential', '')) or 'not recorded'}",
                    f"- exploration_exploitation_balance: {_prompt_text(profile.get('exploration_exploitation_balance', '')) or 'not recorded'}",
                    f"- convergence_behavior: {_prompt_text(profile.get('convergence_behavior', '')) or 'not recorded'}",
                ]
            )
        except Exception as e:
            logger.error("Failed to collect semantic algorithm profile | algorithm=%s | error=%s", algorithm_name, e)
            return f"- profile_error: {e}"

    def _get_selected_algorithms_semantic_profile_info(self, base_algorithm: str, other_algorithms: List[str]) -> str:
        detailed_info = [
            f"## Primary Algorithm Profile: {base_algorithm}",
            self._get_algorithm_semantic_profile_info(base_algorithm),
        ]
        for index, algorithm in enumerate(other_algorithms, 1):
            detailed_info.append(f"## Fusion Candidate {index} Profile: {algorithm}")
            detailed_info.append(self._get_algorithm_semantic_profile_info(algorithm))
        return "\n".join(detailed_info)

    def _get_algorithm_source_code_for_prompt(self, algorithm_name: str) -> str:
        try:
            code = self.algorithm_library.get_algorithm_code(algorithm_name)
            if not code:
                return f"## Source Code: {algorithm_name}\n```python\n# source code unavailable\n```"
            sanitized = _sanitize_code_for_prompt(code)
            if not sanitized:
                sanitized = "# source code unavailable after sanitization"
            return f"## Source Code: {algorithm_name}\n```python\n{sanitized}\n```"
        except Exception as e:
            logger.error("Failed to collect algorithm source code | algorithm=%s | error=%s", algorithm_name, e)
            return f"## Source Code: {algorithm_name}\n```python\n# source code unavailable: {e}\n```"

    def _get_selected_algorithm_source_codes(self, base_algorithm: str, other_algorithms: List[str]) -> str:
        source_blocks = [self._get_algorithm_source_code_for_prompt(base_algorithm)]
        for algorithm in other_algorithms:
            source_blocks.append(self._get_algorithm_source_code_for_prompt(algorithm))
        return "\n\n".join(source_blocks)

    def _build_minimal_no_phase1_guidance(self, diagnosis: Dict[str, Any], target_line: str) -> str:
        design_guidance = diagnosis.get("design_guidance", {}) if isinstance(diagnosis, dict) else {}
        if not isinstance(design_guidance, dict):
            design_guidance = {}

        def first_signal(value: Any) -> str:
            if isinstance(value, list):
                for item in value:
                    text = _prompt_text(item)
                    if text:
                        return text
                return ""
            return _prompt_text(value)

        if target_line == "crossover":
            compact_guidance = {
                "direct_evidence": {
                    "observed_signal": first_signal(design_guidance.get("crossover_directions", [])),
                    "hard_risk_boundary": first_signal(design_guidance.get("risk_controls", [])),
                }
            }
        elif target_line == "mutation":
            compact_guidance = {
                "direct_evidence": {
                    "observed_signal": first_signal(design_guidance.get("mutation_opportunities", [])),
                    "hard_risk_boundary": first_signal(design_guidance.get("risk_controls", [])),
                }
            }
        else:
            raise ValueError(f"Unsupported direct no_phase1 guidance target: {target_line}")

        return json.dumps(compact_guidance, ensure_ascii=False, indent=2)

    def _build_minimal_no_phase1_greedy_guidance(self) -> str:
        diagnosis = self._latest_diagnosis if isinstance(self._latest_diagnosis, dict) else {}
        design_guidance = diagnosis.get("design_guidance", {})
        if not isinstance(design_guidance, dict):
            design_guidance = {}

        def first_signal(value: Any) -> str:
            if isinstance(value, list):
                for item in value:
                    text = _prompt_text(item)
                    if text:
                        return text
                return ""
            return _prompt_text(value)

        return json.dumps(
            {
                "direct_evidence": {
                    "observed_signal": first_signal(design_guidance.get("greedy_opportunities", [])),
                    "hard_risk_boundary": first_signal(design_guidance.get("risk_controls", [])),
                }
            },
            ensure_ascii=False,
            indent=2,
        )

    def _format_prompt_list(self, value: Any, empty_text: str = "none") -> str:
        if isinstance(value, list):
            cleaned = [_prompt_text(item) for item in value if _prompt_text(item)]
            if cleaned:
                return "\n".join(f"- {item}" for item in cleaned)
            return f"- {empty_text}"
        text = _prompt_text(value)
        return f"- {text}" if text else f"- {empty_text}"

    def _build_full_system_crossover_phase2_brief(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        return "\n".join(
            [
                "Fusion decision:",
                f"- strategy_name: {f['strategy_name']}",
                f"- primary_source: {f['sources'].get('primary', '')}",
                f"- adapted_source: {', '.join(f['sources'].get('adapted', [])) or 'none'}",
                f"- source_fit_rationale: {f['selection_reason']}",
                f"- main_framework: {f['main_framework']}",
                f"- integration_method: {f['integration_method']}",
                f"- backbone_flow: {f['backbone_flow']}",
                "- execution_flow:",
                self._format_prompt_list(f["execution_flow"]),
                "- component_transplants:",
                self._format_prompt_list(f["component_transplants"]),
                "- operator_roles:",
                self._format_prompt_list(f["operator_roles"]),
                f"- trigger_rules: {f['trigger_rules']}",
                f"- search_strategy: {f['search_strategy']}",
                f"- adaptive_mechanism: {f['adaptive_mechanism']}",
                f"- mutation_method: {f['mutation_method']}",
                f"- local_optimization: {f['local_optimization']}",
                "- performance_anchors:",
                self._format_prompt_list(f["performance_anchors"]),
                f"- mutation_rate: {f['mutation_rate']}",
                f"- local_search_rule: {f['local_search_rule']}",
                f"- population_size_rule: {f['population_size_rule']}",
                f"- termination_rule: {f['termination_rule']}",
                f"- runtime_budget_controls: {f['runtime_budget_controls']}",
                f"- repair_and_validity: {f['repair_and_validity']}",
                f"- failure_prevention: {f['failure_prevention']}",
                f"- fallback_rule: {f['fallback_rule']}",
                f"- diversity_maintenance: {f['diversity_maintenance']}",
                f"- exploration_exploitation_balance: {f['exploration_exploitation_balance']}",
            ]
        )

    def _build_full_system_mutation_phase2_brief(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        return "\n".join(
            [
                "Innovation decision:",
                f"- innovation_name: {f['innovation_name']}",
                f"- targeted_bottlenecks: {f['targeted_bottlenecks']}",
                f"- technical_breakthroughs: {f['technical_breakthroughs']}",
                f"- primary_state_structure: {f['primary_state_structure']}",
                "- key_operator_pipeline:",
                self._format_prompt_list(f["key_operator_pipeline"]),
                f"- new_search_mechanism: {f['new_search_mechanism']}",
                f"- novel_optimization: {f['novel_optimization']}",
                f"- advanced_adaptation: {f['advanced_adaptation']}",
                f"- theoretical_basis: {f['theoretical_basis']}",
                "- performance_anchors:",
                self._format_prompt_list(f["performance_anchors"]),
                f"- robust_design: {f['robust_design']}",
                f"- intelligent_adaptation: {f['intelligent_adaptation']}",
                f"- convergence_innovation: {f['convergence_innovation']}",
                f"- runtime_budget_controls: {f['runtime_budget_controls']}",
                f"- validity_and_repair: {f['validity_and_repair']}",
                f"- fallback_rule: {f['fallback_rule']}",
            ]
        )

    def _build_full_system_greedy_phase2_context(self) -> str:
        if not self.library_manager:
            return "Current-best solver unavailable."

        try:
            self.refresh_algorithm_profiles()
            library_status = self.library_manager.get_library_status()
            best_algorithm = library_status.get("best_algorithm", "None")
            best_score = library_status.get("best_score", float("inf"))
            if best_algorithm == "None" or best_score == float("inf"):
                return "Current-best solver unavailable."

            snapshot = self._build_profile_snapshot(best_algorithm, best_score)
            strengths = snapshot.get("profile_evidence", {}).get("advantages", [])
            characteristics = snapshot.get("profile_evidence", {}).get("characteristics", [])
            best_code = self.algorithm_library.get_algorithm_code(best_algorithm)
            sanitized_code = _sanitize_code_for_prompt(best_code) if best_code else "code unavailable"
            return "\n".join(
                [
                    "Current-best solver summary:",
                    f"- name: {snapshot['name']}",
                    f"- score_lower_is_better: {snapshot.get('score_lower_is_better', 'unknown')}",
                    f"- family: {snapshot['family']}",
                    f"- core_summary: {snapshot['core_summary']}",
                    "Strengths to preserve:",
                    self._format_prompt_list(strengths, empty_text="no explicit strengths recorded"),
                    "Useful characteristics to keep recognizable:",
                    self._format_prompt_list(characteristics, empty_text="no explicit characteristics recorded"),
                    "",
                    "Current-best solver code:",
                    sanitized_code,
                ]
            )
        except Exception as e:
            logger.warning("Failed to build full-system greedy context: %s", e)
            return "Current-best solver unavailable."

    def _build_ablation_greedy_context(self, include_profile_evidence: bool) -> str:
        if not self.library_manager:
            return "Current-best solver unavailable."

        try:
            library_status = self.library_manager.get_library_status()
            best_algorithm = library_status.get("best_algorithm", "None")
            best_score = library_status.get("best_score", float("inf"))
            if best_algorithm == "None" or best_score == float("inf"):
                return "Current-best solver unavailable."

            best_code = self.algorithm_library.get_algorithm_code(best_algorithm)
            sanitized_code = _sanitize_code_for_prompt(best_code) if best_code else "code unavailable"
            lines = [
                "Current-best solver:",
                f"- name: {best_algorithm}",
                f"- score_lower_is_better: {best_score}",
            ]
            if include_profile_evidence:
                snapshot = self._build_profile_snapshot(best_algorithm, best_score)
                lines.extend(
                    [
                        f"- family: {snapshot['family']}",
                        f"- core_summary: {snapshot['core_summary']}",
                        "Recorded strengths:",
                        self._format_prompt_list(
                            snapshot.get("profile_evidence", {}).get("advantages", []),
                            empty_text="no explicit strengths recorded",
                        ),
                    ]
                )
            lines.extend(["", "Current-best solver code:", sanitized_code])
            return "\n".join(lines)
        except Exception as e:
            logger.warning("Failed to build ablation greedy context: %s", e)
            return "Current-best solver unavailable."

    def _build_ablation_greedy_evidence(self) -> str:
        diagnosis = self._latest_diagnosis if isinstance(self._latest_diagnosis, dict) else {}
        design_guidance = diagnosis.get("design_guidance", {})
        experience_patterns = diagnosis.get("experience_patterns", {})
        if not isinstance(design_guidance, dict):
            design_guidance = {}
        if not isinstance(experience_patterns, dict):
            experience_patterns = {}
        return json.dumps(
            {
                "direct_greedy_evidence": {
                    "bounded_improvement_targets": design_guidance.get("greedy_opportunities", []),
                    "avoid_patterns": experience_patterns.get("failure_patterns", []),
                    "risk_controls": design_guidance.get("risk_controls", []),
                }
            },
            ensure_ascii=False,
            indent=2,
        )

    def _build_greedy_phase2_guidance(self) -> str:
        if not isinstance(self._latest_diagnosis, dict) or not self._latest_diagnosis:
            return "\n".join(
                [
                    "- Keep the change bounded and verifiable.",
                    "- Preserve permutation validity after every change.",
                    "- Favor a small direct improvement over broad redesign.",
                ]
            )

        design_guidance = self._latest_diagnosis.get("design_guidance", {})
        if not isinstance(design_guidance, dict):
            design_guidance = {}
        experience_patterns = self._latest_diagnosis.get("experience_patterns", {})
        if not isinstance(experience_patterns, dict):
            experience_patterns = {}

        compact_guidance = {
            "greedy_guidance": {
                "line_goal": "Improve the current-best solver through the highest-ranked evidence-backed hotspot while preserving its proven backbone and runtime scale.",
                "bounded_improvement_targets": design_guidance.get("greedy_opportunities", []),
                "avoid_patterns": experience_patterns.get("failure_patterns", []),
                "risk_controls": design_guidance.get("risk_controls", []),
            }
        }
        return json.dumps(compact_guidance, ensure_ascii=False, indent=2)

    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        variant = self._get_ablation_variant()
        dispatch = {
            "full_system": self._phase0_prompt_full_system,
            "no_phase1": self._phase0_prompt_no_phase1,
            "no_crossover": self._phase0_prompt_no_crossover,
            "no_mutation": self._phase0_prompt_no_mutation,
            "no_greedy": self._phase0_prompt_no_greedy,
        }
        if variant == "no_phase0":
            raise ValueError("no_phase0 must not request a Phase 0 diagnosis prompt")
        if variant not in dispatch:
            raise ValueError(f"Variant has no Phase 0 prompt: {variant}")
        return dispatch[variant](performance_indicators, history_stats)

    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        variant = self._get_ablation_variant()
        dispatch = {
            "full_system": self._phase1_crossover_prompt_full_system,
            "no_phase0": self._phase1_crossover_prompt_no_phase0,
            "no_mutation": self._phase1_crossover_prompt_no_mutation,
            "no_greedy": self._phase1_crossover_prompt_no_greedy,
        }
        if variant in {"no_phase1", "no_crossover"}:
            raise ValueError(f"{variant} must not request a Phase 1 crossover strategy prompt")
        if variant not in dispatch:
            raise ValueError(f"Variant has no Phase 1 crossover prompt: {variant}")
        return dispatch[variant](phase0_diagnosis)

    def _get_user_innovation_focus(self) -> str:
        if not self.has_enabled_user_mutation_guide():
            return ""

        parts = ["Optional user innovation guidance:"]
        for key in [
            "innovation_focus_areas",
            "specific_ideas",
            "implementation_constraints",
            "performance_targets",
        ]:
            value = self.user_mutation_guide.get(key, [])
            if value:
                parts.append(f"- {key}: {value}")
        return "\n".join(parts)

    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        variant = self._get_ablation_variant()
        dispatch = {
            "full_system": self._phase1_mutation_prompt_full_system,
            "no_phase0": self._phase1_mutation_prompt_no_phase0,
            "no_crossover": self._phase1_mutation_prompt_no_crossover,
            "no_greedy": self._phase1_mutation_prompt_no_greedy,
        }
        if variant in {"no_phase1", "no_mutation"}:
            raise ValueError(f"{variant} must not request a Phase 1 mutation strategy prompt")
        if variant not in dispatch:
            raise ValueError(f"Variant has no Phase 1 mutation prompt: {variant}")
        return dispatch[variant](phase0_diagnosis)

    def _phase0_evidence_blocks(self, performance_indicators: Dict, history_stats: List) -> Dict[str, str]:
        complete_algorithm_data = self._get_all_algorithms_complete_data()
        elimination_data = self._get_elimination_algorithms_complete_data()
        return {
            "performance": json.dumps(performance_indicators, ensure_ascii=False, indent=2),
            "history": json.dumps(history_stats, ensure_ascii=False, indent=2),
            "active": complete_algorithm_data.get("analysis", "No library data available"),
            "eliminated": elimination_data.get("analysis", "No eliminated-algorithm data available"),
        }

    def _build_phase1_crossover_diagnosis_context(self, phase0_diagnosis: Dict[str, Any]) -> str:
        diagnosis = phase0_diagnosis if isinstance(phase0_diagnosis, dict) else {}
        design_guidance = diagnosis.get("design_guidance", {})
        experience_patterns = diagnosis.get("experience_patterns", {})
        technical_effectiveness = diagnosis.get("technical_effectiveness", {})
        parameter_patterns = diagnosis.get("parameter_patterns", {})
        compact_context = {
            "crossover_context": {
                "crossover_directions": design_guidance.get("crossover_directions", []),
                "effective_strategies": technical_effectiveness.get("effective_strategies", []),
                "adaptive_mechanisms": technical_effectiveness.get("adaptive_mechanisms", ""),
                "effective_ranges": parameter_patterns.get("effective_ranges", ""),
                "termination_conditions": parameter_patterns.get("termination_conditions", ""),
                "success_patterns": experience_patterns.get("success_patterns", []),
                "failure_patterns": experience_patterns.get("failure_patterns", []),
                "scalability_insights": experience_patterns.get("scalability_insights", ""),
                "risk_controls": design_guidance.get("risk_controls", []),
            }
        }
        return json.dumps(compact_context, ensure_ascii=False, indent=2)

    def _build_phase1_crossover_diagnosis_context_full_system(self, phase0_diagnosis: Dict[str, Any]) -> str:
        diagnosis = phase0_diagnosis if isinstance(phase0_diagnosis, dict) else {}
        performance_insights = diagnosis.get("performance_insights", {})
        design_guidance = diagnosis.get("design_guidance", {})
        experience_patterns = diagnosis.get("experience_patterns", {})
        technical_effectiveness = diagnosis.get("technical_effectiveness", {})
        parameter_patterns = diagnosis.get("parameter_patterns", {})
        blueprint_context = {
            "crossover_context": {
                "line_goal": "Build one executable fusion around the stronger parent backbone and only the evidence-backed complementary behavior needed for better solution quality.",
                "quality_and_pairing_signals": {
                    "top_performers_analysis": performance_insights.get("top_performers_analysis", ""),
                    "algorithm_type_performance": performance_insights.get("algorithm_type_performance", ""),
                },
                "fusion_opportunity_signals": {
                    "crossover_directions": design_guidance.get("crossover_directions", []),
                    "effective_strategies": technical_effectiveness.get("effective_strategies", []),
                    "success_patterns": experience_patterns.get("success_patterns", []),
                },
                "backbone_preservation_signals": {
                    "adaptive_mechanisms": technical_effectiveness.get("adaptive_mechanisms", ""),
                    "balance_strategies": technical_effectiveness.get("balance_strategies", ""),
                    "effective_ranges": parameter_patterns.get("effective_ranges", ""),
                    "termination_conditions": parameter_patterns.get("termination_conditions", ""),
                },
                "risk_and_budget_signals": {
                    "underperformers_analysis": performance_insights.get("underperformers_analysis", ""),
                    "failure_patterns": experience_patterns.get("failure_patterns", []),
                    "risk_controls": design_guidance.get("risk_controls", []),
                    "scalability_insights": experience_patterns.get("scalability_insights", ""),
                },
            }
        }
        return json.dumps(blueprint_context, ensure_ascii=False, indent=2)

    def _build_phase1_mutation_diagnosis_context(self, phase0_diagnosis: Dict[str, Any]) -> str:
        diagnosis = phase0_diagnosis if isinstance(phase0_diagnosis, dict) else {}
        design_guidance = diagnosis.get("design_guidance", {})
        experience_patterns = diagnosis.get("experience_patterns", {})
        technical_effectiveness = diagnosis.get("technical_effectiveness", {})
        parameter_patterns = diagnosis.get("parameter_patterns", {})
        compact_context = {
            "mutation_context": {
                "mutation_opportunities": design_guidance.get("mutation_opportunities", []),
                "effective_strategies": technical_effectiveness.get("effective_strategies", []),
                "adaptive_mechanisms": technical_effectiveness.get("adaptive_mechanisms", ""),
                "adaptive_parameters": parameter_patterns.get("adaptive_parameters", ""),
                "termination_conditions": parameter_patterns.get("termination_conditions", ""),
                "success_patterns": experience_patterns.get("success_patterns", []),
                "failure_patterns": experience_patterns.get("failure_patterns", []),
                "scalability_insights": experience_patterns.get("scalability_insights", ""),
                "risk_controls": design_guidance.get("risk_controls", []),
            }
        }
        return json.dumps(compact_context, ensure_ascii=False, indent=2)

    def _build_phase1_mutation_diagnosis_context_full_system(self, phase0_diagnosis: Dict[str, Any]) -> str:
        diagnosis = phase0_diagnosis if isinstance(phase0_diagnosis, dict) else {}
        performance_insights = diagnosis.get("performance_insights", {})
        design_guidance = diagnosis.get("design_guidance", {})
        experience_patterns = diagnosis.get("experience_patterns", {})
        technical_effectiveness = diagnosis.get("technical_effectiveness", {})
        parameter_patterns = diagnosis.get("parameter_patterns", {})
        blueprint_context = {
            "mutation_context": {
                "line_goal": "Turn the highest-ranked diagnosed bottleneck into one executable structural innovation that explores a new algorithm direction without sacrificing validity or runtime control.",
                "innovation_launch_signals": {
                    "mutation_opportunities": design_guidance.get("mutation_opportunities", []),
                    "underperformers_analysis": performance_insights.get("underperformers_analysis", ""),
                    "algorithm_type_performance": performance_insights.get("algorithm_type_performance", ""),
                    "effective_strategies": technical_effectiveness.get("effective_strategies", []),
                    "success_patterns": experience_patterns.get("success_patterns", []),
                },
                "adaptation_and_support_signals": {
                    "adaptive_mechanisms": technical_effectiveness.get("adaptive_mechanisms", ""),
                    "balance_strategies": technical_effectiveness.get("balance_strategies", ""),
                    "effective_ranges": parameter_patterns.get("effective_ranges", ""),
                    "adaptive_parameters": parameter_patterns.get("adaptive_parameters", ""),
                },
                "risk_and_budget_signals": {
                    "termination_conditions": parameter_patterns.get("termination_conditions", ""),
                    "failure_patterns": experience_patterns.get("failure_patterns", []),
                    "risk_controls": design_guidance.get("risk_controls", []),
                    "scalability_insights": experience_patterns.get("scalability_insights", ""),
                },
            }
        }
        return json.dumps(blueprint_context, ensure_ascii=False, indent=2)

    def _phase1_crossover_common_inputs(self, phase0_diagnosis: Dict[str, Any], include_diagnosis: bool = True) -> Dict[str, Any]:
        base_algorithm, other_algorithms = self._select_algorithms_with_probability_model()
        selection_reason = _prompt_text((self._last_crossover_sources or {}).get("selection_reason", ""))
        self._last_crossover_sources = {
            "primary": base_algorithm,
            "adapted": list(other_algorithms),
            "selection_reason": selection_reason,
        }
        data = {
            "primary": base_algorithm,
            "adapted": other_algorithms,
            "selection_reason": selection_reason,
            "profiles": self._get_selected_algorithms_semantic_profile_info(base_algorithm, other_algorithms),
            "source_codes": self._get_selected_algorithm_source_codes(base_algorithm, other_algorithms),
        }
        if include_diagnosis:
            data["diagnosis_json"] = self._build_phase1_crossover_diagnosis_context(phase0_diagnosis)
        return data

    def _phase1_mutation_common_inputs(self, phase0_diagnosis: Dict[str, Any], include_diagnosis: bool = True) -> Dict[str, str]:
        data = {"user_guide": self._get_user_innovation_focus()}
        if include_diagnosis:
            data["diagnosis_json"] = self._build_phase1_mutation_diagnosis_context(phase0_diagnosis)
        return data

    def _phase0_prompt_full_system(self, performance_indicators: Dict, history_stats: List) -> str:
        data = self._phase0_evidence_blocks(performance_indicators, history_stats)
        return f"""
Produce one diagnosis JSON object.

Rules:
- Use only measured evidence. Treat explanations of observed performance as plausible hypotheses, not verified causal claims, and identify associations requiring further validation.
- Rank every design-guidance list by expected solution-quality gain; each signal must identify its evidence, expected effect, and runtime or regression risk. Omit unsupported or redundant directions.
- Crossover identifies reusable strengths and lightweight complementarity, but does not choose parents or design a fusion.
- Mutation identifies a concrete bottleneck that can justify one bounded structural innovation, but does not design the new algorithm.
- Greedy identifies a concrete current-best hotspot where a bounded change is likely to improve quality without replacing its backbone.
- Diagnose only: do not select algorithms, design strategies, prescribe code, or write code. Treat repeated full-neighborhood search and stacked heavy frameworks as runtime failures under the 600-second evaluation limit.

Current performance indicators:
{data["performance"]}

Recent evolution history:
{data["history"]}

Active algorithm records:
{data["active"]}

Eliminated algorithm records:
{data["eliminated"]}

Output requirements:
- Return exactly one JSON object. No markdown. No explanations.

JSON schema:
{{
  "performance_insights": {{
    "top_performers_analysis": "Observed strengths and plausible explanations",
    "underperformers_analysis": "Observed failure patterns and plausible explanations",
    "algorithm_type_performance": "Useful performance differences across algorithm families"
  }},
  "technical_effectiveness": {{
    "effective_strategies": ["Reusable high-value mechanisms"],
    "adaptive_mechanisms": "Useful adaptive controls",
    "balance_strategies": "Effective exploration-exploitation patterns"
  }},
  "parameter_patterns": {{
    "effective_ranges": "Useful bounded ranges or scaling rules",
    "termination_conditions": "Effective stopping or budget rules",
    "adaptive_parameters": "Parameters that should adapt during search"
  }},
  "experience_patterns": {{
    "success_patterns": ["Reusable success patterns"],
    "failure_patterns": ["Patterns to avoid"],
    "scalability_insights": "Runtime and scale limits"
  }},
  "design_guidance": {{
    "mutation_opportunities": ["Bottleneck-linked structural innovation opportunities"],
    "crossover_directions": ["Promising backbone-plus-support fusion directions"],
    "greedy_opportunities": ["Low-risk hotspots on the current-best solver"],
    "risk_controls": ["Required safety and runtime boundaries"]
  }}
}}
"""

    def _phase0_prompt_no_phase1(self, performance_indicators: Dict, history_stats: List) -> str:
        data = self._phase0_evidence_blocks(performance_indicators, history_stats)
        return f"""
Produce one diagnosis JSON object.

Rules:
- Treat explanations of observed performance as plausible hypotheses, not verified causal claims, and identify associations requiring further validation.
- Stay at diagnosis level: record observed evidence for direct crossover, direct mutation, and greedy implementation.
- Focus on observed strengths and failure patterns, plausible explanations, operator effects, parameter patterns, and runtime or validity risks.
- Do not choose source algorithms, design a strategy, or write code.
- Phase 1 is removed: do not encode an implicit blueprint, operator sequence, architecture, parameter plan, trigger, fallback design, or implementation plan in any field.

Current performance indicators:
{data["performance"]}

Recent evolution history:
{data["history"]}

Active algorithm records:
{data["active"]}

Eliminated algorithm records:
{data["eliminated"]}

Output requirements:
- Put the single strongest observed signal first in each design_guidance list; later code generation receives only that first signal and the first hard risk boundary.
- Every design_guidance item may state only observed behavior, expected effect, and risk. It must not name an architecture, operator sequence, parameter value, trigger, implementation location, or fallback plan.
- Return exactly one JSON object. No markdown. No explanations.

JSON schema:
{{
  "performance_insights": {{
    "top_performers_analysis": "Observed strengths and plausible explanations",
    "underperformers_analysis": "Observed failure patterns and plausible explanations",
    "algorithm_type_performance": "Observed performance differences across algorithm families"
  }},
  "technical_effectiveness": {{
    "effective_strategies": ["Specific effective strategies"],
    "adaptive_mechanisms": "Observed useful adaptive mechanisms",
    "balance_strategies": "Observed exploration-exploitation balance patterns"
  }},
  "parameter_patterns": {{
    "effective_ranges": "Observed useful parameter ranges or scaling rules",
    "termination_conditions": "Observed effective stopping rules",
    "adaptive_parameters": "Parameters that should adapt during search"
  }},
  "experience_patterns": {{
    "success_patterns": ["Reusable success patterns"],
    "failure_patterns": ["Patterns to avoid"],
    "scalability_insights": "Problem-size or runtime scaling observations"
  }},
  "design_guidance": {{
    "mutation_opportunities": ["Observed mutation-relevant signal and expected effect; no design"],
    "crossover_directions": ["Observed complementarity signal and expected effect; no fusion plan"],
    "greedy_opportunities": ["Observed current-best weakness and expected effect; no edit plan"],
    "risk_controls": ["Observed hard risk boundary; no implementation prescription"]
  }}
}}
"""

    def _phase0_prompt_no_crossover(self, performance_indicators: Dict, history_stats: List) -> str:
        data = self._phase0_evidence_blocks(performance_indicators, history_stats)
        return f"""
Produce one diagnosis JSON object.

Rules:
- Use only the supplied evidence and measured scores.
- Stay at diagnosis level: extract reusable evidence for mutation and greedy implementation.
- Treat explanations of observed performance as plausible hypotheses, not verified causal claims, and identify associations requiring further validation.
- Focus on observed strengths and failure patterns, plausible explanations, operator effects, parameter patterns, and runtime or validity risks.
- Do not choose source algorithms, design a strategy, or write code.
- Crossover is removed: do not analyze parent complementarity, recommend parent pairs, or produce fusion guidance in any field.
- Treat every retained signal as behavior of one solver in isolation. Omit evidence whose benefit depends on combining algorithms instead of relabeling it as mutation, adaptation, or greedy guidance.

Current performance indicators:
{data["performance"]}

Recent evolution history:
{data["history"]}

Active algorithm records:
{data["active"]}

Eliminated algorithm records:
{data["eliminated"]}

Output requirements:
- Keep evidence concise and transferable.
- mutation_opportunities must point to diagnosed bottlenecks that justify architecture-level or structure-level innovation.
- greedy_opportunities must point to small direct-improvement opportunities on a strong current-best solver without changing its overall role.
- Do not carry crossover, parent-complementarity, recombination, or component-transplant guidance into any JSON field.
- design_guidance must stay at the opportunity-signal level; do not specify an architecture, operator sequence, or implementation plan.
- Return exactly one JSON object. No markdown. No explanations.

JSON schema:
{{
  "performance_insights": {{
    "top_performers_analysis": "Observed strengths and plausible explanations",
    "underperformers_analysis": "Observed failure patterns and plausible explanations",
    "algorithm_type_performance": "Observed performance differences across algorithm families"
  }},
  "technical_effectiveness": {{
    "effective_strategies": ["Observed single-solver strategies; exclude parent fusion and component transplant"],
    "adaptive_mechanisms": "Observed within-solver adaptation; exclude cross-algorithm transfer",
    "balance_strategies": "Observed single-solver exploration-exploitation patterns"
  }},
  "parameter_patterns": {{
    "effective_ranges": "Observed useful parameter ranges or scaling rules",
    "termination_conditions": "Observed effective stopping rules",
    "adaptive_parameters": "Parameters that should adapt during search"
  }},
  "experience_patterns": {{
    "success_patterns": ["Reusable success patterns"],
    "failure_patterns": ["Patterns to avoid"],
    "scalability_insights": "Problem-size or runtime scaling observations"
  }},
  "design_guidance": {{
    "mutation_opportunities": ["High-opportunity architecture-level or structure-level innovation directions"],
    "greedy_opportunities": ["Bounded direct-improvement opportunities for the current-best solver"],
    "risk_controls": ["Weak directions, failure risks, or hard constraints that later stages should avoid"]
  }}
}}
"""

    def _phase0_prompt_no_mutation(self, performance_indicators: Dict, history_stats: List) -> str:
        data = self._phase0_evidence_blocks(performance_indicators, history_stats)
        return f"""
Produce one diagnosis JSON object.

Rules:
- Use only the supplied evidence and measured scores.
- Stay at diagnosis level: extract reusable evidence for crossover and greedy implementation.
- Treat explanations of observed performance as plausible hypotheses, not verified causal claims, and identify associations requiring further validation.
- Focus on observed strengths and failure patterns, plausible explanations, operator effects, parameter patterns, and runtime or validity risks.
- Do not choose source algorithms, design a strategy, or write code.
- Mutation is removed: do not identify structural-innovation opportunities or encode mutation guidance in any field.
- Omit evidence whose benefit depends on route-changing perturbation, random injection, restart, a new operator, or a new search structure instead of relocating it to crossover, adaptation, diversity, or greedy fields.

Current performance indicators:
{data["performance"]}

Recent evolution history:
{data["history"]}

Active algorithm records:
{data["active"]}

Eliminated algorithm records:
{data["eliminated"]}

Output requirements:
- Keep evidence concise and transferable.
- crossover_directions must point to promising backbone-plus-support pairings, reusable operator combinations, or fusion-safe complementarity.
- greedy_opportunities must point to small direct-improvement opportunities on a strong current-best solver without changing its overall role.
- Do not carry structural innovation, standalone mutation-style route perturbation, random injection, restart, or mutation-rate guidance into any JSON field, including adaptive_parameters and effective_ranges.
- design_guidance must stay at the opportunity-signal level; do not specify an architecture, operator sequence, or implementation plan.
- Return exactly one JSON object. No markdown. No explanations.

JSON schema:
{{
  "performance_insights": {{
    "top_performers_analysis": "Observed strengths and plausible explanations",
    "underperformers_analysis": "Observed failure patterns and plausible explanations",
    "algorithm_type_performance": "Observed performance differences across algorithm families"
  }},
  "technical_effectiveness": {{
    "effective_strategies": ["Observed non-mutation strategies; exclude route perturbation, random injection, and restart"],
    "adaptive_mechanisms": "Observed non-mutation adaptation that does not alter tours through perturbation",
    "balance_strategies": "Observed balance patterns that do not depend on mutation-style diversification"
  }},
  "parameter_patterns": {{
    "effective_ranges": "Observed useful parameter ranges or scaling rules",
    "termination_conditions": "Observed effective stopping rules",
    "adaptive_parameters": "Non-mutation controls only; exclude mutation probability, strength, restart, and perturbation rules"
  }},
  "experience_patterns": {{
    "success_patterns": ["Reusable success patterns"],
    "failure_patterns": ["Patterns to avoid"],
    "scalability_insights": "Problem-size or runtime scaling observations"
  }},
  "design_guidance": {{
    "crossover_directions": ["High-opportunity component-fusion directions"],
    "greedy_opportunities": ["Bounded direct-improvement opportunities for the current-best solver"],
    "risk_controls": ["Weak directions, failure risks, or hard constraints that later stages should avoid"]
  }}
}}
"""

    def _phase0_prompt_no_greedy(self, performance_indicators: Dict, history_stats: List) -> str:
        data = self._phase0_evidence_blocks(performance_indicators, history_stats)
        return f"""
Produce one diagnosis JSON object.

Rules:
- Use only the supplied evidence and measured scores.
- Stay at diagnosis level: extract reusable evidence for crossover and mutation implementation.
- Treat explanations of observed performance as plausible hypotheses, not verified causal claims, and identify associations requiring further validation.
- Focus on observed strengths and failure patterns, plausible explanations, operator effects, parameter patterns, and runtime or validity risks.
- Do not choose source algorithms, design a strategy, or write code.
- Greedy refinement is removed: do not identify current-best hotspots or promote incumbent/elite post-refinement, best-improving local passes, improvement-triggered intensification, or equivalent local-refinement guidance in any field.
- Omit any signal whose benefit comes from objective-improving repair, completed-tour refinement, deterministic edge exchange, or local-search intensification instead of relocating it to crossover, mutation, adaptation, or risk-control fields.

Current performance indicators:
{data["performance"]}

Recent evolution history:
{data["history"]}

Active algorithm records:
{data["active"]}

Eliminated algorithm records:
{data["eliminated"]}

Output requirements:
- Keep evidence concise and transferable.
- crossover_directions must point to promising backbone-plus-support pairings, reusable operator combinations, or fusion-safe complementarity.
- mutation_opportunities must point to diagnosed bottlenecks that justify architecture-level or structure-level innovation.
- Exclude incumbent, elite, or candidate post-refinement, local-search passes, best-improving moves, and improvement-triggered intensification from every JSON field rather than relocating them to another section.
- design_guidance must stay at the opportunity-signal level; do not specify an architecture, operator sequence, or implementation plan.
- Return exactly one JSON object. No markdown. No explanations.

JSON schema:
{{
  "performance_insights": {{
    "top_performers_analysis": "Observed strengths and plausible explanations",
    "underperformers_analysis": "Observed failure patterns and plausible explanations",
    "algorithm_type_performance": "Observed performance differences across algorithm families"
  }},
  "technical_effectiveness": {{
    "effective_strategies": ["Observed non-refinement strategies; exclude local search and completed-tour improvement"],
    "adaptive_mechanisms": "Observed adaptation that does not trigger incumbent, elite, or candidate refinement",
    "balance_strategies": "Observed balance patterns that do not depend on greedy intensification"
  }},
  "parameter_patterns": {{
    "effective_ranges": "Observed useful parameter ranges or scaling rules",
    "termination_conditions": "Observed stopping rules excluding local-refinement convergence loops",
    "adaptive_parameters": "Controls that do not trigger objective-improving refinement"
  }},
  "experience_patterns": {{
    "success_patterns": ["Reusable success patterns"],
    "failure_patterns": ["Patterns to avoid"],
    "scalability_insights": "Problem-size or runtime scaling observations"
  }},
  "design_guidance": {{
    "mutation_opportunities": ["High-opportunity architecture-level or structure-level innovation directions"],
    "crossover_directions": ["High-opportunity component-fusion directions"],
    "risk_controls": ["Weak directions, failure risks, or hard constraints that later stages should avoid"]
  }}
}}
"""

    def _phase1_crossover_prompt_full_system(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_crossover_common_inputs(phase0_diagnosis, include_diagnosis=False)
        diagnosis_json = self._build_phase1_crossover_diagnosis_context_full_system(phase0_diagnosis)
        return f"""
Produce one fusion-strategy JSON object.

Rules:
- Use the supplied diagnosis, profiles, source code, scores, and fixed parent pair to design one new fusion strategy; do not reselect parents or write code.
- Use the highest-ranked compatible diagnosis signal. Keep the stronger parent as the executable backbone and transplant only behavior already justified by the selected parents.
- All JSON fields must describe the same compact fusion. Mutation and local-optimization fields may only specify subordinate parent-derived support inside that fusion, never an independent innovation or current-best refinement line.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: specify the state, operator behavior, data flow, triggers, parameters, validity, runtime controls, and fallback precisely enough for code generation without access to the diagnosis, profiles, scores, or parent source code.
- Prioritize solution quality, then runtime. Use finite controls comfortably below 600 seconds; cap any required while-loop at min(4*n, 200), and do not use exhaustive 3-opt/k-opt, repeated full neighborhoods, or stacked refinement phases.

Selected algorithms:
- Primary framework candidate: {data["primary"]}
- Fusion candidates: {data["adapted"]}
- Source-fit rationale: {data["selection_reason"] or "not available"}

Candidate algorithm profiles:
{data["profiles"]}

Selected algorithm source code:
{data["source_codes"]}

Supplied diagnosis JSON:
{diagnosis_json}

Return exactly one JSON object. No markdown. No explanations.
{self._phase1_crossover_json_schema(data["primary"], data["adapted"])}
"""

    def _phase1_crossover_prompt_no_phase0(self, phase0_diagnosis: Dict[str, Any]) -> str:
        del phase0_diagnosis
        data = self._phase1_crossover_common_inputs({}, include_diagnosis=False)
        return f"""
Produce one fusion-strategy JSON object.

Rules:
- Use only the fixed parent pair, selected profiles, source code, and measured scores to design one fusion strategy; do not reselect parents or write code.
- Phase 0 is removed: do not infer hidden bottlenecks, reconstruct library-wide lessons, compare unseen alternatives, or create diagnosis-derived opportunities or risk controls.
- Scores, profiles, and source code may only confirm that the fixed literal transfer exists; do not use them to derive a missing diagnosis, tune the transfer to a suspected weakness, or invent new controls.
- Use only explicitly recorded parent behavior. Keep the primary control flow and describe one literal compatible transfer already present in the adapted source.
- All fields must describe that direct transfer. Do not expand it into a broader redesign or multi-module hybrid.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the retained flow, literal transfer, controls, validity, and fallback so code generation needs no parent source code or other upstream material.

Selected algorithms:
- Primary framework candidate: {data["primary"]}
- Fusion candidates: {data["adapted"]}
- Source-fit rationale: {data["selection_reason"] or "not available"}

Candidate algorithm profiles:
{data["profiles"]}

Selected parent source code:
{data["source_codes"]}

Return exactly one JSON object. No markdown. No explanations.
{self._phase1_crossover_json_schema_no_phase0(data["primary"], data["adapted"])}
"""

    def _phase1_crossover_prompt_no_mutation(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_crossover_common_inputs(phase0_diagnosis)
        return f"""
Produce one fusion-strategy JSON object.

Rules:
- Use the supplied diagnosis, fixed parent pair, profiles, source code, and scores to design one fusion strategy; do not reselect parents or write code.
- Mutation is removed: do not use any standalone mutation-style route perturbation outside the parent fusion, random injection, restart, mutation-style diversification, a new operator, or structural innovation, even when present in a selected parent.
- Preserve the primary control flow and transfer only non-mutation parent behavior. Set techniques.mutation_method to "disabled: mutation ablated" and parameters.mutation_rate to "0"; diversity maintenance may use selection only and must not modify tours.
- If the adapted parent has no eligible non-mutation transfer, specify preservation of the primary flow and no transplant; do not compensate with another operator, restart, adaptive perturbation, or diversity mechanism.
- All fields must describe that same direct fusion with finite parent-derived controls.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the retained flow, literal transfer, controls, validity, and fallback so code generation needs no parent source code or other upstream material.

Selected algorithms:
- Primary framework candidate: {data["primary"]}
- Fusion candidates: {data["adapted"]}
- Source-fit rationale: {data["selection_reason"] or "not available"}

Candidate algorithm profiles:
{data["profiles"]}

Selected parent source code:
{data["source_codes"]}

Supplied diagnosis JSON:
{data["diagnosis_json"]}

Return exactly one JSON object. No markdown. No explanations.
{self._phase1_crossover_json_schema_no_mutation(data["primary"], data["adapted"])}
"""

    def _phase1_crossover_prompt_no_greedy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_crossover_common_inputs(phase0_diagnosis)
        return f"""
Produce one fusion-strategy JSON object.

Rules:
- Use the supplied diagnosis, fixed parent pair, profiles, source code, and scores to design one fusion strategy; do not reselect parents or write code.
- Greedy refinement is removed: do not use local search, deterministic improvement passes, incumbent/elite/candidate post-refinement, best-improving moves, improvement-triggered intensification, or local hotspot patches, even when present in a selected parent.
- Preserve one parent backbone and transfer only non-refinement behavior inside its ordinary search flow. Set techniques.local_optimization to "disabled: greedy ablated" and parameters.local_search_prob to "0".
- Repair may restore permutation validity only; it must not improve objective value. If no eligible non-refinement transfer exists, preserve the primary flow without inventing a substitute.
- All fields must describe that same fusion with finite parent-derived controls.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the retained flow, literal transfer, controls, validity, and fallback so code generation needs no parent source code or other upstream material.

Selected algorithms:
- Primary framework candidate: {data["primary"]}
- Fusion candidates: {data["adapted"]}
- Source-fit rationale: {data["selection_reason"] or "not available"}

Candidate algorithm profiles:
{data["profiles"]}

Selected parent source code:
{data["source_codes"]}

Supplied diagnosis JSON:
{data["diagnosis_json"]}

Return exactly one JSON object. No markdown. No explanations.
{self._phase1_crossover_json_schema_no_greedy(data["primary"], data["adapted"])}
"""

    def _phase1_mutation_prompt_full_system(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_mutation_common_inputs(phase0_diagnosis, include_diagnosis=False)
        diagnosis_json = self._build_phase1_mutation_diagnosis_context_full_system(phase0_diagnosis)
        user_guide_block = f"\nOptional user innovation guidance:\n{data['user_guide']}\n" if data["user_guide"] else ""
        return f"""
Produce one innovation-strategy JSON object.

Rules:
- Use the supplied diagnosis to design one genuinely new implementation-ready innovation strategy; optional user guidance may only narrow scope, and no code may be written.
- Use the highest-ranked supported bottleneck and build one structural innovation around one executable state and operator flow.
- All JSON fields must describe that same innovation. Supporting optimization may only make the innovation executable and competitive, never turn it into parent fusion or current-best refinement.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: specify the state, operators, data flow, triggers, parameters, validity, runtime controls, and fallback precisely enough for code generation without access to the diagnosis or other upstream material.
- Prioritize solution quality, then runtime. Use finite controls comfortably below 600 seconds; cap any required while-loop at min(4*n, 200), and do not use exhaustive 3-opt/k-opt, repeated full neighborhoods, stacked local searches, or population-by-full-neighborhood work.

Supplied diagnosis JSON:
{diagnosis_json}{user_guide_block}
Return exactly one JSON object. No markdown. No explanations.
{self._phase1_mutation_json_schema("Brief technical rationale grounded in the supplied diagnosis")}
"""

    def _phase1_mutation_prompt_no_phase0(self, phase0_diagnosis: Dict[str, Any]) -> str:
        del phase0_diagnosis
        return f"""
Produce one innovation-strategy JSON object.

Rules:
- Phase 0 is removed. Define one direct structural change from general TSP knowledge without inferring library strengths, failure causes, bottlenecks, parameter patterns, or missing evidence.
- Do not compare alternatives or simulate a diagnosis. All fields must describe the same direct change and must state that no evidence-backed bottleneck was supplied.
- Do not tune the change to the current library, current-best code, or inferred failure pattern; use only fixed finite controls derived from n.
- Keep the change finite, executable, and bounded; do not expand it into a multi-mechanism architecture.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the state, operator flow, controls, validity, and fallback so code generation needs no upstream material.

Return exactly one JSON object. No markdown. No explanations.
{self._phase1_mutation_json_schema_no_phase0()}
"""

    def _phase1_mutation_prompt_no_crossover(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_mutation_common_inputs(phase0_diagnosis)
        user_guide_block = f"\nOptional user innovation guidance:\n{data['user_guide']}\n" if data["user_guide"] else ""
        return f"""
Produce one innovation-strategy JSON object.

Rules:
- Use the supplied diagnosis to design one implementation-ready innovation strategy; optional user guidance may only narrow scope, and no code may be written.
- Crossover is removed: do not select or fuse parents, transplant a second algorithm's behavior, or combine named frameworks.
- Ignore any optional guidance that requests a parent pair, named-framework combination, component transplant, or recombination; do not recreate crossover under adaptation or hybridization wording.
- Define one bottleneck-driven structural change inside one self-contained backbone; all fields must describe that same change.
- Keep the operator flow and controls finite and directly executable.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the state, operator flow, controls, validity, and fallback so code generation needs no diagnosis or other upstream material.

Supplied diagnosis JSON:
{data["diagnosis_json"]}{user_guide_block}
Return exactly one JSON object. No markdown. No explanations.
{self._phase1_mutation_json_schema_no_crossover()}
"""

    def _phase1_mutation_prompt_no_greedy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        data = self._phase1_mutation_common_inputs(phase0_diagnosis)
        user_guide_block = f"\nOptional user innovation guidance:\n{data['user_guide']}\n" if data["user_guide"] else ""
        return f"""
Produce one innovation-strategy JSON object.

Rules:
- Use the supplied diagnosis to design one implementation-ready innovation strategy; optional user guidance may only narrow scope, and no code may be written.
- Greedy refinement is removed: do not use local search, deterministic improvement passes, incumbent/elite/candidate post-refinement, best-improving moves, improvement-triggered intensification, or a local hotspot patch.
- core_innovations.novel_optimization may only support the new exploratory mechanism without improving a completed tour; it must not recreate a local-refinement stage.
- Validity repair may only remove duplicates or restore a permutation; it must not select lower-cost moves, improve edges, or act as hidden local search.
- Define one exploratory structural change inside one self-contained backbone; all fields must describe that same change rather than a refinement pipeline.
- Keep the operator flow and controls finite and directly executable.
- {PHASE1_IMPLEMENTABILITY_RULE}
- Make the JSON self-contained: fully specify the state, operator flow, controls, validity, and fallback so code generation needs no diagnosis or other upstream material.

Supplied diagnosis JSON:
{data["diagnosis_json"]}{user_guide_block}
Return exactly one JSON object. No markdown. No explanations.
{self._phase1_mutation_json_schema_no_greedy()}
"""

    def _phase1_crossover_json_schema(self, primary: str, adapted: List[str]) -> str:
        return f"""
JSON schema:
{{
  "source_algorithms": {{
    "primary": "{primary}",
    "adapted": {json.dumps(adapted, ensure_ascii=False)},
    "selection_reason": "Why this pair is complementary"
  }},
  "strategy_name": "Concise snake_case fusion name, maximum 48 characters",
  "architecture": {{
    "main_framework": "Main backbone",
    "integration_method": "How components are integrated",
    "execution_flow": ["Ordered executable steps"],
    "operator_roles": ["Role of each operator"],
    "repair_and_validity": "Permutation preservation or repair",
    "fallback_rule": "Fallback when fusion cannot apply"
  }},
  "techniques": {{
    "search_strategy": "Search method and reason",
    "mutation_method": "Mutation role",
    "local_optimization": "Local optimization role",
    "adaptive_mechanism": "Adaptive control"
  }},
  "parameters": {{
    "mutation_rate": "Mutation-rate rule",
    "local_search_prob": "Local-search frequency rule",
    "population_size": "Problem-size-based population rule",
    "termination": "Finite stopping rule"
  }},
  "implementation_hints": {{
    "backbone_flow": "Implementation-ready backbone flow",
    "performance_anchors": ["Behaviors that must be preserved"],
    "component_transplants": ["Borrowed components worth implementing"],
    "trigger_rules": "Support-operator activation rules",
    "runtime_budget_controls": ["Runtime caps or simplifications"],
    "failure_prevention": ["Critical failure-prevention rules"]
  }},
  "experience_application": {{
    "diversity_maintenance": "Diversity mechanism",
    "exploration_exploitation_balance": "Exploration-exploitation control"
  }}
}}
"""

    def _phase1_mutation_json_schema(self, theoretical_basis_text: str) -> str:
        return f"""
JSON schema:
{{
  "innovation_name": "Concise snake_case innovation name, maximum 48 characters",
  "problem_focus": {{
    "targeted_bottlenecks": "Bottlenecks addressed",
    "technical_breakthroughs": "Structural changes addressing them"
  }},
  "core_innovations": {{
    "new_search_mechanism": "Primary new search mechanism",
    "novel_optimization": "Supporting optimization technique",
    "advanced_adaptation": "Bounded adaptive control",
    "theoretical_basis": "{theoretical_basis_text}"
  }},
  "parameter_system": {{
    "robust_design": "Bounded parameter design",
    "intelligent_adaptation": "Adaptive parameter logic",
    "convergence_innovation": "Convergence or early-stop rule"
  }},
  "implementation_hints": {{
    "primary_state_structure": "State structure carrying the innovation",
    "key_operator_pipeline": ["Ordered executable operators"],
    "performance_anchors": ["Behaviors that must be preserved"],
    "runtime_budget_controls": ["Runtime caps or simplifications"],
    "validity_and_repair": ["Permutation preservation or repair"],
    "fallback_rule": "Fallback when innovation cannot safely apply"
  }}
}}
"""

    def _phase1_crossover_json_schema_no_phase0(self, primary: str, adapted: List[str]) -> str:
        return self._render_crossover_ablation_json_schema(
            primary,
            adapted,
            {
                "selection_reason": "Fixed source-pair reason already recorded; do not infer diagnosis evidence",
                "integration_method": "One literal compatible transfer already present in the adapted source",
                "mutation_method": "Existing parent mutation role only; do not infer or add a new role",
                "local_optimization": "Existing parent local-optimization role only; do not infer or add a new role",
                "mutation_rate": "Existing parent constant or 0; no diagnosis-based tuning",
                "local_search_prob": "Existing parent constant or 0; no diagnosis-based tuning",
                "component_transplants": "Exactly the literal compatible transfer from the adapted source",
                "diversity_maintenance": "Existing parent behavior only; no diagnosis-derived mechanism",
            },
        )

    def _phase1_crossover_json_schema_no_mutation(self, primary: str, adapted: List[str]) -> str:
        return self._render_crossover_ablation_json_schema(
            primary,
            adapted,
            {
                "selection_reason": "Why the fixed pair supports a non-mutation transfer",
                "integration_method": "How one non-mutation parent component is integrated",
                "mutation_method": "disabled: mutation ablated",
                "local_optimization": "Parent-derived local-optimization role, if present",
                "mutation_rate": "0",
                "local_search_prob": "Finite parent-derived local-search rule",
                "component_transplants": "Non-mutation parent components only",
                "diversity_maintenance": "Selection-only diversity control that never modifies a tour",
            },
        )

    def _phase1_crossover_json_schema_no_greedy(self, primary: str, adapted: List[str]) -> str:
        return self._render_crossover_ablation_json_schema(
            primary,
            adapted,
            {
                "selection_reason": "Why the fixed pair supports a non-refinement transfer",
                "integration_method": "How one non-refinement parent component is integrated",
                "mutation_method": "Parent-derived mutation role, if present",
                "local_optimization": "disabled: greedy ablated",
                "mutation_rate": "Finite parent-derived mutation-rate rule",
                "local_search_prob": "0",
                "component_transplants": "Non-refinement parent components only",
                "diversity_maintenance": "Non-refinement diversity mechanism",
            },
        )

    def _render_crossover_ablation_json_schema(
        self,
        primary: str,
        adapted: List[str],
        descriptions: Dict[str, str],
    ) -> str:
        return f"""
Type contract: every placeholder shown as quoted text must be returned as a JSON string. Keep numeric-looking parameter values quoted.

JSON schema:
{{
  "source_algorithms": {{
    "primary": "{primary}",
    "adapted": {json.dumps(adapted, ensure_ascii=False)},
    "selection_reason": "{descriptions['selection_reason']}"
  }},
  "strategy_name": "Concise snake_case fusion name, maximum 48 characters",
  "architecture": {{
    "main_framework": "Retained primary-source backbone",
    "integration_method": "{descriptions['integration_method']}",
    "execution_flow": ["Ordered executable steps for the retained backbone and eligible transfer"],
    "operator_roles": ["Role of each retained operator"],
    "repair_and_validity": "Permutation-validity repair only within the stated ablation boundary",
    "fallback_rule": "Return the valid retained primary flow when the eligible transfer cannot apply"
  }},
  "techniques": {{
    "search_strategy": "Retained backbone search method",
    "mutation_method": "{descriptions['mutation_method']}",
    "local_optimization": "{descriptions['local_optimization']}",
    "adaptive_mechanism": "Finite retained control that does not replace the ablated component"
  }},
  "parameters": {{
    "mutation_rate": "{descriptions['mutation_rate']}",
    "local_search_prob": "{descriptions['local_search_prob']}",
    "population_size": "Problem-size-based retained population rule",
    "termination": "Finite retained stopping rule"
  }},
  "implementation_hints": {{
    "backbone_flow": "Implementation-ready retained primary flow",
    "performance_anchors": ["Retained primary behaviors that must not change"],
    "component_transplants": ["{descriptions['component_transplants']}"],
    "trigger_rules": "Existing finite activation rules only",
    "runtime_budget_controls": ["Finite caps for the retained flow"],
    "failure_prevention": ["Do not recreate the ablated component in another field or operator"]
  }},
  "experience_application": {{
    "diversity_maintenance": "{descriptions['diversity_maintenance']}",
    "exploration_exploitation_balance": "Balance using only retained components"
  }}
}}
"""

    def _phase1_mutation_json_schema_no_phase0(self) -> str:
        return self._render_mutation_ablation_json_schema(
            {
                "target": "No Phase 0 diagnosis supplied; state one general TSP limitation only",
                "breakthrough": "One direct structural change not tailored to library evidence",
                "mechanism": "One fixed finite search mechanism based only on general TSP knowledge",
                "optimization": "Minimal support required to execute that mechanism; no inferred hotspot",
                "adaptation": "Problem-size-derived finite control only",
                "basis": "General TSP rationale only; do not claim diagnosis evidence",
                "anchors": "Generic validity and runtime behavior only",
            },
        )

    def _phase1_mutation_json_schema_no_crossover(self) -> str:
        return self._render_mutation_ablation_json_schema(
            {
                "target": "One diagnosis-supported bottleneck for a single self-contained solver",
                "breakthrough": "One structural change inside one backbone; no fusion or transplant",
                "mechanism": "One self-contained new search mechanism",
                "optimization": "Support for the same mechanism without combining another framework",
                "adaptation": "Bounded within-solver control; no parent or component transfer",
                "basis": "Rationale grounded in the supplied diagnosis without crossover",
                "anchors": "Single-backbone behaviors that must be preserved",
            },
        )

    def _phase1_mutation_json_schema_no_greedy(self) -> str:
        return self._render_mutation_ablation_json_schema(
            {
                "target": "One diagnosis-supported exploration bottleneck excluding refinement hotspots",
                "breakthrough": "One exploratory structural change; no completed-tour improvement stage",
                "mechanism": "One exploratory new search mechanism",
                "optimization": "Non-refinement support only; no local search or objective-improving pass",
                "adaptation": "Bounded control for the exploratory mechanism, not greedy intensification",
                "basis": "Rationale grounded in the supplied diagnosis without greedy refinement",
                "anchors": "Non-refinement behaviors that must be preserved",
            },
        )

    def _render_mutation_ablation_json_schema(self, descriptions: Dict[str, str]) -> str:
        return f"""
Type contract: every placeholder shown as quoted text must be returned as a JSON string. In particular, primary_state_structure must be one JSON string, not an object or array.

JSON schema:
{{
  "innovation_name": "Concise snake_case innovation name, maximum 48 characters",
  "problem_focus": {{
    "targeted_bottlenecks": "{descriptions['target']}",
    "technical_breakthroughs": "{descriptions['breakthrough']}"
  }},
  "core_innovations": {{
    "new_search_mechanism": "{descriptions['mechanism']}",
    "novel_optimization": "{descriptions['optimization']}",
    "advanced_adaptation": "{descriptions['adaptation']}",
    "theoretical_basis": "{descriptions['basis']}"
  }},
  "parameter_system": {{
    "robust_design": "Finite parameter rules for the retained mechanism",
    "intelligent_adaptation": "Only the bounded adaptation allowed above",
    "convergence_innovation": "Finite stopping rule without replacing the ablated component"
  }},
  "implementation_hints": {{
    "primary_state_structure": "State structure carrying only the retained innovation",
    "key_operator_pipeline": ["Ordered operators for that one innovation"],
    "performance_anchors": ["{descriptions['anchors']}"],
    "runtime_budget_controls": ["Finite caps or simplifications"],
    "validity_and_repair": ["Permutation repair only; do not recreate the ablated component"],
    "fallback_rule": "Return the last valid incumbent without adding a substitute mechanism"
  }}
}}
"""

    def select_crossover_sources_without_phase1(self) -> Dict[str, Any]:
        """Select crossover sources without generating a fusion-strategy plan."""
        algorithm_names = [
            str(name).strip()
            for name in self.algorithm_library.get_algorithm_names()
            if str(name).strip() and self.algorithm_library.algorithm_exists(str(name).strip())
        ]
        if len(algorithm_names) < 2:
            raise RuntimeError("Direct crossover generation requires at least two active source algorithms")

        selected = random.sample(algorithm_names, 2)
        primary = selected[0]
        adapted = [selected[1]]
        return {
            "primary": primary,
            "adapted": adapted,
        }

    def _build_crossover_prompt_without_phase1(
        self, diagnosis: Dict[str, Any], sources: Dict[str, Any]
    ) -> str:
        primary = sources.get("primary", "")
        adapted = sources.get("adapted", [])
        source_codes = self._get_selected_algorithm_source_codes(primary, adapted)
        diagnosis_json = self._build_minimal_no_phase1_guidance(diagnosis or {}, "crossover")
        contract = self._phase2_ablation_code_contract(
            "Crossover/Fusion Track Algorithm",
            [
                f"Primary source: {primary}",
                f"Adapted source: {adapted[0] if adapted else ''}",
                "Modify the primary source directly with compatible code already present in the adapted source.",
            ],
        )
        return f"""
Implement one bounded fusion solver directly from the selected parent code and one observed diagnosis signal.

Selected parent pair:
- primary_source: {primary}
- adapted_source: {adapted[0] if adapted else ''}

Selected parent source code:
{source_codes}

Diagnosis guidance:
{diagnosis_json}

Requirements:
- Work only from the selected parent code and the single observed signal above.
- Parent selection is already fixed; do not reselect or replace the chosen sources.
- Phase 1 is removed: do not create or infer a blueprint, rank mechanisms, compare integration alternatives, redesign control flow, or invent an operator, parameter, trigger, fallback, or staged plan.
- In source order, transfer the first directly compatible adapted-parent mechanism into an already existing corresponding role in the primary code. Do not optimize the transfer or choose a different mechanism because it appears stronger.
- Preserve both source mechanisms' existing constants and bounds. If no literal transfer fits, return the valid primary solver without adding a substitute.
{contract}
"""

    def _build_mutation_prompt_without_phase1(self, diagnosis: Dict[str, Any]) -> str:
        diagnosis_json = self._build_minimal_no_phase1_guidance(diagnosis or {}, "mutation")
        contract = self._phase2_ablation_code_contract(
            "Mutation/Innovation Track Algorithm",
            [
                "Apply one diagnosis-supported structural change directly while coding.",
            ],
        )
        return f"""
Implement one bounded innovation solver directly from one observed diagnosis signal.

Diagnosis guidance:
{diagnosis_json}

Requirements:
- Use only the single observed signal above.
- Phase 1 is removed: do not create or infer a blueprint, architecture, operator pipeline, parameter plan, trigger system, fallback design, staged control, or compare alternatives before coding.
- Use deterministic nearest-neighbor construction as the fixed backbone; do not choose or invent another framework.
- Translate the signal literally into one inline bounded edit only when it names a concrete operation. Use only constants explicitly present in the signal; do not infer or tune missing values.
- If literal translation is impossible, keep the fixed backbone. Do not reinterpret the signal, add helpers or support mechanisms, or design a substitute.
{contract}
"""

    def _phase2_crossover_fields(self, crossover_strategy: Dict[str, Any]) -> Dict[str, Any]:
        architecture = crossover_strategy.get("architecture", {})
        techniques = crossover_strategy.get("techniques", {})
        parameters = crossover_strategy.get("parameters", {})
        implementation_hints = crossover_strategy.get("implementation_hints", {})
        experience = crossover_strategy.get("experience_application", {})
        sources = crossover_strategy.get("source_algorithms", {})
        flow = architecture.get("execution_flow", [])
        operator_roles = architecture.get("operator_roles", [])
        component_transplants = implementation_hints.get("component_transplants", [])
        return {
            "strategy_name": crossover_strategy.get("strategy_name", ""),
            "sources": sources,
            "selection_reason": sources.get("selection_reason", ""),
            "main_framework": architecture.get("main_framework", ""),
            "integration_method": architecture.get("integration_method", ""),
            "execution_flow": flow if isinstance(flow, list) else [str(flow)],
            "operator_roles": operator_roles if isinstance(operator_roles, list) else [str(operator_roles)],
            "repair_and_validity": architecture.get("repair_and_validity", ""),
            "fallback_rule": architecture.get("fallback_rule", ""),
            "search_strategy": techniques.get("search_strategy", ""),
            "mutation_method": techniques.get("mutation_method", ""),
            "local_optimization": techniques.get("local_optimization", ""),
            "adaptive_mechanism": techniques.get("adaptive_mechanism", ""),
            "mutation_rate": parameters.get("mutation_rate", ""),
            "local_search_rule": parameters.get("local_search_prob", ""),
            "population_size_rule": parameters.get("population_size", ""),
            "termination_rule": parameters.get("termination", ""),
            "backbone_flow": implementation_hints.get("backbone_flow", ""),
            "performance_anchors": implementation_hints.get("performance_anchors", []),
            "component_transplants": component_transplants if isinstance(component_transplants, list) else [str(component_transplants)],
            "trigger_rules": implementation_hints.get("trigger_rules", ""),
            "runtime_budget_controls": _prompt_scalar_or_list(implementation_hints.get("runtime_budget_controls", "")),
            "failure_prevention": _prompt_scalar_or_list(implementation_hints.get("failure_prevention", "")),
            "diversity_maintenance": experience.get("diversity_maintenance", ""),
            "exploration_exploitation_balance": experience.get("exploration_exploitation_balance", ""),
        }

    def _phase2_mutation_fields(self, mutation_strategy: Dict[str, Any]) -> Dict[str, Any]:
        problem_focus = mutation_strategy.get("problem_focus", {})
        core_innovations = mutation_strategy.get("core_innovations", {})
        parameter_system = mutation_strategy.get("parameter_system", {})
        implementation_hints = mutation_strategy.get("implementation_hints", {})
        operator_pipeline = implementation_hints.get("key_operator_pipeline", [])
        return {
            "innovation_name": mutation_strategy.get("innovation_name", ""),
            "targeted_bottlenecks": problem_focus.get("targeted_bottlenecks", ""),
            "technical_breakthroughs": problem_focus.get("technical_breakthroughs", ""),
            "new_search_mechanism": core_innovations.get("new_search_mechanism", ""),
            "novel_optimization": core_innovations.get("novel_optimization", ""),
            "advanced_adaptation": core_innovations.get("advanced_adaptation", ""),
            "theoretical_basis": core_innovations.get("theoretical_basis", ""),
            "robust_design": parameter_system.get("robust_design", ""),
            "intelligent_adaptation": parameter_system.get("intelligent_adaptation", ""),
            "convergence_innovation": parameter_system.get("convergence_innovation", ""),
            "primary_state_structure": implementation_hints.get("primary_state_structure", ""),
            "key_operator_pipeline": operator_pipeline if isinstance(operator_pipeline, list) else [str(operator_pipeline)],
            "performance_anchors": implementation_hints.get("performance_anchors", []),
            "runtime_budget_controls": _prompt_scalar_or_list(implementation_hints.get("runtime_budget_controls", "")),
            "validity_and_repair": _prompt_scalar_or_list(implementation_hints.get("validity_and_repair", "")),
            "fallback_rule": implementation_hints.get("fallback_rule", ""),
        }

    def _build_no_phase0_crossover_phase2_brief(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        return "\n".join([
            "Fixed fusion decision without Phase 0 diagnosis:",
            f"- strategy_name: {f['strategy_name']}",
            f"- primary_source: {f['sources'].get('primary', '')}",
            f"- adapted_source: {', '.join(f['sources'].get('adapted', [])) or 'none'}",
            f"- retained_primary_flow: {f['backbone_flow']}",
            f"- literal_parent_transfer: {f['integration_method']}",
            "- execution_flow:",
            self._format_prompt_list(f["execution_flow"]),
            "- eligible_component_transplants:",
            self._format_prompt_list(f["component_transplants"]),
            f"- existing_mutation_role: {f['mutation_method']}",
            f"- existing_local_optimization_role: {f['local_optimization']}",
            f"- mutation_rate: {f['mutation_rate']}",
            f"- local_search_rule: {f['local_search_rule']}",
            f"- termination_rule: {f['termination_rule']}",
            f"- repair_and_validity: {f['repair_and_validity']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _build_no_mutation_crossover_phase2_brief(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        return "\n".join([
            "Non-mutation fusion decision:",
            f"- strategy_name: {f['strategy_name']}",
            f"- primary_source: {f['sources'].get('primary', '')}",
            f"- adapted_source: {', '.join(f['sources'].get('adapted', [])) or 'none'}",
            f"- retained_primary_flow: {f['backbone_flow']}",
            f"- non_mutation_transfer: {f['integration_method']}",
            "- execution_flow:",
            self._format_prompt_list(f["execution_flow"]),
            "- non_mutation_component_transplants:",
            self._format_prompt_list(f["component_transplants"]),
            f"- mutation_method: {f['mutation_method']}",
            f"- mutation_rate: {f['mutation_rate']}",
            f"- retained_local_optimization: {f['local_optimization']}",
            f"- retained_adaptive_control: {f['adaptive_mechanism']}",
            f"- selection_only_diversity: {f['diversity_maintenance']}",
            f"- repair_and_validity: {f['repair_and_validity']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _build_no_greedy_crossover_phase2_brief(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        return "\n".join([
            "Non-refinement fusion decision:",
            f"- strategy_name: {f['strategy_name']}",
            f"- primary_source: {f['sources'].get('primary', '')}",
            f"- adapted_source: {', '.join(f['sources'].get('adapted', [])) or 'none'}",
            f"- retained_primary_flow: {f['backbone_flow']}",
            f"- non_refinement_transfer: {f['integration_method']}",
            "- execution_flow:",
            self._format_prompt_list(f["execution_flow"]),
            "- non_refinement_component_transplants:",
            self._format_prompt_list(f["component_transplants"]),
            f"- retained_mutation_role: {f['mutation_method']}",
            f"- local_optimization: {f['local_optimization']}",
            f"- local_search_rule: {f['local_search_rule']}",
            f"- retained_adaptive_control: {f['adaptive_mechanism']}",
            f"- repair_and_validity: {f['repair_and_validity']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _build_no_phase0_mutation_phase2_brief(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        return "\n".join([
            "Fixed innovation decision without Phase 0 diagnosis:",
            f"- innovation_name: {f['innovation_name']}",
            f"- general_problem_focus: {f['targeted_bottlenecks']}",
            f"- direct_structural_change: {f['technical_breakthroughs']}",
            f"- primary_state_structure: {f['primary_state_structure']}",
            "- fixed_operator_pipeline:",
            self._format_prompt_list(f["key_operator_pipeline"]),
            f"- fixed_search_mechanism: {f['new_search_mechanism']}",
            f"- minimal_execution_support: {f['novel_optimization']}",
            f"- problem_size_control: {f['advanced_adaptation']}",
            f"- general_tsp_basis: {f['theoretical_basis']}",
            f"- finite_parameter_design: {f['robust_design']}",
            f"- termination_rule: {f['convergence_innovation']}",
            f"- validity_and_repair: {f['validity_and_repair']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _build_no_crossover_mutation_phase2_brief(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        return "\n".join([
            "Single-backbone innovation decision:",
            f"- innovation_name: {f['innovation_name']}",
            f"- targeted_bottleneck: {f['targeted_bottlenecks']}",
            f"- single_backbone_structural_change: {f['technical_breakthroughs']}",
            f"- primary_state_structure: {f['primary_state_structure']}",
            "- single_backbone_operator_pipeline:",
            self._format_prompt_list(f["key_operator_pipeline"]),
            f"- new_search_mechanism: {f['new_search_mechanism']}",
            f"- same_mechanism_support: {f['novel_optimization']}",
            f"- within_solver_adaptation: {f['advanced_adaptation']}",
            f"- parameter_design: {f['robust_design']}",
            f"- termination_rule: {f['convergence_innovation']}",
            f"- validity_and_repair: {f['validity_and_repair']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _build_no_greedy_mutation_phase2_brief(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        return "\n".join([
            "Exploratory non-refinement innovation decision:",
            f"- innovation_name: {f['innovation_name']}",
            f"- exploration_bottleneck: {f['targeted_bottlenecks']}",
            f"- exploratory_structural_change: {f['technical_breakthroughs']}",
            f"- primary_state_structure: {f['primary_state_structure']}",
            "- exploratory_operator_pipeline:",
            self._format_prompt_list(f["key_operator_pipeline"]),
            f"- new_search_mechanism: {f['new_search_mechanism']}",
            f"- non_refinement_support: {f['novel_optimization']}",
            f"- exploratory_adaptation: {f['advanced_adaptation']}",
            f"- finite_parameter_design: {f['robust_design']}",
            f"- termination_rule: {f['convergence_innovation']}",
            f"- validity_only_repair: {f['validity_and_repair']}",
            f"- fallback_rule: {f['fallback_rule']}",
        ])

    def _phase2_crossover_prompt_full_system(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        strategy_brief = self._build_full_system_crossover_phase2_brief(crossover_strategy)
        contract = self._phase2_code_contract(
            "Crossover/Fusion Track Algorithm",
            [
                f"Main framework: {f['main_framework']}",
                f"Integration method: {f['integration_method']}",
                f"Backbone flow: {f['backbone_flow']}",
            ],
        )
        return f"""
Implement the supplied fusion strategy as one new algorithm.

Fusion strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement the supplied backbone flow and justified transplant as one solver; do not reselect parents or redesign the strategy.
- Treat the JSON fields as one coherent implementation. Do not create a separate module for every field or mechanically stack every mentioned technique.
- Use every strategy field according to its role: realize every executable decision in the same solver, and use rationale fields only to preserve design intent. Do not omit, replace, or redesign any executable strategy decision.
{contract}
"""

    def _phase2_crossover_prompt_no_phase0(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        strategy_brief = self._build_no_phase0_crossover_phase2_brief(crossover_strategy)
        contract = self._phase2_ablation_code_contract(
            "Crossover/Fusion Track Algorithm",
            [
                f"Main framework: {f['main_framework']}",
                f"Integration method: {f['integration_method']}",
                f"Backbone flow: {f['backbone_flow']}",
            ],
        )
        return f"""
Implement the supplied fusion strategy as code only.

Fusion strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without reselecting parents or redesigning the strategy.
- Phase 0 is removed: do not infer hidden bottlenecks, reconstruct library evidence, or improve the strategy using source-code analysis.
- Treat the strategy as the complete decision: implement only its literal primary flow, transfer, constants, and bounds. Do not tune it, fill perceived gaps, add unsupported alternatives, or introduce extra modules.
{contract}
"""

    def _phase2_crossover_prompt_no_mutation(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        strategy_brief = self._build_no_mutation_crossover_phase2_brief(crossover_strategy)
        contract = self._phase2_ablation_code_contract(
            "Crossover/Fusion Track Algorithm",
            [
                f"Main framework: {f['main_framework']}",
                f"Integration method: {f['integration_method']}",
                f"Backbone flow: {f['backbone_flow']}",
            ],
        )
        return f"""
Implement the supplied fusion strategy as code only.

Fusion strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without reselecting parents or redesigning the strategy.
- Mutation is removed: mutation_method must remain disabled and mutation_rate must remain zero. Do not implement any standalone mutation-style route perturbation outside the parent fusion, random injection, restart, mutation-style diversification, a new operator, or structural innovation from either parent.
- Implement only the primary flow and literal non-mutation parent transfer named in the strategy. If that transfer cannot be implemented without mutation behavior, keep the primary flow; do not reinterpret selection, adaptation, diversity, repair, or fallback as mutation compensation.
{contract}
"""

    def _phase2_crossover_prompt_no_greedy(self, crossover_strategy: Dict[str, Any]) -> str:
        f = self._phase2_crossover_fields(crossover_strategy)
        strategy_brief = self._build_no_greedy_crossover_phase2_brief(crossover_strategy)
        contract = self._phase2_ablation_code_contract(
            "Crossover/Fusion Track Algorithm",
            [
                f"Main framework: {f['main_framework']}",
                f"Integration method: {f['integration_method']}",
                f"Backbone flow: {f['backbone_flow']}",
            ],
        )
        return f"""
Implement the supplied fusion strategy as code only.

Fusion strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without reselecting parents or redesigning the strategy.
- Greedy refinement is removed: local_optimization must remain disabled and local_search_rule must remain zero. Do not implement local search, deterministic improvement passes, or incumbent/elite/candidate refinement from either parent.
- Repair may restore permutation validity only and must not compare route cost. Implement only non-refinement complementary behavior inside the normal parent-fusion flow; do not reinterpret selection, repair, fallback, adaptation, or acceptance as greedy compensation.
{contract}
"""

    def _phase2_mutation_prompt_full_system(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        strategy_brief = self._build_full_system_mutation_phase2_brief(mutation_strategy)
        contract = self._phase2_code_contract(
            "Mutation/Innovation Track Algorithm",
            [
                f"Targeted bottlenecks: {f['targeted_bottlenecks']}",
                f"Primary state structure: {f['primary_state_structure']}",
            ],
        )
        return f"""
Implement the supplied innovation strategy as one new algorithm.

Innovation strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement the named state, operator flow, and structural innovation as one new solver without re-diagnosing or redesigning it.
- Treat the JSON fields as one coherent implementation. Adaptation and optimization fields constrain the same innovation; they are not invitations to add separate modules.
- Use every strategy field according to its role: realize every executable decision in the same solver, and use rationale fields only to preserve design intent. Do not omit, replace, or redesign any executable strategy decision.
{contract}
"""

    def _phase2_mutation_prompt_no_phase0(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        strategy_brief = self._build_no_phase0_mutation_phase2_brief(mutation_strategy)
        contract = self._phase2_ablation_code_contract(
            "Mutation/Innovation Track Algorithm",
            [
                f"Targeted bottlenecks: {f['targeted_bottlenecks']}",
                f"Primary state structure: {f['primary_state_structure']}",
            ],
        )
        return f"""
Implement the supplied innovation strategy as code only.

Innovation strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without re-diagnosing or redesigning it.
- Phase 0 is removed: do not infer hidden bottlenecks, reconstruct library evidence, or improve the strategy through code-level diagnosis.
- Treat the strategy as the complete decision: implement only its literal state, structural change, constants, and bounds. Do not tune it, fill perceived gaps, add unsupported alternatives, or introduce extra modules.
{contract}
"""

    def _phase2_mutation_prompt_no_crossover(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        strategy_brief = self._build_no_crossover_mutation_phase2_brief(mutation_strategy)
        contract = self._phase2_ablation_code_contract(
            "Mutation/Innovation Track Algorithm",
            [
                f"Targeted bottlenecks: {f['targeted_bottlenecks']}",
                f"Primary state structure: {f['primary_state_structure']}",
            ],
        )
        return f"""
Implement the supplied innovation strategy as code only.

Innovation strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without re-diagnosing or redesigning it.
- Crossover is removed: use one self-contained backbone only; do not select parents, transplant second-algorithm behavior, or combine named frameworks.
- Ignore any strategy or optional-guidance fragment that names a second framework, parent, transplant, recombination, or hybrid. Implement the remaining single-backbone structural change without adding fusion-like support modules.
{contract}
"""

    def _phase2_mutation_prompt_no_greedy(self, mutation_strategy: Dict[str, Any]) -> str:
        f = self._phase2_mutation_fields(mutation_strategy)
        strategy_brief = self._build_no_greedy_mutation_phase2_brief(mutation_strategy)
        contract = self._phase2_ablation_code_contract(
            "Mutation/Innovation Track Algorithm",
            [
                f"Targeted bottlenecks: {f['targeted_bottlenecks']}",
                f"Primary state structure: {f['primary_state_structure']}",
            ],
        )
        return f"""
Implement the supplied innovation strategy as code only.

Innovation strategy blueprint:
{strategy_brief}

Implementation boundary:
- Implement this blueprint without re-diagnosing or redesigning it.
- Greedy refinement is removed: do not implement local search, deterministic improvement passes, incumbent/elite/candidate post-refinement, best-improving moves, or improvement-triggered intensification.
- Validity repair may remove duplicates or restore a permutation only; it must not compare objective values or improve edges. Implement only the exploratory structural change and non-refinement support named in the strategy; do not reinterpret optimization, repair, acceptance, fallback, or adaptation as greedy compensation.
{contract}
"""

    def _phase2_greedy_prompt_full_system(self) -> str:
        best_library_algo_info = self._build_full_system_greedy_phase2_context()
        evidence_text = self._build_greedy_phase2_guidance()
        contract = self._phase2_code_contract(
            "Greedy/Local-Improvement Track Algorithm",
            [
                "Modify the provided solver conservatively.",
                "Keep the change small, direct, and bounded.",
            ],
        )
        return f"""
Generate one new low-risk improved algorithm from the provided current-best solver.

Current best solver:
{best_library_algo_info}

Usable evidence:
{evidence_text}

Implementation boundary:
- Apply the supplied guidance directly to the current-best solver without redesigning or returning it unchanged.
- Use the first diagnosis-ranked hotspot that maps to concrete existing code. Preserve the baseline backbone and unrelated behavior.
- Implement only the bounded change needed for that hotspot; do not stack new refinement phases, broaden the search architecture, or trade a small expected gain for near-timeout work.
- Prioritize solution quality, then runtime, and retain the last valid baseline incumbent if the change cannot safely apply.
{contract}
"""

    def _phase2_greedy_prompt_no_phase0(self) -> str:
        best_library_algo_info = self._build_ablation_greedy_context(include_profile_evidence=False)
        evidence_text = "No Phase 0 diagnosis or hotspot evidence is available."
        contract = self._phase2_ablation_code_contract(
            "Greedy/Local-Improvement Track Algorithm",
            [
                "Modify the provided solver conservatively.",
                "Keep the change small, direct, and bounded.",
            ],
        )
        return f"""
Improve the provided current-best solver directly.

Current best solver:
{best_library_algo_info}

Usable evidence:
{evidence_text}

Implementation boundary:
- Copy the supplied current-best solver and keep its control flow.
- Phase 0 is removed: do not inspect the code to discover a hotspot, infer a bottleneck, reconstruct library evidence, or introduce a new initializer, operator, local-search phase, restart rule, or architecture.
- No profile-derived target or diagnosis-backed edit is supplied. Preserve the valid baseline behavior rather than inventing a target, value, mechanism, or substitute diagnosis.
{contract}
"""

    def _phase2_greedy_prompt_no_phase1(self) -> str:
        best_library_algo_info = self._build_ablation_greedy_context(include_profile_evidence=False)
        evidence_text = self._build_minimal_no_phase1_greedy_guidance()
        contract = self._phase2_ablation_code_contract(
            "Greedy/Local-Improvement Track Algorithm",
            [
                "Modify the provided solver conservatively.",
                "Keep the change small, direct, and bounded.",
            ],
        )
        return f"""
Improve the provided current-best solver directly.

Current best solver:
{best_library_algo_info}

Usable evidence:
{evidence_text}

Implementation boundary:
- Apply only the single observed signal directly to the current-best solver.
- Phase 1 is removed: do not create or infer a refinement strategy, compare edits, choose a mechanism, or form a blueprint, operator plan, parameter plan, trigger rule, fallback design, or multi-stage control.
- Apply the signal literally only when it names an exact existing action and any required value. Otherwise preserve the valid baseline behavior; do not add helpers, operators, inferred thresholds, or stages.
{contract}
"""

    def _phase2_greedy_prompt_no_crossover(self) -> str:
        best_library_algo_info = self._build_ablation_greedy_context(include_profile_evidence=True)
        evidence_text = self._build_ablation_greedy_evidence()
        contract = self._phase2_ablation_code_contract(
            "Greedy/Local-Improvement Track Algorithm",
            [
                "Modify the provided solver conservatively.",
                "Keep the change small, direct, and bounded.",
            ],
        )
        return f"""
Improve the provided current-best solver directly.

Current best solver:
{best_library_algo_info}

Usable evidence:
{evidence_text}

Implementation boundary:
- Apply the supplied diagnosis hints directly to the current-best solver without redesigning it or returning it unchanged.
- Crossover is removed: do not select a second parent, fuse frameworks, transplant second-algorithm behavior, or add a component that simulates parent fusion.
- Make one bounded diagnosis-named edit inside the supplied solver only. Use no second algorithm's mechanism, profile, control flow, or terminology, and do not broaden the edit into a hybrid.
{contract}
"""

    def _phase2_greedy_prompt_no_mutation(self) -> str:
        best_library_algo_info = self._build_ablation_greedy_context(include_profile_evidence=True)
        evidence_text = self._build_ablation_greedy_evidence()
        contract = self._phase2_ablation_code_contract(
            "Greedy/Local-Improvement Track Algorithm",
            [
                "Modify the provided solver conservatively.",
                "Keep the change small, direct, and bounded.",
            ],
        )
        return f"""
Improve the provided current-best solver directly.

Current best solver:
{best_library_algo_info}

Usable evidence:
{evidence_text}

Implementation boundary:
- Apply the supplied diagnosis hints directly to the current-best solver without redesigning it or returning it unchanged.
- Mutation is removed: do not add a new operator, initializer, restart system, search architecture, or adaptive mechanism.
- Do not change the trigger, probability, strength, or form of any existing route perturbation, random injection, restart, or diversification behavior. Apply one diagnosis-named deterministic local edit to existing non-mutation behavior while preserving the supplied solver's backbone.
{contract}
"""

    def phase2_code_generation(self, phase1_strategy: Dict, target_line: str) -> str:
        if not isinstance(phase1_strategy, dict):
            raise ValueError("Phase 2 requires a structured context object")
        variant = self._get_ablation_variant()
        if variant == "no_crossover" and target_line == "crossover":
            raise ValueError("no_crossover must not request crossover code generation")
        if variant == "no_mutation" and target_line == "mutation":
            raise ValueError("no_mutation must not request mutation code generation")
        if variant == "no_greedy" and target_line == "greedy":
            raise ValueError("no_greedy must not request greedy code generation")
        if variant == "no_phase1":
            diagnosis = phase1_strategy.get("phase0_diagnosis", {})
            if target_line == "crossover":
                sources = phase1_strategy.get("crossover_sources")
                if not isinstance(sources, dict) or not sources.get("primary") or not sources.get("adapted"):
                    raise ValueError("Direct crossover generation requires two selected source algorithms")
                return self._build_crossover_prompt_without_phase1(diagnosis, sources)
            if target_line == "mutation":
                return self._build_mutation_prompt_without_phase1(diagnosis)
            if target_line == "greedy":
                return self._phase2_greedy_prompt_no_phase1()
            raise ValueError(f"Unknown evolution line type: {target_line}")

        if target_line == "crossover":
            strategy = phase1_strategy.get("crossover_strategy")
            if not isinstance(strategy, dict) or not strategy:
                raise ValueError("Phase 2 crossover requires the Phase 1 crossover strategy")
            dispatch = {
                "full_system": self._phase2_crossover_prompt_full_system,
                "no_phase0": self._phase2_crossover_prompt_no_phase0,
                "no_mutation": self._phase2_crossover_prompt_no_mutation,
                "no_greedy": self._phase2_crossover_prompt_no_greedy,
            }
            if variant not in dispatch:
                raise ValueError(f"Variant has no Phase 2 crossover prompt: {variant}")
            return dispatch[variant](strategy)

        if target_line == "mutation":
            strategy = phase1_strategy.get("mutation_strategy")
            if not isinstance(strategy, dict) or not strategy:
                raise ValueError("Phase 2 mutation requires the Phase 1 mutation strategy")
            dispatch = {
                "full_system": self._phase2_mutation_prompt_full_system,
                "no_phase0": self._phase2_mutation_prompt_no_phase0,
                "no_crossover": self._phase2_mutation_prompt_no_crossover,
                "no_greedy": self._phase2_mutation_prompt_no_greedy,
            }
            if variant not in dispatch:
                raise ValueError(f"Variant has no Phase 2 mutation prompt: {variant}")
            return dispatch[variant](strategy)

        if target_line == "greedy":
            dispatch = {
                "full_system": self._phase2_greedy_prompt_full_system,
                "no_phase0": self._phase2_greedy_prompt_no_phase0,
                "no_crossover": self._phase2_greedy_prompt_no_crossover,
                "no_mutation": self._phase2_greedy_prompt_no_mutation,
            }
            if variant not in dispatch:
                raise ValueError(f"Variant has no Phase 2 greedy prompt: {variant}")
            return dispatch[variant]()

        raise ValueError(f"Unknown evolution line type: {target_line}")

    def _phase2_code_contract(
        self,
        line_title: str,
        comment_lines: Optional[List[str]] = None,
    ) -> str:
        guidance = "\n".join(f"    - {line}" for line in (comment_lines or []))
        if not guidance:
            guidance = "    - Implement the provided TSP strategy as complete solver logic."

        identity_contract = (
            "Before the EVOLVE-BLOCK, generate exactly these two identity lines:\n"
            "Algorithm name: <a concise snake_case name generated for this algorithm, maximum 48 characters>\n"
            "Algorithm description: <one concise description of the implemented algorithm>"
        )

        return f"""
{identity_contract}

Then return exactly one executable Python block delimited by:
# EVOLVE-BLOCK-START
# EVOLVE-BLOCK-END

Inside the markers, the first executable definition must be:
def solve_tsp(dist_matrix):

Requirements:
- Implement exactly one complete solve_tsp(dist_matrix). Keep allowed imports (random, numpy, math, time), state, and helpers inside it; define every helper before use and give every branch executable behavior.
- Use only dist_matrix: no external access, global or introspection state, dynamic execution, benchmark hard-coding, cached answers, placeholders, or identity-only search.
- Return an exact permutation of 0..n-1 for every n; handle n <= 1, guard sampling and indexing for small n, and deterministically preserve or repair validity.
- Keep all arithmetic finite and real-valued; do not use a formula that can produce complex, NaN, or infinite control values for valid inputs.
- Finish comfortably below the 600-second evaluation limit. Use finite guarded loops; cap any necessary while-loop at min(4*n, 200), and forbid repeated full neighborhoods inside population/generation loops, exhaustive 3-opt/k-opt, stacked heavy refinement, or oversized candidate sets.
- Preserve supplied performance anchors and follow the supplied fallback. If no fallback applies, return the last valid incumbent after deterministic repair, never a random or fabricated fallback.
- Outside the two identity lines, return code only: no markdown, JSON, explanations, placeholders, ellipses, or empty bodies.

Track: {line_title}
Implementation notes:
{guidance}
"""

    def _phase2_ablation_code_contract(
        self,
        line_title: str,
        comment_lines: Optional[List[str]] = None,
    ) -> str:
        contract = self._phase2_code_contract(line_title, comment_lines)
        return contract + (
            "\nA pre-evaluation smoke test calls solve_tsp 12 times for n=1..6 under one combined 20-second "
            "limit. Scale work down for small n and do not use a fixed high population, iteration, neighborhood, "
            "restart, or refinement floor.\n"
        )