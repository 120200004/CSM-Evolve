import json
import logging
import math
import random
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

_SEQ_HELPER_CODE = '''
# ===== Sequence autocorrelation helpers =====
import numpy as np
from scipy.signal import fftconvolve

def compute_c1(sequence):
    """Compute C₁ = 2n * max(b) / (sum(a))²."""
    if len(sequence) < 1:
        return 1e6
    seq_arr = np.array(sequence, dtype=np.float64)
    n = len(seq_arr)
    b = fftconvolve(seq_arr, seq_arr, mode='full')
    max_b = np.max(b)
    sum_a = np.sum(seq_arr)
    if sum_a < 0.01:
        return 1e6
    c1 = 2.0 * n * max_b / (sum_a * sum_a)
    return float(c1)

def compute_inv_c1(sequence):
    """Compute 1/C₁."""
    c1 = compute_c1(sequence)
    return 1.0 / c1 if c1 > 0 else 0.0

def is_valid_sequence(sequence):
    """Check the evaluator interface, bounds, and minimum sum."""
    if not isinstance(sequence, list):
        return False
    if len(sequence) == 0:
        return False
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 <= x <= 1000:
            return False
    return sum(sequence) >= 0.01
# ===== End of sequence autocorrelation helpers =====
'''


class PromptSampler:
    def __init__(self, program_db, algorithm_library,
                 library_manager=None, llm_client=None):
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.csm_evolve_ref = None
        self.library_manager = library_manager
        self.llm_client = llm_client
        self.algorithm_scorer = None


    def set_algorithm_scorer(self, scorer):
        self.algorithm_scorer = scorer

    def set_csm_evolve_reference(self, csm_evolve_instance):
        self.csm_evolve_ref = csm_evolve_instance
        logger.info("CSM-Evolve reference set.")

    def refresh_algorithm_profiles(self):
        self.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        for name, profile in self.algorithm_profiles.items():
            if profile.get("core_idea", "").startswith("The algorithm name does not establish"):
                # Historical fallback text is not an analysis of the implementation.
                self.algorithm_profiles[name] = {
                    "algorithm_name": name,
                    "core_idea": "Algorithm-specific description unavailable; consult the supplied implementation.",
                    "source_required": True,
                }
                continue
            self.algorithm_profiles[name] = self._without_false_task_length(profile)
        logger.info(f"Algorithm-profile cache refreshed: {len(self.algorithm_profiles)} algorithms.")

    @staticmethod
    def _without_false_task_length(profile: Dict[str, Any]) -> Dict[str, Any]:
        # The evaluator uses len(sequence); the task does not require n=100.
        cleaned = profile.copy()
        for field, value in profile.items():
            entries = value if isinstance(value, list) else [value]
            filtered = [entry for entry in entries if not (
                isinstance(entry, str) and "n=100" in entry.lower()
                and any(word in entry.lower() for word in ("task", "problem", "target")))]
            if filtered != entries:
                cleaned[field] = filtered if isinstance(value, list) else "Unknown; unsupported task-level length claim omitted"
        return cleaned

    def _select_algorithms_with_probability_model(self) -> Tuple[str, List[str]]:
        if self.algorithm_scorer is None:
            return self._select_algorithms_default()
        try:
            logger.info("[Algorithm selection] Starting probability-based selection.")
            self._force_sync_performance_records()
            probabilities = self.algorithm_scorer.score_algorithms()
            if not probabilities:
                return self._select_algorithms_default()
            probabilities = {name: probability for name, probability in probabilities.items()
                             if self.algorithm_library.algorithm_exists(name)
                             and isinstance(probability, (int, float))
                             and math.isfinite(probability) and probability > 0}
            if not probabilities:
                return self._select_algorithms_default()
            base_algorithm = self.algorithm_scorer.select_algorithm_by_probability(probabilities)
            if not base_algorithm or not self.algorithm_library.algorithm_exists(base_algorithm):
                return self._select_algorithms_default()
            logger.info(f"Base algorithm: {base_algorithm}")
            other_algorithms = self._get_crossover_adapted_algorithms(
                base_algorithm, self.library_manager.performance_records if self.library_manager else {})
            valid_other_algos = []
            for algo in other_algorithms:
                algo_str = str(algo).strip()
                if (algo_str != base_algorithm and
                        self.algorithm_library.algorithm_exists(algo_str) and
                        algo_str not in valid_other_algos):
                    valid_other_algos.append(algo_str)
            if not valid_other_algos:
                backup_algos = self._select_other_algorithms_fallback(base_algorithm)
                for algo in backup_algos:
                    if algo not in valid_other_algos and algo != base_algorithm:
                        valid_other_algos.append(algo)
            logger.info(f"Algorithm selection completed: {base_algorithm}, {valid_other_algos}")
            return base_algorithm, valid_other_algos[:1]
        except Exception as e:
            logger.error(f"Probability-based algorithm selection failed: {e}")
            return self._select_algorithms_default()

    def _get_crossover_adapted_algorithms(self, base_algorithm: str, valid_scores: Dict[str, float]) -> List[str]:
        try:
            phase_client = self._get_phase_client_unified("1_selection")
            if not phase_client:
                return self._select_other_algorithms_fallback(base_algorithm)

            base_profile = self.algorithm_profiles.get(base_algorithm, {})
            available_algorithms = [algo for algo in self.algorithm_library.get_algorithm_names()
                                    if algo != base_algorithm]

            algorithm_performance_info = {}
            for algo_name in available_algorithms:
                profile = self.algorithm_profiles.get(algo_name, {})
                score = valid_scores.get(algo_name)
                algorithm_performance_info[algo_name] = {
                    "performance_score": score if self._is_valid_score(score) else "Unavailable",
                    "algorithm_type": profile.get("algorithm_type", "Unknown"),
                    "core_idea": profile.get("core_idea", ""),
                    "characteristics": profile.get("characteristics", []),
                }

            prompt = f"""
Select one complementary algorithm to combine with the named base algorithm for FirstAutocorrIneq: minimize C1 = 2n*max(a*a)/(sum(a))**2 for a finite nonnegative sequence. Prefer components that can cooperate to improve valid solution quality; runtime is a constraint. Use only the supplied evidence.

[Base algorithm information]
- Algorithm name: {base_algorithm}
- Algorithm information: {base_profile}
- Recorded C1 (smaller is better): {valid_scores.get(base_algorithm, "Unavailable")}

[Available compatible-algorithm information]
{json.dumps(algorithm_performance_info, ensure_ascii=False, indent=2)}

[Important] Return algorithm names exactly as the keys listed under “Available compatible-algorithm information,” including spaces and punctuation. Do not modify or regenerate them.

[Return format: use the algorithm names exactly as listed above.]
{{
    "adapted_algorithms": ["Algorithm 1"],
    "selection_reason": "Selection rationale"
}}
"""
            llm_response = phase_client.generate_code(prompt, stream=False)
            if not llm_response:
                return self._select_other_algorithms_fallback(base_algorithm)

            from utils.c1_utils import ResponseParser
            selection_data = ResponseParser.extract_json_from_response(llm_response)
            if not isinstance(selection_data, dict):
                return self._select_other_algorithms_fallback(base_algorithm)

            adapted_algorithms = selection_data.get("adapted_algorithms", [])
            if not isinstance(adapted_algorithms, list):
                return self._select_other_algorithms_fallback(base_algorithm)
            valid_algos = []

            def normalize_name(name: str) -> str:
                name = name.strip()
                name = ' '.join(name.split())
                name = name.replace(': ', ':')
                name = name.replace(' - ', '-').replace('- ', '-').replace(' -', '-')
                return name

            norm_to_original = {normalize_name(algo): algo for algo in available_algorithms}

            for algo in adapted_algorithms:
                algo_str = str(algo).strip()
                norm_algo = normalize_name(algo_str)
                if norm_algo in norm_to_original:
                    original_name = norm_to_original[norm_algo]
                    if original_name != base_algorithm and original_name not in valid_algos:
                        valid_algos.append(original_name)
                        logger.info(f"Algorithm-name match: model response '{algo_str}' -> library entry '{original_name}'.")
                else:
                    if algo_str in available_algorithms and algo_str not in valid_algos and algo_str != base_algorithm:
                        valid_algos.append(algo_str)
                        logger.info(f"Exact algorithm-name match: '{algo_str}'.")
                    else:
                        logger.warning(f"Could not match algorithm name: '{algo_str}'.")

            if not valid_algos:
                logger.warning("No compatible second parent was matched; using the fallback strategy.")
                return self._select_other_algorithms_fallback(base_algorithm)

            return valid_algos[:1]

        except Exception as e:
            logger.error(f"Compatible-algorithm recommendation failed: {e}")
            return self._select_other_algorithms_fallback(base_algorithm)

    def _force_sync_performance_records(self):
        if self.algorithm_scorer is None:
            return
        try:
            if not (self.library_manager and self.algorithm_scorer):
                return
            library_records = self.library_manager.performance_records
            scorer_records = self.algorithm_scorer.performance_records
            if not library_records or scorer_records is None:
                return
            real_algorithms = set()
            try:
                algo_names = self.algorithm_library.get_algorithm_names()
                if algo_names:
                    real_algorithms = {str(name).strip() for name in algo_names if name}
            except Exception:
                real_algorithms = set()
            updated = 0
            new = 0
            lib_to_remove = [k for k in library_records.keys()
                             if str(k).strip() not in real_algorithms]
            for k in lib_to_remove:
                del library_records[k]
            scorer_to_remove = [k for k in scorer_records.keys()
                                if str(k).strip() not in real_algorithms]
            for k in scorer_to_remove:
                del scorer_records[k]
            for algo_name in real_algorithms:
                lib_score = library_records.get(algo_name)
                scorer_score = scorer_records.get(algo_name)
                if lib_score is not None and scorer_score is not None:
                    if lib_score != scorer_score:
                        better_score = min(lib_score, scorer_score)
                        library_records[algo_name] = better_score
                        scorer_records[algo_name] = better_score
                        updated += 1
                elif lib_score is not None and scorer_score is None:
                    scorer_records[algo_name] = lib_score
                    new += 1
                elif scorer_score is not None and lib_score is None:
                    if self._is_valid_score(scorer_score):
                        library_records[algo_name] = scorer_score
                        new += 1
            if updated > 0 or new > 0:
                logger.info(f"[Performance synchronization] Updated {updated} records and added {new} records.")
        except Exception as e:
            logger.error(f"Performance-record synchronization failed: {e}")

    def _is_valid_score(self, score: float) -> bool:
        # Use the same positive C₁ range as the library manager.
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 1e6)

    def _select_other_algorithms_fallback(self, base_algorithm: str) -> List[str]:
        algorithm_names = self.algorithm_library.get_algorithm_names()
        algorithm_names = [str(name) for name in algorithm_names]
        base_algorithm = str(base_algorithm)
        other_algos = [algo for algo in algorithm_names if algo != base_algorithm]
        if not other_algos:
            return other_algos
        try:
            all_performance = {}
            if self.algorithm_scorer and hasattr(self.algorithm_scorer, 'performance_records'):
                for algo, score in self.algorithm_scorer.performance_records.items():
                    if (algo in other_algos and self._is_valid_score(score)):
                        all_performance[algo] = score
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                for algo, score in self.library_manager.performance_records.items():
                    if (algo in other_algos and self._is_valid_score(score)):
                        if algo not in all_performance or score < all_performance[algo]:
                            all_performance[algo] = score
            if all_performance:
                sorted_algos = sorted(all_performance.items(), key=lambda x: x[1])
                selected = [algo[0] for algo in sorted_algos[:1]]
                logger.info(f"Selected algorithms using the performance-priority fallback: {selected}")
                return selected
            else:
                profiles = self.algorithm_profiles
                base_profile = profiles.get(base_algorithm, {})
                base_type = base_profile.get('algorithm_type', 'Unknown')
                different_type_algos = []
                same_type_algos = []
                for algo in other_algos:
                    profile = profiles.get(algo, {})
                    algo_type = profile.get('algorithm_type', 'Unknown')
                    if algo_type != base_type:
                        different_type_algos.append(algo)
                    else:
                        same_type_algos.append(algo)
                if different_type_algos:
                    selected = different_type_algos[:1]
                elif same_type_algos:
                    selected = same_type_algos[:1]
                else:
                    selected = other_algos[:1]
                logger.info(f"Selected algorithms using the type-diversity fallback: {selected}")
                return selected
        except Exception as e:
            logger.warning(f"Fallback strategy failed: {e}; using random selection.")
            selected = random.sample(other_algos, 1) if other_algos else []
            logger.info(f"Selected algorithms using the random fallback: {selected}")
            return selected

    def _get_phase_client_unified(self, phase_name: str):
        if hasattr(self, 'csm_evolve_ref') and self.csm_evolve_ref:
            try:
                client = self.csm_evolve_ref._get_phase_client(
                    phase_name,
                    generation=self.csm_evolve_ref._current_generation,
                    attempt=0)
                if client and hasattr(client, 'generate_code'):
                    return client
            except Exception:
                pass
        if hasattr(self, 'llm_client') and self.llm_client:
            if hasattr(self, 'csm_evolve_ref') and self.csm_evolve_ref:
                try:
                    self.llm_client.generation = self.csm_evolve_ref._current_generation
                    self.llm_client.phase = phase_name
                    self.llm_client.attempt = 0
                except Exception:
                    pass
            return self.llm_client
        return None

    def _select_algorithms_default(self) -> Tuple[str, List[str]]:
        """Select default algorithms for the First Autocorrelation Inequality problem."""
        algorithm_names = self.algorithm_library.get_algorithm_names()
        if not algorithm_names:
            return "", []
        base_algorithm = algorithm_names[0]
        other_algos = algorithm_names[1:2]
        return base_algorithm, other_algos

    # ========== Phase 0: Problem diagnosis ==========
    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        self.refresh_algorithm_profiles()
        current_best_score = performance_indicators.get('current_best_score', 'Unknown')
        prompt = f"""
    Analyze the supplied FirstAutocorrIneq algorithm descriptions and measured C₁ records to identify concrete design opportunities.

     ## Background
        - Sequence a = [a₁,…,aₙ] contains nonnegative real values, and b[k] = Σ_i a[i]·a[k-i] is its self-convolution.
        - The objective is C₁ = 2n·max(b) / (Σ a)². Minimize C₁ (equivalently, maximize 1/C₁).
        - Current best C₁: {current_best_score}
        - Sequence length is chosen by the algorithm; there is no required n=100. Compute C₁ using the actual returned length.
        - Reference C₁: 1.50313. Treat it as context, not a stopping rule; seek lower C₁ where feasible.
        - Recorded historical statistics: {history_stats}

    ## Algorithm-library performance data
    {self._get_all_algorithms_complete_data().get('analysis', 'None available')}

    ## Eliminated-algorithm evidence (descriptions, original performance, and reasons)
    {self._get_elimination_algorithms_complete_data().get('analysis', 'None available')}

    ## Diagnosis
        - Compare measured C₁ values and available trajectories; explain strengths, bottlenecks, and parameter patterns only where the records support them. If evidence is absent, say so.
        - Use eliminated descriptions, scores, and reasons to identify failures worth avoiding. Treat untested causes as hypotheses.
        - For crossover, suggest complementary components, their handoff, and when exploration or refinement is useful.
        - For mutation, identify a concrete task-specific bottleneck and a plausible redesign; consider any evidenced issue, not a fixed list.
        - For greedy improvement, suggest a direct change to the best library algorithm, preserving its useful components.
        - Prioritize lower valid C₁ and reliable implementation; consider runtime within the evaluator limit. State evidence gaps rather than inventing results.

   ## Output-format requirements
    Return the result strictly in the following JSON format:
    {{
        "performance_insights": {{
            "top_performers_analysis": "Analysis of the best-performing algorithms and their characteristics",
            "underperformers_analysis": "Analysis of lower-performing algorithms and possible reasons",
            "algorithm_type_performance": "Comparison of algorithm types on this problem"
        }},
        "technical_effectiveness": {{
            "adaptive_mechanisms": "Observed effects of adaptive mechanisms, or no supporting evidence"
        }},
        "parameter_patterns": {{
            "effective_ranges": "Measured parameter patterns, or no supporting evidence",
            "adaptive_parameters": "Evidence for adapting parameters, or why fixed values suffice"
        }},
        "experience_patterns": {{
           "success_patterns": ["Successful pattern 1"],
           "failure_patterns": ["Observed failure pattern and its evidence"]
        }},
        "design_guidance": {{
            "crossover_directions": ["Complementary components, handoff, and failure to avoid"],
            "mutation_opportunities": ["Observed bottleneck, plausible redesign, and failure to avoid"],
            "greedy_directions": ["Evidence-based improvement to the current best algorithm"],
            "implementation_considerations": "Implementation details and pitfalls to consider"
        }}
    }}

    Begin the analysis and return only valid JSON.
    """
        return prompt

    # ========== Phase 1: Crossover strategy ==========
    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> Tuple[str, List[str]]:
        self.refresh_algorithm_profiles()
        base_algorithm, other_algorithms = self._select_algorithms_with_probability_model()
        other_algorithms = other_algorithms[:1]
        selected_parents = [base_algorithm] + other_algorithms if base_algorithm and other_algorithms else []
        if len(selected_parents) != 2 or len(set(selected_parents)) != 2:
            raise ValueError("Crossover requires two distinct available parent algorithms")
        selected_algorithms_detailed_info = self._get_selected_algorithms_complete_info(
            base_algorithm, other_algorithms
        )
        target_algorithms = f"{base_algorithm} + {other_algorithms[0]}"

        prompt = f"""
    Design a practical FirstAutocorrIneq strategy that fuses the two selected parents to minimize C₁.

    ## Design basis
        - **Problem definition**
            - Sequence a = [a₁,…,aₙ] contains nonnegative real values, and b[k] = Σ_i a[i]·a[k-i] is its self-convolution.
            - The objective is C₁ = 2n·max(b) / (Σ a)². Minimize C₁ (equivalently, maximize 1/C₁).
        - **Target algorithms**: exactly two selected parents: {target_algorithms}

    ## Available algorithm information (base the design on these algorithms)
    {selected_algorithms_detailed_info}

    ## Diagnostic evidence and design guidance (JSON)
    {json.dumps(phase0_diagnosis, ensure_ascii=False, indent=2)}

    ## FirstAutocorrIneq implementation priorities
    Design specifically for minimizing C₁ for nonnegative sequences. Explain what each parent contributes and how their components interact. Aim to improve on the measured best C₁ and, where feasible, the reference 1.50313. Correctness and solution quality take priority over runtime; keep the strategy as simple as the evidence allows.

    ## Output format
    Return the strategy in the following JSON format:

    {{
        "strategy_name": "A name reflecting the design strategy",
        "parent_algorithms": {json.dumps(selected_parents)},
        "architecture": {{
            "main_framework": "Identify the primary search procedure and explain its role",
            "integration_method": "Describe how components from the two selected parents cooperate",
            "execution_flow": "List the complete algorithm steps in order"
        }},
        "techniques": {{
            "initialization": "Describe the initialization method and the reason for choosing it",
            "optimization": "Describe the core optimization technique and its role",
            "post_processing": "Describe post-processing and its trigger if useful; otherwise say none is needed",
            "adaptive_mechanism": "Describe adaptation and its trigger if justified; otherwise say none is needed"
        }},
        "experience_application": {{
            "applied_success_patterns": "List the successful patterns used",
            "diversity_maintenance": "Describe diversity control if used; otherwise state why it is unnecessary",
            "avoided_failures": "Explain how recorded failure patterns are avoided",
            "exploration_exploitation_balance": "Describe the strategy for balancing exploration and exploitation"
        }},
        "design_reference": {{
            "followed_directions": "Identify the design directions followed",
            "performance_basis": "State the supplied performance data that support the design choices",
            "technical_basis": "Explain the technical rationale for the design choices"
        }}
    }}

    ## Quality requirements
    1. **Implementability**: Every design choice must be implementable in Python.
    2. **Suitability**: Parameter settings must match the task and 600-second single-evaluation limit.
    3. **Clarity**: Make every field specific and unambiguous.
    4. **Evidence alignment**: Base design choices on supplied experience and performance data; distinguish measured findings from hypotheses.
    5. **Two-parent limit**: Use exactly the two selected parents without substituting others. Explain what each contributes, how components exchange information, and when exploration and refinement run.
    """
        return prompt, selected_parents

    # ========== Phase 1: Mutation strategy ==========
    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        prompt = f"""
    Design a complete FirstAutocorrIneq algorithm that addresses the bottlenecks supported by the supplied evidence.

    ## Design basis
        - **Problem definition**
            - Sequence a = [a₁,…,aₙ] contains nonnegative real values, and b[k] = Σ_i a[i]·a[k-i] is its self-convolution.
            - The objective is C₁ = 2n·max(b) / (Σ a)². Minimize C₁ (equivalently, maximize 1/C₁).
        - **Design mode**: Modify algorithmic techniques.
        - **Objective**: Address limitations identified in the available evidence.

    ## Diagnostic evidence and design guidance (JSON)
    {json.dumps(phase0_diagnosis, ensure_ascii=False, indent=2)}

    ## Design task
    Design a FirstAutocorrIneq algorithm with a concrete, implementable change grounded in the diagnosis. Identify the actual bottleneck in the evidence (which may involve initialization, exploration, refinement, parameters, evaluation, numerical stability, execution flow, or another observed issue); these are examples, not a fixed checklist. If no bottleneck is supported, state that and propose only a clearly labeled hypothesis. Specify the complete search procedure, component interactions, parameters, and stopping conditions so the algorithm can be implemented from this strategy alone. Change only components relevant to the bottleneck; unchanged components need no invented novelty. Aim for lower C₁ than the measured best, including below the reference 1.50313 where feasible. Preserve correctness and valid finite nonnegative output; performance quality takes priority over runtime.

    ## Output format
    Return the strategy in the following JSON format:

    {{
        "innovation_name": "A name reflecting the proposed modification",
        "problem_focus": {{
            "targeted_bottlenecks": "Identify the specific limitations to address",
            "technical_breakthroughs": "Describe the concrete technical changes to implement",
            "performance_targets": "State measurable performance targets only when supported by the supplied evidence"
        }},
        "core_innovations": {{
            "novel_initialization": "Describe an initialization change only if needed; otherwise retain the sound method",
            "novel_optimization": "Describe the bottleneck-driven search change",
            "advanced_adaptation": "Describe adaptation only if justified; otherwise say none is needed",
            "theoretical_basis": "State the theoretical or empirical basis"
        }},
        "parameter_system": {{
            "robust_design": "Describe a robust parameter design",
            "intelligent_adaptation": "Describe parameter adaptation only if needed; otherwise use fixed controls",
            "convergence_innovation": "Describe a practical stopping rule"
        }},
        "design_reference": {{
            "followed_opportunities": "Identify the modification opportunities followed",
            "avoided_failures": "Identify the failure patterns avoided"
        }}
    }}

    ## Quality requirements
    1. **Specificity**: Describe the proposed technical changes concretely.
    2. **Implementability**: Every proposed change must be implementable in Python.
    3. **Technical detail**: Include implementation-relevant details and avoid unsupported claims.
    4. **Time budget**: Respect the 600-second single-evaluation limit.
    """
        return prompt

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

    # ========== Phase 2 prompt builders ==========
    def _build_crossover_prompt(self, crossover_strategy: Dict) -> str:
        parents = crossover_strategy.get('parent_algorithms', [])
        parent_code = self._get_selected_algorithms_complete_info(
            parents[0], parents[1:]) if isinstance(parents, list) and parents else "No parent source was selected."

        prompt = f"""Implement the supplied FirstAutocorrIneq crossover strategy as complete executable Python code.

    # Problem background (First Autocorrelation Inequality)
        - Objective: Minimize C₁ = 2n·max(b)/(Σ a)², equivalently maximize 1/C₁.
        - b = a * a is the full self-convolution, and n is the returned sequence length.
        - Implement `search_for_best_sequence()` with no arguments; return a finite nonnegative Python list that minimizes C₁.

    ## Algorithm strategy (JSON)
    {json.dumps(crossover_strategy, ensure_ascii=False, indent=2)}

    ## Selected parent descriptions, performance, and implementations
    {parent_code}

    ## Implementation priorities
    Implement the specified search and component interactions faithfully, aiming for lower valid C₁ rather than merely reproducing the baseline. Correctness and performance quality take priority over speed. Return a nonempty Python list of finite values in [0, 1000] with sum greater than 0.01. Stay within the 600-second evaluator limit; do not print from the algorithm. Include only needed imports and helpers.

    ## Code requirements
    Return self-contained Python code that implements the supplied design, computes C1 from the full self-convolution in double precision, and checks that the final sequence meets the stated evaluator contract. Use only the imports and helper functions actually needed.

    ## Optional helper reference (include only functions actually called)
    {_SEQ_HELPER_CODE}

    ## Output format
    === Crossover-line algorithm ===
    Algorithm name: [CamelCase name]
    Algorithm description: [Brief description]

    # EVOLVE-BLOCK-START
    # Add only imports required by the designed search.

    # Define only the helpers used by this algorithm. Do not use undefined functions or parameters.

    # Define search_for_best_sequence() with a complete, valid search.
    # Return a finite nonnegative sequence satisfying this task's evaluator.
    # EVOLVE-BLOCK-END

    Put all executable code inside the two EVOLVE markers; keep the algorithm name and description above them.
    """
        return prompt

    def _build_mutation_prompt(self, mutation_strategy: Dict) -> str:
        prompt = f"""Implement the supplied FirstAutocorrIneq algorithm strategy, including its concrete changes that address the diagnosed bottleneck.

    # Problem background (First Autocorrelation Inequality)
        - Objective: Minimize C₁ = 2n·max(b)/(Σ a)², equivalently maximize 1/C₁.
        - b = a * a is the full self-convolution, and n is the returned sequence length.
        - Implement `search_for_best_sequence()` with no arguments; return a finite nonnegative Python list that minimizes C₁.

    ## Algorithm strategy (JSON)
    {json.dumps(mutation_strategy, ensure_ascii=False, indent=2)}

    ## Implementation priorities
    Implement the specified search and component interactions faithfully, aiming for lower valid C₁ rather than merely reproducing the baseline. Correctness and performance quality take priority over speed. Return a nonempty Python list of finite values in [0, 1000] with sum greater than 0.01. Stay within the 600-second evaluator limit; do not print from the algorithm. Include only needed imports and helpers.

    ## Code requirements
    Return self-contained Python code that implements the supplied design, computes C1 from the full self-convolution in double precision, and checks that the final sequence meets the stated evaluator contract. Use only the imports and helper functions actually needed.

    ## Optional helper reference (include only functions actually called)
    {_SEQ_HELPER_CODE}

    ## Output format
    === Mutation-line algorithm ===
    Algorithm name: [CamelCase name]
    Algorithm description: [Brief description]

    # EVOLVE-BLOCK-START
    # Add only imports required by the designed search.

    # Define only the helpers used by this algorithm. Do not use undefined functions or parameters.

    # Define search_for_best_sequence() with a complete, valid modified search.
    # Return a finite nonnegative sequence satisfying this task's evaluator.
    # EVOLVE-BLOCK-END

    Put all executable code inside the two EVOLVE markers; keep the algorithm name and description above them.
    """
        return prompt

    def _build_greedy_prompt(self, best_library_algo_info: str,
                             phase0_diagnosis: Optional[Dict[str, Any]] = None) -> str:
        prompt = f"""Improve the supplied current best FirstAutocorrIneq algorithm using its code and diagnostic evidence to seek lower C₁.

    # Problem background (First Autocorrelation Inequality)
        - Objective: Minimize C₁ = 2n·max(b)/(Σ a)², equivalently maximize 1/C₁.
        - b = a * a is the full self-convolution, and n is the returned sequence length.
        - Implement `search_for_best_sequence()` with no arguments; return a finite nonnegative Python list that minimizes C₁.

    ## Baseline algorithm and source (base the improvement on this code)
    {best_library_algo_info}

    ## Diagnostic evidence
    {json.dumps(phase0_diagnosis or {}, ensure_ascii=False, indent=2)}

    ## Modification criterion
    Directly improve the supplied current best library algorithm using its code, description, performance, and diagnostic evidence. Use observed strengths and avoid recorded failures; label untested ideas as hypotheses. Seek lower C₁, including below the reference when feasible. Preserve validity and prioritize correctness and performance quality over speed.

    ## Implementation priorities
    Implement the specified search and component interactions faithfully, aiming for lower valid C₁ rather than merely reproducing the baseline. Correctness and performance quality take priority over speed. Return a nonempty Python list of finite values in [0, 1000] with sum greater than 0.01. Stay within the 600-second evaluator limit; do not print from the algorithm. Include only needed imports and helpers.

    ## Code requirements
    Return self-contained Python code that implements the supplied design, computes C1 from the full self-convolution in double precision, and checks that the final sequence meets the stated evaluator contract. Use only the imports and helper functions actually needed.

    ## Optional helper reference (include only functions actually called)
    {_SEQ_HELPER_CODE}

    ## Output format
    === Greedy-line algorithm ===
    Algorithm name: [CamelCase name of the improved algorithm]
    Algorithm description: [Brief description of the improvement]

    # EVOLVE-BLOCK-START
    # Add only imports required by the designed search.

    # Define only the helpers used by this algorithm. Do not use undefined functions or parameters.

    # Define search_for_best_sequence() with a complete, valid improvement.
    # Return a finite nonnegative sequence satisfying this task's evaluator.
    # EVOLVE-BLOCK-END

    Put all executable code inside the two EVOLVE markers; keep the algorithm name and description above them.
    """
        return prompt

    # ========== Helper methods ==========
    def _get_selected_algorithms_complete_info(self, base_algorithm: str,
                                                other_algorithms: List[str]) -> str:
        if not base_algorithm and not other_algorithms:
            return "The algorithm library is empty; no stored parent algorithms are available."
        detailed_info = []
        base_info = self._get_algorithm_complete_info(base_algorithm)
        detailed_info.append(f"## Base algorithm: {base_algorithm}")
        detailed_info.append(base_info)
        for i, algorithm in enumerate(other_algorithms[:1]):
            algo_info = self._get_algorithm_complete_info(algorithm)
            detailed_info.append(f"## Auxiliary algorithm {i + 1}: {algorithm}")
            detailed_info.append(algo_info)
        code_references = self._get_selected_algorithms_code_references(
            base_algorithm, other_algorithms)
        if code_references:
            detailed_info.append("## Algorithm implementation references")
            detailed_info.append(code_references)
        return "\n".join(detailed_info)

    def _get_algorithm_complete_info(self, algorithm_name: str) -> str:
        try:
            profile = self.algorithm_profiles.get(algorithm_name, {})
            performance = self._get_algorithm_performance_estimate(algorithm_name)
            info_sections = []
            info_sections.append(f"**Algorithm name**: {profile.get('algorithm_name', algorithm_name)}")
            info_sections.append(f"**Algorithm type**: {profile.get('algorithm_type', 'Unknown')}")
            info_sections.append(f"**Core idea**: {profile.get('core_idea', 'Not provided')}")
            search_strategy = profile.get('search_strategy')
            if search_strategy:
                info_sections.append(f"**Search strategy**: {search_strategy}")
            characteristics = profile.get('characteristics', [])
            if isinstance(characteristics, list):
                info_sections.append(f"**Characteristics**: {', '.join(characteristics)}")
            else:
                info_sections.append(f"**Characteristics**: {characteristics}")
            advantages = profile.get('advantages', [])
            if isinstance(advantages, list):
                info_sections.append(f"**Advantages**: {', '.join(advantages)}")
            else:
                info_sections.append(f"**Advantages**: {advantages}")
            disadvantages = profile.get('disadvantages', [])
            if isinstance(disadvantages, list):
                info_sections.append(f"**Limitations**: {', '.join(disadvantages)}")
            else:
                info_sections.append(f"**Limitations**: {disadvantages}")
            hyperparameters = profile.get('hyperparameters', [])
            if hyperparameters and isinstance(hyperparameters, list):
                hyperparams_info = []
                for hp in hyperparameters:
                    if isinstance(hp, dict):
                        name = hp.get('name', 'Unknown')
                        value = hp.get('value', 'Unknown')
                        hyperparams_info.append(f"{name}={value}")
                if hyperparams_info:
                    info_sections.append(f"**Hyperparameters**: {', '.join(hyperparams_info)}")
            elif isinstance(hyperparameters, str):
                info_sections.append(f"**Hyperparameters**: {hyperparameters}")
            if 'exploration_exploitation_balance' in profile:
                info_sections.append(
                    f"**Exploration-exploitation balance**: {profile['exploration_exploitation_balance']}")
            if 'parameter_sensitivity' in profile:
                info_sections.append(f"**Parameter sensitivity**: {profile['parameter_sensitivity']}")
            if 'convergence_behavior' in profile:
                info_sections.append(f"**Convergence behavior**: {profile['convergence_behavior']}")
            if 'suitable_problem_scales' in profile:
                info_sections.append(f"**Suitable problem scales**: {profile['suitable_problem_scales']}")
            score_text = f"{performance:.10f}" if math.isfinite(performance) else "Unavailable"
            info_sections.append(f"**Performance score**: {score_text}")
            info_sections.append(f"**Implementation complexity**: {profile.get('implementation_complexity', 'Unknown')}")
            info_sections.append(f"**Combination potential**: {profile.get('combination_potential', 'Unknown')}")
            time_complexity = profile.get('time_complexity')
            space_complexity = profile.get('space_complexity')
            if time_complexity or space_complexity:
                complexity_info = []
                if time_complexity:
                    complexity_info.append(f"Time: {time_complexity}")
                if space_complexity:
                    complexity_info.append(f"Space: {space_complexity}")
                info_sections.append(f"**Complexity**: {'; '.join(complexity_info)}")
            return "\n".join([f"- {section}" for section in info_sections])
        except Exception as e:
            logger.error(f"Failed to retrieve complete information for algorithm {algorithm_name}: {e}")
            return f"- Information retrieval failed: {str(e)}"

    def _get_selected_algorithms_code_references(self, base_algorithm: str,
                                                  other_algorithms: List[str]) -> str:
        code_references = []
        all_algos = [base_algorithm] + other_algorithms
        for algo_name in all_algos:
            try:
                code = self.algorithm_library.get_algorithm_code(algo_name)
                if code:
                    code_references.append(f"### {algo_name} implementation")
                    code_references.append("```python")
                    code_references.append(code)
                    code_references.append("```")
            except Exception as e:
                logger.debug(f"Failed to retrieve code reference for algorithm {algo_name}: {e}")
        return "\n".join(code_references) if code_references else "Algorithm code references are unavailable."


    def _get_best_library_algorithm_info(self) -> str:
        if not self.library_manager:
            raise ValueError("Greedy improvement requires an evaluated library algorithm")
        self.refresh_algorithm_profiles()
        status = self.library_manager.get_library_status()
        name = status.get("best_algorithm")
        score = status.get("best_score")
        if not name or name == "None" or not self._is_valid_score(score):
            raise ValueError("No valid best library algorithm is available for greedy improvement")
        code = self.algorithm_library.get_algorithm_code(name)
        if not code:
            raise ValueError(f"Best library algorithm source is missing: {name}")
        return ("### Current best library algorithm\n"
                + self._get_algorithm_complete_info(name)
                + "\n### Current best algorithm code\n"
                + "```python\n" + code.rstrip() + "\n```")

    def _get_all_algorithms_complete_data(self) -> Dict:
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            if not algorithm_names:
                return {"algorithms": [], "analysis": "The algorithm library is empty."}
            analysis = []
            analysis.append(f"### Algorithm library overview: {len(algorithm_names)} algorithms")
            all_algorithms = []
            for algo_name in algorithm_names:
                score = self._get_algorithm_performance_estimate(algo_name)
                algo_info = self._get_algorithm_complete_info(algo_name)
                if self.algorithm_profiles.get(algo_name, {}).get("source_required"):
                    algo_info += "\n" + self._get_selected_algorithms_code_references(algo_name, [])
                all_algorithms.append({
                    'name': algo_name,
                    'score': score,
                    'info': algo_info
                })
            all_algorithms.sort(key=lambda x: x['score'])
            analysis.append("\n### Performance ranking (best to worst)")
            for idx, algo in enumerate(all_algorithms, 1):
                score_text = (f"{algo['score']:.10f}" if math.isfinite(algo['score']) else "Unavailable")
                analysis.append(f"{idx}. {algo['name']}: {score_text}")
            analysis.append("\n### Complete algorithm profiles")
            for algo in all_algorithms:
                analysis.append(algo['info'])
            return {
                "algorithms": all_algorithms,
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"algorithms": [], "analysis": f"Failed to retrieve data: {str(e)}"}

    def _get_elimination_algorithms_complete_data(self) -> Dict:
        try:
            eliminated_profiles = self.algorithm_library.load_eliminated_profiles()
            if not eliminated_profiles:
                return {"count": 0, "analysis": "No eliminated-algorithm records are available."}
            analysis = [f"### Eliminated algorithms with recorded evidence: {len(eliminated_profiles)}"]
            for name, raw_profile in eliminated_profiles.items():
                profile = self._without_false_task_length(raw_profile) if isinstance(raw_profile, dict) else {}
                score = profile.get('old_performance')
                score_text = (f"{float(score):.10g}" if isinstance(score, (int, float))
                              and math.isfinite(score) else "Unavailable")
                analysis.extend([
                    f"\n[Eliminated algorithm: {name}]",
                    f"- Recorded C₁ performance before elimination: {score_text}",
                    f"- Elimination reason: {profile.get('elimination_reason', 'Unavailable')}",
                    f"- Recorded disadvantages: {profile.get('disadvantages', 'Unavailable')}",
                    f"- Core idea: {profile.get('core_idea', 'Unavailable')}",
                    f"- Characteristics: {profile.get('characteristics', 'Unavailable')}",
                    f"- Advantages: {profile.get('advantages', 'Unavailable')}",
                    f"- Exploration/exploitation: {profile.get('exploration_exploitation_balance', 'Unavailable')}",
                    f"- Parameter sensitivity: {profile.get('parameter_sensitivity', 'Unavailable')}"
                ])
            return {
                "count": len(eliminated_profiles),
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"count": 0, "analysis": f"Eliminated-algorithm analysis failed: {str(e)}"}

    def _get_algorithm_performance_estimate(self, algorithm_name: str) -> float:
        try:
            performance_sources = []
            if self.algorithm_scorer and hasattr(self.algorithm_scorer, 'performance_records'):
                scorer_score = self.algorithm_scorer.performance_records.get(algorithm_name)
                if scorer_score is not None and self._is_valid_score(scorer_score):
                    performance_sources.append(scorer_score)
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                library_score = self.library_manager.performance_records.get(algorithm_name)
                if library_score is not None and self._is_valid_score(library_score):
                    performance_sources.append(library_score)
            if performance_sources:
                best_score = min(performance_sources)
                logger.debug(f"Estimated performance for {algorithm_name}: {best_score:.10f}")
                return best_score
            return float('inf')
        except Exception as e:
            logger.warning(f"Failed to estimate performance for {algorithm_name}: {e}")
            return float('inf')
