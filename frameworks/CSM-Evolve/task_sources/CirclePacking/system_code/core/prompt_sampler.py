# prompt_sampler.py - perimeter-4 rectangle, 21 circles
import json
import logging
import math
import random
from typing import Optional, Dict, List, Tuple, Any

from core.algorithm_scorer import AlgorithmScorer

logger = logging.getLogger(__name__)


class PromptSampler:
    def __init__(self, algorithm_library, num_circles: int = 21,
                 library_manager=None, llm_client=None, user_mutation_guide=None,
                 container_type: str = None, target_value: Optional[float] = None):
        self.algorithm_library = algorithm_library
        self.num_circles = num_circles
        self.container_type = container_type or "rectangle"
        self.target_value = target_value
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.csm_evolve_ref = None
        self.library_manager = library_manager
        self.llm_client = llm_client
        self.user_mutation_guide = user_mutation_guide or {}

        self.selected_crossover_parents = []

        if library_manager:
            self.algorithm_scorer = AlgorithmScorer(library_manager)
            self._validate_algorithm_profiles_lightweight()
        else:
            logger.info("Library manager is not configured.")

    def _problem_definition(self) -> str:
        reference = (f" The reference benchmark is {self.target_value:.16f}; maximize the raw sum of radii, "
                     "aiming to approach or exceed this value."
                     if self.target_value is not None else "")
        return (f"Pack {self.num_circles} circles in a rectangle with perimeter 4 and maximize "
                "the sum of their radii. The width is variable and the height is 2 minus the width. "
                "Circles must not overlap or extend beyond the rectangle." + reference)

    def _output_contract(self) -> str:
        return ("run_packing() must return (centers, radii, sum_radii, width), with centers shaped (21, 2), "
                "radii shaped (21,), finite values, sum_radii equal to sum(radii), width strictly between 0 and 2, "
                "and rectangle height equal to 2 minus width.")

    def _output_example(self) -> str:
        return "    # Define any needed helpers and a complete run_packing() function."

    def set_user_mutation_guide(self, mutation_config: Dict):
        self.user_mutation_guide = mutation_config
        logger.info(f"User-guided mutation configuration set: {mutation_config.get('enabled', False)}")

    def set_csm_evolve_reference(self, csm_evolve_instance):
        self.csm_evolve_ref = csm_evolve_instance
        logger.info("CSM-Evolve reference set.")

    def refresh_algorithm_profiles(self):
        self.algorithm_profiles = self.algorithm_library.load_algorithm_profile()
        logger.info(f"Algorithm-profile cache refreshed: {len(self.algorithm_profiles)} algorithms.")

    def _validate_algorithm_profiles_lightweight(self):
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            missing_count = sum(1 for name in algorithm_names if name not in self.algorithm_profiles)
            if missing_count > 0:
                logger.warning(f"{missing_count} algorithms have no profile.")
        except Exception:
            pass

    def _select_algorithms_with_probability_model(self) -> Tuple[str, List[str]]:
        if not self.algorithm_scorer:
            logger.error("Algorithm scorer is not configured.")
            return self._select_algorithms_default()
        try:
            logger.info("[Algorithm selection] Starting probability-based selection.")
            self._force_sync_performance_records()
            algorithm_scores = self.algorithm_scorer.score_algorithms()
            if not algorithm_scores:
                return self._select_algorithms_default()
            valid_scores = {k: v for k, v in algorithm_scores.items()
                            if v > 0.001 and self.algorithm_library.algorithm_exists(k)}
            if not valid_scores:
                return self._select_algorithms_default()
            probabilities = self.algorithm_scorer.normalize_scores_to_probabilities(valid_scores)
            base_algorithm = self.algorithm_scorer.select_algorithm_by_probability(probabilities)
            if not base_algorithm or not self.algorithm_library.algorithm_exists(base_algorithm):
                return self._select_algorithms_default()
            logger.info(f"Base algorithm: {base_algorithm}")
            other_algorithms = self._get_crossover_adapted_algorithms(base_algorithm, valid_scores)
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
                    if (algo not in valid_other_algos and
                            algo != base_algorithm and
                            len(valid_other_algos) < 1):
                        valid_other_algos.append(algo)
            logger.info(f"Algorithm selection completed: {base_algorithm}, {valid_other_algos[:1]}")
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
                if algo_name in valid_scores:
                    profile = self.algorithm_profiles.get(algo_name, {})
                    algorithm_performance_info[algo_name] = {
                        "performance_score": valid_scores[algo_name],
                        "algorithm_type": profile.get("algorithm_type", "Unknown"),
                        "core_idea": profile.get("core_idea", ""),
                        "characteristics": profile.get("characteristics", {}),
                        "hyperparameters": profile.get("hyperparameters", {}),
                    }
            prompt = f"""
    Recommend one complementary parent for the selected base algorithm. Favor components that can be integrated into a valid packing method, using the recorded performance and descriptions as evidence.

    [Task]
    {self._problem_definition()}

    [Base algorithm information]
    - Algorithm name: {base_algorithm}
    - Algorithm information: {base_profile}

    [Available compatible-algorithm information]
    {json.dumps(algorithm_performance_info, ensure_ascii=False, indent=2)}

    [Return format]
    {{
        "adapted_algorithms": ["Complementary parent algorithm"],
        "selection_reason": "Selection rationale"
    }}
    """
            llm_response = phase_client.generate_code(prompt, stream=False)
            if not llm_response:
                return self._select_other_algorithms_fallback(base_algorithm)
            try:
                selection_data = json.loads(llm_response)
            except:
                import re
                json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
                if json_match:
                    selection_data = json.loads(json_match.group())
                else:
                    return self._select_other_algorithms_fallback(base_algorithm)
            adapted_algorithms = selection_data.get("adapted_algorithms", [])
            valid_algos = []
            for algo in adapted_algorithms:
                algo_str = str(algo).strip()
                if algo_str in available_algorithms and algo_str not in valid_algos:
                    valid_algos.append(algo_str)
            return valid_algos[:1] if valid_algos else self._select_other_algorithms_fallback(base_algorithm)[:1]
        except Exception as e:
            logger.error(f"Compatible-algorithm recommendation failed: {e}")
            return self._select_other_algorithms_fallback(base_algorithm)

    def _force_sync_performance_records(self):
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
                        better_score = max(lib_score, scorer_score)
                        library_records[algo_name] = better_score
                        scorer_records[algo_name] = better_score
                        updated += 1
                elif lib_score is not None and scorer_score is None:
                    scorer_records[algo_name] = lib_score
                    new += 1
                elif scorer_score is not None and lib_score is None:
                    if self._is_valid_circle_score(scorer_score):
                        library_records[algo_name] = scorer_score
                        new += 1
            if updated > 0 or new > 0:
                logger.info(f"[Performance synchronization] Updated {updated} records and added {new} records.")
        except Exception as e:
            logger.error(f"Performance-record synchronization failed: {e}")

    def _is_valid_circle_score(self, score: float) -> bool:
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                score > 0 and score <= 3.0)

    def _select_other_algorithms_fallback(self, base_algorithm: str) -> List[str]:
        algorithm_names = self.algorithm_library.get_algorithm_names()
        algorithm_names = [str(name) for name in algorithm_names]
        base_algorithm = str(base_algorithm)
        other_algos = [algo for algo in algorithm_names if algo != base_algorithm]
        if len(other_algos) < 2:
            return other_algos
        try:
            all_performance = {}
            if self.algorithm_scorer and hasattr(self.algorithm_scorer, 'performance_records'):
                for algo, score in self.algorithm_scorer.performance_records.items():
                    if (algo in other_algos and
                            self._is_valid_circle_score(score) and
                            score < float('inf')):
                        all_performance[algo] = score
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                for algo, score in self.library_manager.performance_records.items():
                    if (algo in other_algos and
                            self._is_valid_circle_score(score) and
                            score < float('inf')):
                        if algo not in all_performance or score > all_performance[algo]:
                            all_performance[algo] = score
            if all_performance:
                sorted_algos = sorted(all_performance.items(), key=lambda x: x[1], reverse=True)
                selected = [algo[0] for algo in sorted_algos[:2]]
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
                if len(different_type_algos) >= 2:
                    selected = different_type_algos[:2]
                elif len(different_type_algos) == 1 and same_type_algos:
                    selected = [different_type_algos[0], same_type_algos[0]]
                else:
                    selected = other_algos[:2]
                logger.info(f"Selected algorithms using the type-diversity fallback: {selected}")
                return selected
        except Exception as e:
            logger.warning(f"Fallback strategy failed: {e}; using random selection.")
            if len(other_algos) >= 2:
                selected = random.sample(other_algos, 2)
            else:
                selected = other_algos
            logger.info(f"Selected algorithms using the random fallback: {selected}")
            return selected

    def _get_phase_client_unified(self, phase_name: str):
        if hasattr(self, 'csm_evolve_ref') and self.csm_evolve_ref:
            try:
                client = self.csm_evolve_ref._get_phase_client(phase_name,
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
                except:
                    pass
            return self.llm_client
        return None

    def _select_algorithms_default(self) -> Tuple[str, List[str]]:
        algorithm_names = self.algorithm_library.get_algorithm_names()
        if not algorithm_names:
            return "", []
        base_algorithm = algorithm_names[0]
        other_algos = algorithm_names[1:2]
        return base_algorithm, other_algos

    # ----------------- Circle-packing prompts (maximize the sum of radii) -----------------
    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        self.refresh_algorithm_profiles()
        problem_size = self._problem_definition()
        current_best_score = performance_indicators.get('current_best_score', 'Unknown')
        prompt = f"""
    Analyze the recorded circle-packing algorithms and propose evidence-based ways to obtain a larger valid sum of radii.

    ## Background
    - **Problem size**: {problem_size}
    - **Current best sum of radii**: {current_best_score}
    - **Historical evolution statistics**: {history_stats}

    ## Data-source analysis

    ### 1. Algorithm-library performance data
    {self._get_all_algorithms_complete_data().get('analysis', 'No data available')}

    ### 2. Eliminated-algorithm analysis
    {self._get_elimination_algorithms_complete_data().get('analysis', 'No data available')}

    Compare retained and eliminated algorithm descriptions with their recorded sums of radii. Distinguish observed performance from hypotheses about its cause. Derive useful lessons and avoidable failure modes without treating any one technique as universally good or bad. The goal is a larger valid sum of radii for 21 circles in a perimeter-4 rectangle; validity and solution quality come before runtime, while runtime remains a practical constraint.

    ## Analysis
    - Identify measured strengths, weaknesses, effective parameters, and avoidable failure modes. Do not infer performance for algorithms without recorded scores.
    - For direct improvement, identify a limitation of the current best algorithm and a concrete modification, using retained and eliminated descriptions and scores.
    - For combining two algorithms, identify complementary components, when to explore or refine, how layouts pass between components, and how feasibility is preserved. These are examples, not a mandatory component list.
    - For a new modification strategy, identify an evidenced bottleneck and a possible replacement or redesign. Consider initialization, exploration, refinement, width or radius adjustment, parameters, numerical behavior, and execution flow only where the records support them.
    - State why each proposal might increase the valid sum of radii, and which observed failure it avoids. Mark untested explanations as hypotheses.

    ## Output format (follow exactly)
    Return valid JSON in the following format. Include every field and do not add explanatory text:
    {{
        "performance_insights": {{
            "top_performers_analysis": "Analysis of the best-performing algorithms and their characteristics",
            "underperformers_analysis": "Analysis of lower-performing algorithms and possible reasons",
            "algorithm_type_performance": "Comparison of algorithm types for circle packing"
        }},
        "technical_effectiveness": {{
            "adaptive_mechanisms": "Observed effects of adaptive components, if any; otherwise state that none are evidenced"
        }},
        "parameter_patterns": {{
            "effective_ranges": "Observed effective parameter ranges and recommendations",
            "adaptive_parameters": "Evidence for parameter adaptation, if any; otherwise state that fixed parameters may suffice"
        }},
        "experience_patterns": {{
            "success_patterns": ["Successful pattern 1"],
            "failure_patterns": ["Observed failure pattern and its evidence"]
        }},
        "design_guidance": {{
            "crossover_directions": ["Evidence-based component combination, handoff, and failure to avoid"],
            "mutation_opportunities": ["Evidenced bottleneck, implementable redesign, and failure to avoid"],
            "greedy_directions": ["Limitation of the best algorithm, direct improvement, and failure to avoid"]
        }}
    }}

    ## Analysis requirements
    1. **Data-grounded**: Base every analysis on the supplied performance data.
    2. **Specific**: Avoid vague statements; name algorithms and parameter values when the data provide them.
    3. **Actionable**: State concrete design opportunities supported by the supplied evidence.
    4. **Problem-specific**: Analyze the circle-packing problem that maximizes the sum of radii.
    5. **Concise**: Do not repeat the same advice across fields.

    """
        return prompt

    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        self.refresh_algorithm_profiles()
        base_algorithm, other_algorithms = self._select_algorithms_with_probability_model()
        self.selected_crossover_parents = ([base_algorithm] if base_algorithm else []) + other_algorithms[:1]
        if len(self.selected_crossover_parents) != 2:
            raise ValueError("Crossover requires two distinct available parent algorithms")
        selected_algorithms_detailed_info = self._get_selected_algorithms_complete_info(
            base_algorithm, other_algorithms[:1]
        )
        target_algorithms = " + ".join(self.selected_crossover_parents)
        design_task = (
            f"Design a concrete strategy for combining {target_algorithms}. "
            "Use their actual code, descriptions, and recorded performance to choose complementary components. "
            "Specify when each component runs, how layouts pass between them, how feasibility is maintained, "
            "and why the combination may improve the valid sum of radii. Prefer solution quality and correctness; "
            "consider runtime without making it the primary objective. Label untested mechanisms as hypotheses."
        )
        design_guidance = phase0_diagnosis.get('design_guidance', {})
        experience_patterns = phase0_diagnosis.get('experience_patterns', {})
        performance_insights = phase0_diagnosis.get('performance_insights', {})

        prompt = f"""
    Design a feasible, high-quality packing strategy for the selected algorithms.

    ## Design basis
    - **Problem size**: {self._problem_definition()}
    - **Target algorithms**: {target_algorithms}

    ## Available algorithm information (base the design on these algorithms)
    {selected_algorithms_detailed_info}

    ## Recorded diagnosis (evaluate against the selected parents and task)

    ### 1. Performance insights
    {performance_insights.get('top_performers_analysis', 'Use observed characteristics of top-performing algorithms to inform the main framework.')}

    ### 2. Effective technical components
    {performance_insights.get('algorithm_type_performance', 'Refer to technical components supported by the available results.')}

    ### 3. Parameter patterns
    {phase0_diagnosis.get('parameter_patterns', {}).get('effective_ranges', 'Set parameters within ranges supported by the available experience.')}

    ### 4. Successful patterns
    {', '.join(experience_patterns.get('success_patterns', ['Apply successful patterns supported by the available results.']))}

    ### 5. Combination directions
    {', '.join(design_guidance.get('crossover_directions', ['Use the combination directions supported by the available guidance.']))}

    ### 6. Failure patterns to avoid
    {', '.join(experience_patterns.get('failure_patterns', ['Use eliminated-algorithm evidence where available.']))}

    ## Design task
    {design_task}
    The two selected parents are the design basis. Compare their actual components, strengths, and weaknesses before choosing what to retain, adapt, or omit. Specify a coherent backbone, component handoffs, and conditions for exploration and refinement where useful. A feasible n=21 strategy must handle the variable rectangle width (height = 2 - width), circle boundaries, pairwise non-overlap, and reliable calculation of the sum of radii. Do not paste two complete algorithms together or claim a performance gain before evaluation.

    ## Output format
    Return the strategy in the following JSON format. Include no additional text or explanation:

    {{
        "strategy_name": "A name that reflects the design strategy",
        "parent_algorithms": {json.dumps(self.selected_crossover_parents)},
        "architecture": {{
            "main_framework": "Identify the primary search procedure and explain its role",
            "integration_method": "Describe how the two parents' selected components are connected",
            "execution_flow": "List the complete algorithm steps in order"
        }},
        "techniques": {{
            "initialization": "Describe the initialization method and the reason for choosing it",
            "optimization": "Describe the core optimization techniques and their roles",
            "post_processing": "Describe post-processing and its trigger if useful; otherwise state that none is needed",
            "adaptive_mechanism": "Describe an adaptive mechanism and its trigger if useful; otherwise state why it is unnecessary"
        }},
        "experience_application": {{
            "applied_success_patterns": "List the successful patterns used when supported by the supplied evidence",
            "diversity_maintenance": "Describe diversity controls if useful; otherwise state why they are unnecessary",
            "exploration_exploitation_balance":"Describe when the chosen components explore or refine, if both roles are present"
        }},
        "design_reference": {{
            "followed_directions": "Identify the design directions followed and the modules or techniques that implement them",
            "performance_basis": "State the performance data in the supplied materials that support the design choices; do not invent results or references",
            "technical_basis": "Explain the technical rationale for the design choices"
        }}
    }}

    ## Quality requirements
    1. **Implementability**: Every design choice must be implementable in Python.
    2. **Suitability**: Parameter settings and component handoffs must fit the problem size (n={self.num_circles}) and preserve valid geometry.
    3. **Clarity**: Make every field specific and unambiguous; prioritize solution quality and reliability over speed, while respecting practical evaluation time.
    """
        return prompt

    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        design_guidance = phase0_diagnosis.get('design_guidance', {})
        experience_patterns = phase0_diagnosis.get('experience_patterns', {})
        performance_insights = phase0_diagnosis.get('performance_insights', {})
        user_guide = self._get_user_innovation_focus()

        prompt = f"""
    Design an implementable packing algorithm around a bottleneck supported by the supplied evidence.

    ## Design basis
    - **Problem size**: {self._problem_definition()}
    - **Objective**: Design one packing algorithm that addresses a limitation identified in the available evidence.

    ## Experience guidance

    1. Key limitations
    {performance_insights.get('underperformers_analysis', 'Use the available performance evidence to identify limitations to address.')}

    2. Opportunities to improve technical components
    {phase0_diagnosis.get('technical_effectiveness', {}).get('adaptive_mechanisms', 'Use the available evidence to identify technical components that may be improved.')}

    3. Parameter-adjustment needs
    {phase0_diagnosis.get('parameter_patterns', {}).get('adaptive_parameters', 'Consider parameter-adaptation strategies when supported by the available evidence.')}

    4. Failure patterns
    {', '.join(experience_patterns.get('failure_patterns', ['Avoid failure patterns identified in the available evidence.']))}

    5. Modification opportunities
    {', '.join(design_guidance.get('mutation_opportunities', ['Use the modification opportunities supported by the available guidance.']))}

    6. Retained-algorithm strengths and evidence
    {performance_insights.get('top_performers_analysis', 'Use the retained descriptions and performance records to choose a sound starting point.')}

    {user_guide}

    ## Design task
    Design one coherent circle-packing algorithm from the supplied bottleneck evidence and advice. Consider whether the bottleneck lies in generating diverse feasible layouts, local refinement, radius or width adjustment, parameter choices, repair, execution flow, or another observed issue. These are possibilities, not mandatory components. Explain the new structure or redesign, its role and trigger conditions, and how it could increase the valid sum of radii for 21 circles without breaking the return contract. Use eliminated-algorithm lessons to avoid repeating measured weaknesses. Put correctness and solution quality first; account for runtime second. Do not assert an unmeasured gain.

    ## Output format
    Return the strategy in the following JSON format. Include no additional text or explanation:

    {{
        "innovation_name": "A name that reflects the proposed modification",
        "problem_focus": {{
            "targeted_bottlenecks": "Identify the specific limitations to address",
            "technical_breakthroughs": "Describe the concrete technical changes to be implemented",
            "performance_targets": "State measurable performance targets only when supported by the supplied evidence"
        }},
        "core_innovations": {{
            "novel_initialization": "Describe an initialization change only if the bottleneck calls for it; otherwise state that the sound method remains",
            "novel_optimization": "Describe the component changed to address the evidenced bottleneck",
            "advanced_adaptation": "Describe adaptation only if justified; otherwise state that none is needed",
            "theoretical_basis": "State the theoretical or empirical basis"
        }},
        "parameter_system": {{
            "robust_design": "Describe a robust parameter design and relate it to the problem scale",
            "intelligent_adaptation": "Describe parameter adaptation only if needed; otherwise state that fixed controls suffice",
            "convergence_innovation": "Describe a practical stopping rule"
        }},
        "design_reference": {{
            "followed_opportunities": "Identify the modification opportunities followed and how they are implemented",
            "avoided_failures": "Identify the failure patterns avoided and how they are addressed"
        }}
    }}

    ## Quality requirements
    1. **Specificity**: Describe the proposed technical changes concretely.
    2. **Implementability**: Every proposed change must be implementable in Python.
    3. **Technical detail**: Include implementation-relevant details and avoid unsupported claims.
    """
        return prompt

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

    def _build_crossover_prompt(self, crossover_strategy):
        strategy_name = crossover_strategy.get('strategy_name', 'Task-specific algorithm')
        parents = crossover_strategy.get('parent_algorithms', [])
        parent_info = self._get_selected_algorithms_complete_info(
            parents[0], parents[1:]) if isinstance(parents, list) and len(parents) == 2 else "Two parent sources are required."
        architecture = crossover_strategy.get('architecture', {})
        techniques = crossover_strategy.get('techniques', {})
        experience = crossover_strategy.get('experience_application', {})
        design_reference = crossover_strategy.get('design_reference', {})

        prompt = f"""
    Implement the proposed two-parent strategy in complete, executable Python code. Prioritize a valid, high-quality packing and reliable execution; consider runtime after those requirements.

    ## Problem definition
    {self._problem_definition()} {self._output_contract()}

    ## Code-generation basis
    **Strategy name**: {strategy_name}

    ### Selected parent descriptions, performance, and implementations
    {parent_info}

    Use the parents' real implementations and descriptions as references. Integrate only the components chosen in the strategy, with explicit data flow between them; do not merely concatenate both programs. If a proposed detail would break geometric validity or the required interface, implement the nearest valid version and make that choice clear in the algorithm description.

    ### Architecture
    - Main framework: {architecture.get('main_framework', 'Framework to implement')}
    - Design organization: {architecture.get('integration_method', 'Design organization to implement')}
    - Execution flow: {architecture.get('execution_flow', 'Execution flow to follow')}

    ### Technical components
    - Initialization method: {techniques.get('initialization', 'Initialization strategy')}
    - Optimization method: {techniques.get('optimization', 'Optimization method')}
    - Post-processing: {techniques.get('post_processing', 'None unless justified by the strategy')}
    - Adaptive mechanism: {techniques.get('adaptive_mechanism', 'None unless justified by the strategy')}

    ### Application of experience
    - Successful patterns: {experience.get('applied_success_patterns', 'Patterns to apply')}
    - Diversity maintenance: {experience.get('diversity_maintenance', 'How diversity is maintained')}
    - Balance strategy: {experience.get('exploration_exploitation_balance', 'Strategy for balancing exploration and exploitation')}

    ### Design rationale
    - Directions followed: {design_reference.get('followed_directions', 'Design directions to follow')}
    - Performance basis: {design_reference.get('performance_basis', 'Available performance evidence')}
    - Technical basis: {design_reference.get('technical_basis', 'Technical rationale')}

    ## Quality requirements (mandatory)
    1. **Syntax**: Define all variables and functions and avoid syntax errors.
    2. **Complete logic**: Implement the chosen flow from initialization through output; include repair or post-processing only where useful.
    3. **Constraints**: Every circle must remain inside the variable-width rectangle and no pair may overlap; the evaluator validates both.
    4. **Executability**: The code must run directly and return a valid result.
    5. **Practical runtime**: Bound restarts and optimization work for the evaluator's time limit. Do not sacrifice packing quality or correctness merely to meet an arbitrary asymptotic target.
    6. **Numerical stability**: Avoid division by zero and overflow; use numerically stable methods.
    7. **Code style**: Import only required libraries, use clear function names, and add appropriate comments.

    ## Output format (follow exactly)
    Return only the specified algorithm name, brief description, and complete code block; add no other text.
    **Required:**
        1. run_packing() must follow this output contract: {self._output_contract()}
    Use the following structure:

    === Crossover-line algorithm ===
    Algorithm name: {strategy_name}
    Algorithm description: [Description of the generated algorithm]

    # EVOLVE-BLOCK-START
    # Include only imports and helper functions required by the algorithm.

{self._output_example()}

    # EVOLVE-BLOCK-END

    Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
    """
        return prompt

    def _build_mutation_prompt(self, mutation_strategy):
        innovation_name = mutation_strategy.get('innovation_name', 'Modified algorithm')
        problem_focus = mutation_strategy.get('problem_focus', {})
        core_innovations = mutation_strategy.get('core_innovations', {})
        parameter_system = mutation_strategy.get('parameter_system', {})
        design_reference = mutation_strategy.get('design_reference', {})

        prompt = f"""
    Implement the proposed bottleneck-driven strategy in complete, executable Python code. Prioritize a valid, high-quality packing and reliable execution; consider runtime after those requirements.

    ## Problem definition
    {self._problem_definition()} {self._output_contract()}

    ## Code-generation basis
    **Modification name**: {innovation_name}

    Implement one self-contained packing algorithm from the supplied bottleneck-driven strategy. Keep its proposed structure and component roles coherent. The strategy may change initialization, search, refinement, parameters, feasibility handling, or execution flow when justified; it need not change every component. Explain the implemented change in the algorithm description.

    ### Problem focus
    - Limitations addressed: {problem_focus.get('targeted_bottlenecks', 'Limitations to address')}
    - Technical changes: {problem_focus.get('technical_breakthroughs', 'Technical changes to implement')}
    - Performance targets: {problem_focus.get('performance_targets', 'Performance targets')}

    ### Core method references
    1. Initialization: {core_innovations.get('novel_initialization', 'Proposed initialization method')}
    2. Optimization: {core_innovations.get('novel_optimization', 'Proposed optimization technique')}
    3. Adaptation: {core_innovations.get('advanced_adaptation', 'Proposed adaptive mechanism')}
    4. Basis: {core_innovations.get('theoretical_basis', 'Theoretical or empirical basis')}

    ### Parameter-system references
    - Robust design: {parameter_system.get('robust_design', 'Robust parameter design')}
    - Adaptation: {parameter_system.get('intelligent_adaptation', 'Parameter-adaptation logic')}
    - Convergence: {parameter_system.get('convergence_innovation', 'Convergence criterion')}

    ### Design references
    - Opportunities followed: {design_reference.get('followed_opportunities', 'Modification opportunities to follow')}
    - Failure patterns avoided: {design_reference.get('avoided_failures', 'Failure patterns to avoid')}

    ## Quality requirements (mandatory)
    1. **Syntax**: Define all variables and functions and avoid syntax errors.
    2. **Complete logic**: Implement the chosen flow from initialization through output; include repair or post-processing only where useful.
    3. **Constraints**: Every circle must remain inside the variable-width rectangle and no pair may overlap; the evaluator validates both.
    4. **Executability**: The code must run directly and return a valid result.
    5. **Practical runtime**: Bound restarts and optimization work for the evaluator's time limit. Do not sacrifice packing quality or correctness merely to meet an arbitrary asymptotic target.
    6. **Numerical stability**: Avoid division by zero and overflow; use numerically stable methods.
    7. **Code style**: Import only required libraries, use clear function names, and add appropriate comments.

    ## Output format (follow exactly)
    Return only the specified algorithm name, brief description, and complete code block; add no other text.
    **Required:**
        1. run_packing() must follow this output contract: {self._output_contract()}

    Use the following structure:

    === Mutation-line algorithm ===
    Algorithm name: {innovation_name}
    Algorithm description: [Description of the modified algorithm]

    # EVOLVE-BLOCK-START
    # Include only imports and helper functions required by the algorithm.

{self._output_example()}
    # EVOLVE-BLOCK-END

    Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
    """
        return prompt

    def _build_greedy_prompt(self, best_library_algo_info, phase0_diagnosis=None):
        phase0_experience = ""
        if phase0_diagnosis:
            diag = phase0_diagnosis
            perf_insights = diag.get('performance_insights', {})
            param_patterns = diag.get('parameter_patterns', {})
            exp_patterns = diag.get('experience_patterns', {})
            design_guide = diag.get('design_guidance', {})

            useful_parts = []

            top_performers = perf_insights.get('top_performers_analysis', '').strip()
            if top_performers:
                useful_parts.append(f"Top-performing algorithm characteristics: {top_performers}")

            effective_ranges = param_patterns.get('effective_ranges', '').strip()
            if effective_ranges:
                useful_parts.append(f"Effective parameter ranges: {effective_ranges}")

            success_patterns = exp_patterns.get('success_patterns', [])
            if success_patterns and isinstance(success_patterns, list):
                success_str = ', '.join(str(p) for p in success_patterns if p)
                if success_str:
                    useful_parts.append(f"Successful patterns: {success_str}")

            failure_patterns = exp_patterns.get('failure_patterns', [])
            if failure_patterns and isinstance(failure_patterns, list):
                failure_str = ', '.join(str(p) for p in failure_patterns if p)
                if failure_str:
                    useful_parts.append(f"Failure patterns to avoid: {failure_str}")

            greedy_directions = design_guide.get('greedy_directions', [])
            if isinstance(greedy_directions, list) and greedy_directions:
                useful_parts.append(f"Direct improvement directions: {', '.join(str(d) for d in greedy_directions if d)}")

            if useful_parts:
                phase0_experience = "\n".join([f"- {part}" for part in useful_parts])
                phase0_experience = "\n### Diagnostic evidence relevant to improving the supplied baseline\n" + phase0_experience
            else:
                phase0_experience = "\n### Diagnostic evidence\nNo diagnostic evidence is available.\n"
        else:
            phase0_experience = "\n### Diagnostic evidence\nNo diagnostic evidence is available.\n"

        prompt = f"""
    Improve the current best library algorithm for this circle-packing problem. Return complete, executable Python code.

    ## Problem definition
    {self._problem_definition()} {self._output_contract()}

    ## Baseline algorithm and source
    {best_library_algo_info}

    ## Relevant diagnostic evidence
    {phase0_experience}

    ## Modification criterion
    Use the current best algorithm's code and description together with the supplied diagnostic lessons from retained and eliminated algorithms. Choose one coherent improvement or a tightly coupled set of changes that addresses a supported limitation and avoids a repeated failure mode. Adapt the advice to this n=21 variable-width rectangle rather than applying it rigidly. Preserve valid packing and the required return contract. Seek a larger valid sum of radii; correctness and solution quality come first, with runtime kept practical. Do not claim an unmeasured gain.

    ## Quality requirements (mandatory)
    1. **Syntax**: Define all variables and functions and avoid syntax errors.
    2. **Complete logic**: Implement the chosen improvement through output; include repair or post-processing only where useful.
    3. **Constraints**: Every circle must remain inside the variable-width rectangle and no pair may overlap; the evaluator validates both.
    4. **Executability**: The code must run directly and return a valid result.
    5. **Practical runtime**: Bound restarts and optimization work for the evaluator's time limit. Do not sacrifice packing quality or correctness merely to meet an arbitrary asymptotic target.
    6. **Numerical stability**: Avoid division by zero and overflow; use numerically stable methods.
    7. **Code style**: Import only required libraries, use clear function names, and add appropriate comments.

    ## Output format (follow exactly)
    Return only the specified algorithm name, brief description, and complete code block; add no other text.
    **Required:**
        1. run_packing() must follow this output contract: {self._output_contract()}

    Use the following structure:
    === Greedy-line algorithm ===
    Algorithm name: [Name reflecting the improvement]
    Algorithm description: [Specific improvement based on the problem analysis]

    # EVOLVE-BLOCK-START
    # Include only imports and helper functions required by the algorithm.

{self._output_example()}
    # EVOLVE-BLOCK-END

    Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
    """
        return prompt

    def _get_user_innovation_focus(self) -> str:
        if not self.user_mutation_guide or not self.user_mutation_guide.get('enabled', False):
            return ""
        focus_areas = self.user_mutation_guide.get('innovation_focus_areas', [])
        specific_ideas = self.user_mutation_guide.get('specific_ideas', [])
        implementation_constraints = self.user_mutation_guide.get('implementation_constraints', [])
        performance_targets = self.user_mutation_guide.get('performance_targets', {})
        focus_info = []
        focus_info.append("### User-provided guidance:")
        if focus_areas:
            focus_info.append(f"- **Focus areas**: {focus_areas}")
        if specific_ideas:
            focus_info.append(f"- **Specific ideas**: {specific_ideas}")
        if implementation_constraints:
            focus_info.append(f"- **Implementation constraints**: {implementation_constraints}")
        if performance_targets:
            focus_info.append(f"- **Performance targets**: {performance_targets}")
        return "\n".join(focus_info)

    def _get_selected_algorithms_complete_info(self, base_algorithm: str, other_algorithms: List[str]) -> str:
        if not base_algorithm and not other_algorithms:
            return "The algorithm library is empty; no stored parent algorithms are available."
        detailed_info = []
        base_info = self._get_algorithm_complete_info(base_algorithm)
        detailed_info.append(f"## Base algorithm: {base_algorithm}")
        detailed_info.append(base_info)
        for i, algorithm in enumerate(other_algorithms[:]):
            algo_info = self._get_algorithm_complete_info(algorithm)
            detailed_info.append(f"## Auxiliary algorithm {i+1}: {algorithm}")
            detailed_info.append(algo_info)
        code_references = self._get_selected_algorithms_code_references(base_algorithm, other_algorithms)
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
                for hp in hyperparameters[:3]:
                    if isinstance(hp, dict):
                        name = hp.get('name', 'Unknown')
                        value = hp.get('value', 'Unknown')
                        desc = hp.get('description', '')
                        hyperparams_info.append(f"{name}={value}{'('+desc+')' if desc else ''}")
                if hyperparams_info:
                    info_sections.append(f"**Hyperparameters**: {', '.join(hyperparams_info)}")
            elif isinstance(hyperparameters, str):
                info_sections.append(f"**Hyperparameters**: {hyperparameters}")
            if 'exploration_exploitation_balance' in profile:
                info_sections.append(f"**Exploration-exploitation balance**: {profile['exploration_exploitation_balance']}")
            if 'parameter_sensitivity' in profile:
                info_sections.append(f"**Parameter sensitivity**: {profile['parameter_sensitivity']}")
            if 'convergence_behavior' in profile:
                info_sections.append(f"**Convergence behavior**: {profile['convergence_behavior']}")
            if 'suitable_problem_scales' in profile:
                info_sections.append(f"**Suitable problem scales**: {profile['suitable_problem_scales']}")
            score_text = f"{performance:.10f} (sum of radii)" if performance is not None else "Not recorded"
            info_sections.append(f"**Performance score**: {score_text}")
            info_sections.append(f"**Implementation complexity**: {profile.get('implementation_complexity', 'Medium')}")
            info_sections.append(f"**Combination potential**: {profile.get('combination_potential', 'Medium')}")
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

    def _get_selected_algorithms_code_references(self, base_algorithm: str, other_algorithms: List[str]) -> str:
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

    def _get_framework_incumbent_info(self) -> str:
        framework = self.csm_evolve_ref
        code = getattr(framework, "current_code", None) or getattr(framework, "initial_code", None)
        if not isinstance(code, str) or not code.strip():
            return ("### Greedy-line basis: The algorithm library is empty and no framework starting code is available. "
                    "Design from the problem definition and available evidence; do not claim to reuse a parent algorithm.")
        return ("### Greedy-line basis: Framework incumbent code (not a stored library algorithm)\n"
                "Use this code as the current baseline; do not describe it as a library parent.\n"
                "```python\n" + code.rstrip() + "\n```")

    def _get_best_library_algorithm_info(self) -> str:
        """Return full information for the current best algorithm in the library."""
        try:
            self.refresh_algorithm_profiles()
            if not self.library_manager:
                return self._get_framework_incumbent_info()
            library_status = self.library_manager.get_library_status()
            best_algorithm = library_status.get("best_algorithm", "None")
            best_score = library_status.get("best_score", 0.0)
            if best_algorithm == "None" or best_score == 0.0:
                return self._get_framework_incumbent_info()
            best_profile = self.algorithm_profiles.get(best_algorithm, {})
            best_code = self.algorithm_library.get_algorithm_code(best_algorithm)
            if not best_code:
                return self._get_framework_incumbent_info()
            info_sections = []
            info_sections.append("### Greedy-line basis: Current best algorithm in the library")
            info_sections.append(f"- **Algorithm name**: {best_algorithm}")
            info_sections.append(f"- **Current score**: {best_score:.10f} (sum of radii)")
            info_sections.append(f"- **Algorithm type**: {best_profile.get('algorithm_type', 'Unknown')}")
            info_sections.append(f"- **Core idea**: {best_profile.get('core_idea', 'Not provided')}")
            info_sections.append(f"- **Characteristics**: {best_profile.get('characteristics', 'Not provided')}")
            info_sections.append(f"- **Advantages**: {best_profile.get('advantages', 'Not provided')}")
            info_sections.append(f"- **Limitations**: {best_profile.get('disadvantages', 'Not provided')}")
            info_sections.append(f"- **Time complexity**: {best_profile.get('time_complexity', 'Unknown')}")
            info_sections.append(f"- **Space complexity**: {best_profile.get('space_complexity', 'Unknown')}")
            info_sections.append(f"- **Hyperparameters**: {best_profile.get('hyperparameters', 'Not provided')}")
            info_sections.append(f"- **Implementation complexity**: {best_profile.get('implementation_complexity', 'Low')}")
            info_sections.append(f"- **Combination potential**: {best_profile.get('combination_potential', 'High')}")
            if best_code:
                info_sections.append("\n### Current best algorithm code")
                info_sections.append("```python")
                info_sections.append(best_code)
                info_sections.append("```")
            return "\n".join(info_sections)
        except Exception as e:
            logger.warning(f"Failed to retrieve best-algorithm information: {e}")
            return self._get_framework_incumbent_info()

    def _get_all_algorithms_complete_data(self) -> Dict:
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            if not algorithm_names:
                return {"analysis": "The algorithm library is empty."}
            analysis = []
            analysis.append(f"### Algorithm library overview: {len(algorithm_names)} algorithms")
            all_algorithms = []
            for algo_name in algorithm_names:
                profile = self.algorithm_profiles.get(algo_name, {})
                score = self._get_algorithm_accurate_score(algo_name)
                algo_info = f"""
    [Algorithm: {algo_name}]
    - Performance score: {f'{score:.10f}' if score is not None else 'Not recorded'}
    - Algorithm type: {profile.get('algorithm_type', 'Unknown')}
    - Core idea: {profile.get('core_idea', 'Not provided')}
    - Technical characteristics: {', '.join(profile.get('characteristics', [])) if profile.get('characteristics') else 'Not provided'}
    - Advantages: {', '.join(profile.get('advantages', [])) if profile.get('advantages') else 'Not provided'}
    - Limitations: {', '.join(profile.get('disadvantages', [])) if profile.get('disadvantages') else 'Not provided'}
    - Exploration-exploitation balance: {profile.get('exploration_exploitation_balance', 'Unknown')}
    - Parameter sensitivity: {profile.get('parameter_sensitivity', 'Unknown')}
    """
                all_algorithms.append({
                    'name': algo_name,
                    'score': score,
                    'info': algo_info
                })
            all_algorithms.sort(key=lambda x: x['score'] if x['score'] is not None else float('-inf'), reverse=True)
            analysis.append("\n### Performance ranking (best to worst)")
            for idx, algo in enumerate(all_algorithms, 1):
                score_text = f"{algo['score']:.10f}" if algo['score'] is not None else "Not recorded"
                analysis.append(f"{idx}. {algo['name']}: {score_text}")
            analysis.append("\n### Complete algorithm profiles")
            for algo in all_algorithms:
                analysis.append(algo['info'])
            return {
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"analysis": f"Failed to retrieve data: {str(e)}"}

    def _get_elimination_algorithms_complete_data(self) -> Dict:
        try:
            eliminated_profiles = self.algorithm_library.load_eliminated_profiles()
            if not eliminated_profiles:
                return {"count": 0, "analysis": "No eliminated-algorithm records are available."}
            analysis = []
            analysis.append(f"### Number of eliminated algorithms: {len(eliminated_profiles)}")
            analysis.append("\n### Eliminated algorithms: descriptions and recorded performance")
            for name, profile in eliminated_profiles.items():
                recorded_score = profile.get('old_performance')
                score_text = (f"{float(recorded_score):.10f} (sum of radii)"
                              if isinstance(recorded_score, (int, float)) else "Not recorded")
                analysis.append(
                    f"- {name}: score={score_text}; core idea={profile.get('core_idea', 'Not recorded')}; "
                    f"search strategy={profile.get('search_strategy', 'Not recorded')}; "
                    f"strengths={profile.get('advantages', 'Not recorded')}; "
                    f"limitations={profile.get('disadvantages', 'Not recorded')}; "
                    f"elimination reason={profile.get('elimination_reason', 'Not recorded')}")
            reason_stats = {}
            for profile in eliminated_profiles.values():
                reason = profile.get('elimination_reason', 'Unknown reason')
                if reason not in reason_stats:
                    reason_stats[reason] = 0
                reason_stats[reason] += 1
            analysis.append("\n### Main elimination reasons")
            for reason, count in sorted(reason_stats.items(), key=lambda x: x[1], reverse=True):
                analysis.append(f"- {reason}: {count}")
            disadvantage_stats = {}
            for profile in eliminated_profiles.values():
                disadvantages = profile.get('disadvantages', [])
                if isinstance(disadvantages, list):
                    for dis in disadvantages:
                        if isinstance(dis, str) and dis.strip():
                            if dis not in disadvantage_stats:
                                disadvantage_stats[dis] = 0
                            disadvantage_stats[dis] += 1
            analysis.append("\n### Common technical limitations")
            for dis, count in sorted(disadvantage_stats.items(), key=lambda x: x[1], reverse=True)[:10]:
                analysis.append(f"- {dis}: {count} algorithms")
            analysis.append("\n### Lessons from eliminated algorithms")
            failure_modes = []
            for reason in reason_stats.keys():
                reason_lower = str(reason).lower()
                if '\u53c2\u6570' in reason_lower and '\u654f\u611f' in reason_lower:
                    failure_modes.append("High parameter sensitivity")
                elif '\u91cd\u53e0' in reason_lower:
                    failure_modes.append("Overlap issues")
                elif '\u6536\u655b' in reason_lower:
                    failure_modes.append("Convergence issues")
                elif '\u590d\u6742' in reason_lower:
                    failure_modes.append("High computational complexity")
            for mode in set(failure_modes):
                analysis.append(f"- Avoid: {mode}")
            return {
                "count": len(eliminated_profiles),
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"count": 0, "analysis": f"Eliminated-algorithm analysis failed: {str(e)}"}

    def _get_algorithm_accurate_score(self, algorithm_name: str) -> float:
        try:
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                score = self.library_manager.performance_records.get(algorithm_name)
                if score is not None and self._is_valid_circle_score(score):
                    return float(score)
            if self.algorithm_scorer and hasattr(self.algorithm_scorer, 'performance_records'):
                score = self.algorithm_scorer.performance_records.get(algorithm_name)
                if score is not None and self._is_valid_circle_score(score):
                    return float(score)
            profile = self.algorithm_profiles.get(algorithm_name, {})
            if 'best_performance' in profile:
                score = profile['best_performance']
                if isinstance(score, (int, float)) and self._is_valid_circle_score(score):
                    return float(score)
            return self._get_algorithm_performance_estimate(algorithm_name)
        except Exception:
            return None

    def _get_algorithm_performance_estimate(self, algorithm_name: str) -> float:
        try:
            performance_sources = []
            if self.algorithm_scorer and hasattr(self.algorithm_scorer, 'performance_records'):
                scorer_score = self.algorithm_scorer.performance_records.get(algorithm_name)
                if scorer_score is not None and self._is_valid_circle_score(scorer_score):
                    performance_sources.append(scorer_score)
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                library_score = self.library_manager.performance_records.get(algorithm_name)
                if library_score is not None and self._is_valid_circle_score(library_score):
                    performance_sources.append(library_score)
            profile = self.algorithm_profiles.get(algorithm_name, {})
            if 'best_performance' in profile:
                profile_score = profile['best_performance']
                if isinstance(profile_score, (int, float)) and self._is_valid_circle_score(profile_score):
                    performance_sources.append(float(profile_score))
            if performance_sources:
                best_score = max(performance_sources)  # Higher scores are better.
                logger.debug(f"Estimated performance for {algorithm_name}: {best_score:.10f}")
                return best_score
            return None
        except Exception as e:
            logger.warning(f"Failed to estimate performance for {algorithm_name}: {e}")
            return None

