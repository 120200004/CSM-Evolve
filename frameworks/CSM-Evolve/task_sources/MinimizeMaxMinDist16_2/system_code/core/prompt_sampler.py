# PromptSampler for the MinimizeMaxMinDist benchmark.
import json
import logging
import math
from typing import Optional, Dict, List, Tuple, Any

from core.algorithm_scorer import AlgorithmScorer
from core.problem_diagnosis import ProblemDiagnosis

logger = logging.getLogger(__name__)

# ===== Point-distribution helpers =====
_POINT_HELPER_CODE = '''
# ===== Point-distribution helpers =====
import numpy as np
from scipy.spatial.distance import pdist

def compute_min_max_ratio(points):
    """Compute the minimum-to-maximum pairwise-distance ratio."""
    if len(points) < 2:
        return 0.0
    distances = pdist(points)
    d_min = np.min(distances)
    d_max = np.max(distances)
    if d_max == 0:
        return 0.0
    return d_min / d_max

def compute_combined_score(points):
    """Compute combined_score = (d_max / d_min)^2."""
    ratio = compute_min_max_ratio(points)
    if ratio == 0:
        return 1e6
    return (1.0 / ratio) ** 2

def is_valid_points(points):
    """Validate a set of 16 points in two dimensions with coordinates in [0, 1]."""
    if points.shape != (16, 2):
        return False
    if not np.all(np.isfinite(points)) or np.any(points < 0) or np.any(points > 1):
        return False
    if np.min(pdist(points)) <= 1e-9:
        return False
    return True
# ===== End of point-distribution helpers =====
'''


class PromptSampler:
    def __init__(self, program_db, algorithm_library,
                 num_units: int = 16,
                 library_manager=None, llm_client=None, user_mutation_guide=None):
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.num_units = num_units  # Number of points.
        self.problem_diagnosis = ProblemDiagnosis(num_points=num_units)
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.csm_evolve_ref = None
        self.library_manager = library_manager
        self.llm_client = llm_client
        self.user_mutation_guide = user_mutation_guide or {}

        if library_manager:
            self.algorithm_scorer = AlgorithmScorer(library_manager)
            self._validate_algorithm_profiles_lightweight()
        else:
            logger.info("Algorithm-library manager has not been set.")
        self._profiles_validated = True

    def set_user_mutation_guide(self, mutation_config: Dict):
        self.user_mutation_guide = mutation_config
        logger.info(f"User-guided mutation configuration set: {mutation_config.get('enabled', False)}")

    def set_csm_evolve_reference(self, csm_evolve_instance):
        self.csm_evolve_ref = csm_evolve_instance
        logger.info("CSM-Evolve references have been set.")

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
            logger.error("Algorithm scorer has not been set.")
            return self._select_algorithms_default()
        try:
            logger.info("[Algorithm selection] Starting probabilistic-model selection.")
            self._force_sync_performance_records()
            algorithm_scores = self.algorithm_scorer.score_algorithms()
            if not algorithm_scores:
                return self._select_algorithms_default()
            valid_scores = {k: v for k, v in algorithm_scores.items()
                            if v is not None and self.algorithm_library.algorithm_exists(k)}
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
                            algo != base_algorithm and not valid_other_algos):
                        valid_other_algos.append(algo)
            valid_other_algos = valid_other_algos[:1]
            logger.info(f"Algorithm selection completed: base={base_algorithm}, others={valid_other_algos}")
            return base_algorithm, valid_other_algos
        except Exception as e:
            logger.error(f"Probabilistic-model algorithm selection failed: {e}")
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
As an algorithm-combination expert, recommend one algorithm that is most compatible with the selected base algorithm for complementary integration.
The task is to place 16 points in [0,1]^2 while minimizing (d_max/d_min)^2. Favor complementary components that may improve the valid raw objective, using the available performance evidence.

[Base algorithm information]
- Algorithm name: {base_algorithm}
- Algorithm information: {base_profile}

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

            try:
                selection_data = json.loads(llm_response)
            except Exception:
                import re
                json_match = re.search(r'\{.*\}', llm_response, re.DOTALL)
                if json_match:
                    selection_data = json.loads(json_match.group())
                else:
                    return self._select_other_algorithms_fallback(base_algorithm)

            adapted_algorithms = selection_data.get("adapted_algorithms", [])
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
                        logger.info(f"Matched LLM output '{algo_str}' to library algorithm '{original_name}'.")
                else:
                    if algo_str in available_algorithms and algo_str not in valid_algos and algo_str != base_algorithm:
                        valid_algos.append(algo_str)
                        logger.info(f"Matched algorithm name directly: '{algo_str}'.")
                    else:
                        logger.warning(f"Could not match algorithm name: '{algo_str}'.")

            if not valid_algos:
                logger.warning("No valid parent match; falling back to the backup strategy.")
                return self._select_other_algorithms_fallback(base_algorithm)

            return valid_algos[:1]

        except Exception as e:
            logger.error(f"Crossover-compatible algorithm recommendation failed: {e}")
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
                logger.info(f"[Performance synchronization] updated={updated}, added={new}.")
        except Exception as e:
            logger.error(f"Performance-record synchronization failed: {e}")

    def _is_valid_score(self, score: float) -> bool:
        # combined_score is checked for finite, positive values.
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 <= score < 100)

    def _select_other_algorithms_fallback(self, base_algorithm: str) -> List[str]:
        candidates = [name for name in self.algorithm_library.get_algorithm_names()
                      if name != base_algorithm]
        if not candidates:
            return []
        records = getattr(self.library_manager, "performance_records", {}) if self.library_manager else {}
        measured = [(records[name], name) for name in candidates
                    if name in records and self._is_valid_score(records[name])]
        if measured:
            return [min(measured)[1]]
        base_type = self.algorithm_profiles.get(base_algorithm, {}).get("algorithm_type")
        complementary = [name for name in candidates
                         if self.algorithm_profiles.get(name, {}).get("algorithm_type") != base_type]
        return [(complementary or candidates)[0]]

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
        """Choose the default algorithm for MinimizeMaxMinDist (n=16, d=2)."""
        algorithm_names = self.algorithm_library.get_algorithm_names()
        if not algorithm_names:
            return "", []
        records = getattr(self.library_manager, "performance_records", {}) if self.library_manager else {}
        measured = [(records[name], name) for name in algorithm_names
                    if name in records and self._is_valid_score(records[name])]
        base_algorithm = min(measured)[1] if measured else algorithm_names[0]
        other_algos = self._select_other_algorithms_fallback(base_algorithm)
        return base_algorithm, other_algos

    # ========== Phase 0: Problem diagnosis ==========
    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        current_best_score = performance_indicators.get('current_best_score', 'Unknown')
        target_value = 12.88927
        prompt = f"""
You are an expert in point-distribution optimization. Use the complete performance data to identify concrete, evidence-based performance patterns and design opportunities.

## Background
    - **Problem definition**: Place 16 points in the unit square [0,1]×[0,1] and maximize min_distance / max_distance, equivalently minimizing (max/min)^2.
    - **Problem type**: Point-distribution optimization, a geometric layout problem that minimizes (d_max/d_min)^2.
    - **Problem size**: 16 points
    - **Current best score**: {current_best_score}
    - **Historical evolution statistics**: {history_stats}

## Data-source analysis
### 1. Algorithm-library performance data
{self._get_all_algorithms_complete_data().get('analysis', 'No data available')}

### 2. Eliminated-algorithm analysis
{self._get_elimination_algorithms_complete_data().get('analysis', 'No data available')}

## Analysis requirements (five dimensions)

### Dimension 1: Performance insights
    - **Top-performing algorithms**: Which algorithms achieved the smallest (d_max/d_min)^2, and what characteristics contributed to their performance?
    - **Underperforming algorithms**: Which algorithms achieved higher scores, and what may account for their performance?
    - **Effective technical components**: Identify techniques reflected in the supplied data, without assuming a particular initialization or optimizer was used.

### Dimension 2: Technical effectiveness
    - **Effective technical components**: Which specific techniques performed well on this problem?
    - **Adaptive mechanisms**: Assess the observed effects of existing adaptive mechanisms.
    - **Exploration-exploitation balance**: Assess how the algorithms balance exploring new configurations with exploiting known dense layouts.

### Dimension 3: Parameter patterns
    - **Effective parameter ranges**: Which parameter settings performed well at the current problem scale?
    - **Termination-criterion refinement**: Are the current termination criteria appropriate, and how might they be refined?
    - **Adaptive-parameter recommendations**: Which parameters may be suitable for adaptive adjustment?

### Dimension 4: Summary of empirical patterns
    - **Successful patterns**: Which design patterns were associated with lower scores?
    - **Failure patterns**: Which practices were associated with worse scores, invalid outputs, or unnecessary cost?
    - **Task relevance**: Draw conclusions for 16 points in two dimensions; do not infer trends from unavailable problem sizes.

### Dimension 5: Design guidance
    **Crossover-line directions (for algorithm combination)**:
    - Use active and eliminated algorithm descriptions and performance records to explain how compatible components could be combined, when to explore or refine, and which observed weaknesses to avoid.

    **Mutation-line opportunities (for algorithm modification)**:
    - Compare active and eliminated descriptions with their performance records. Identify plausible bottlenecks and lessons to avoid, distinguishing evidence from hypotheses. Consider exploration, refinement, parameters, control flow and other issues suggested by the data; these examples are not exhaustive. Propose feasible new structures or changes to address the identified bottleneck.

    **Current-best improvement**:
    - Summarize how to improve the current best library algorithm using its description and the performance evidence. Include useful lessons and weaknesses to avoid from eliminated algorithms.
    - Aim to approach or improve on the task target ({target_value}) without treating that target as guaranteed.

**Implementation considerations**:
        - Identify implementation details that require care, such as numerical tolerances, floating-point precision, and boundary handling.
        - Identify common implementation pitfalls to avoid.

## Output-format requirements
Return the result strictly in the following JSON format:
{{
    "performance_insights": {{
            "top_performers_analysis": "Analysis of the best-performing algorithms and their characteristics",
            "underperformers_analysis": "Analysis of lower-performing algorithms and possible reasons",
            "algorithm_type_performance": "Comparison of algorithm types on the current problem"
    }},
    "technical_effectiveness": {{
            "effective_strategies": ["Strategy 1", "Strategy 2"],
            "adaptive_mechanisms": "Assessment of adaptive mechanisms and possible refinements",
            "balance_strategies": "Analysis of the exploration-exploitation balance"
    }},
    "parameter_patterns": {{
            "effective_ranges": "Observed effective parameter ranges and recommendations",
            "termination_conditions": "Analysis of termination criteria and possible refinements",
            "adaptive_parameters": "Parameters suitable for adaptive adjustment and possible strategies"
    }},
    "experience_patterns": {{
        "success_patterns": ["Successful pattern 1"],
        "failure_patterns": ["Failure pattern 1"],
        "task_specific_insights": "Conclusions supported for n=16,d=2"
    }},
    "design_guidance": {{
        "greedy_directions": ["Evidence-backed improvement to the current best algorithm"],
        "crossover_directions": ["Direction 1", "Direction 2"],
        "mutation_opportunities": ["Opportunity 1", "Opportunity 2"],
        "implementation_considerations": "Implementation details and pitfalls to consider"
    }}
}}

    ## Analysis-quality requirements
    1. **Data-grounded**: Base every analysis on the supplied performance data.
    2. **Specific**: Avoid vague statements; provide algorithm names, parameter values, and technical components when available.
    3. **Actionable**: State concrete design opportunities supported by the supplied evidence.
    4. **Problem-specific**: Analyze the problem of placing 16 points in the unit square [0,1]×[0,1] while minimizing (d_max/d_min)².
    5. **Useful**: Keep conclusions concise and prioritize solution quality and correctness; consider runtime after those.

    Begin the analysis and return only valid JSON.
"""
        return prompt

    # ========== Phase 1: Crossover strategy ==========
    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        base_algorithm, other_algorithms = self._select_algorithms_with_probability_model()
        if not base_algorithm or len(other_algorithms) != 1:
            raise ValueError("Crossover requires two distinct available parent algorithms")
        self.selected_crossover_parents = [base_algorithm, *other_algorithms]
        selected_algorithms_detailed_info = self._get_selected_algorithms_complete_info(
            base_algorithm, other_algorithms
        )
        target_algorithms = f"{base_algorithm} + {other_algorithms[0]}"
        design_task = (
            f"Design an implementable combination strategy for **{base_algorithm}** and **{other_algorithms[0]}** "
            "that avoids unnecessary complexity and targets a lower raw objective than either parent."
        )

        design_guidance = phase0_diagnosis.get('design_guidance', {})
        experience_patterns = phase0_diagnosis.get('experience_patterns', {})
        performance_insights = phase0_diagnosis.get('performance_insights', {})
        parameter_patterns = phase0_diagnosis.get('parameter_patterns', {})
        technical_effectiveness = phase0_diagnosis.get('technical_effectiveness', {})

        success_patterns = experience_patterns.get('success_patterns', [])
        if isinstance(success_patterns, str):
            success_patterns = [success_patterns]

        crossover_directions = design_guidance.get('crossover_directions', [])
        if isinstance(crossover_directions, str):
            crossover_directions = [crossover_directions]

        effective_strategies = technical_effectiveness.get('effective_strategies', [])
        if isinstance(effective_strategies, str):
            effective_strategies = [effective_strategies]

        algorithm_type_performance = performance_insights.get(
            'algorithm_type_performance', 'Refer to technical components supported by the available data')

        prompt = f"""
You are an expert in point-distribution optimization. Design a practical strategy based on the requirements below.

## Design basis
- **Problem definition**: Place 16 points in the unit square [0,1]×[0,1] and minimize (d_max/d_min)^2, equivalently maximizing the ratio between the minimum and maximum pairwise distances.
- **Reference target**: 12.88927; aim to approach or improve on it when the evidence supports a feasible route, without assuming success.
- **Target algorithms**: {target_algorithms}

## Available algorithm information (base the design on these algorithms)
{selected_algorithms_detailed_info}

## Diagnostic guidance (apply where supported by the selected parents)

### 1. Performance insights
{performance_insights.get('top_performers_analysis', 'Use implementation evidence to guide the main design.')}

### 2. Effective technical components
{', '.join(effective_strategies) if effective_strategies else algorithm_type_performance}

### 3. Parameter patterns
{parameter_patterns.get('effective_ranges', 'Set parameters within empirically supported ranges')}

### 4. Successful patterns
{', '.join(success_patterns) if success_patterns else 'Apply successful patterns supported by the available data'}

### 5. Suggested combination directions
{', '.join(crossover_directions) if crossover_directions else 'Follow a direction supported by the available data'}

### 6. Weaknesses to avoid
{experience_patterns.get('failure_patterns', [])}

## Design task
{design_task}
Use the selected parents' code and descriptions to specify which component comes from each parent, how the components interact, when exploration and refinement run, and why the combination may improve the raw objective. Do not require every component from either parent.

## Output format
Return the strategy strictly in the following JSON format:

{{
     "strategy_name": "A name reflecting the design strategy",
     "parent_algorithms": {json.dumps(([base_algorithm] if base_algorithm else []) + other_algorithms)},
    "architecture": {{
         "main_framework": "Identify the primary search procedure and explain its role",
         "integration_method": "Describe how components from the two parents interact",
         "execution_flow": "List the complete algorithm steps in order"
    }},
    "techniques": {{
         "initialization": "Describe the initialization method and rationale",
         "optimization": "Describe the core optimization technique",
         "post_processing": "Describe post-processing and its activation conditions",
         "adaptive_mechanism": "Describe the adaptive mechanism"
    }},
    "experience_application": {{
         "applied_success_patterns": "List successful patterns used as references",
         "diversity_maintenance": "Describe how point-set diversity is maintained",
         "exploration_exploitation_balance": "Describe how exploration and exploitation are balanced"
    }},
    "design_reference": {{
         "followed_directions": "Describe the design directions followed",
         "performance_basis": "List the performance data supporting the design",
         "technical_basis": "Explain the technical rationale for the design choices"
    }}
}}

    ## Quality requirements
    1. **Implementability**: The design must be implementable in Python.
    2. **Feasibility**: Design specifically for n=16,d=2; prioritize result quality and correctness, then account for runtime.
    3. **Clarity**: Make every field specific and unambiguous.
    4. **Evidence alignment**: Base design choices on available algorithms, task constraints, and performance data.
"""
        return prompt

    # ========== Phase 1: Mutation strategy ==========
    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        design_guidance = phase0_diagnosis.get('design_guidance', {})
        experience_patterns = phase0_diagnosis.get('experience_patterns', {})
        performance_insights = phase0_diagnosis.get('performance_insights', {})
        parameter_patterns = phase0_diagnosis.get('parameter_patterns', {})
        technical_effectiveness = phase0_diagnosis.get('technical_effectiveness', {})
        user_guide = self._get_user_innovation_focus()

        failure_patterns = experience_patterns.get('failure_patterns', [])
        if isinstance(failure_patterns, str):
            failure_patterns = [failure_patterns]

        mutation_opportunities = design_guidance.get('mutation_opportunities', [])
        if isinstance(mutation_opportunities, str):
            mutation_opportunities = [mutation_opportunities]

        adaptive_mechanisms = technical_effectiveness.get('adaptive_mechanisms', 'Consider modifications in these technical areas')
        if isinstance(adaptive_mechanisms, list):
            adaptive_mechanisms = ', '.join(adaptive_mechanisms)

        underperformers_analysis = performance_insights.get(
            'underperformers_analysis', 'Design changes that address the observed performance bottlenecks')

        prompt = f"""
You are an expert in point-distribution optimization. Design a practical algorithm-modification strategy based on the requirements below.

## Design basis
- **Problem definition**: Place 16 points in the unit square [0,1]×[0,1] and minimize (d_max/d_min)^2, equivalently maximizing the ratio between the minimum and maximum pairwise distances.
- **Reference target**: 12.88927; aim to approach or improve on it when the evidence supports a feasible route, without assuming success.
- **Design mode**: Algorithmic modification
- **Goal**: Address observed bottlenecks

## Diagnostic guidance (use only evidence supported by the supplied data)

1. **Observed bottlenecks**
{underperformers_analysis}

2. **Technical opportunities**
{adaptive_mechanisms}

3. **Parameter evidence, when relevant**
{parameter_patterns.get('adaptive_parameters', 'No parameter bottleneck was established')}

4. **Patterns to avoid**
{', '.join(failure_patterns) if failure_patterns else 'Avoid failure patterns supported by the available data'}

5. **Suggested modification directions**
{', '.join(mutation_opportunities) if mutation_opportunities else 'Follow a direction supported by the available data'}

6. **User-provided ideas (optional reference)**
{user_guide}

## Modification task
Design a complete point-distribution algorithm for n=16,d=2 that:
1. **Addresses a specific observed bottleneck** in the library descriptions and performance records while minimizing (d_max/d_min)^2. Consider components, parameters, and execution flow as possibilities, not a fixed checklist.
2. **Is implementable** with manageable complexity.
3. **Targets** the specific bottlenecks identified in the supplied analysis. Specify initialization, state representation, objective evaluation, search and refinement steps, their order and activation conditions, parameters, termination and valid output. Introduce a new structure when appropriate; do not assume a parent or unsupported evidence.

## Output format
Return the modification strategy strictly in the following JSON format:

{{
     "innovation_name": "Modification-specific algorithm name in camel case",
    "problem_focus": {{
         "targeted_bottlenecks": "List the specific bottlenecks to address",
         "technical_breakthroughs": "Describe the planned technical change without claiming an unverified breakthrough",
         "performance_targets": "State concrete performance targets"
    }},
    "core_innovations": {{
         "novel_initialization": "Describe a valid initialization for the designed algorithm",
         "novel_optimization": "Describe the complete ordered search and refinement flow, state, activation conditions, termination, bottleneck-focused change and return of a valid (16, 2) point array",
         "advanced_adaptation": "Describe adaptation only if justified; otherwise say none",
         "theoretical_basis": "State the theoretical or empirical basis"
    }},
    "parameter_system": {{
         "robust_design": "Describe a robust parameter design",
         "intelligent_adaptation": "Describe parameter adaptation only if justified; otherwise say none",
         "convergence_innovation": "Describe the convergence criterion"
    }},
    "design_reference": {{
         "followed_opportunities": "List the modification opportunities followed",
         "avoided_failures": "List the failure patterns avoided"
    }}
}}

    ## Quality requirements
    1. **Substantive change**: Address the identified bottleneck with a concrete change; parameters alone are acceptable when evidence shows they are the bottleneck.
    2. **Implementability**: Every proposed change must be implementable in Python.
    3. **Specificity**: Include technical details in every description.
    4. **Task fit**: Design for n=16,d=2. Prioritize solution quality and correctness, then runtime.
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

    # ========== Three Phase 2 code-generation prompt builders ==========
    def _build_crossover_prompt(self, crossover_strategy: Dict) -> str:
        strategy_name = crossover_strategy.get('strategy_name', 'Task-specific algorithm')
        parents = crossover_strategy.get('parent_algorithms', [])
        parent_code = self._get_selected_algorithms_code_references(
            parents[0], parents[1:]) if isinstance(parents, list) and parents else "No parent source was selected."
        architecture = crossover_strategy.get('architecture', {})
        techniques = crossover_strategy.get('techniques', {})
        experience = crossover_strategy.get('experience_application', {})
        design_reference = crossover_strategy.get('design_reference', {})

        prompt = f"""You are an expert in implementing point-distribution optimization algorithms. Implement the strategy below as correct, high-quality, directly executable Python code.

## Problem definition
Place 16 points in the unit square [0,1]×[0,1] and minimize (d_max/d_min)^2.
Return a NumPy array with shape (16,2), with all coordinates in [0,1].

## Code-generation basis
**Strategy name**: {strategy_name}

## Selected parent implementations
{parent_code}
Implement the fusion plan below using the supplied parent code. Keep only compatible components, with clear execution order and activation conditions. Favor a valid, lower-scoring point set over small runtime savings.

### Architecture
- Main framework: {architecture.get('main_framework', 'Specify the framework to implement')}
- Design organization: {architecture.get('integration_method', 'Specify the design organization')}
- Execution flow: {architecture.get('execution_flow', 'Specify the execution steps')}

### Technical components
- Initialization method: {techniques.get('initialization', 'Specify an initialization strategy')}
- Optimization method: {techniques.get('optimization', 'Specify the optimization method')}
- Post-processing: {techniques.get('post_processing', 'Specify post-processing')}
- Adaptive mechanism: {techniques.get('adaptive_mechanism', 'Specify the adaptive mechanism')}

### Empirical guidance
- Successful patterns: {experience.get('applied_success_patterns', 'Specify applicable patterns')}
- Diversity maintenance: {experience.get('diversity_maintenance', 'Specify how to maintain diversity')}
- Exploration-exploitation balance: {experience.get('exploration_exploitation_balance', 'Specify the balance strategy')}

### Design references
- Directions followed: {design_reference.get('followed_directions', 'Specify the design directions followed')}
- Performance basis: {design_reference.get('performance_basis', 'Summarize the supporting performance analysis')}
- Technical basis: {design_reference.get('technical_basis', 'Summarize the supporting technical analysis')}

## Output format (must be followed exactly)
**Requirements**:
    1. Use the supplied point-distribution helpers:
       - `compute_min_max_ratio(points)` computes the minimum-to-maximum distance ratio.
       - `compute_combined_score(points)` computes `combined_score`.
       - `is_valid_points(points)` validates the point set.
    2. **Numerical stability**: Do not use objective-function penalty values greater than 1e10.
    3. **Validity**: Before returning, call `is_valid_points` and ensure it returns True.
    4. **Valid return value**: Never return `float('inf')` or `np.inf`.
    5. **Completeness**: Return a complete, self-contained Python script with imports and every referenced helper defined inside the block. Do not print to stdout. Finish within the evaluator's 600-second limit.

Use the following output structure:
=== Crossover-line algorithm ===
Algorithm name: [Algorithm name in camel case]
Algorithm description: [Description of the generated algorithm]

# EVOLVE-BLOCK-START
{_POINT_HELPER_CODE}
# Define any required helper functions here.

# Implement `def run_packing():` to return one valid (16, 2) NumPy array.
# EVOLVE-BLOCK-END

Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
"""
        return prompt

    def _build_mutation_prompt(self, mutation_strategy: Dict) -> str:
        innovation_name = mutation_strategy.get('innovation_name', 'Modified algorithm')
        baseline_code = self._get_best_library_algorithm_info()
        problem_focus = mutation_strategy.get('problem_focus', {})
        core_innovations = mutation_strategy.get('core_innovations', {})
        parameter_system = mutation_strategy.get('parameter_system', {})
        design_reference = mutation_strategy.get('design_reference', {})

        prompt = f"""You are an expert in implementing point-distribution optimization algorithms. Implement the strategy below as correct, high-quality, directly executable Python code.

## Problem definition
Place 16 points in the unit square [0,1]×[0,1] and minimize (d_max/d_min)^2.
Return a NumPy array with shape (16,2), with all coordinates in [0,1].

## Code-generation basis
**Modification name**: {innovation_name}

## Available reference implementation
{baseline_code}
Implement the complete bottleneck-focused plan below for n=16,d=2, including the specified execution order and activation conditions. Reuse reference components only when they serve the plan; a new structure is allowed. Avoid unrelated mechanisms. Favor a valid, lower-scoring point set over small runtime savings.

### Problem focus
- Bottlenecks to address: {problem_focus.get('targeted_bottlenecks', 'Specify the bottlenecks to address')}
- Technical changes: {problem_focus.get('technical_breakthroughs', 'Specify the technical changes')}
- Performance targets: {problem_focus.get('performance_targets', 'Specify the performance targets')}

### Core modifications
1. Initialization: {core_innovations.get('novel_initialization', 'Use a valid initialization')}
2. Optimization: {core_innovations.get('novel_optimization', 'Specify the optimization method')}
3. Adaptation: {core_innovations.get('advanced_adaptation', 'No adaptation is required unless justified')}
4. Basis: {core_innovations.get('theoretical_basis', 'Specify the theoretical or empirical basis')}

### Parameter-system references
- Robustness: {parameter_system.get('robust_design', 'Specify a robust parameter system')}
- Adaptation: {parameter_system.get('intelligent_adaptation', 'Specify adaptive parameter logic')}
- Convergence: {parameter_system.get('convergence_innovation', 'Specify the convergence criterion')}

### Design references
- Opportunities followed: {design_reference.get('followed_opportunities', 'Specify the opportunities followed')}
- Failure patterns avoided: {design_reference.get('avoided_failures', 'Specify the failure patterns avoided')}

## Output format (must be followed exactly)
**Requirements**:
    1. Use the supplied point-distribution helpers:
       - `compute_min_max_ratio(points)` computes the minimum-to-maximum distance ratio.
       - `compute_combined_score(points)` computes `combined_score`.
       - `is_valid_points(points)` validates the point set.
    2. **Numerical stability**: Do not use objective-function penalty values greater than 1e10.
    3. **Validity**: Before returning, call `is_valid_points` and ensure it returns True.
    4. **Valid return value**: Never return `float('inf')` or `np.inf`.
    5. **Completeness**: Return a complete, self-contained Python script with imports and every referenced helper defined inside the block. Do not print to stdout. Finish within the evaluator's 600-second limit.

Use the following output structure:
=== Mutation-line algorithm ===
Algorithm name: [Modified algorithm name in camel case]
Algorithm description: [Description of the modified algorithm]

# EVOLVE-BLOCK-START
{_POINT_HELPER_CODE}
# Define any required helper functions here.

# Implement `def run_packing():` to return one valid (16, 2) NumPy array.
# EVOLVE-BLOCK-END

Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
"""
        return prompt

    def _build_greedy_prompt(self, best_library_algo_info: str,
                             phase0_diagnosis: Optional[Dict[str, Any]] = None) -> str:
        phase0_experience = ""
        if phase0_diagnosis:
            diag = phase0_diagnosis
            perf_insights = diag.get('performance_insights', {})
            param_patterns = diag.get('parameter_patterns', {})
            exp_patterns = diag.get('experience_patterns', {})
            design_guidance = diag.get('design_guidance', {})

            useful_parts = []
            top_performers = perf_insights.get('top_performers_analysis', '').strip()
            if top_performers:
                useful_parts.append(f"Top-performing algorithm characteristics: {top_performers}")
            effective_ranges = param_patterns.get('effective_ranges', '').strip()
            if effective_ranges:
                useful_parts.append(f"Effective parameter ranges: {effective_ranges}")
            success_patterns = exp_patterns.get('success_patterns', [])
            if isinstance(success_patterns, str):
                success_patterns = [success_patterns]
            if success_patterns:
                useful_parts.append(f"Successful patterns: {', '.join(success_patterns)}")
            failure_patterns = exp_patterns.get('failure_patterns', [])
            if isinstance(failure_patterns, str):
                failure_patterns = [failure_patterns]
            if failure_patterns:
                useful_parts.append(f"Failure patterns to avoid: {', '.join(failure_patterns)}")
            implementation_notes = design_guidance.get('implementation_considerations', '')
            if implementation_notes:
                useful_parts.append(f"Implementation cautions: {implementation_notes}")
            greedy_directions = design_guidance.get('greedy_directions', [])
            if greedy_directions:
                useful_parts.append(f"Improvement directions: {greedy_directions}")
            if useful_parts:
                phase0_experience = "\n".join([f"- {part}" for part in useful_parts])

        prompt = f"""You are an expert in point-distribution optimization. Use the supplied baseline code and diagnostic experience to guide targeted modifications.

    ## Problem definition
Place 16 points in the unit square [0,1]×[0,1] and minimize (d_max/d_min)^2.
Return a NumPy array with shape (16,2), with all coordinates in [0,1].

    ## Baseline algorithm and source (modify this code)
{best_library_algo_info}

## Diagnostic experience
{phase0_experience}

## Modification guidance
Use the diagnostic experience above to identify weaknesses in the supplied baseline and make targeted modifications.

### Use of diagnostic experience
1. **Successful patterns**: Apply relevant successful patterns when modifying the supplied baseline.
2. **Failure patterns**: Avoid the failure patterns identified in the analysis.
3. **Effective parameter ranges**: Use the parameter guidance to adjust hyperparameters.
4. **Top-performing algorithm characteristics**: Consider the effective techniques reported for the strongest algorithms.

### Modification criterion
Improve the current best library algorithm's code in ways supported by its description, the active and eliminated libraries' performance evidence, and the diagnosis. Aim toward or beyond the task target of 12.88927 when feasible. Preserve valid output and favor solution quality and correctness; then consider runtime. Do not force a fixed number or type of changes.


## Output format (must be followed exactly)
**Requirements**:
    1. **Numerical stability**: Do not use objective-function penalty values greater than 1e10.
    2. **Validity**: Before returning, call `is_valid_points` and ensure it returns True.
    3. **Valid return value**: Never return `float('inf')` or `np.inf`.
    4. **Completeness**: Return a complete, self-contained Python script with imports and every referenced helper defined inside the block. Do not print to stdout. Finish within the evaluator's 600-second limit.

Use the following output structure:
=== Greedy-line algorithm ===
Algorithm name: [Modified algorithm name in camel case]
Algorithm description: [Description of the modification]

# EVOLVE-BLOCK-START

{_POINT_HELPER_CODE}
# Define any required helper functions here.

# Implement `def run_packing():` to return one valid (16, 2) NumPy array.
# EVOLVE-BLOCK-END

Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
"""
        return prompt

    # ========== Helper methods ==========
    def _get_user_innovation_focus(self) -> str:
        if not self.user_mutation_guide or not self.user_mutation_guide.get('enabled', False):
            return "### User-guided mutation: disabled; use the diagnostic evidence supplied here."
        focus_areas = self.user_mutation_guide.get('innovation_focus_areas', [])
        specific_ideas = self.user_mutation_guide.get('specific_ideas', [])
        implementation_constraints = self.user_mutation_guide.get('implementation_constraints', [])
        performance_targets = self.user_mutation_guide.get('performance_targets', {})
        focus_info = []
        focus_info.append("### User-provided innovation points:")
        if focus_areas:
            focus_info.append(f"- **Focus areas**: {focus_areas}")
        if specific_ideas:
            focus_info.append(f"- **Specific ideas**: {specific_ideas}")
        if implementation_constraints:
            focus_info.append(f"- **Implementation constraints**: {implementation_constraints}")
        if performance_targets:
            focus_info.append(f"- **Performance targets**: {performance_targets}")
        focus_info.append("\n**Mutation-strategy requirements:**")
        focus_info.append("- Prioritize innovation in the user-specified focus areas.")
        focus_info.append("- Account for the user's specific ideas.")
        focus_info.append("- Follow the stated implementation constraints.")
        return "\n".join(focus_info)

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
        try:
            profile = self.algorithm_profiles.get(algorithm_name, {})
            performance = self._get_algorithm_performance_estimate(algorithm_name)
            info_sections = []
            info_sections.append(f"**Algorithm name**: {profile.get('algorithm_name', algorithm_name)}")
            info_sections.append(f"**Algorithm type**: {profile.get('algorithm_type', 'Unknown')}")
            info_sections.append(f"**Core idea**: {profile.get('core_idea', 'Not described')}")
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
                        hyperparams_info.append(
                            f"{name}={value}{'(' + desc + ')' if desc else ''}")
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
            info_sections.append(f"**Performance score**: {performance:.10f}" if performance is not None else "**Performance score**: unavailable")
            info_sections.append(f"**Implementation complexity**: {profile.get('implementation_complexity', 'Medium')}")
            info_sections.append(f"**Combination potential**: {profile.get('combination_potential', 'Moderate')}")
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
                    code_references.append(f"### Code for {algo_name}")
                    code_references.append("```python")
                    code_references.append(code)
                    code_references.append("```")
            except Exception as e:
                logger.debug(f"Failed to retrieve code reference for {algo_name}: {e}")
        return "\n".join(code_references) if code_references else "Algorithm-code references are unavailable."

    def _get_framework_incumbent_info(self) -> str:
        framework = self.csm_evolve_ref
        code = getattr(framework, "current_code", None) or getattr(framework, "initial_code", None)
        if not isinstance(code, str) or not code.strip():
            return ("### Reference: The algorithm library is empty and no framework starting code is available. "
                    "Design from the problem definition and available evidence; do not claim to reuse a parent algorithm.")
        return ("### Reference: Framework incumbent code (not a stored library algorithm)\n"
                "Use this code as the current baseline; do not describe it as a library parent.\n"
                "```python\n" + code.rstrip() + "\n```")

    def _get_best_library_algorithm_info(self) -> str:
        try:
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
            info_sections.append("### Current best algorithm in the library")
            info_sections.append(f"- **Algorithm name**: {best_algorithm}")
            info_sections.append(f"- **Current score**: {best_score:.10f}")
            info_sections.append(f"- **Algorithm type**: {best_profile.get('algorithm_type', 'Unknown')}")
            info_sections.append(f"- **Core idea**: {best_profile.get('core_idea', 'Not described')}")
            info_sections.append(f"- **Characteristics**: {best_profile.get('characteristics', 'Not described')}")
            info_sections.append(f"- **Advantages**: {best_profile.get('advantages', 'Not described')}")
            info_sections.append(f"- **Limitations**: {best_profile.get('disadvantages', 'Not described')}")
            info_sections.append(f"- **Time complexity**: {best_profile.get('time_complexity', 'Unknown')}")
            info_sections.append(f"- **Space complexity**: {best_profile.get('space_complexity', 'Unknown')}")
            info_sections.append(f"- **Hyperparameters**: {best_profile.get('hyperparameters', 'None recorded')}")
            info_sections.append(f"- **Implementation complexity**: {best_profile.get('implementation_complexity', 'Unknown')}")
            info_sections.append(f"- **Combination potential**: {best_profile.get('combination_potential', 'Unknown')}")
            if best_code:
                info_sections.append("\n### Current best algorithm code")
                info_sections.append("```python")
                info_sections.append(best_code)
                info_sections.append("```")
            return "\n".join(info_sections)
        except Exception as e:
            logger.warning(f"Failed to retrieve best-algorithm library information: {e}")
            return self._get_framework_incumbent_info()

    def _get_all_algorithms_complete_data(self) -> Dict:
        try:
            algorithm_names = self.algorithm_library.get_algorithm_names()
            if not algorithm_names:
                return {"algorithms": [], "analysis": "The algorithm library is empty."}
            analysis = []
            analysis.append(f"### Algorithm-library overview: {len(algorithm_names)} algorithms")
            all_algorithms = []
            for algo_name in algorithm_names:
                profile = self.algorithm_profiles.get(algo_name, {})
                score = self._get_algorithm_accurate_score(algo_name)
                score_text = f"{score:.10f}" if score is not None else "unavailable"
                algo_info = f"""
**Algorithm: {algo_name}**
- Performance score: {score_text}
- Algorithm type: {profile.get('algorithm_type', 'Unknown')}
- Core idea: {profile.get('core_idea', 'Not described')[:200]}
- Characteristics: {', '.join(profile.get('characteristics', [])) if profile.get('characteristics') else 'Not described'}
- Advantages: {', '.join(profile.get('advantages', [])) if profile.get('advantages') else 'Not described'}
- Limitations: {', '.join(profile.get('disadvantages', [])) if profile.get('disadvantages') else 'Not described'}
- Exploration-exploitation balance: {profile.get('exploration_exploitation_balance', 'Unknown')}
- Parameter sensitivity: {profile.get('parameter_sensitivity', 'Unknown')}
"""
                all_algorithms.append({
                    'name': algo_name,
                    'score': score,
                    'info': algo_info
                })
            all_algorithms.sort(key=lambda x: (x['score'] is None, x['score'] or 0))
            analysis.append("\n### Performance ranking (best to worst)")
            for idx, algo in enumerate(all_algorithms, 1):
                score_text = f"{algo['score']:.10f}" if algo['score'] is not None else "unavailable"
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
            analysis = []
            analysis.append(f"### Total eliminated algorithms: {len(eliminated_profiles)}")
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
            for dis, count in sorted(disadvantage_stats.items(),
                                     key=lambda x: x[1], reverse=True)[:10]:
                analysis.append(f"- {dis}: {count} algorithms")
            analysis.append("\n### Lessons from eliminated algorithms")
            failure_modes = []
            for reason in reason_stats.keys():
                reason_lower = str(reason).lower()
                if ('parameter' in reason_lower and 'sensitivity' in reason_lower) or ('\u53c2\u6570' in reason_lower and '\u654f\u611f' in reason_lower):
                    failure_modes.append("High parameter sensitivity")
                elif 'overlap' in reason_lower or '\u91cd\u53e0' in reason_lower:
                    failure_modes.append("Overlap issues")
                elif 'convergence' in reason_lower or '\u6536\u655b' in reason_lower:
                    failure_modes.append("Convergence issues")
                elif 'complex' in reason_lower or '\u590d\u6742' in reason_lower:
                    failure_modes.append("High computational complexity")
            for mode in set(failure_modes):
                analysis.append(f"- Avoid {mode}")
            analysis.append("\n### Eliminated algorithm evidence")
            for name, profile in eliminated_profiles.items():
                analysis.append(
                    f"- {name}: original score={profile.get('old_performance', 'unknown')}; "
                    f"idea={profile.get('core_idea', 'unknown')}; "
                    f"limitations={profile.get('disadvantages', [])}; "
                    f"reason={profile.get('elimination_reason', 'unknown')}"
                )
            return {
                "count": len(eliminated_profiles),
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"count": 0, "analysis": f"Eliminated-algorithm analysis failed: {str(e)}"}

    def _get_algorithm_accurate_score(self, algorithm_name: str) -> Optional[float]:
        return self._get_algorithm_performance_estimate(algorithm_name)

    def _get_algorithm_performance_estimate(self, algorithm_name: str) -> Optional[float]:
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
            profile = self.algorithm_profiles.get(algorithm_name, {})
            if 'best_performance' in profile:
                profile_score = profile['best_performance']
                if isinstance(profile_score, (int, float)) and self._is_valid_score(profile_score):
                    performance_sources.append(float(profile_score))
            if performance_sources:
                best_score = min(performance_sources)
                logger.debug(f"Estimated performance for {algorithm_name}: {best_score:.10f}")
                return best_score
            return None
        except Exception as e:
            logger.warning(f"Failed to estimate performance for {algorithm_name}: {e}")
            return None
