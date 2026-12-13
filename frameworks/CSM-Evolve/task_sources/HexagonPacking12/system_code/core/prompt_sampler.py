# prompt_sampler.py - Hexagonal packing (n=12; minimize the outer-hexagon side length)
import json
import logging
import math
import random
import textwrap
from typing import Optional, Dict, List, Tuple, Any

from core.algorithm_scorer import AlgorithmScorer

logger = logging.getLogger(__name__)
_GEOMETRY_HELPER_CODE = '''
    # ===== Geometry helpers =====
    import math as _math

    def hexagon_vertices(center_x, center_y, side_length, angle_degrees):
        """Return the six vertices of a regular hexagon. The outer hexagon uses angle_degrees=0.0."""
        verts = []
        ar = _math.radians(angle_degrees)
        for i in range(6):
            a = ar + i * _math.pi / 3
            verts.append((center_x + side_length * _math.cos(a),
                          center_y + side_length * _math.sin(a)))
        return verts

    def _normalize_vec(v):
        m = _math.sqrt(v[0] ** 2 + v[1] ** 2)
        return (v[0] / m, v[1] / m) if m else (0.0, 0.0)

    def _sat_polygons_intersect(verts1, verts2, tol=1e-6):
        """Apply the separating-axis test, matching the evaluator's polygons_intersect function."""
        def edge_normals(vs):
            ns = []
            for i in range(len(vs)):
                p1, p2 = vs[i], vs[(i + 1) % len(vs)]
                ns.append(_normalize_vec((-(p2[1] - p1[1]), p2[0] - p1[0])))
            return ns
        def project(vs, ax):
            dots = [v[0] * ax[0] + v[1] * ax[1] for v in vs]
            return min(dots), max(dots)
        for ax in edge_normals(verts1) + edge_normals(verts2):
            lo1, hi1 = project(verts1, ax)
            lo2, hi2 = project(verts2, ax)
            if hi1 < lo2 - tol or hi2 < lo1 - tol:
                return False          # A separating axis was found; the polygons do not intersect.
        return True

    def hexagons_overlap(params1, params2, tol=1e-6):
        """Return True when two hexagons overlap.
        params has the form (cx, cy, side_length, angle_degrees)."""
        return _sat_polygons_intersect(
            hexagon_vertices(*params1), hexagon_vertices(*params2), tol)

    def point_in_hexagon(point, hex_params, tol=1e-6):
        """Return whether a point is inside or on the hexagon boundary.
        This matches the evaluator's is_inside_hexagon function within tolerance tol."""
        verts = hexagon_vertices(*hex_params)
        for i in range(6):
            p1, p2 = verts[i], verts[(i + 1) % 6]
            ex, ey = p2[0] - p1[0], p2[1] - p1[1]
            if ex * (point[1] - p1[1]) - ey * (point[0] - p1[0]) < -tol:
                return False
        return True

    def all_contained(inner_params_list, outer_params, tol=1e-6):
        """Check whether every vertex of every inner hexagon lies inside the outer hexagon."""
        for params in inner_params_list:
            for v in hexagon_vertices(*params):
                if not point_in_hexagon(v, outer_params, tol):
                    return False
        return True

    def is_valid_packing(centers, side_lengths, outer_side, angles, tol=1e-6):
        """Validate a packing, matching the evaluator's validate_packing function.
        The outer hexagon is fixed at center (0, 0) with angle 0 degrees.
        Return True if the packing is valid."""
        n = len(centers)
        outer = (0.0, 0.0, outer_side, 0.0)  # Keep the outer-hexagon parameters consistent.
        inner = [(float(centers[i][0]), float(centers[i][1]),
                  float(side_lengths[i]), float(angles[i])) for i in range(n)]
        if not all_contained(inner, outer, tol):
            return False
        for i in range(n):
            for j in range(i + 1, n):
                if hexagons_overlap(inner[i], inner[j], tol):
                    return False
        return True

    def compute_min_outer_side(centers, side_lengths, angles, margin=1e-6):
        """Return the outer side length enclosing every inner-hexagon vertex."""
        max_required_side = 0.0
        sqrt3 = _math.sqrt(3)

        for i in range(len(centers)):
            cx, cy = float(centers[i][0]), float(centers[i][1])
            sl = float(side_lengths[i])
            ang = float(angles[i])

            verts = hexagon_vertices(cx, cy, sl, ang)
            for (px, py) in verts:
                for k in range(6):
                    normal_angle = _math.pi / 6 + k * _math.pi / 3
                    proj_dist = px * _math.cos(normal_angle) + py * _math.sin(normal_angle)
                    if proj_dist > 0:
                        required_side = proj_dist * 2.0 / sqrt3
                        max_required_side = max(max_required_side, required_side)

        return max_required_side + margin
    # ===== End of geometry helpers =====
'''

class PromptSampler:
    def __init__(self, program_db, algorithm_library, num_units: int,
                 library_manager=None, llm_client=None):
        self.program_db = program_db
        self.algorithm_library = algorithm_library
        self.num_units = num_units
        self.algorithm_profiles = algorithm_library.load_algorithm_profile()
        self.csm_evolve_ref = None
        self.library_manager = library_manager
        self.llm_client = llm_client

        self.selected_crossover_parents = []

        if library_manager:
            self.algorithm_scorer = AlgorithmScorer(library_manager)
            self._validate_algorithm_profiles_lightweight()
        else:
            logger.info("Library manager is not configured.")
        self._profiles_validated = True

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

    def _select_algorithms_with_probability_model(self, diagnosis: Dict[str, Any]) -> Tuple[str, List[str]]:
        if not self.algorithm_scorer:
            logger.error("Algorithm scorer is not configured.")
            return self._select_algorithms_default()
        try:
            logger.info("[Algorithm selection] Starting probability-based selection.")
            self._force_sync_performance_records()
            probabilities = self.algorithm_scorer.score_algorithms()
            if not probabilities:
                return self._select_algorithms_default()
            probabilities = {name: probability for name, probability in probabilities.items()
                             if self.algorithm_library.algorithm_exists(name)}
            if not probabilities:
                return self._select_algorithms_default()
            valid_scores = {name: score for name in probabilities
                            if (score := self._get_algorithm_accurate_score(name)) is not None}
            base_algorithm = self.algorithm_scorer.select_algorithm_by_probability(probabilities)
            if not base_algorithm or not self.algorithm_library.algorithm_exists(base_algorithm):
                return self._select_algorithms_default()
            logger.info(f"Base algorithm: {base_algorithm}")
            other_algorithms = self._get_crossover_adapted_algorithms(base_algorithm, valid_scores, diagnosis)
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
                            not valid_other_algos):
                        valid_other_algos.append(algo)
            logger.info(f"Algorithm selection completed: {base_algorithm}, {valid_other_algos}")
            return base_algorithm, valid_other_algos[:1]
        except Exception as e:
            logger.error(f"Probability-based algorithm selection failed: {e}")
            return self._select_algorithms_default()

    def _get_crossover_adapted_algorithms(self, base_algorithm: str, valid_scores: Dict[str, float],
                                          diagnosis: Dict[str, Any]) -> List[str]:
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
                        "outer_side_length": valid_scores[algo_name],
                        "algorithm_type": profile.get("algorithm_type", "Unknown"),
                        "core_idea": profile.get("core_idea", ""),
                        "characteristics": profile.get("characteristics", {}),
                        "hyperparameters": profile.get("hyperparameters", {}),
                    }

            prompt = f"""
    For packing {self.num_units} unit hexagons with minimum valid outer side length, recommend one complementary parent for the selected base algorithm. Smaller recorded side lengths are better. Use the diagnosis where relevant; do not assume a proposed combination will improve the result.

    [Diagnosis: combination directions and failures to avoid]
    {json.dumps({'crossover_directions': diagnosis.get('design_guidance', {}).get('crossover_directions', []), 'failure_patterns': diagnosis.get('experience_patterns', {}).get('failure_patterns', [])}, ensure_ascii=False)}

    [Base algorithm information]
    - Algorithm name: {base_algorithm}
    - Recorded outer side length: {valid_scores.get(base_algorithm, 'unknown')}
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

            # Normalize whitespace, colon spacing, and hyphen formatting in returned names.
            def normalize_name(name: str) -> str:
                name = name.strip()
                name = ' '.join(name.split())  # Collapse repeated whitespace.
                name = name.replace(': ', ':')  # Remove spaces after colons.
                name = name.replace(' - ', '-').replace('- ', '-').replace(' -', '-')  # Normalize hyphens.
                return name

            # Map normalized names back to their library names.
            norm_to_original = {normalize_name(algo): algo for algo in available_algorithms}

            for algo in adapted_algorithms:
                algo_str = str(algo).strip()
                norm_algo = normalize_name(algo_str)
                if norm_algo in norm_to_original:
                    original_name = norm_to_original[norm_algo]
                    if original_name != base_algorithm and original_name not in valid_algos:
                        valid_algos.append(original_name)
                        logger.info(f"Matched returned name '{algo_str}' to library algorithm '{original_name}'.")
                else:
                    # Fall back to an exact string match.
                    if algo_str in available_algorithms and algo_str not in valid_algos and algo_str != base_algorithm:
                        valid_algos.append(algo_str)
                        logger.info(f"Matched library algorithm by exact name: '{algo_str}'.")
                    else:
                        logger.warning(
                            f"Could not match algorithm name '{algo_str}'. Available names include: {list(available_algorithms)[:5]}...")

            if not valid_algos:
                logger.warning(f"No compatible algorithm was matched ({valid_algos}); using the fallback strategy.")
                return self._select_other_algorithms_fallback(base_algorithm)

            return valid_algos[:1]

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
                        better_score = min(lib_score, scorer_score)  # Lower side lengths are better.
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
        # Reject side lengths outside the valid range.
        return (isinstance(score, (int, float)) and
                score != float('inf') and
                not math.isnan(score) and
                0 < score < 10)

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
                    if (algo in other_algos and self._is_valid_score(score)):
                        all_performance[algo] = score
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                for algo, score in self.library_manager.performance_records.items():
                    if (algo in other_algos and self._is_valid_score(score)):
                        if algo not in all_performance or score < all_performance[algo]:
                            all_performance[algo] = score
            if all_performance:
                sorted_algos = sorted(all_performance.items(), key=lambda x: x[1])  # Lower side lengths are better.
                selected = [sorted_algos[0][0]]
                logger.info(f"Selected algorithms using the performance-priority fallback: {selected}")
                return selected
            else:
                profiles = self.algorithm_profiles
                base_profile = profiles.get(base_algorithm, {})
                base_type = base_profile.get('algorithm_type', 'Unknown')
                different_type_algos = []
                for algo in other_algos:
                    profile = profiles.get(algo, {})
                    algo_type = profile.get('algorithm_type', 'Unknown')
                    if algo_type != base_type:
                        different_type_algos.append(algo)
                selected = (different_type_algos or other_algos)[:1]
                logger.info(f"Selected algorithms using the type-diversity fallback: {selected}")
                return selected
        except Exception as e:
            logger.warning(f"Fallback strategy failed: {e}; using random selection.")
            if len(other_algos) >= 2:
                selected = random.sample(other_algos, 1)
            else:
                selected = other_algos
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
        algorithm_names = self.algorithm_library.get_algorithm_names()
        if not algorithm_names:
            return "", []
        base_algorithm = algorithm_names[0]
        other_algos = algorithm_names[1:2]
        return base_algorithm, other_algos

    def phase0_diagnosis(self, performance_indicators: Dict, history_stats: List) -> str:
        self.refresh_algorithm_profiles()
        current_best_score = performance_indicators.get('current_best_score', 'Unknown')
        target_value = 3.9419123
        prompt = f"""
    You are an expert in hexagon-packing optimization. Use the available performance data to identify concrete, evidence-based performance patterns and design opportunities.

    ## Background
    - **Problem definition**: Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length. Each inner hexagon's center (x_i, y_i) and rotation angle angle_i are free variables. Inner hexagons must not overlap or extend beyond the outer boundary.
    - **Current best side length**: {current_best_score} (reference value {target_value})
    - **Historical evolution statistics**: {history_stats}

    ## Data-source analysis
    ### 1. Algorithm-library performance data
    {self._get_all_algorithms_complete_data().get('analysis', 'No data available')}

    ### 2. Eliminated-algorithm analysis
    {self._get_elimination_algorithms_complete_data().get('analysis', 'No data available')}

    Compare the active and eliminated algorithm descriptions with their recorded side lengths. Treat an absent score as unknown, not as evidence of poor performance. Extract useful experience for improving the current best algorithm, combining two parents, and designing a new task-specific algorithm. Explain which observed weaknesses should not be repeated. Aim to approach or improve on the reference value without assuming that any proposed change will succeed.

    ## Analysis
    - Identify measured strengths, weaknesses, useful parameters, geometry handling, and failure modes. Distinguish observed results from hypotheses about their causes.
    - For direct improvement, identify a limitation of the best recorded algorithm and a concrete change to its code; retain useful behavior and avoid a documented eliminated-algorithm weakness.
    - For combining two algorithms, identify compatible components, when exploration and refinement should run, how candidate layouts pass between them, and how feasibility is preserved.
    - For a new algorithm design, identify an evidenced bottleneck and an implementable remedy. Consider search components, parameters, geometric validity, or execution flow as the records warrant; these examples are not an exhaustive list.
    - Explain how each direction could reduce the valid outer side length toward or below the reference value. Prioritize quality and correctness while accounting for runtime.

    ## Output format (follow exactly)
    Return valid JSON in the following format. Include every field and do not add explanatory text:
    {{
        "performance_insights": {{
            "top_performers_analysis": "Analysis of the best-performing algorithms and their characteristics",
            "underperformers_analysis": "Analysis of lower-performing algorithms and possible reasons",
            "algorithm_type_performance": "Comparison of algorithm types for hexagon packing"
        }},
        "technical_effectiveness": {{
            "effective_strategies": ["Strategy 1", "Strategy 2"],
            "adaptive_mechanisms": "Assessment of observed adaptive mechanisms and possible refinements"
        }},
        "parameter_patterns": {{
            "effective_ranges": "Observed effective parameter ranges and recommendations",
            "adaptive_parameters": "Parameters suitable for adaptive adjustment and possible strategies"
        }},
        "experience_patterns": {{
            "success_patterns": ["Successful pattern 1"],
            "failure_patterns": ["Failure pattern 1"]
        }},
        "design_guidance": {{
            "crossover_directions": [
                "Evidence-based combination of compatible parent components"
            ],
            "mutation_opportunities": [
                "Observed bottleneck and an implementable task-specific redesign"
            ],
            "greedy_directions": ["Direct improvement to the current best algorithm and failure to avoid"]
        }}
    }}

    ## Analysis requirements
    1. **Data-grounded**: Base every analysis on the supplied performance data.
    2. **Specific**: Name algorithms, parameter values, and technical components when the data provide them.
    3. **Actionable**: State concrete design opportunities supported by the supplied evidence.
    4. **Problem-specific**: Analyze the hexagon-packing problem that minimizes the outer side length.
    5. **Concise**: Do not repeat advice across fields or require a technique without evidence.

    """
        return prompt

    def phase1_crossover_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        base_algorithm, other_algorithms = self._select_algorithms_with_probability_model(phase0_diagnosis)
        self.selected_crossover_parents = ([base_algorithm] if base_algorithm else []) + other_algorithms[:1]
        if len(self.selected_crossover_parents) != 2 or self.selected_crossover_parents[0] == self.selected_crossover_parents[1]:
            raise ValueError("Crossover requires two distinct available parent algorithms")
        selected_algorithms_detailed_info = self._get_selected_algorithms_complete_info(
            base_algorithm, other_algorithms
        )
        target_algorithms = " + ".join(self.selected_crossover_parents)
        design_task = (
            f"Design a concrete combination strategy for {target_algorithms}. "
            "Use the supplied parent code, descriptions, and recorded performance. Preserve valid geometry, "
            "prioritize a smaller outer side length, and consider runtime after solution quality."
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
            'algorithm_type_performance', 'Use technical components supported by the available evidence.')

        prompt = f"""
    You are an expert in hexagon-packing algorithm design. Develop a practical strategy using the evidence and requirements below.

    ## Design basis
    - **Problem definition**: Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length. Each inner hexagon has a free center (x_i, y_i) and rotation angle angle_i. Inner hexagons must not overlap or extend beyond the outer boundary.
    - **Algorithms to combine**: {target_algorithms}

    ## Available algorithms (base the design on these algorithms)
    {selected_algorithms_detailed_info}

    ## Evidence and experience (apply where relevant)

    ### 1. Performance insights
    {performance_insights.get('top_performers_analysis', 'Use characteristics supported by the available evidence to inform the design.')}

    ### 2. Effective technical components
    {', '.join(effective_strategies) if effective_strategies else algorithm_type_performance}

    ### 3. Parameter patterns
    {parameter_patterns.get('effective_ranges', 'Use parameter ranges supported by the available evidence.')}

    ### 4. Successful patterns
    {', '.join(success_patterns) if success_patterns else 'Use successful patterns supported by the available evidence.'}

    ### 5. Combination directions
    {', '.join(crossover_directions) if crossover_directions else 'Use combination directions supported by the available evidence.'}

    ### 6. Failures to avoid
    {', '.join(experience_patterns.get('failure_patterns', [])) if experience_patterns.get('failure_patterns') else 'Use documented failures in the eliminated-algorithm records where available.'}

    ## Design task
    {design_task} Explain which parent supplies each component, how their interfaces and assumptions fit, when exploration and exploitation are used, and why the combination could reduce the outer side length. Avoid unsupported claims of improvement.

    ## Output format
    Return only valid JSON in the following format. Do not add explanatory text:

    {{
        "strategy_name": "Name describing the combination strategy",
        "parent_algorithms": {json.dumps(self.selected_crossover_parents)},
        "architecture": {{
            "main_framework": "Identify the primary search procedure and explain its role",
            "integration_method": "Describe how available design components are organized; do not imply unavailable parent algorithms were combined",
            "execution_flow": "List the complete algorithm steps in order"
        }},
        "techniques": {{
            "initialization": "Describe the initialization method and why it is used",
            "optimization": "Describe the core optimization techniques and their roles",
            "post_processing": "Describe the post-processing method and its trigger conditions",
            "adaptive_mechanism": "Describe the adaptive mechanism"
        }},
        "experience_application": {{
            "applied_success_patterns": "List the successful patterns used",
            "diversity_maintenance": "Describe how layout diversity is maintained",
            "exploration_exploitation_balance": "Describe the exploration-exploitation strategy"
        }},
        "design_reference": {{
            "followed_directions": "Identify the design directions followed",
            "performance_basis": "List the performance data supporting the design",
            "technical_basis": "Explain the technical rationale for the design choices"
        }}
    }}

    ## Quality requirements
    1. **Implementability**: Each design choice must be implementable in Python; NumPy, SciPy, or Numba may be used.
    2. **Appropriate configuration**: Match parameter settings to problem size (n={self.num_units}) and account for evaluation runtime.
    3. **Clarity**: Make every field specific and unambiguous.
    4. **Evidence alignment**: Base design choices on available algorithms, task constraints, and performance data.
    """
        return prompt

    def phase1_mutation_strategy(self, phase0_diagnosis: Dict[str, Any]) -> str:
        design_guidance = phase0_diagnosis.get('design_guidance', {})
        experience_patterns = phase0_diagnosis.get('experience_patterns', {})
        performance_insights = phase0_diagnosis.get('performance_insights', {})
        parameter_patterns = phase0_diagnosis.get('parameter_patterns', {})
        technical_effectiveness = phase0_diagnosis.get('technical_effectiveness', {})

        failure_patterns = experience_patterns.get('failure_patterns', [])
        if isinstance(failure_patterns, str):
            failure_patterns = [failure_patterns]

        mutation_opportunities = design_guidance.get('mutation_opportunities', [])
        if isinstance(mutation_opportunities, str):
            mutation_opportunities = [mutation_opportunities]

        adaptive_mechanisms = technical_effectiveness.get('adaptive_mechanisms', 'Consider changes to technical components supported by the evidence.')
        if isinstance(adaptive_mechanisms, list):
            adaptive_mechanisms = ', '.join(adaptive_mechanisms)

        underperformers_analysis = performance_insights.get(
            'underperformers_analysis', 'Address performance limitations supported by the available evidence.')

        prompt = f"""
    You are an expert in hexagon-packing algorithm design. Develop a practical algorithm-modification strategy using the evidence and requirements below.

    ## Design basis
    - **Problem definition**: Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length. Each inner hexagon has a free center (x_i, y_i) and rotation angle angle_i. Inner hexagons must not overlap or extend beyond the outer boundary.
    - **Design mode**: Algorithm modification
    - **Objective**: Address limitations identified in the supplied evidence.

    ## Evidence and experience (apply where relevant)

    1. **Performance limitations**
    {underperformers_analysis}

    2. **Technical opportunities**
    {adaptive_mechanisms}

    3. **Parameter-adjustment opportunities**
    {parameter_patterns.get('adaptive_parameters', 'Identify parameters that may benefit from evidence-based adaptation.')}

    4. **Observed failure patterns**
    {', '.join(failure_patterns) if failure_patterns else 'Use failure patterns supported by the available evidence.'}

    5. **Modification opportunities**
    {', '.join(mutation_opportunities) if mutation_opportunities else 'Use modification opportunities supported by the available evidence.'}

    ## Design task
    Identify the most consequential evidenced bottleneck, then design a realistic algorithm for packing {self.num_units} unit hexagons that addresses it. Consider new search components, parameter control, geometry handling, or execution flow as the evidence warrants. Explain why the design might approach or improve on the reference side length, and avoid weaknesses recorded for eliminated algorithms. Keep it implementable and account for evaluation runtime.

    ## Output format
    Return only valid JSON in the following format:

    {{
        "innovation_name": "Name describing the proposed modification",
        "problem_focus": {{
            "targeted_bottlenecks": "Specific limitations to address",
            "technical_breakthroughs": "Specific technical changes to implement",
            "performance_targets": "Performance objectives supported by the evidence"
        }},
        "core_innovations": {{
            "novel_initialization": "Proposed initialization method",
            "novel_optimization": "Proposed optimization technique",
            "advanced_adaptation": "Proposed adaptive mechanism",
            "theoretical_basis": "Theoretical or empirical basis"
        }},
        "parameter_system": {{
            "robust_design": "Robust parameter design",
            "intelligent_adaptation": "Parameter-adaptation logic",
            "convergence_innovation": "Proposed convergence criterion"
        }},
        "design_reference": {{
            "followed_opportunities": "Modification opportunities followed",
            "avoided_failures": "Failure patterns addressed"
        }}
    }}

    ## Quality requirements
    1. **Targeted change**: Make the change respond to the evidenced bottleneck; a new component is useful only when justified.
    2. **Implementability**: All proposed changes must be implementable in Python; NumPy, SciPy, Numba, DEAP, or CVXPY may be used.
    3. **Technical detail**: Include implementation-relevant details.
    4. **Runtime**: Account for evaluation runtime after validity and solution quality.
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

        # =========================================================================
        # Phase 2 code-generation prompt builders.
        # The prompts include geometry helpers and require final packing validation.
        # =========================================================================

    def _build_crossover_prompt(self, crossover_strategy: Dict) -> str:
        strategy_name = crossover_strategy.get('strategy_name', 'Task-specific algorithm')
        parents = self.selected_crossover_parents
        parent_code = self._get_selected_algorithms_code_references(
            parents[0], parents[1:]) if isinstance(parents, list) and parents else "No parent source was selected."
        architecture = crossover_strategy.get('architecture', {})
        techniques = crossover_strategy.get('techniques', {})
        experience = crossover_strategy.get('experience_application', {})
        design_reference = crossover_strategy.get('design_reference', {})

        prompt = f"""You are an expert in implementing hexagon-packing algorithms. Reproduce the strategy below faithfully as executable Python code. Prioritize geometric validity and solution quality; then consider runtime.

    ## Problem definition
    Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length.
    Each inner hexagon has a free center (x_i, y_i) and rotation angle angle_i. Inner hexagons must not overlap or extend beyond the outer boundary.
    Return four values: (centers, side_lengths, outer_side, angles), where:
    - centers: array of shape (n, 2) containing the hexagon centers
    - side_lengths: array of shape (n,) containing the side lengths (typically all 1)
    - outer_side: scalar outer-hexagon side length to minimize
    - angles: array of shape (n,) containing the rotation angles in degrees

    ## Strategy
    **Name**: {strategy_name}

    ## Selected parent implementations
    {parent_code}

    ### Architecture
    - Main framework: {architecture.get('main_framework', 'Framework to implement')}
    - Design organization: {architecture.get('integration_method', 'Design organization to implement')}
    - Execution flow: {architecture.get('execution_flow', 'Execution flow to follow')}

    ### Technical components
    - Initialization: {techniques.get('initialization', 'Initialization method')}
    - Optimization: {techniques.get('optimization', 'Optimization method')}
    - Post-processing: {techniques.get('post_processing', 'Post-processing method')}
    - Adaptive mechanism: {techniques.get('adaptive_mechanism', 'Adaptive mechanism')}

    ### Use of prior evidence
    - Successful patterns: {experience.get('applied_success_patterns', 'Patterns to consider')}
    - Diversity maintenance: {experience.get('diversity_maintenance', 'Diversity strategy')}
    - Exploration-exploitation balance: {experience.get('exploration_exploitation_balance', 'Balance strategy')}

    ### Design basis
    - Directions followed: {design_reference.get('followed_directions', 'Design directions to follow')}
    - Performance basis: {design_reference.get('performance_basis', 'Performance evidence')}
    - Technical basis: {design_reference.get('technical_basis', 'Technical evidence')}

    ## Output requirements (follow exactly)
    1. Use the supplied geometry helpers for containment, overlap checks, computing `outer_side`, and final validation. Call `compute_min_outer_side(centers, side_lengths, angles)` and `is_valid_packing(centers, side_lengths, outer_side, angles)`.
    2. Do not use Shapely `Polygon.contains()` or `Polygon.intersects()` as the final validation.
    3. If using `scipy.optimize.differential_evolution`, do not pass `rtol`, `atol`, or `ftol`.
    4. Base loop and array sizes on `n = {self.num_units}`; do not hard-code a different size.
    5. Do not call `np.random.seed()` or `random.seed()`.
    6. Return `(centers, side_lengths, outer_side, angles)` from `run_packing()`.
    7. Fix the center of the outer hexagon at `(0, 0)`.
    8. Keep penalty values at or below `1e10`; a continuous penalty on the order of `1e6` is recommended.
    9. Ensure that `is_valid_packing` returns True before returning. If needed, adjust `outer_side`.
    10. Never return `float('inf')` or `np.inf` as `outer_side`. If optimization fails, compute a finite value with `compute_min_outer_side`.
    11. Return a complete, standalone Python script with all required imports and the supplied geometry helpers; do not assume external variables are defined.

    Use the following output structure:
    === Crossover-line algorithm ===
    Algorithm name: [Algorithm name]
    Algorithm description: [Description of the generated algorithm]

    # EVOLVE-BLOCK-START
{textwrap.dedent(_GEOMETRY_HELPER_CODE).strip()}

    # Define a complete run_packing() for n = {self.num_units}.
    # Compute finite centers, side lengths, angles, and outer_side; validate before returning.
    # EVOLVE-BLOCK-END

    Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
    """
        return prompt

    def _build_mutation_prompt(self, mutation_strategy: Dict) -> str:
        innovation_name = mutation_strategy.get('innovation_name', 'Modified algorithm')
        problem_focus = mutation_strategy.get('problem_focus', {})
        core_innovations = mutation_strategy.get('core_innovations', {})
        parameter_system = mutation_strategy.get('parameter_system', {})
        design_reference = mutation_strategy.get('design_reference', {})

        prompt = f"""You are an expert in implementing hexagon-packing algorithms. Reproduce the strategy below faithfully as executable Python code. Prioritize geometric validity and solution quality; then consider runtime.

    ## Problem definition
    Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length.
    Each inner hexagon has a free center (x_i, y_i) and rotation angle angle_i. Inner hexagons must not overlap or extend beyond the outer boundary.
    Return four values: (centers, side_lengths, outer_side, angles), where:
    - centers: array of shape (n, 2) containing the hexagon centers
    - side_lengths: array of shape (n,) containing the side lengths (typically all 1)
    - outer_side: scalar outer-hexagon side length to minimize
    - angles: array of shape (n,) containing the rotation angles in degrees

    ## Modification strategy
    **Name**: {innovation_name}

    ### Problem focus
    - Limitations addressed: {problem_focus.get('targeted_bottlenecks', 'Limitations to address')}
    - Technical changes: {problem_focus.get('technical_breakthroughs', 'Technical changes to implement')}
    - Performance objectives: {problem_focus.get('performance_targets', 'Objectives supported by the evidence')}

    ### Core method references
    1. Initialization: {core_innovations.get('novel_initialization', 'Proposed initialization method')}
    2. Optimization: {core_innovations.get('novel_optimization', 'Proposed optimization technique')}
    3. Adaptation: {core_innovations.get('advanced_adaptation', 'Proposed adaptive mechanism')}
    4. Basis: {core_innovations.get('theoretical_basis', 'Theoretical or empirical basis')}

    ### Parameter-system references
    - Robust design: {parameter_system.get('robust_design', 'Robust parameter design')}
    - Adaptation: {parameter_system.get('intelligent_adaptation', 'Parameter-adaptation logic')}
    - Convergence: {parameter_system.get('convergence_innovation', 'Proposed convergence criterion')}

    ### Design references
    - Opportunities followed: {design_reference.get('followed_opportunities', 'Modification opportunities to follow')}
    - Failure patterns addressed: {design_reference.get('avoided_failures', 'Failure patterns to address')}

    ## Output requirements (follow exactly)
    1. Use the supplied geometry helpers for containment, overlap checks, computing `outer_side`, and final validation. Call `compute_min_outer_side(centers, side_lengths, angles)` and `is_valid_packing(centers, side_lengths, outer_side, angles)`.
    2. Do not use Shapely `Polygon.contains()` or `Polygon.intersects()` as the final validation.
    3. If using `scipy.optimize.differential_evolution`, do not pass `rtol`, `atol`, or `ftol`.
    4. Base loop and array sizes on `n = {self.num_units}`; do not hard-code a different size.
    5. Do not call `np.random.seed()` or `random.seed()`.
    6. Return `(centers, side_lengths, outer_side, angles)` from `run_packing()`.
    7. Fix the center of the outer hexagon at `(0, 0)`.
    8. Keep penalty values at or below `1e10`; a continuous penalty on the order of `1e6` is recommended.
    9. Ensure that `is_valid_packing` returns True before returning. If needed, adjust `outer_side`.
    10. Never return `float('inf')` or `np.inf` as `outer_side`. If optimization fails, compute a finite value with `compute_min_outer_side`.
    11. Return a complete, standalone Python script with all required imports and the supplied geometry helpers; do not assume external variables are defined.

    Use the following output structure:
    === Mutation-line algorithm ===
    Algorithm name: [Algorithm name]
    Algorithm description: [Description]

    # EVOLVE-BLOCK-START
{textwrap.dedent(_GEOMETRY_HELPER_CODE).strip()}

    # Define a complete run_packing() for n = {self.num_units}.
    # Compute finite centers, side lengths, angles, and outer_side; validate before returning.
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
            if success_patterns:
                useful_parts.append(f"Successful patterns: {', '.join(success_patterns)}")
            failure_patterns = exp_patterns.get('failure_patterns', [])
            if failure_patterns:
                useful_parts.append(f"Failure patterns to avoid: {', '.join(failure_patterns)}")
            greedy_directions = design_guidance.get('greedy_directions', [])
            if greedy_directions:
                useful_parts.append(f"Direct improvement directions: {', '.join(greedy_directions)}")
            if useful_parts:
                phase0_experience = "\n".join([f"- {part}" for part in useful_parts])
                phase0_experience = "\n### Diagnostic evidence to guide the modification\n" + phase0_experience

        prompt = f"""You are an expert in hexagon-packing algorithm optimization. Use the supplied baseline code and relevant diagnostic evidence to develop an improvement.

    ## Problem definition
    Place {self.num_units} unit regular hexagons (side length 1) inside a larger regular hexagon and minimize the outer side length.
    Each inner hexagon has a free center (x_i, y_i) and rotation angle angle_i. Inner hexagons must not overlap or extend beyond the outer boundary.
    Return four values: (centers, side_lengths, outer_side, angles), where:
    - centers: array of shape (n, 2) containing the hexagon centers
    - side_lengths: array of shape (n,) containing the side lengths (typically all 1)
    - outer_side: scalar outer-hexagon side length to minimize
    - angles: array of shape (n,) containing the rotation angles in degrees

    ## Current best algorithm and source
    {best_library_algo_info}

    ## Diagnostic evidence
    {phase0_experience}

    ## Modification task
    Choose a concrete change supported by the recorded performance and descriptions. Improve the current best algorithm's code while preserving its useful behavior; avoid repeating documented weaknesses of eliminated algorithms. Aim for a smaller valid outer side length, with correctness and solution quality before runtime.

    ## Output requirements (follow exactly)
    1. Reuse the supplied geometry helpers. Call `compute_min_outer_side(centers, side_lengths, angles)` and `is_valid_packing(centers, side_lengths, outer_side, angles)`.
    2. If using `scipy.optimize.differential_evolution`, do not pass `rtol`, `atol`, or `ftol`.
    3. Base all loops on `n = {self.num_units}`.
    4. Do not call `np.random.seed()` or `random.seed()`.
    5. Return `(centers, side_lengths, outer_side, angles)` from `run_packing()`.
    6. Keep penalty values at or below `1e10`.
    7. Ensure `is_valid_packing` returns True before returning.
    8. Never return `float('inf')` or `np.inf` as `outer_side`; compute a finite value with `compute_min_outer_side` if optimization fails.
    9. Return a complete, standalone Python script with all required imports and geometry helpers.

    Use the following output structure:
    === Greedy-line algorithm ===
    Algorithm name: [Algorithm name]
    Algorithm description: [Description]

    # EVOLVE-BLOCK-START
{textwrap.dedent(_GEOMETRY_HELPER_CODE).strip()}

    # Define a complete run_packing() for n = {self.num_units}.
    # Improve the supplied baseline and validate the finite result before returning.
    # EVOLVE-BLOCK-END

    Please ensure that all code is between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
    """
        return prompt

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
            performance = self._get_algorithm_accurate_score(algorithm_name)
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
            info_sections.append(f"**Recorded outer side length**: {performance:.10f}" if performance is not None else "**Recorded outer side length**: unknown")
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
            info_sections.append("### Greedy-line basis: Current best algorithm in the library")
            info_sections.append(f"- **Algorithm name**: {best_algorithm}")
            info_sections.append(f"- **Current score**: {best_score:.10f} (side length)")
            info_sections.append(f"- **Algorithm type**: {best_profile.get('algorithm_type', 'Unknown')}")
            info_sections.append(f"- **Core idea**: {best_profile.get('core_idea', 'Not provided')}")
            info_sections.append(f"- **Characteristics**: {best_profile.get('characteristics', 'Not provided')}")
            info_sections.append(f"- **Advantages**: {best_profile.get('advantages', 'Not provided')}")
            info_sections.append(f"- **Limitations**: {best_profile.get('disadvantages', 'Not provided')}")
            info_sections.append(f"- **Time complexity**: {best_profile.get('time_complexity', 'Unknown')}")
            info_sections.append(f"- **Space complexity**: {best_profile.get('space_complexity', 'Unknown')}")
            info_sections.append(f"- **Hyperparameters**: {best_profile.get('hyperparameters', 'Not provided')}")
            info_sections.append(f"- **Implementation complexity**: {best_profile.get('implementation_complexity', 'Unknown')}")
            info_sections.append(f"- **Combination potential**: {best_profile.get('combination_potential', 'Unknown')}")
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
                return {"algorithms": [], "analysis": "The algorithm library is empty."}
            analysis = []
            analysis.append(f"### Algorithm library overview: {len(algorithm_names)} algorithms")
            all_algorithms = []
            for algo_name in algorithm_names:
                profile = self.algorithm_profiles.get(algo_name, {})
                score = self._get_algorithm_accurate_score(algo_name)
                score_text = f"{score:.10f}" if score is not None else "unknown"
                algo_info = f"""
[Algorithm: {algo_name}]
- Recorded outer side length: {score_text}
- Algorithm type: {profile.get('algorithm_type', 'Unknown')}
- Core idea: {profile.get('core_idea', 'Not provided')[:200]}
- Characteristics: {', '.join(profile.get('characteristics', [])) if profile.get('characteristics') else 'Not provided'}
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
            all_algorithms.sort(key=lambda x: (x['score'] is None, x['score'] if x['score'] is not None else float('inf')))
            analysis.append("\n### Performance ranking (best to worst)")
            for idx, algo in enumerate(all_algorithms, 1):
                score_text = f"{algo['score']:.10f}" if algo['score'] is not None else "unknown"
                analysis.append(f"{idx}. {algo['name']}: {score_text}")
            analysis.append("\n### Algorithm profiles")
            for algo in all_algorithms:
                analysis.append(algo['info'])
            return {
                "algorithms": all_algorithms,
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"algorithms": [], "analysis": f"Failed to retrieve algorithm data: {str(e)}"}

    def _get_elimination_algorithms_complete_data(self) -> Dict:
        try:
            eliminated_profiles = self.algorithm_library.load_eliminated_profiles()
            if not eliminated_profiles:
                return {"count": 0, "analysis": "No eliminated-algorithm records are available."}
            analysis = []
            analysis.append(f"### Eliminated algorithms: {len(eliminated_profiles)}")
            analysis.append("### Recorded eliminated algorithms and performance")
            for name, profile in eliminated_profiles.items():
                score = profile.get('old_performance')
                score_text = f"{score:.10f}" if isinstance(score, (int, float)) and self._is_valid_score(score) else "unknown"
                analysis.append(
                    f"- {name}: outer side length={score_text}; core idea={profile.get('core_idea', 'unknown')}; "
                    f"limitations={profile.get('disadvantages', [])}; elimination reason={profile.get('elimination_reason', 'unknown')}"
                )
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
            analysis.append("\n### Summary of elimination experience")
            failure_modes = []
            for reason in reason_stats.keys():
                reason_lower = str(reason).lower()
                if ('parameter' in reason_lower and 'sensitiv' in reason_lower) or ('\u53c2\u6570' in reason_lower and '\u654f\u611f' in reason_lower):
                    failure_modes.append("high parameter sensitivity")
                elif 'overlap' in reason_lower or '\u91cd\u53e0' in reason_lower:
                    failure_modes.append("overlap issues")
                elif 'converg' in reason_lower or '\u6536\u655b' in reason_lower:
                    failure_modes.append("convergence issues")
                elif 'complex' in reason_lower or '\u590d\u6742' in reason_lower:
                    failure_modes.append("high computational complexity")
            for mode in set(failure_modes):
                analysis.append(f"- Avoid {mode}")
            return {
                "count": len(eliminated_profiles),
                "analysis": "\n".join(analysis)
            }
        except Exception as e:
            return {"count": 0, "analysis": f"Eliminated-algorithm analysis failed: {str(e)}"}

    def _get_algorithm_accurate_score(self, algorithm_name: str) -> float:
        try:
            if hasattr(self.algorithm_scorer, 'performance_records'):
                score = self.algorithm_scorer.performance_records.get(algorithm_name)
                if score is not None and self._is_valid_score(score):
                    return float(score)
            profile = self.algorithm_profiles.get(algorithm_name, {})
            if 'best_performance' in profile:
                score = profile['best_performance']
                if isinstance(score, (int, float)) and self._is_valid_score(score):
                    return float(score)
            if self.library_manager and hasattr(self.library_manager, 'performance_records'):
                score = self.library_manager.performance_records.get(algorithm_name)
                if score is not None and self._is_valid_score(score):
                    return float(score)
            return None
        except Exception:
            return None
