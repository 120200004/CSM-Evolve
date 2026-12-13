import ast
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Any

from utils.c1_utils import ResponseParser

logger = logging.getLogger(__name__)


class AlgorithmProfileGenerator:
    def __init__(self, profile_llm_client, library_path: str = "algorithm_library"):
        self.profile_llm_client = profile_llm_client
        self.library_path = library_path
        self.debug_dir = os.path.join(library_path, "debug_profiles")
        os.makedirs(self.debug_dir, exist_ok=True)

    def initialize_algorithm_profiles(self) -> Dict[str, Any]:
        """
        Initialize profiles for all algorithms.
        Returns a dictionary containing all algorithm profiles.
        """
        logger.info("Initializing all algorithm profiles...")

        try:
            from algorithm_library.algorithm_library import AlgorithmLibrary
            library = AlgorithmLibrary(self.library_path)

            algorithm_names = library.get_algorithm_names()
            logger.info(f"Found {len(algorithm_names)} algorithms requiring profile initialization: {algorithm_names}")

            if not algorithm_names:
                logger.warning("The algorithm library is empty; profiles cannot be initialized.")
                return {}

            existing_profiles = library.load_algorithm_profile()
            logger.info(f"Loaded {len(existing_profiles)} existing algorithm profiles")

            algorithms_to_process = []
            for algo_name in algorithm_names:
                if algo_name not in existing_profiles:
                    algorithms_to_process.append(algo_name)
                else:
                    profile = existing_profiles[algo_name]
                    required_fields = ['algorithm_name', 'algorithm_type', 'core_idea', 'characteristics']
                    if not all(field in profile and profile[field] for field in required_fields):
                        algorithms_to_process.append(algo_name)

            if not algorithms_to_process:
                logger.info("All algorithm profiles are complete; no initialization is needed")
                return existing_profiles

            logger.info(f"Generating profiles for {len(algorithms_to_process)} algorithms")

            updated_profiles = existing_profiles.copy()
            success_count = 0

            for algorithm_name in algorithms_to_process:
                logger.info(f"Generating a profile for algorithm {algorithm_name}...")

                try:
                    code = library.get_algorithm_code(algorithm_name)
                    if not code:
                        logger.warning(f"Could not read the code for algorithm {algorithm_name}; skipping.")
                        continue

                    profile = self.generate_comprehensive_profile(algorithm_name, code)

                    if profile:
                        updated_profiles[algorithm_name] = profile
                        library.save_algorithm_profile(updated_profiles)
                        success_count += 1
                        logger.info(f"Generated profile for algorithm {algorithm_name}.")
                    else:
                        logger.warning(f"Failed to generate a profile for algorithm {algorithm_name}")
                        fallback_profile = self._create_specific_fallback_profile(algorithm_name)
                        updated_profiles[algorithm_name] = fallback_profile
                        library.save_algorithm_profile(updated_profiles)

                except Exception as e:
                    logger.error(f"Exception while processing algorithm {algorithm_name}: {e}")
                    fallback_profile = self._create_specific_fallback_profile(algorithm_name)
                    updated_profiles[algorithm_name] = fallback_profile
                    library.save_algorithm_profile(updated_profiles)

            library.save_algorithm_profile(updated_profiles)

            logger.info(f"Algorithm-profile initialization completed; generated {success_count}/{len(algorithms_to_process)} profiles successfully")
            return updated_profiles

        except Exception as e:
            logger.error(f"Critical error while initializing algorithm profiles: {e}")
            return {}

    def generate_comprehensive_profile(self, algorithm_name: str, code: str) -> Dict[str, Any]:
        """Generate an algorithm profile for the First Autocorrelation Inequality task."""
        logger.info(f"Generating an optimization profile for algorithm {algorithm_name}...")

        hyperparameters = self._extract_essential_hyperparameters(algorithm_name, code)
        llm_profile = self._generate_essential_llm_profile(algorithm_name, code, hyperparameters)

        essential_profile = {
            "algorithm_name": algorithm_name,
            "algorithm_type": llm_profile.get("algorithm_type", "Unknown; not established from the supplied code"),
            "core_idea": llm_profile.get("core_idea", ""),
            "characteristics": llm_profile.get("characteristics", []),
            "advantages": llm_profile.get("advantages", []),
            "disadvantages": llm_profile.get("disadvantages", []),
            "time_complexity": llm_profile.get("time_complexity", "Unknown"),
            "space_complexity": llm_profile.get("space_complexity", "Unknown"),
            "hyperparameters": hyperparameters,
            "implementation_complexity": llm_profile.get("implementation_complexity", "Unknown; not established from the supplied code"),
            "combination_potential": llm_profile.get("combination_potential", "Unknown; not established from the supplied code"),
            "exploration_exploitation_balance": llm_profile.get("exploration_exploitation_balance", "Unknown; not established from the supplied code"),
            "parameter_sensitivity": llm_profile.get("parameter_sensitivity", "Unknown; not established from the supplied code"),
            "convergence_behavior": llm_profile.get("convergence_behavior", "Unknown; not established from the supplied code"),
            "suitable_problem_scales": llm_profile.get("suitable_problem_scales", "Unknown; not established from the supplied code")
        }

        self._save_essential_debug_info(algorithm_name, essential_profile)
        return essential_profile


    def _extract_essential_hyperparameters(self, algorithm_name: str, code: str) -> List[Dict[str, Any]]:
        logger.info(f"Extracting required hyperparameters for algorithm {algorithm_name}...")

        llm_hyperparameters = self._extract_hyperparameters_with_llm(algorithm_name, code)

        if not llm_hyperparameters:
            local_hyperparameters = self._extract_hyperparameters_enhanced(code)
            for param in local_hyperparameters:
                if 'description' not in param:
                    param['description'] = self._get_parameter_description(param['name'])
            return local_hyperparameters

        return llm_hyperparameters

    def _generate_essential_llm_profile(self, algorithm_name: str, code: str,
                                        hyperparameters: List) -> Dict[str, Any]:
        prompt = self._build_essential_llm_prompt(algorithm_name, code, hyperparameters)

        try:
            response = self.profile_llm_client.generate_code(prompt, stream=False)

            if not response:
                logger.warning(f"The LLM returned an empty response for {algorithm_name}")
                return self._create_essential_fallback_profile(algorithm_name)

            profile = self._parse_llm_response(response, algorithm_name)
            return profile

        except Exception as e:
            logger.error(f"LLM profile generation failed for {algorithm_name}: {e}")
            return self._create_essential_fallback_profile(algorithm_name)

    def _build_essential_llm_prompt(self, algorithm_name: str, code: str,
                                    hyperparameters: List) -> str:
        hyperparams_str = "\n".join([
            f"- {hp['name']}: value={hp['value']}, type={hp.get('type', 'unknown')}, description={hp.get('description', '')}"
            for hp in hyperparameters
        ]) if hyperparameters else "No explicit hyperparameters were detected."

        code_preview = code

        return f"""
    Analyze the supplied implementation for the First Autocorrelation Inequality task. The objective is to minimize C₁ = 2n·max(b)/(∑a)², where b is the full self-convolution a * a and n is the returned sequence length. Describe only implementation details supported by the supplied code; do not infer undocumented mechanisms.

    [Analysis framework]
    1. Algorithm type: identify the method or combination of methods implemented in the code.
    2. Search strategy: describe initialization, variation or recombination operators, and any local refinement that are present in the code.
    3. Implementation details: describe convolution computation, numerical safeguards, and bounds handling only when visible in the code.
    4. Complexity and convergence: derive complexity from implemented operations; describe convergence behavior only when supported by the implementation.
    5. Advantages and limitations: report concrete properties supported by the code, not assumed performance claims.

    [Key code sections]
    {code_preview}

    [Hyperparameters]
    {hyperparams_str}

    [Output requirements]
    Return valid JSON using exactly the following keys. Use concrete, code-supported descriptions:

    {{
        "algorithm_name": "{algorithm_name}",
        "algorithm_type": "Method type supported by the implementation",
        "core_idea": "Describe the implemented search procedure and how it relates to minimizing C1",
        "characteristics": ["Code-supported characteristic 1", "Code-supported characteristic 2"],
        "advantages": ["Concrete property supported by the code"],
        "disadvantages": ["Concrete limitation supported by the code"],
        "time_complexity": "Complexity derived from implemented operations, or undetermined",
        "space_complexity": "Space complexity derived from stored data, or undetermined",
        "implementation_complexity": "high, medium, or low, with a code-based rationale",
        "combination_potential": "Describe only combinations supported by the implementation",
        "exploration_exploitation_balance": "Describe only what can be inferred from the implementation",
        "parameter_sensitivity": "Describe only what can be inferred from the implementation",
        "convergence_behavior": "Describe only what can be inferred from the implementation",
        "suitable_problem_scales": "Sequence lengths actually supported by the code, or unknown"
    }}

    Avoid vague or unsupported adjectives. If a property cannot be determined from the code, state that it cannot be determined; do not guess.
    """

    def _extract_hyperparameters_with_llm(self, algorithm_name: str, code: str) -> List[Dict[str, Any]]:
        prompt = self._build_hyperparameter_extraction_prompt(algorithm_name, code)

        try:
            logger.info(f"Extracting hyperparameters for algorithm {algorithm_name} using the LLM...")
            response = self.profile_llm_client.generate_code(prompt, stream=False)

            if not response:
                logger.warning(f"The LLM returned an empty response while extracting hyperparameters for {algorithm_name}.")
                return []

            hyperparameters = self._parse_llm_hyperparameter_response(response, algorithm_name)
            logger.info(f"The LLM extracted {len(hyperparameters)} hyperparameters.")
            return hyperparameters

        except Exception as e:
            logger.error(f"LLM hyperparameter extraction failed for {algorithm_name}: {e}")
            return []

    def _build_hyperparameter_extraction_prompt(self, algorithm_name: str, code: str) -> str:
        return f"""
    Analyze the following First Autocorrelation Inequality implementation and identify its adjustable hyperparameters.

    [Problem background]
    The objective is to minimize C₁ = 2n·max(b)/(∑a)², where b is the full self-convolution a * a and n is the returned sequence length. The evaluator clips sequence values to [0, 1000].

    [Algorithm name]
    {algorithm_name}

    [Algorithm code]
    {code}

    [Extraction requirements]
    Identify hyperparameters from the supplied code and return valid JSON. For each hyperparameter, include:
    - name: the exact variable or argument name used in the supplied code
    - value: the default value in the code
    - type: int/float/bool/str
    - description: a brief description of the parameter's role
    - typical_range: a range explicitly supported by the code, or unknown
    - impact: an effect established by the code or measured records, or unknown

    [Return format]
    {{
      "hyperparameters": [
        {{
          "name": "<parameter name read from the code>",
          "value": "<value read from the code>",
          "type": "int",
          "description": "<role supported by the code>",
          "typical_range": "<range supported by the code, or unknown>",
          "impact": "<effect supported by the code, or unknown>"
        }}
      ]
    }}

    [Important notes]
    1. Return JSON only; do not include any other text.
    2. Ensure that the JSON is valid.
    3. Identify parameters present in the code using their actual names; return an empty list if none are present.
    4. If the code does not specify a default value, report "not specified"; do not infer one.
    """

    def _parse_llm_hyperparameter_response(self, response: str, algorithm_name: str) -> List[Dict[str, Any]]:
        result = ResponseParser.extract_json_from_response(response)
        if not isinstance(result, dict) or not isinstance(result.get("hyperparameters"), list):
            logger.warning("No complete hyperparameter JSON for %s", algorithm_name)
            return []
        return [{
            "name": param["name"], "value": str(param["value"]),
            "type": param.get("type", "unknown"),
            "description": param.get("description", ""),
            "typical_range": param.get("typical_range", "Unknown"),
            "impact": param.get("impact", "Not established by extraction"),
            "source": "llm_extraction",
        } for param in result["hyperparameters"]
            if isinstance(param, dict) and isinstance(param.get("name"), str)
            and param["name"].strip() and "value" in param]

    def _extract_hyperparameters_enhanced(self, code: str) -> List[Dict[str, Any]]:
        """Read literal controls and function defaults without renaming or guessing."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        control_names = {
            "n", "sequence_length", "population_size", "pop_size", "popsize",
            "mutation_rate", "mut_rate", "crossover_rate", "cross_rate",
            "iterations", "max_iter", "max_iterations", "maxiter",
            "temperature", "initial_temp", "cooling_rate", "tabu_tenure",
            "neighborhood_size", "learning_rate", "lr", "step_size", "tolerance", "tol"
        }
        params = []
        seen = set()

        def add(name, expression, source):
            try:
                value = ast.literal_eval(expression)
            except (ValueError, TypeError, SyntaxError):
                return
            if not isinstance(value, (int, float, bool, str)):
                return
            key = (name, type(value).__name__, repr(value))
            if key in seen:
                return
            seen.add(key)
            params.append({
                "name": name, "value": str(value), "type": type(value).__name__,
                "description": self._get_parameter_description(name),
                "typical_range": "Unknown; only the supplied literal value was extracted",
                "impact": "Not measured by static extraction",
                "source": source
            })

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    name = target.id if isinstance(target, ast.Name) else (
                        target.attr if isinstance(target, ast.Attribute) else "")
                    if name and (name.isupper() or name.lower() in control_names):
                        add(name, node.value, "ast_assignment")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                positional = node.args.posonlyargs + node.args.args
                defaults = node.args.defaults
                for argument, default in zip(positional[len(positional) - len(defaults):], defaults):
                    add(argument.arg, default, "function_default")
                for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if default is not None:
                        add(argument.arg, default, "function_default")
        return params


    def _get_parameter_description(self, param_name: str) -> str:
        """Return a description of a sequence-optimization parameter."""
        descriptions = {
            'population_size': 'Number of individuals in the population',
            'mutation_rate': 'Probability that an individual undergoes mutation',
            'crossover_rate': 'Probability that individuals undergo crossover',
            'max_iterations': 'Maximum number of iterations',
            'iterations': 'Number of algorithm iterations',
            'temperature': 'Initial temperature for simulated annealing',
            'cooling_rate': 'Cooling rate for simulated annealing',
            'tabu_tenure': 'Length of the tabu list',
            'neighborhood_size': 'Neighborhood size used for local search',
            'learning_rate': 'Learning rate',
            'step_size': 'Search step size',
            'tolerance': 'Convergence tolerance'
        }
        return descriptions.get(param_name, 'Algorithm hyperparameter')


    def _parse_llm_response(self, response: str, algorithm_name: str) -> Dict[str, Any]:
        profile = ResponseParser.extract_json_from_response(response)
        if not isinstance(profile, dict):
            logger.warning("No complete profile JSON for %s", algorithm_name)
            return self._create_specific_fallback_profile(algorithm_name)
        profile = self._ensure_llm_profile_completeness(profile, algorithm_name)
        quality_ok = self._validate_profile_quality(profile)
        if not quality_ok:
            logger.warning("Profile quality is inadequate; retaining supplied fields without inventing details: %s", algorithm_name)
        profile["profile_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        profile["profile_quality"] = "llm_generated" if quality_ok else "llm_partial"
        return profile

    def _ensure_llm_profile_completeness(self, profile: Dict[str, Any], algorithm_name: str) -> Dict[str, Any]:
        profile["algorithm_name"] = algorithm_name
        for field in ("characteristics", "advantages", "disadvantages"):
            if field in profile and not isinstance(profile[field], list):
                profile[field] = [profile[field]]

        return profile

    def _validate_profile_quality(self, profile: Dict[str, Any]) -> bool:
        """Validate the quality of a First Autocorrelation Inequality algorithm profile."""
        if not profile:
            return False

        required_fields = [
            'algorithm_name', 'algorithm_type', 'core_idea',
            'characteristics', 'advantages', 'disadvantages',
            'exploration_exploitation_balance'
        ]

        for field in required_fields:
            if field not in profile or not profile[field]:
                logger.warning(f"The profile is missing the required field: {field}")
                return False

        vague_terms = [
            'basic algorithm', 'general-purpose algorithm', 'optimization algorithm', 'Metaheuristic algorithm',
            'strong search capability', 'high efficiency', 'simple implementation', 'good performance',
            'basic sequence-optimization algorithm', 'may require tuning'
        ]

        core_idea = profile.get('core_idea', '')
        if any(term in core_idea for term in vague_terms):
            logger.warning("The core idea contains ambiguous descriptions.")
            return False

        algo_type = profile.get('algorithm_type', '')
        if any(term in algo_type for term in vague_terms):
            logger.warning("The algorithm-type description is ambiguous.")
            return False

        if len(core_idea) < 20:
            logger.warning("The core-idea description is too short.")
            return False

        characteristics = profile.get('characteristics', [])
        if not characteristics or len(characteristics) < 2:
            logger.warning("The characteristic description is insufficient.")
            return False

        exploration = profile.get('exploration_exploitation_balance', '')
        if len(exploration) < 20 or any(term in exploration for term in vague_terms):
            logger.warning("The exploration-exploitation balance is not described specifically.")
            return False

        return True


    def _create_specific_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Unknown; inspect the supplied algorithm code",
            "core_idea": "The algorithm name does not establish its search mechanism. Inspect the supplied implementation; the task objective is to minimize C₁.",
            "characteristics": ["Optimizes a sequence for the First Autocorrelation Inequality task", "Sequence length must be read from the implementation"],
            "advantages": ["Not inferred from the algorithm name"],
            "disadvantages": ["Not inferred from the algorithm name"],
            "time_complexity": "Unknown; derive from the supplied implementation",
            "space_complexity": "Unknown; derive from the supplied implementation",
            "implementation_complexity": "Unknown; inspect the supplied implementation",
            "combination_potential": "Unknown; assess compatibility from the supplied implementation",
            "exploration_exploitation_balance": "Unknown; determine from the search steps in the supplied implementation",
            "parameter_sensitivity": "Unknown; inspect the parameters used by the supplied implementation",
            "convergence_behavior": "Unknown; derive from the update and stopping rules in the supplied implementation",
            "suitable_problem_scales": "Sequence lengths actually supported by the code, or unknown",
            "profile_quality": "specific_fallback",
            "note": "Fallback profile; algorithm-specific fields require source-code analysis"
        }

    def _create_essential_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        return self._create_specific_fallback_profile(algorithm_name)

    def _save_essential_debug_info(self, algorithm_name: str, profile: Dict):
        debug_info = {
            "algorithm_name": algorithm_name,
            "essential_profile": profile,
            "timestamp": self._get_timestamp()
        }

        debug_file = os.path.join(self.debug_dir, f"{algorithm_name}_essential.json")
        try:
            with open(debug_file, 'w', encoding='utf-8') as f:
                json.dump(debug_info, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug(f"Failed to save required debugging information: {e}")

    def update_algorithm_profile(self, algorithm_name: str, code: str) -> bool:
        try:
            logger.info(f"Generating an optimization profile for algorithm {algorithm_name}...")

            profile = self.generate_comprehensive_profile(algorithm_name, code)

            if profile:
                from algorithm_library.algorithm_library import AlgorithmLibrary
                library = AlgorithmLibrary(self.library_path)
                existing_profiles = library.load_algorithm_profile()

                existing_profiles[algorithm_name] = profile

                library.save_algorithm_profile(existing_profiles)

                logger.info(f"Updated profile for algorithm {algorithm_name}.")
                return True
            else:
                logger.warning(f"Failed to generate a profile for algorithm {algorithm_name}")
                return False

        except Exception as e:
            logger.error(f"Failed to update the profile for algorithm {algorithm_name}: {e}")
            return self._create_fallback_profile_and_save(algorithm_name)


    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _create_fallback_profile_and_save(self, algorithm_name: str) -> bool:
        try:
            from algorithm_library.algorithm_library import AlgorithmLibrary
            library = AlgorithmLibrary(self.library_path)
            existing_profiles = library.load_algorithm_profile()

            fallback_profile = self._create_specific_fallback_profile(algorithm_name)

            existing_profiles[algorithm_name] = fallback_profile
            library.save_algorithm_profile(existing_profiles)

            logger.info(f"Saved the baseline profile for algorithm {algorithm_name} (First Autocorrelation Inequality)")
            return True
        except Exception as e:
            logger.error(f"Failed to save the basic profile for {algorithm_name}: {e}")
            return False
