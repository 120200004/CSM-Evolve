import ast
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class AlgorithmProfileGenerator:
    def __init__(self, profile_llm_client, library_path: str = "algorithm_library"):
        self.profile_llm_client = profile_llm_client
        self.library_path = library_path
        self.debug_dir = os.path.join(library_path, "debug_profiles")
        os.makedirs(self.debug_dir, exist_ok=True)

    # profile_generator.py

    def initialize_algorithm_profiles(self) -> Dict[str, Any]:
        """
        Initialize profiles for all algorithms
        Returns a dictionary containing all algorithm profiles.
        """
        logger.info("Initializing all algorithm profiles...")

        try:
            from algorithm_library.algorithm_library import AlgorithmLibrary
            library = AlgorithmLibrary(self.library_path)

            algorithm_names = library.get_algorithm_names()
            logger.info(f"Found {len(algorithm_names)} algorithms that require profile initialization: {algorithm_names}")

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
                        fallback_profile = self._create_essential_fallback_profile(algorithm_name)
                        updated_profiles[algorithm_name] = fallback_profile
                        library.save_algorithm_profile(updated_profiles)

                except Exception as e:
                    logger.error(f"Exception while processing algorithm {algorithm_name}: {e}")
                    fallback_profile = self._create_essential_fallback_profile(algorithm_name)
                    updated_profiles[algorithm_name] = fallback_profile
                    library.save_algorithm_profile(updated_profiles)

            library.save_algorithm_profile(updated_profiles)

            logger.info(f"Algorithm-profile initialization completed; generated {success_count}/{len(algorithms_to_process)} profiles successfully")
            return updated_profiles

        except Exception as e:
            logger.error(f"Critical error while initializing algorithm profiles: {e}")
            return {}

    def generate_comprehensive_profile(self, algorithm_name: str, code: str) -> Dict[str, Any]:
        """Generate an optimization profile for SecondAutocorrIneq (maximize C₂)"""
        logger.info(f"Generating an optimization profile for algorithm {algorithm_name}...")

        hyperparameters = self._extract_essential_hyperparameters(algorithm_name, code)
        llm_profile = self._generate_essential_llm_profile(algorithm_name, code, hyperparameters)

        essential_profile = {
            "algorithm_name": algorithm_name,
            "algorithm_type": llm_profile.get("algorithm_type", "Unknown"),
            "core_idea": llm_profile.get("core_idea", ""),
            "characteristics": llm_profile.get("characteristics", []),
            "advantages": llm_profile.get("advantages", []),
            "disadvantages": llm_profile.get("disadvantages", []),
            "time_complexity": llm_profile.get("time_complexity", "Unknown"),
            "space_complexity": llm_profile.get("space_complexity", "Unknown"),
            "hyperparameters": hyperparameters,
            "implementation_complexity": llm_profile.get("implementation_complexity", "Unknown"),
            "combination_potential": llm_profile.get("combination_potential", "Unknown"),
            "exploration_exploitation_balance": llm_profile.get("exploration_exploitation_balance", "Unknown"),
            "parameter_sensitivity": llm_profile.get("parameter_sensitivity", "Unknown"),
            "convergence_behavior": llm_profile.get("convergence_behavior", "Unknown"),
            "suitable_problem_scales": llm_profile.get("suitable_problem_scales", "Unknown"),
            "profile_quality": llm_profile.get("profile_quality", "unverified_fallback"),
            "note": llm_profile.get("note", "")
        }

        self._save_essential_debug_info(algorithm_name, essential_profile)
        return essential_profile

    def _extract_essential_hyperparameters(self, algorithm_name: str, code: str) -> List[Dict[str, Any]]:
        logger.info(f"Extracting required hyperparameters for algorithm {algorithm_name}...")

        llm_hyperparameters = self._extract_hyperparameters_with_llm(algorithm_name, code)

        if not llm_hyperparameters:
            local_hyperparameters = self._extract_hyperparameters_enhanced(code)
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
            logger.error(f"LLM profile generation failed for algorithm {algorithm_name}: {e}")
            return self._create_essential_fallback_profile(algorithm_name)

    def _build_essential_llm_prompt(self, algorithm_name: str, code: str,
                                    hyperparameters: List) -> str:
        hyperparams_str = "\n".join([
            f"- {hp['name']}: value={hp['value']}, type={hp.get('type', 'unknown')}, description={hp.get('description', '')}"
            for hp in hyperparameters
        ]) if hyperparameters else "No explicit hyperparameters were detected."

        code_preview = code

        return f"""
    Analyze the supplied implementation for the Second Autocorrelation Inequality task. The objective is to maximize C₂ = ||f*f||₂² / (||f*f||₁·||f*f||∞). The evaluator treats f as a nonnegative sequence. Describe only implementation details supported by the supplied code; do not infer undocumented mechanisms.

    [Analysis framework]
    1. Algorithm type: identify the method or combination of methods implemented in the code.
    2. Search strategy: describe initialization, variation or recombination operators, and any local refinement present in the code.
    3. Implementation details: describe convolution computation, numerical safeguards, bounds handling, and sequence-length handling only when visible in the code.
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
        "core_idea": "Describe the implemented search procedure and how it relates to maximizing C2",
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
        "suitable_problem_scales": "State the task scale visible in the code, or report it as undetermined"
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

            hyperparameters = self._parse_llm_hyperparameter_response(response)
            logger.info(f"The LLM extracted {len(hyperparameters)} hyperparameters.")
            return hyperparameters

        except Exception as e:
            logger.error(f"LLM hyperparameter extraction failed for {algorithm_name}: {e}")
            return []

    def _build_hyperparameter_extraction_prompt(self, algorithm_name: str, code: str) -> str:
        return f"""
    Analyze the following Second Autocorrelation Inequality implementation and identify its adjustable hyperparameters.

    [Problem background]
    The objective is to maximize C₂ = ||f*f||₂² / (||f*f||₁·||f*f||∞). The evaluator treats f as a nonnegative sequence.

    [Algorithm name]
    {algorithm_name}

    [Algorithm code]
    {code}

    [Extraction requirements]
    Identify hyperparameters from the supplied code and return valid JSON. For each hyperparameter, include:
    - name: the exact identifier used in the supplied code
    - value: the default value in the code
    - type: int/float/bool/str
    - description: a brief description of the parameter's role
    - typical_range: the range supported by code or supplied measurements; otherwise unknown
    - impact: code-supported role; measured sensitivity only if supplied, otherwise unknown

    [Return format]
    {{
      "hyperparameters": [
        {{
          "name": "population_size",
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
    3. Identify all adjustable parameters where possible.
    4. If the code does not specify a default value, report "not specified"; do not infer one.
    """

    def _parse_llm_hyperparameter_response(self, response: str) -> List[Dict[str, Any]]:
        from utils.c2_utils import ResponseParser
        result = ResponseParser.extract_json_from_response(response)
        parameters = result.get("hyperparameters") if isinstance(result, dict) else None
        if not isinstance(parameters, list):
            return []
        return [
            {"name": item["name"], "value": str(item["value"]),
             "type": item.get("type", "unknown"), "description": item.get("description", ""),
             "typical_range": item.get("typical_range", "Unknown"),
             "impact": item.get("impact", "Unknown"), "source": "llm_extraction"}
            for item in parameters if isinstance(item, dict) and item.get("name") and "value" in item
        ]

    def _extract_hyperparameters_enhanced(self, code: str) -> List[Dict[str, Any]]:
        """Record literal settings without relabeling them or inventing tuned ranges."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        records = []
        seen = set()

        def record(name, node):
            try:
                value = ast.literal_eval(node)
            except (ValueError, TypeError, SyntaxError):
                return
            if not isinstance(value, (int, float, str, bool, list, tuple)):
                return
            if isinstance(value, (list, tuple)) and len(value) > 20:
                return
            text = ast.unparse(node)
            key = (name, text)
            if key in seen:
                return
            seen.add(key)
            records.append({
                "name": name, "value": text, "type": type(value).__name__,
                "description": f"Literal setting at line {node.lineno}; role requires code analysis",
                "typical_range": "Unknown: no range measurement supplied",
                "impact": "Unknown: no sensitivity measurement supplied",
                "source": "code_literal"
            })

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        record(target.id, node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
                record(node.target.id, node.value)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.posonlyargs + node.args.args
                for arg, default in zip(args[-len(node.args.defaults):], node.args.defaults):
                    record(arg.arg, default)
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if default is not None:
                        record(arg.arg, default)
            elif isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg:
                        record(keyword.arg, keyword.value)
        return records

    def _parse_llm_response(self, response: str, algorithm_name: str) -> Dict[str, Any]:
        if not response or not response.strip():
            logger.warning(f"The LLM returned an empty response for {algorithm_name}")
            return self._create_essential_fallback_profile(algorithm_name)

        cleaned_response = response.strip()
        logger.info(f"Parsing the LLM response for algorithm {algorithm_name}; response length: {len(cleaned_response)}")

        try:
            from utils.c2_utils import ResponseParser
            profile = ResponseParser.extract_json_from_response_three_phase(cleaned_response)
            if not isinstance(profile, dict):
                return self._create_essential_fallback_profile(algorithm_name)
            profile["algorithm_name"] = algorithm_name

            profile = self._ensure_llm_profile_completeness(profile)

            quality_ok = self._validate_profile_quality(profile)
            if not quality_ok:
                logger.warning(f"Profile description is incomplete: {algorithm_name}")
                profile = self._improve_profile_quality(profile, algorithm_name)

            profile["profile_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            profile["profile_quality"] = "llm_generated" if quality_ok else "incomplete"

            return profile

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed for {algorithm_name}: {e}")
            return self._create_essential_fallback_profile(algorithm_name)

    def _ensure_llm_profile_completeness(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        required_fields = [
            "algorithm_type", "core_idea", "characteristics", "advantages", "disadvantages",
            "time_complexity", "space_complexity", "implementation_complexity",
            "combination_potential", "exploration_exploitation_balance",
            "parameter_sensitivity", "convergence_behavior", "suitable_problem_scales"
        ]

        for field in required_fields:
            profile.setdefault(field, "Unknown")

        if "characteristics" in profile and not isinstance(profile["characteristics"], list):
            profile["characteristics"] = [profile["characteristics"]]

        if "advantages" in profile and not isinstance(profile["advantages"], list):
            profile["advantages"] = [profile["advantages"]]

        if "disadvantages" in profile and not isinstance(profile["disadvantages"], list):
            profile["disadvantages"] = [profile["disadvantages"]]

        return profile

    def _validate_profile_quality(self, profile: Dict[str, Any]) -> bool:
        """Validate recorded descriptions for SecondAutocorrIneq."""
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
            'Basic algorithm', 'General algorithm', 'Optimization algorithm', 'Metaheuristic algorithm',
            'Strong search capability', 'High efficiency', 'Simple implementation', 'Effective performance',
            'Basic sequence-optimization algorithm', 'May require tuning'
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

    def _improve_profile_quality(self, profile: Dict[str, Any], algorithm_name: str) -> Dict[str, Any]:
        """Mark missing evidence without inventing mechanisms or advantages."""
        defaults = self._create_essential_fallback_profile(algorithm_name)
        for field, value in defaults.items():
            if not profile.get(field):
                profile[field] = value
        profile["algorithm_name"] = algorithm_name
        profile["note"] = "Incomplete description; unknown fields are not evidence of algorithm behavior."
        return profile

    def _create_essential_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        """A failed profile request supplies no evidence about the algorithm's mechanisms."""
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Unknown: profile generation failed",
            "core_idea": "Description unavailable; inspect the supplied algorithm code before drawing conclusions.",
            "characteristics": [],
            "advantages": [],
            "disadvantages": [],
            "time_complexity": "Unknown",
            "space_complexity": "Unknown",
            "implementation_complexity": "Unknown",
            "combination_potential": "Unknown",
            "exploration_exploitation_balance": "Unknown",
            "parameter_sensitivity": "Unknown",
            "convergence_behavior": "Unknown",
            "suitable_problem_scales": "Unknown"
        }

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
            logger.debug(f"Failed to save essential debugging information: {e}")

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

            fallback_profile = self._create_essential_fallback_profile(algorithm_name)

            existing_profiles[algorithm_name] = fallback_profile
            library.save_algorithm_profile(existing_profiles)

            logger.info(f"Saved the basic profile for algorithm {algorithm_name} (Second Autocorrelation Inequality)")
            return True
        except Exception as e:
            logger.error(f"Failed to save the basic profile for {algorithm_name}: {e}")
            return False
