import ast
import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class AlgorithmProfileGenerator:
    def __init__(self, profile_llm_client, library_path: str = "algorithm_library"):
        self.profile_llm_client = profile_llm_client
        self.library_path = library_path
        self.debug_dir = os.path.join(library_path, "debug_profiles")
        os.makedirs(self.debug_dir, exist_ok=True)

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
                        fallback_profile = self._create_fallback_profile(algorithm_name)
                        updated_profiles[algorithm_name] = fallback_profile
                        library.save_algorithm_profile(updated_profiles)

                except Exception as e:
                    logger.error(f"Exception while processing algorithm {algorithm_name}: {e}")
                    fallback_profile = self._create_fallback_profile(algorithm_name)
                    updated_profiles[algorithm_name] = fallback_profile
                    library.save_algorithm_profile(updated_profiles)

            library.save_algorithm_profile(updated_profiles)

            logger.info(f"Algorithm-profile initialization completed; generated {success_count}/{len(algorithms_to_process)} profiles successfully")
            return updated_profiles

        except Exception as e:
            logger.error(f"Critical error while initializing algorithm profiles: {e}")
            return {}

    def generate_comprehensive_profile(self, algorithm_name: str, code: str) -> Dict[str, Any]:
        """Generate an optimization profile for MinimizeMaxMinDist (n=16, d=2)"""
        logger.info(f"Generating an optimization profile for algorithm {algorithm_name}...")

        hyperparameters = self._extract_essential_hyperparameters(algorithm_name, code)
        llm_profile = self._generate_essential_llm_profile(algorithm_name, code, hyperparameters)

        essential_profile = {
            "algorithm_name": algorithm_name,
            "algorithm_type": llm_profile.get("algorithm_type", "Metaheuristic algorithm"),
            "core_idea": llm_profile.get("core_idea", ""),
            "characteristics": llm_profile.get("characteristics", []),
            "advantages": llm_profile.get("advantages", []),
            "disadvantages": llm_profile.get("disadvantages", []),
            "time_complexity": llm_profile.get("time_complexity", "Unknown"),
            "space_complexity": llm_profile.get("space_complexity", "Unknown"),
            "hyperparameters": hyperparameters,
            "implementation_complexity": llm_profile.get("implementation_complexity", "Medium"),
            "combination_potential": llm_profile.get("combination_potential", "Medium"),
            "exploration_exploitation_balance": llm_profile.get("exploration_exploitation_balance", "Analyze the implementation"),
            "parameter_sensitivity": llm_profile.get("parameter_sensitivity", "Requires case-specific analysis"),
            "convergence_behavior": llm_profile.get("convergence_behavior", "Requires case-specific analysis"),
            "suitable_problem_scales": llm_profile.get("suitable_problem_scales", "Analyze based on the code")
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
    Analyze the supplied implementation for MinimizeMaxMinDist with n=16 points in [0,1]^2. The objective is to minimize combined_score = (d_max/d_min)^2, which is equivalent to maximizing d_min/d_max. Describe only implementation details supported by the supplied code; do not infer undocumented mechanisms.

    [Analysis framework]
    1. Algorithm type: identify the continuous optimizer, heuristic, or hybrid method implemented.
    2. Search strategy: describe initialization, the objective or surrogate used, and any stages or restarts visible in the code.
    3. Implementation: describe boundary handling, pairwise-distance computation, duplicate-point handling, and random seeds only when present.
    4. Complexity and convergence: derive complexity from implemented operations; describe convergence behavior only when supported by the code.
    5. Advantages and limitations: report concrete properties supported by the implementation.

    [Key code sections]
    {code_preview}

    [Hyperparameters]
    {hyperparams_str}

    [Output requirements]
    Return valid JSON using exactly the following keys. Use concrete, code-supported descriptions:

    {{
        "algorithm_name": "{algorithm_name}",
        "algorithm_type": "Method type supported by the implementation",
        "core_idea": "Describe the implemented search procedure and objective",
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
        "suitable_problem_scales": "Configured task scale: n=16, d=2"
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
        """Build the hyperparameter-extraction prompt for MinimizeMaxMinDist (n=16, d=2)."""
        return f"""
    Analyze the following point-distribution optimizer and identify its adjustable hyperparameters.

    [Problem background]
    MinimizeMaxMinDist (n=16, d=2): place 16 points in the unit square [0,1]^2 and minimize combined_score = (d_max/d_min)^2.

    [Algorithm name]
    {algorithm_name}

    [Algorithm code]
    {code}

    [Extraction requirements]
    Identify all hyperparameters in the code and return the result in strict JSON format. Include the following information for each hyperparameter:
    - name: the standard name of the hyperparameter
    - value: the default value in the code
    - type: parameter type (int, float, bool, or str)
    - description: a brief description of the parameter's role
    Describe the role only as supported by the implementation; do not infer performance effects or ranges.

    [Return format]
    {{
      "hyperparameters": [
        {{
          "name": "max_iterations",
          "value": "<value read from the code>",
          "type": "int",
          "description": "<role supported by the code>"
        }},
        {{
          "name": "tolerance",
          "value": "<value read from the code>",
          "type": "float",
          "description": "<role supported by the code>"
        }}
      ]
    }}

    [Important notes]
    1. Return JSON only; do not include any other text.
    2. Ensure that the JSON is valid.
    3. Identify all adjustable parameters where possible.
    4. If the code does not specify a default value, report "not specified"; do not infer one.
    """

    def _parse_llm_hyperparameter_response(self, response: str, algorithm_name: str) -> List[Dict[str, Any]]:
        if not response or not response.strip():
            return []

        cleaned_response = self._deep_clean_response(response)

        try:
            if cleaned_response.strip().startswith('{') and cleaned_response.strip().endswith('}'):
                result = json.loads(cleaned_response.strip())
                if 'hyperparameters' in result and isinstance(result['hyperparameters'], list):
                    validated_params = []
                    for param in result['hyperparameters']:
                        if 'name' in param and 'value' in param:
                            validated_param = {
                                'name': param['name'],
                                'value': str(param['value']),
                                'type': param.get('type', 'unknown'),
                                'description': param.get('description', ''),
                                'typical_range': param.get('typical_range', 'Unknown'),
                                'impact': param.get('impact', 'Affects algorithm performance'),
                                'source': 'llm_extraction'
                            }
                            validated_params.append(validated_param)
                    return validated_params

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing of the LLM hyperparameter response failed for {algorithm_name}: {e}")

        try:
            json_patterns = [
                r'```(?:json)?\s*(\{{.*?"hyperparameters".*?\}})\s*```',
                r'(\{{.*?"hyperparameters".*?\}})'
            ]

            for pattern in json_patterns:
                matches = re.findall(pattern, cleaned_response, re.DOTALL)
                for match in matches:
                    try:
                        result = json.loads(match)
                        if 'hyperparameters' in result:
                            validated_params = []
                            for param in result['hyperparameters']:
                                if 'name' in param and 'value' in param:
                                    validated_param = {
                                        'name': param['name'],
                                        'value': str(param['value']),
                                        'type': param.get('type', 'unknown'),
                                        'description': param.get('description', ''),
                                        'typical_range': param.get('typical_range', 'Unknown'),
                                        'impact': param.get('impact', 'Affects algorithm performance'),
                                        'source': 'llm_extraction'
                                    }
                                    validated_params.append(validated_param)
                            return validated_params
                    except:
                        continue
        except Exception as e:
            logger.warning(f"Fallback parsing of the LLM hyperparameter response failed for {algorithm_name}: {e}")

        return []

    def _extract_hyperparameters_enhanced(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters = []

        try:
            regex_params = self._extract_hyperparameters(code)
            hyperparameters.extend(regex_params)

            ast_params = self._extract_hyperparameters_with_ast(code)
            hyperparameters.extend(ast_params)

            function_params = self._extract_function_parameters(code)
            hyperparameters.extend(function_params)

            seen = set()
            unique_hyperparameters = []
            for param in hyperparameters:
                key = (param['name'], param['value'])
                if key not in seen:
                    seen.add(key)
                    unique_hyperparameters.append(param)

            return unique_hyperparameters
        except Exception as e:
            logger.error(f"Local hyperparameter extraction failed: {e}")
            return self._extract_hyperparameters(code)

    def _extract_hyperparameters(self, code: str) -> List[Dict[str, str]]:
        hyperparameters = []

        param_patterns = {
             "population_size": {
            'patterns': [
                r'population_size\s*=\s*(\d+)',
                r'pop_size\s*=\s*(\d+)',
                r'n_population\s*=\s*(\d+)',
                r'self\.population_size\s*=\s*(\d+)'
            ],
            'impact': 'Affects global-search capability and computational cost',
            'type': 'int'
        },
        "mutation_rate": {
            'patterns': [
                r'mutation_rate\s*=\s*([\d.]+)',
                r'mutate_rate\s*=\s*([\d.]+)',
                r'self\.mutation_rate\s*=\s*([\d.]+)'
            ],
            'impact': 'Affects algorithm diversity and convergence speed',
            'type': 'float'
        },
        "crossover_rate": {
            'patterns': [
                r'crossover_rate\s*=\s*([\d.]+)',
                r'cx_rate\s*=\s*([\d.]+)',
                r'self\.crossover_rate\s*=\s*([\d.]+)'
            ],
            'impact': 'Affects information-exchange efficiency in the population',
            'type': 'float'
        },
        "max_iterations": {
            'patterns': [
                r'max_iterations\s*=\s*(\d+)',
                r'max_iter\s*=\s*(\d+)',
                r'iterations\s*=\s*(\d+)',
                r'maxiter\s*=\s*(\d+)',
                r'self\.max_iterations\s*=\s*(\d+)'
            ],
            'impact': 'Affects solution accuracy and computation time',
            'type': 'int'
        },
        "temperature": {
            'patterns': [
                r'temperature\s*=\s*([\d.]+)',
                r'initial_temp\s*=\s*([\d.]+)',
                r'T0\s*=\s*([\d.]+)',
                r'self\.temperature\s*=\s*([\d.]+)'
            ],
            'impact': 'Affects the simulated-annealing acceptance probability',
            'type': 'float'
        },
        "cooling_rate": {
            'patterns': [
                r'cooling_rate\s*=\s*([\d.]+)',
                r'alpha\s*=\s*([\d.]+)',
                r'decay\s*=\s*([\d.]+)',
                r'self\.cooling_rate\s*=\s*([\d.]+)'
            ],
            'impact': 'Affects the simulated-annealing cooling rate',
            'type': 'float'
        },
        "tabu_tenure": {
            'patterns': [
                r'tabu_tenure\s*=\s*(\d+)',
                r'tenure\s*=\s*(\d+)',
                r'self\.tabu_tenure\s*=\s*(\d+)'
            ],
            'impact': 'Affects the memory length of tabu search',
            'type': 'int'
        },
        "repulsion_coefficient": {
            'patterns': [r'repulsion_coefficient\s*=\s*([\d.]+)', r'repulsion\s*=\s*([\d.]+)'],
            'impact': 'Affects the repulsion between points',
            'type': 'float'
        },
        "grid_size": {
            'patterns': [r'grid_size\s*=\s*(\d+)', r'num_grids\s*=\s*(\d+)'],
            'impact': 'Affects the granularity of the spatial grid',
            'type': 'int'
        },
        'neighborhood_size': {
            'patterns': [
                r'neighborhood_size\s*=\s*(\d+)',
                r'k\s*=\s*(\d+)',
                r'self\.neighborhood_size\s*=\s*(\d+)'
            ],
            'impact': 'Affects the neighborhood-search range',
            'type': 'int'
        }
        }

        found_params = set()

        for param_name, param_info in param_patterns.items():
            for pattern in param_info['patterns']:
                matches = re.findall(pattern, code, re.IGNORECASE)
                for match in matches:
                    if param_name not in found_params:
                        hyperparameters.append({
                            'name': param_name,
                            'value': match,
                            'impact': param_info['impact'],
                            'type': param_info['type'],
                            'typical_range': self._get_typical_range(param_name)
                        })
                        found_params.add(param_name)
                        break

        return hyperparameters

    def _extract_hyperparameters_with_ast(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters = []

        try:
            tree = ast.parse(code)

            class HyperparameterVisitor(ast.NodeVisitor):
                def __init__(self, outer):
                    self.outer = outer
                    self.params = []
                    self.param_patterns = {
                        'population': ['population', 'pop_size', 'popsize'],
                        'mutation': ['mutation_rate', 'mut_rate', 'pm'],
                        'crossover': ['crossover_rate', 'cross_rate', 'pc'],
                        'iteration': ['iterations', 'max_iter', 'max_iterations'],
                        'temperature': ['temperature', 'temp', 'initial_temp'],
                        'cooling': ['cooling_rate', 'cooling', 'alpha'],
                        'tabu': ['tabu_tenure', 'tenure'],
                        'neighborhood': ['neighborhood_size', 'k_size', 'k'],
                        'repulsion': ['repulsion_coefficient', 'repulsion'],
                        'grid': ['grid_size', 'num_grids']
                    }

                def get_param_name(self, target_name):
                    target_lower = target_name.lower()
                    for std_name, variants in self.param_patterns.items():
                        if any(variant in target_lower for variant in variants):
                            if std_name == 'repulsion':
                                return 'repulsion_coefficient'
                            if std_name == 'grid':
                                return 'grid_size'
                            return std_name + '_size' if std_name in ['population',
                                                                      'neighborhood'] else std_name + '_rate' if std_name in [
                                'mutation', 'crossover', 'cooling'] else std_name
                    return None

                def visit_Assign(self, node):
                    try:
                        if isinstance(node.targets[0], ast.Name):
                            target_name = node.targets[0].id
                            param_name = self.get_param_name(target_name)

                            if param_name:
                                value = self._extract_value(node.value)
                                if value is not None:
                                    self.params.append({
                                        'name': param_name,
                                        'value': str(value),
                                        'impact': self.outer._get_typical_impact(param_name),
                                        'type': 'int' if isinstance(value, int) else 'float',
                                        'typical_range': self.outer._get_typical_range(param_name),
                                        'source': 'ast_assignment'
                                    })
                    except Exception as e:
                        logger.debug(f"Failed to process an AST assignment node: {e}")

                    self.generic_visit(node)

                def _extract_value(self, node):
                    if isinstance(node, ast.Num):
                        return node.n
                    elif isinstance(node, ast.Constant):
                        return node.value
                    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                        operand_value = self._extract_value(node.operand)
                        if operand_value is not None:
                            if isinstance(node.op, ast.USub):
                                return -operand_value
                            else:
                                return operand_value
                    elif isinstance(node, ast.BinOp):
                        left = self._extract_value(node.left)
                        right = self._extract_value(node.right)
                        if left is not None and right is not None:
                            if isinstance(node.op, ast.Mult):
                                return left * right
                            elif isinstance(node.op, ast.Div):
                                return left / right
                            elif isinstance(node.op, ast.Add):
                                return left + right
                            elif isinstance(node.op, ast.Sub):
                                return left - right
                    return None

            visitor = HyperparameterVisitor(self)
            visitor.visit(tree)
            hyperparameters.extend(visitor.params)

        except SyntaxError as e:
            logger.warning(f"AST parsing failed: {e}")
        except Exception as e:
            logger.warning(f"AST analysis exception: {e}")

        return hyperparameters

    def _extract_function_parameters(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters = []

        function_patterns = [
            r'def\s+\w+\([^)]*?(\w+)\s*=\s*(\d+\.?\d*)[^)]*\)',
            r'def\s+\w+\([^)]*?(\w+)\s*=\s*(\d+)[^)]*\)'
        ]

        param_mapping = {
            'population': ['population', 'pop_size', 'popsize'],
            'mutation': ['mutation_rate', 'mut_rate', 'pm'],
            'crossover': ['crossover_rate', 'cross_rate', 'pc'],
            'iteration': ['iterations', 'max_iter', 'max_iterations'],
            'temperature': ['temperature', 'temp', 'initial_temp'],
            'cooling': ['cooling_rate', 'cooling', 'alpha'],
            'tabu': ['tabu_tenure', 'tenure'],
            'neighborhood': ['neighborhood_size', 'k_size', 'k'],
            'repulsion': ['repulsion_coefficient', 'repulsion'],
            'grid': ['grid_size', 'num_grids']
        }

        for pattern in function_patterns:
            matches = re.findall(pattern, code, re.IGNORECASE)
            for param_name, value in matches:
                std_name = None
                for std_param, variants in param_mapping.items():
                    if any(variant == param_name.lower() for variant in variants):
                        if std_param == 'repulsion':
                            std_name = 'repulsion_coefficient'
                        elif std_param == 'grid':
                            std_name = 'grid_size'
                        else:
                            std_name = std_param + '_size' if std_param in ['population',
                                                                          'neighborhood'] else std_param + '_rate' if std_param in [
                                'mutation', 'crossover', 'cooling'] else std_param
                        break

                if std_name:
                    hyperparameters.append({
                        'name': std_name,
                        'value': value,
                        'impact': self._get_typical_impact(std_name),
                        'type': 'int' if '.' not in value else 'float',
                        'typical_range': self._get_typical_range(std_name),
                        'source': 'function_parameter'
                    })

        return hyperparameters

    def _get_parameter_description(self, param_name: str) -> str:
        """Get parameter descriptions for point-distribution optimization"""
        descriptions = {
            'population_size': 'Number of individuals in the population; each individual encodes a set of point coordinates',
            'mutation_rate': 'Probability that an individual undergoes mutation',
            'crossover_rate': 'Probability that individuals undergo crossover',
            'iterations': 'Number of algorithm iterations',
            'max_iterations': 'Maximum number of iterations',
            'repulsion_coefficient': 'Repulsion strength between points',
            'grid_size': 'Number of spatial grid cells',
            'temperature': 'Initial temperature for simulated annealing',
            'cooling_rate': 'Cooling rate for simulated annealing',
            'tabu_tenure': 'Length of the tabu list',
            'neighborhood_size': 'Neighborhood-search size',
            'tolerance': 'Convergence tolerance',
            'learning_rate': 'Learning rate',
            'step_size': 'Search step size'
        }
        return descriptions.get(param_name, 'algorithm hyperparameter')

    def _get_typical_impact(self, param_name: str) -> str:
        """Get parameter-impact descriptions for point-distribution optimization"""
        impacts = {
            'population_size': 'Affects global-search capability and computational cost',
            'mutation_rate': 'Affects algorithm diversity and convergence speed',
            'crossover_rate': 'Affects information exchange and convergence speed',
            'iteration': 'Affects solution accuracy and computation time',
            'max_iterations': 'Affects solution accuracy and computation time',
            'temperature': 'Affects the simulated-annealing acceptance probability',
            'cooling_rate': 'Affects the simulated-annealing cooling rate',
            'tabu': 'Affects the memory length of tabu search',
            'neighborhood_size': 'Affects the neighborhood-search range',
            'repulsion_coefficient': 'Affects the repulsion strength between points',
            'grid_size': 'Affects the granularity of the spatial partition',
            'tolerance': 'Affects the precision of convergence checks',
            'step_size': 'Affects search granularity and convergence speed'
        }
        return impacts.get(param_name, 'Affects algorithm performance')

    def _get_typical_range(self, param_name: str) -> str:
        ranges = {
            'population_size': '10-200',
            'mutation_rate': '0.01-0.2',
            'crossover_rate': '0.6-0.95',
            'iteration': '100-5000',
            'temperature': '100-10000',
            'cooling_rate': '0.85-0.99',
            'tabu': '5-50',
            'repulsion_coefficient': '0.1-0.5',
            'grid_size': '5-20',
            'neighborhood_size': '5-20'
        }
        return ranges.get(param_name, 'Adjust based on the problem')


    def _parse_llm_response(self, response: str, algorithm_name: str) -> Dict[str, Any]:
        if not response or not response.strip():
            logger.warning(f"The LLM returned an empty response for {algorithm_name}")
            return self._create_specific_fallback_profile(algorithm_name)

        cleaned_response = self._deep_clean_response(response)
        logger.info(f"Parsing the LLM response for algorithm {algorithm_name}; response length: {len(cleaned_response)}")

        try:
            json_str = None

            patterns = [
                r'```json\s*(.+?)\s*```',
                r'```\s*(.+?)\s*```',
                r'(\{\s*"algorithm_name".+?\})'
            ]

            for pattern in patterns:
                matches = re.findall(pattern, cleaned_response, re.DOTALL)
                if matches:
                    json_str = matches[0]
                    break

            if not json_str:
                json_str = cleaned_response

            profile = json.loads(json_str.strip())

            profile = self._ensure_llm_profile_completeness(profile)

            if not self._validate_profile_quality(profile):
                logger.warning(f"Profile quality is inadequate; attempting repair: {algorithm_name}")
                profile = self._improve_profile_quality(profile, algorithm_name)

            profile["profile_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            profile["profile_quality"] = "llm_generated"

            return profile

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed for {algorithm_name}: {e}")
            return self._create_specific_fallback_profile(algorithm_name)

    def _ensure_llm_profile_completeness(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        required_fields = [
            "algorithm_type", "core_idea", "characteristics", "advantages", "disadvantages",
            "time_complexity", "space_complexity", "implementation_complexity",
            "combination_potential", "exploration_exploitation_balance",
            "parameter_sensitivity", "convergence_behavior", "suitable_problem_scales"
        ]

        for field in required_fields:
            if field not in profile or not profile[field]:
                if field == "exploration_exploitation_balance":
                    profile[field] = "Analyze based on the specific search strategy"
                elif field == "parameter_sensitivity":
                    profile[field] = "Analyze based on parameter settings"
                elif field == "convergence_behavior":
                    profile[field] = "Analyze based on the iteration process"
                elif field == "suitable_problem_scales":
                    profile[field] = "Analyze based on algorithm complexity"
                else:
                    pass

        if "characteristics" in profile and not isinstance(profile["characteristics"], list):
            profile["characteristics"] = [profile["characteristics"]]

        if "advantages" in profile and not isinstance(profile["advantages"], list):
            profile["advantages"] = [profile["advantages"]]

        if "disadvantages" in profile and not isinstance(profile["disadvantages"], list):
            profile["disadvantages"] = [profile["disadvantages"]]

        return profile

    def _validate_profile_quality(self, profile: Dict[str, Any]) -> bool:
        """Validate profile quality for MinimizeMaxMinDist (n=16, d=2)"""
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
            'Basic point-distribution optimization algorithm', 'May require tuning'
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
        """Improve profile quality for MinimizeMaxMinDist (n=16, d=2)"""
        issues = []

        core_idea = profile.get('core_idea', '')
        if len(core_idea) < 60 or any(term in core_idea for term in ['basic algorithm', 'general-purpose algorithm']):
            profile['core_idea'] = f"{algorithm_name}'s implementation strategy, "
            if 'genetic' in profile.get('algorithm_type', '').lower() or 'evolution' in profile.get('algorithm_type', '').lower():
                # Updated from the former hexagon-specific wording.
                profile['core_idea'] += "Optimizes point positions by simulating population evolution through selection, crossover, and mutation to minimize (d_max/d_min)^2."
            elif 'annealing' in profile.get('algorithm_type', '').lower() or 'annealing' in profile.get('algorithm_type',
                                                                                           '').lower():
                # Updated from the former hexagon-specific wording.
                profile['core_idea'] += "Uses temperature-controlled acceptance of inferior solutions to adjust point positions and minimize (d_max/d_min)^2."
            elif 'local search' in profile.get('algorithm_type', '').lower() or 'local' in profile.get('algorithm_type',
                                                                                           '').lower():
                # Updated from the former hexagon-specific wording.
                profile['core_idea'] += "Searches the solution neighborhood and improves point positions through exchanges and displacements."
            elif 'gradient' in profile.get('algorithm_type', '').lower() or 'bfgs' in profile.get('algorithm_type', '').lower():
                profile['core_idea'] += "Uses gradient information to iteratively optimize point coordinates and minimize (d_max/d_min)^2."
            else:
                # Updated for point-distribution optimization.
                profile['core_idea'] += "Uses its implemented search strategy and optimization techniques to solve the MinimizeMaxMinDist point-distribution problem."
            issues.append("core_idea_improved")

        algo_type = profile.get('algorithm_type', '')
        if any(term in algo_type for term in ['basic algorithm', 'general-purpose algorithm', 'metaheuristic algorithm']):
            if 'population' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Evolutionary-algorithm variant"
            elif 'temperature' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Simulated-annealing variant"
            elif '2-opt' in profile.get('core_idea', '').lower() or '3-opt' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Local-search algorithm"
            elif 'bfgs' in profile.get('core_idea', '').lower() or 'gradient' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Gradient-based optimization algorithm"
            else:
                profile['algorithm_type'] = "Heuristic search algorithm"
            issues.append("algorithm_type_improved")

        if 'advantages' in profile:
            new_advantages = []
            for adv in profile['advantages']:
                if isinstance(adv, str) and any(term in adv for term in ['strong search capability', 'high efficiency', 'simple implementation']):
                    if 'genetic' in profile.get('algorithm_type', '').lower() or 'evolution' in profile.get('algorithm_type', '').lower():
                        # Updated for point-distribution optimization.
                        new_advantages.append("Strong global-search capability for exploring different point layouts")
                    elif 'local' in profile.get('algorithm_type', '').lower():
                        new_advantages.append("Effective local optimization that can quickly improve the current point layout")
                    elif 'gradient' in profile.get('algorithm_type', '').lower():
                        new_advantages.append("Fast convergence with precise local search")
                    else:
                        new_advantages.append("An effective search strategy that can improve point-distribution uniformity")
                else:
                    new_advantages.append(adv)
            profile['advantages'] = new_advantages

        if 'disadvantages' in profile:
            new_disadvantages = []
            for dis in profile['disadvantages']:
                if isinstance(dis, str) and any(term in dis for term in ['may require tuning', 'limited effectiveness']):
                    new_disadvantages.append("Parameters require careful tuning to achieve the best performance")
                    new_disadvantages.append("May become trapped in a local optimum; a restart strategy may be needed")
                else:
                    new_disadvantages.append(dis)
            profile['disadvantages'] = new_disadvantages

        profile['quality_improvements'] = issues
        return profile

    def _create_specific_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        """Create a type-specific fallback profile for MinimizeMaxMinDist (n=16, d=2)"""
        algo_lower = algorithm_name.lower()

        if any(x in algo_lower for x in ['genetic', 'ga', 'evolution', 'de']):
            algo_type = "Evolutionary-algorithm variant"
            core_idea = "Optimizes point positions by simulating natural selection and evolving a population through selection, crossover, and mutation to minimize (d_max/d_min)^2."
            advantages = ["Strong global-search capability", "Can be processed in parallel", "Suitable for high-dimensional search spaces"]
            disadvantages = ["Parameter-sensitive and may require tuning", "Convergence may be slow"]
            exploration_balance = "Crossover supports exploration, while selection and mutation balance exploitation."
        elif any(x in algo_lower for x in ['annealing', 'simulated annealing', 'sa']):
            algo_type = "Simulated-annealing variant"
            core_idea = "Simulates annealing: temperature controls acceptance of inferior solutions while point positions are adjusted to minimize (d_max/d_min)^2."
            advantages = ["Can escape local optima", "Uses intuitive, interpretable parameters"]
            disadvantages = ["Performance depends on the cooling schedule", "Can incur substantial computational cost"]
            exploration_balance = "Balances exploration at high temperatures and exploitation at low temperatures."
        elif any(x in algo_lower for x in ['bfgs', 'slsqp', 'gradient', 'scipy']):
            algo_type = "Gradient-based optimization algorithm"
            core_idea = "Uses objective-function gradients to update point coordinates iteratively and minimize (d_max/d_min)^2."
            advantages = ["Fast convergence", "Precise local search"]
            disadvantages = ["Depends on the initial points", "May become trapped in a local optimum"]
            exploration_balance = "Emphasizes local exploitation and should be combined with global search."
        elif any(x in algo_lower for x in ['2-opt', '3-opt', 'local', 'exchange']):
            algo_type = "Local-search algorithm"
            core_idea = "Searches the solution neighborhood and improves point positions through exchanges, displacements, and repulsion."
            advantages = ["Simple and efficient to implement", "Effective local optimization"]
            disadvantages = ["Can become trapped in local optima", "May require multiple restarts"]
            exploration_balance = "Uses neighborhood search for local exploitation, with limited global exploration."
        elif any(x in algo_lower for x in ['halton', 'sobol', 'fibonacci', 'spiral', 'sequence']):
            algo_type = "Low-discrepancy sequence initialization"
            core_idea = "Uses a low-discrepancy sequence to generate uniformly distributed initial points, followed by optimizer-based refinement."
            advantages = ["Uniform initial distribution", "Deterministic and reproducible"]
            disadvantages = ["Requires an optimizer", "Limited effectiveness when used alone"]
            exploration_balance = "Provides a good initial solution and relies on subsequent optimization."
        else:
            algo_type = "Heuristic search algorithm"
            core_idea = f"{algorithm_name} implements its search strategy to solve the MinimizeMaxMinDist point-distribution problem"
            advantages = ["Effective search strategy", "Can find a better layout"]
            disadvantages = ["Requires parameter tuning", "May not reach the global optimum"]
            exploration_balance = "Requires analysis of the specific implementation"

        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": algo_type,
            "core_idea": core_idea,
            "characteristics": [f"Point-distribution optimization based on {algo_type}", "Objective: minimize (d_max/d_min)^2"],
            "advantages": advantages,
            "disadvantages": disadvantages,
            "time_complexity": "O(iter * n²) - estimated from a typical implementation (n=16 points)",
            "space_complexity": "O(n²) - for storing the pairwise-distance matrix",
            "implementation_complexity": "Medium",
            "combination_potential": "Moderate - can serve as a hybrid-algorithm component",
            "exploration_exploitation_balance": exploration_balance,
            "parameter_sensitivity": "Moderate - some parameters require adjustment",
            "convergence_behavior": "Progressively converges to a locally or globally better layout",
            "suitable_problem_scales": "Suitable for point-distribution optimization with n=16 and d=2",
            "profile_quality": "specific_fallback",
            "note": "This is a concrete fallback profile; regenerate it with the LLM for a more detailed analysis."
        }

    def _create_essential_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        """Create a basic fallback profile for MinimizeMaxMinDist (n=16, d=2)"""
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Metaheuristic algorithm",
            "core_idea": "A point-distribution optimization algorithm based on the supplied implementation; objective: minimize (d_max/d_min)^2",
            "characteristics": ["Point-distribution optimization algorithm"],
            "advantages": ["Simple implementation"],
            "disadvantages": ["May require tuning"],
            "time_complexity": "Unknown",
            "space_complexity": "Unknown",
            "implementation_complexity": "Medium",
            "combination_potential": "Moderate",
            "suitable_problem_scales": "n=16, d=2"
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
            return self._create_essential_fallback_and_save(algorithm_name)

    def _create_essential_fallback_and_save(self, algorithm_name: str) -> bool:
        try:
            from algorithm_library.algorithm_library import AlgorithmLibrary
            library = AlgorithmLibrary(self.library_path)
            existing_profiles = library.load_algorithm_profile()

            fallback_profile = self._create_essential_fallback_profile(algorithm_name)

            existing_profiles[algorithm_name] = fallback_profile
            library.save_algorithm_profile(existing_profiles)

            logger.info(f"Saved the core profile for algorithm {algorithm_name}.")
            return True
        except Exception as e:
            logger.error(f"Failed to save the core profile for {algorithm_name}: {e}")
            return False

    def _create_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        """Create a fallback profile for MinimizeMaxMinDist (n=16, d=2)"""
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Metaheuristic algorithm",
            "core_idea": "A point-distribution optimization algorithm based on the supplied implementation; objective: minimize (d_max/d_min)^2",
            "characteristics": ["Point-distribution optimization algorithm"],
            "time_complexity": "Unknown",
            "space_complexity": "Unknown",
            "convergence_characteristics": "Unknown",
            "advantages": ["Simple implementation"],
            "disadvantages": ["May require tuning"],
            "combination_potential": "Moderate",
            "implementation_complexity": "Medium",
            "suitable_problem_scales": "n=16, d=2"
        }

    def _deep_clean_response(self, response: str) -> str:
        think_patterns = [
            r'Thought:.*?(?=\n|\{)',
            r'Analysis:.*?(?=\n|\{)',
            r'First,.*?(?=\n|\{)',
            r'Let me.*?(?=\n|\{)',
            r'Steps:.*?(?=\n|\{)',
            r'Approach:.*?(?=\n|\{)',
            r'Please note.*?(?=\n|\{)',
            r'Additionally.*?(?=\n|\{)'
        ]

        cleaned = response
        for pattern in think_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.DOTALL)

        cleaned = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', cleaned)

        cleaned = cleaned.replace('\r\n', '\n').replace('\r', '\n')

        cleaned = '\n'.join(line.rstrip() for line in cleaned.split('\n'))

        return cleaned.strip()

    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _create_fallback_profile_and_save(self, algorithm_name: str) -> bool:
        try:
            from algorithm_library.algorithm_library import AlgorithmLibrary
            library = AlgorithmLibrary(self.library_path)
            existing_profiles = library.load_algorithm_profile()

            fallback_profile = self._create_fallback_profile(algorithm_name)

            existing_profiles[algorithm_name] = fallback_profile
            library.save_algorithm_profile(existing_profiles)

            logger.info(f"Saved the basic profile for algorithm {algorithm_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to save the basic profile for {algorithm_name}: {e}")
            return False
