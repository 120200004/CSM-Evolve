import ast
import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class AlgorithmProfileGenerator:
    def __init__(self, profile_llm_client, library_path: str = "algorithm_library", task_description=None):
        self.profile_llm_client = profile_llm_client
        self.library_path = library_path
        self.task_description = task_description or "Circle packing; infer the task details only from the supplied algorithm code."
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
            for algo_name in algorithm_names:
                if algo_name in existing_profiles:
                    continue
                debug_path = os.path.join(self.debug_dir, f"{algo_name}_essential.json")
                if os.path.isfile(debug_path):
                    with open(debug_path, encoding="utf-8") as saved:
                        existing_profiles[algo_name] = json.load(saved)["essential_profile"]
            if existing_profiles:
                library.save_algorithm_profile(existing_profiles)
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
        """Generate an algorithm profile with information used by the evolution stages."""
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
            "combination_potential": llm_profile.get("combination_potential", "Moderate"),
            "exploration_exploitation_balance": llm_profile.get("exploration_exploitation_balance", "Analyze the specific implementation"),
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
    You are an expert in circle-packing algorithms. Task definition: {self.task_description} Analyze only the implementation supported by the supplied code; do not infer undocumented mechanisms.

    Analyze the algorithm using the following structure:

    1. Algorithm type: identify the optimization method, heuristic, or hybrid design. For optimization methods, name the optimizer and explain the constraint handling and stages present in the code.
    2. Search strategy: identify initialization functions, the optimization or adjustment steps, and how candidate solutions are accepted.
    3. Implementation details: explain overlap handling, boundary handling, and the stopping conditions visible in the code.
    4. Performance characteristics: derive time complexity from the implemented loops and describe convergence behavior only when supported by the implementation.
    5. Advantages and limitations: state concrete technical properties supported by the code. Do not claim that the method is fast, accurate, or robust without evidence in the implementation.

    [Key code sections]
    {code_preview}

    [Hyperparameters]
    {hyperparams_str}

    [Output requirements]
    Return valid JSON using exactly the following keys. Fill each field with concrete details supported by the code:

    {{
        "algorithm_name": "{algorithm_name}",
        "algorithm_type": "Specific method type supported by the implementation",
        "core_idea": "Describe the implemented search procedure and objective",
        "characteristics": [
            "Concrete implementation characteristic 1",
            "Concrete implementation characteristic 2",
            "Concrete implementation characteristic 3"
        ],
        "advantages": [
            "Concrete advantage supported by the implementation",
            "Another concrete advantage supported by the implementation"
        ],
        "disadvantages": [
            "Concrete limitation supported by the implementation",
            "Another concrete limitation supported by the implementation"
        ],
        "time_complexity": "Complexity derived from the implemented operations",
        "space_complexity": "Space complexity derived from the stored data",
        "implementation_complexity": "high, medium, or low, with a code-based rationale",
        "combination_potential": "high, medium, or low, with a code-based rationale",
        "exploration_exploitation_balance": "Describe only what can be inferred from the implementation",
        "parameter_sensitivity": "Describe only what can be inferred from the implementation",
        "convergence_behavior": "Describe only what can be inferred from the implementation",
        "suitable_problem_scales": "State the configured task scale or explain the limitation"
    }}

    Avoid vague or unsupported adjectives such as "powerful," "efficient," "simple," "robust," or "high-performing." If a property cannot be determined from the code, state that it cannot be determined; do not guess.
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
            logger.info(f"LLM extracted {len(hyperparameters)} hyperparameters")
            return hyperparameters

        except Exception as e:
            logger.error(f"LLM hyperparameter extraction failed for {algorithm_name}: {e}")
            return []

    def _build_hyperparameter_extraction_prompt(self, algorithm_name: str, code: str) -> str:
        return f"""
Analyze the following algorithm for {self.task_description} and identify its adjustable hyperparameters.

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
- typical_range: the typical range of values for the parameter
- impact: the parameter's effect on algorithm performance

[Return format]
{{
  "hyperparameters": [
    {{
      "name": "example_float_parameter",
      "value": "<value read from the code>",
      "type": "float",
      "description": "<role supported by the code>",
      "typical_range": "<range supported by the code, or unknown>",
      "impact": "<effect supported by the code, or unknown>"
    }},
    {{
      "name": "example_integer_parameter",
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
4. If a parameter has no explicit default value, mark it as "not specified" rather than inferring a value.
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
            'population_size': {
                'patterns': [
                    r'population_size\s*=\s*(\d+)',
                    r'pop_size\s*=\s*(\d+)',
                    r'popsize\s*=\s*(\d+)',
                    r'self\.population_size\s*=\s*(\d+)',
                    r'self\.pop_size\s*=\s*(\d+)',
                    r'population\s*=\s*(\d+)'
                ],
                'impact': 'Affects global-search capability and computational cost',
                'type': 'int'
            },
            'mutation_rate': {
                'patterns': [
                    r'mutation_rate\s*=\s*([\d.]+)',
                    r'mut_rate\s*=\s*([\d.]+)',
                    r'pm\s*=\s*([\d.]+)',
                    r'self\.mutation_rate\s*=\s*([\d.]+)',
                    r'self\.mut_rate\s*=\s*([\d.]+)'
                ],
                'impact': 'Affects algorithm diversity and convergence speed',
                'type': 'float'
            },
            'crossover_rate': {
                'patterns': [
                    r'crossover_rate\s*=\s*([\d.]+)',
                    r'cross_rate\s*=\s*([\d.]+)',
                    r'pc\s*=\s*([\d.]+)',
                    r'self\.crossover_rate\s*=\s*([\d.]+)',
                    r'self\.cross_rate\s*=\s*([\d.]+)'
                ],
                'impact': 'Affects information exchange and convergence speed',
                'type': 'float'
            },
            'iterations': {
                'patterns': [
                    r'iterations\s*=\s*(\d+)',
                    r'max_iter\s*=\s*(\d+)',
                    r'max_iterations\s*=\s*(\d+)',
                    r'num_iterations\s*=\s*(\d+)',
                    r'self\.iterations\s*=\s*(\d+)',
                    r'self\.max_iter\s*=\s*(\d+)'
                ],
                'impact': 'Affects solution accuracy and computation time',
                'type': 'int'
            },
            'temperature': {
                'patterns': [
                    r'temperature\s*=\s*([\d.]+)',
                    r'initial_temp\s*=\s*([\d.]+)',
                    r'temp\s*=\s*([\d.]+)',
                    r'self\.temperature\s*=\s*([\d.]+)',
                    r'self\.initial_temp\s*=\s*([\d.]+)'
                ],
                'impact': 'Affects the simulated-annealing acceptance probability',
                'type': 'float'
            },
            'cooling_rate': {
                'patterns': [
                    r'cooling_rate\s*=\s*([\d.]+)',
                    r'cooling\s*=\s*([\d.]+)',
                    r'alpha\s*=\s*([\d.]+)',
                    r'self\.cooling_rate\s*=\s*([\d.]+)'
                ],
                'impact': 'Affects the simulated-annealing cooling rate',
                'type': 'float'
            },
            'tabu_tenure': {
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
                'impact': 'Affects the repulsion strength between circles',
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
                        logger.debug(f"Failed to process AST assignment node: {e}")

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
        descriptions = {
            'population_size': 'Number of individuals in the population; each encodes circle positions and radii',
            'mutation_rate': 'Probability that an individual undergoes mutation',
            'crossover_rate': 'Probability that individuals undergo crossover',
            'iterations': 'Number of algorithm iterations',
            'repulsion_coefficient': 'Strength of repulsion between circles',
            'grid_size': 'Number of cells in the spatial grid',
            'temperature': 'Initial temperature for simulated annealing',
            'cooling_rate': 'Cooling rate for simulated annealing',
            'tabu_tenure': 'Length of the tabu list',
            'neighborhood_size': 'Size of the neighborhood used for local search'
        }
        return descriptions.get(param_name, 'Algorithm hyperparameter')

    def _get_typical_impact(self, param_name: str) -> str:
        impacts = {
            'population_size': 'Affects global-search capability and computational cost',
            'mutation_rate': 'Affects algorithm diversity and convergence speed',
            'crossover_rate': 'Affects information exchange and convergence speed',
            'iteration': 'Affects solution accuracy and computation time',
            'temperature': 'Affects the simulated-annealing acceptance probability',
            'cooling_rate': 'Affects the simulated-annealing cooling rate',
            'tabu': 'Affects the memory length of tabu search',
            'neighborhood_size': 'Affects the neighborhood-search range',
            'repulsion_coefficient': 'Affects the repulsion strength between circles',
            'grid_size': 'Affects the granularity of the spatial grid'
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
        logger.info(f"Parsing the LLM response for {algorithm_name} ({len(cleaned_response)} characters)")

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
        if not profile:
            return False

        required_fields = [
            'algorithm_type', 'core_idea', 'characteristics', 'advantages', 'disadvantages',
            'time_complexity', 'space_complexity', 'implementation_complexity',
            'combination_potential', 'exploration_exploitation_balance'
        ]

        for field in required_fields:
            if field not in profile or not profile[field]:
                logger.warning(f"The profile is missing the required field: {field}")
                return False

        vague_terms = [
            'basic algorithm', 'general-purpose algorithm', 'optimization algorithm', 'Metaheuristic algorithm',
            'strong search capability', 'high efficiency', 'simple implementation', 'good performance',
            'basic circle-packing algorithm', 'may require tuning'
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
        issues = []

        core_idea = profile.get('core_idea', '')
        if len(core_idea) < 60 or any(term in core_idea for term in ['basic algorithm', 'general-purpose algorithm']):
            profile['core_idea'] = f"Implementation strategy used by {algorithm_name}: "
            if '\u9057\u4f20' in profile.get('algorithm_type', ''):
                profile['core_idea'] += "optimizes circle positions through population evolution, selection, crossover, and mutation"
            elif '\u9000\u706b' in profile.get('algorithm_type', ''):
                profile['core_idea'] += "adjusts circle positions using temperature-controlled acceptance of inferior solutions"
            elif '\u5c40\u90e8\u641c\u7d22' in profile.get('algorithm_type', ''):
                profile['core_idea'] += "improves circle positions through neighborhood search and position updates"
            else:
                profile['core_idea'] += "solves circle packing with the search and optimization steps in the supplied implementation"
            issues.append("core_idea_improved")

        algo_type = profile.get('algorithm_type', '')
        if any(term in algo_type for term in ['basic algorithm', 'general-purpose algorithm', 'metaheuristic algorithm']):
            if 'population' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Genetic-algorithm variant"
            elif 'temperature' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Simulated-annealing variant"
            elif '2-opt' in profile.get('core_idea', '').lower() or '3-opt' in profile.get('core_idea', '').lower():
                profile['algorithm_type'] = "Local-search algorithm"
            else:
                profile['algorithm_type'] = "Heuristic search algorithm"
            issues.append("algorithm_type_improved")

        if 'advantages' in profile:
            new_advantages = []
            for adv in profile['advantages']:
                if isinstance(adv, str) and any(term in adv for term in ['strong search capability', 'high efficiency', 'simple implementation']):
                    if '\u9057\u4f20' in profile.get('algorithm_type', ''):
                        new_advantages.append("Supports broad exploration of alternative circle layouts")
                    elif '\u5c40\u90e8' in profile.get('algorithm_type', ''):
                        new_advantages.append("Can improve the current layout through local search")
                    else:
                        new_advantages.append("Uses the search strategy implemented in the supplied code")
                else:
                    new_advantages.append(adv)
            profile['advantages'] = new_advantages

        if 'disadvantages' in profile:
            new_disadvantages = []
            for dis in profile['disadvantages']:
                if isinstance(dis, str) and any(term in dis for term in ['may require tuning', 'limited effectiveness']):
                    new_disadvantages.append("Parameters require careful tuning to achieve the best performance")
                    new_disadvantages.append("May become trapped in a local optimum; restart behavior depends on the implementation")
                else:
                    new_disadvantages.append(dis)
            profile['disadvantages'] = new_disadvantages

        profile['quality_improvements'] = issues
        return profile

    def _create_specific_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        algo_lower = algorithm_name.lower()

        if any(x in algo_lower for x in ['genetic', 'ga', '\u8fdb\u5316']):
            algo_type = "Genetic-algorithm variant"
            core_idea = "Optimizes circle positions through population evolution using selection, crossover, and mutation."
            advantages = ["Strong global-search capability", "Can be processed in parallel"]
            disadvantages = ["Parameter-sensitive and may require tuning", "Convergence may be slow"]
            exploration_balance = "Crossover supports exploration, while selection and mutation shape the search around retained candidates."
        elif any(x in algo_lower for x in ['annealing', 'simulated annealing', 'sa']):
            algo_type = "Simulated-annealing variant"
            core_idea = "Adjusts circle positions using temperature-controlled acceptance of inferior solutions."
            advantages = ["Can accept inferior moves and thereby leave some local optima", "Temperature has a direct role in the acceptance rule"]
            disadvantages = ["Performance depends on the cooling schedule", "Repeated evaluation may be computationally costly"]
            exploration_balance = "Higher temperatures permit broader moves, while lower temperatures reduce acceptance of inferior solutions."
        elif any(x in algo_lower for x in ['2-opt', '3-opt', 'local', '\u5c40\u90e8', '\u4ea4\u6362']):
            algo_type = "Local-search algorithm"
            core_idea = "Searches the neighborhood of the current solution and updates circle positions using the moves implemented in the code."
            advantages = ["Uses direct local moves", "Can refine an existing layout"]
            disadvantages = ["May become trapped in a local optimum", "May require restarts for broader exploration"]
            exploration_balance = "Emphasizes local refinement; global exploration depends on the initialization and restart strategy."
        else:
            algo_type = "Heuristic search algorithm"
            core_idea = f"{algorithm_name} applies the search and optimization steps implemented in the supplied code to the circle-packing task."
            advantages = ["The search steps are defined by the supplied implementation", "Can produce candidate circle layouts"]
            disadvantages = ["Requires parameter tuning", "May not reach the global optimum"]
            exploration_balance = "Requires analysis of the specific implementation"

        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": algo_type,
            "core_idea": core_idea,
            "characteristics": [f"Circle-packing method classified as {algo_type}", "Search steps are described from the implementation"],
            "advantages": advantages,
            "disadvantages": disadvantages,
            "time_complexity": "Unknown; derive from the supplied implementation",
            "space_complexity": "Unknown; derive from the supplied implementation",
            "implementation_complexity": "Medium",
            "combination_potential": "Moderate - can serve as a hybrid-algorithm component",
            "exploration_exploitation_balance": exploration_balance,
            "parameter_sensitivity": "Moderate - some parameters require adjustment",
            "convergence_behavior": "Depends on the update and stopping rules in the implementation",
            "suitable_problem_scales": "Determine from the implementation and evaluation setting",
            "profile_quality": "specific_fallback",
            "note": "Fallback profile; inspect the implementation for a code-specific description"
        }

    def _create_essential_fallback_profile(self, algorithm_name: str) -> Dict[str, Any]:
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Metaheuristic algorithm",
            "core_idea": "Circle-packing algorithm described from the supplied implementation.",
            "characteristics": ["Produces candidate circle-packing layouts"],
            "advantages": ["Simple implementation"],
            "disadvantages": ["May require tuning"],
            "time_complexity": "Unknown",
            "space_complexity": "Unknown",
            "implementation_complexity": "Medium",
            "combination_potential": "Moderate"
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
        return {
            "algorithm_name": algorithm_name,
            "algorithm_type": "Metaheuristic algorithm",
            "core_idea": "Circle-packing algorithm described from the supplied implementation.",
            "characteristics": ["Produces candidate circle-packing layouts"],
            "time_complexity": "Unknown",
            "space_complexity": "Unknown",
            "convergence_characteristics": "Unknown",
            "advantages": ["Simple implementation"],
            "disadvantages": ["May require tuning"],
            "combination_potential": "Moderate",
            "implementation_complexity": "Medium"
        }

    def _deep_clean_response(self, response: str) -> str:
        think_patterns = [
            r'\u601d\u8003[:：].*?(?=\n|\{)',
            r'\u5206\u6790[:：].*?(?=\n|\{)',
            r'\u9996\u5148[，,].*?(?=\n|\{)',
            r'\u8ba9\u6211.*?(?=\n|\{)',
            r'\u6b65\u9aa4[:：].*?(?=\n|\{)',
            r'\u601d\u8def[:：].*?(?=\n|\{)',
            r'\u8bf7\u6ce8\u610f.*?(?=\n|\{)',
            r'\u53e6\u5916.*?(?=\n|\{)'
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

            logger.info(f"Saved the baseline profile for algorithm {algorithm_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to save the basic profile for {algorithm_name}: {e}")
            return False
