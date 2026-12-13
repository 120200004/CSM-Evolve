import ast
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class AlgorithmProfileGenerator:
    """Generate and persist compact algorithm profiles for the active library."""

    REQUIRED_PROFILE_FIELDS = [
        "algorithm_type",
        "core_idea",
        "characteristics",
        "advantages",
        "disadvantages",
        "time_complexity",
        "space_complexity",
        "implementation_complexity",
        "combination_potential",
        "exploration_exploitation_balance",
        "parameter_sensitivity",
        "convergence_behavior",
        "suitable_problem_scales",
    ]

    def __init__(self, profile_llm_client, library_path: str = "algorithm_library"):
        self.profile_llm_client = profile_llm_client
        self.library_path = library_path

    def initialize_algorithm_profiles(self) -> Dict[str, Any]:
        logger.info("Initializing algorithm profiles")

        from algorithm_library.algorithm_library import AlgorithmLibrary

        library = AlgorithmLibrary(self.library_path)
        algorithm_names = library.get_algorithm_names()
        logger.info("Profile candidates discovered | algorithms=%s", len(algorithm_names))
        if not algorithm_names:
            logger.warning("Algorithm library is empty; profile initialization cannot proceed")
            return {}

        existing_profiles = library.load_algorithm_profile()
        logger.info("Existing profiles loaded | count=%s", len(existing_profiles))

        algorithms_to_process = [
            name
            for name in algorithm_names
            if not self._is_profile_complete(existing_profiles.get(name))
        ]
        if not algorithms_to_process:
            logger.info("All algorithm profiles are complete")
            return existing_profiles

        logger.info("Generating missing profiles | count=%s", len(algorithms_to_process))
        updated_profiles = dict(existing_profiles)
        failed_algorithms: List[str] = []

        for algorithm_name in algorithms_to_process:
            logger.info("Generating profile | algorithm=%s", algorithm_name)
            try:
                code = library.get_algorithm_code(algorithm_name)
                if not code:
                    failed_algorithms.append(algorithm_name)
                    logger.warning("Algorithm code is unavailable | algorithm=%s", algorithm_name)
                    continue
                updated_profiles[algorithm_name] = self.generate_comprehensive_profile(algorithm_name, code)
                logger.info("Profile generated | algorithm=%s", algorithm_name)
            except Exception as exc:
                logger.error("Profile generation failed | algorithm=%s | error=%s", algorithm_name, exc)
                failed_algorithms.append(algorithm_name)

        if failed_algorithms:
            raise RuntimeError(f"Algorithm profile generation failed | algorithms={failed_algorithms}")

        library.save_algorithm_profile(updated_profiles)
        logger.info("Profile generation complete | generated=%s", len(algorithms_to_process))
        return updated_profiles

    def update_algorithm_profile(self, algorithm_name: str, code: str) -> bool:
        try:
            logger.info("Refreshing profile | algorithm=%s", algorithm_name)
            profile = self.generate_comprehensive_profile(algorithm_name, code)

            from algorithm_library.algorithm_library import AlgorithmLibrary

            library = AlgorithmLibrary(self.library_path)
            profiles = library.load_algorithm_profile()
            profiles[algorithm_name] = profile
            library.save_algorithm_profile(profiles)
            logger.info("Profile updated | algorithm=%s", algorithm_name)
            return True
        except Exception as exc:
            logger.error("Profile update failed | algorithm=%s | error=%s", algorithm_name, exc)
            return False

    def generate_comprehensive_profile(self, algorithm_name: str, code: str) -> Dict[str, Any]:
        basic_features = self._extract_essential_features(code)
        hyperparameters = self._extract_essential_hyperparameters(algorithm_name, code)
        llm_profile = self._generate_essential_llm_profile(
            algorithm_name,
            code,
            basic_features,
            hyperparameters,
        )

        missing_fields = [field for field in self.REQUIRED_PROFILE_FIELDS if not llm_profile.get(field)]
        if missing_fields:
            raise ValueError(
                f"Profile response missing fields | algorithm={algorithm_name} | fields={missing_fields}"
            )

        llm_profile["algorithm_name"] = algorithm_name
        llm_profile["hyperparameters"] = hyperparameters
        llm_profile["profile_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        llm_profile["profile_quality"] = "llm_generated"
        return llm_profile

    def _is_profile_complete(self, profile: Dict[str, Any]) -> bool:
        if not isinstance(profile, dict):
            return False
        if not profile.get("algorithm_name"):
            return False
        return all(profile.get(field) for field in self.REQUIRED_PROFILE_FIELDS)

    def _extract_essential_features(self, code: str) -> Dict[str, Any]:
        lines = code.splitlines()
        return {
            "code_complexity": len(lines),
            "function_count": len(re.findall(r"def\s+\w+", code)),
            "algorithm_family": self._detect_algorithm_family(code),
            "parameter_count": len(re.findall(r"def\s+\w+\(([^)]*)", code)),
            "comment_density": self._calculate_comment_density(lines),
        }

    def _calculate_comment_density(self, lines: List[str]) -> float:
        if not lines:
            return 0.0
        comment_lines = sum(1 for line in lines if line.strip().startswith("#"))
        return comment_lines / len(lines)

    def _extract_essential_hyperparameters(self, algorithm_name: str, code: str) -> List[Dict[str, Any]]:
        logger.info("Extracting essential hyperparameters | algorithm=%s", algorithm_name)
        parameters = self._extract_hyperparameters_enhanced(code)
        for parameter in parameters:
            parameter.setdefault("description", self._get_parameter_description(parameter["name"]))
        return parameters

    def _generate_essential_llm_profile(
        self,
        algorithm_name: str,
        code: str,
        basic_features: Dict[str, Any],
        hyperparameters: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        prompt = self._build_essential_llm_prompt(algorithm_name, code, basic_features, hyperparameters)
        response = self.profile_llm_client.generate_code(prompt, stream=False)
        if not response:
            raise ValueError(f"Empty profile response | algorithm={algorithm_name}")
        return self._parse_llm_response(response, algorithm_name)

    def _build_essential_llm_prompt(
        self,
        algorithm_name: str,
        code: str,
        basic_features: Dict[str, Any],
        hyperparameters: List[Dict[str, Any]],
    ) -> str:
        hyperparams_text = "\n".join(
            [
                f"- {item['name']}: value={item['value']}, type={item.get('type', 'unknown')}, "
                f"description={item.get('description', '')}, typical_range={item.get('typical_range', 'not specified')}, "
                f"impact={item.get('impact', '')}"
                for item in hyperparameters
            ]
        ) or "No obvious tunable hyperparameters detected."

        return f"""
You are a TSP algorithm analyst. Inspect the supplied implementation and report only concrete evidence from the code.

Algorithm name: {algorithm_name}

Static features:
{json.dumps(basic_features, ensure_ascii=False, indent=2)}

Detected hyperparameters:
{hyperparams_text}

Implementation:
```python
{code}
```

Return exactly one JSON object with these fields:
{{
  "algorithm_name": "{algorithm_name}",
  "algorithm_type": "Specific family and variant",
  "core_idea": "Concrete search mechanism and execution flow",
  "characteristics": ["Concrete implementation characteristic"],
  "advantages": ["Concrete technical advantage"],
  "disadvantages": ["Concrete technical limitation"],
  "time_complexity": "Complexity derived from the implementation",
  "space_complexity": "Space usage derived from the implementation",
  "implementation_complexity": "High, medium, or low with evidence",
  "combination_potential": "Compatible components and technical reason",
  "exploration_exploitation_balance": "How the implementation balances both behaviors",
  "parameter_sensitivity": "Parameters that affect behavior and how",
  "convergence_behavior": "Expected convergence behavior from the implementation",
  "suitable_problem_scales": "Problem-size guidance derived from complexity"
}}

Rules:
1. Output JSON only.
2. Use evidence from the code only.
3. Do not invent components that are not implemented.
4. Avoid vague statements such as high efficiency or strong robustness without code evidence.
"""

    def _parse_llm_response(self, response: str, algorithm_name: str) -> Dict[str, Any]:
        if not response or not response.strip():
            raise ValueError(f"Empty profile response | algorithm={algorithm_name}")

        cleaned_response = self._deep_clean_response(response)
        logger.info("Parsing profile response | algorithm=%s | chars=%s", algorithm_name, len(cleaned_response))

        candidate_json_strings: List[str] = []
        stripped = cleaned_response.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidate_json_strings.append(stripped)

        fence_patterns = [
            r"```json\s*(.+?)\s*```",
            r"```\s*(.+?)\s*```",
        ]
        for pattern in fence_patterns:
            for match in re.findall(pattern, cleaned_response, re.DOTALL):
                candidate_json_strings.append(match.strip())

        start_idx = cleaned_response.find("{")
        end_idx = cleaned_response.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            candidate_json_strings.append(cleaned_response[start_idx:end_idx + 1].strip())

        last_error = None
        seen = set()
        profile = None
        for json_str in candidate_json_strings:
            if not json_str or json_str in seen:
                continue
            seen.add(json_str)
            try:
                profile = json.loads(json_str)
                break
            except json.JSONDecodeError as exc:
                last_error = exc

        if profile is None:
            raise last_error or json.JSONDecodeError("No valid JSON object found", cleaned_response, 0)

        profile = self._ensure_llm_profile_completeness(profile, algorithm_name)
        if not self._validate_profile_quality(profile):
            raise ValueError(f"Profile quality validation failed | algorithm={algorithm_name}")
        return profile

    def _ensure_llm_profile_completeness(self, profile: Dict[str, Any], algorithm_name: str) -> Dict[str, Any]:
        missing_fields = [field for field in self.REQUIRED_PROFILE_FIELDS if not profile.get(field)]
        if missing_fields:
            raise ValueError(
                f"Profile response missing fields | algorithm={algorithm_name} | fields={missing_fields}"
            )

        for field in ("characteristics", "advantages", "disadvantages"):
            if not isinstance(profile.get(field), list):
                profile[field] = [profile[field]]
        return profile

    def _validate_profile_quality(self, profile: Dict[str, Any]) -> bool:
        vague_terms = [
            "basic algorithm",
            "general algorithm",
            "optimized algorithm",
            "high efficiency",
            "strong robustness",
            "easy implementation",
        ]

        if not profile:
            return False

        for field in [
            "algorithm_type",
            "core_idea",
            "characteristics",
            "advantages",
            "disadvantages",
            "time_complexity",
            "space_complexity",
            "implementation_complexity",
            "combination_potential",
            "exploration_exploitation_balance",
        ]:
            if not profile.get(field):
                logger.warning("Profile quality failed | missing_field=%s", field)
                return False

        core_idea = str(profile.get("core_idea", ""))
        algorithm_type = str(profile.get("algorithm_type", ""))
        exploration = str(profile.get("exploration_exploitation_balance", ""))
        characteristics = profile.get("characteristics", [])

        if len(core_idea) < 20 or any(term in core_idea.lower() for term in vague_terms):
            return False
        if any(term in algorithm_type.lower() for term in vague_terms):
            return False
        if not isinstance(characteristics, list) or len(characteristics) < 2:
            return False
        if len(exploration) < 20 or any(term in exploration.lower() for term in vague_terms):
            return False
        return True

    def _extract_hyperparameters_enhanced(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters: List[Dict[str, Any]] = []
        try:
            hyperparameters.extend(self._extract_hyperparameters(code))
            hyperparameters.extend(self._extract_hyperparameters_with_ast(code))
            hyperparameters.extend(self._extract_function_parameters(code))
        except Exception as exc:
            logger.error("Local hyperparameter extraction failed | error=%s", exc)
            hyperparameters = self._extract_hyperparameters(code)

        unique: List[Dict[str, Any]] = []
        seen = set()
        for item in hyperparameters:
            key = (item["name"], item["value"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique

    def _extract_hyperparameters(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters: List[Dict[str, Any]] = []
        param_patterns = {
            "population_size": {
                "patterns": [
                    r"population_size\s*=\s*(\d+)",
                    r"pop_size\s*=\s*(\d+)",
                    r"popsize\s*=\s*(\d+)",
                    r"self\.population_size\s*=\s*(\d+)",
                    r"self\.pop_size\s*=\s*(\d+)",
                    r"population\s*=\s*(\d+)",
                ],
                "impact": "Controls population diversity and computation cost",
                "type": "int",
            },
            "mutation_rate": {
                "patterns": [
                    r"mutation_rate\s*=\s*([\d.]+)",
                    r"mut_rate\s*=\s*([\d.]+)",
                    r"pm\s*=\s*([\d.]+)",
                    r"self\.mutation_rate\s*=\s*([\d.]+)",
                    r"self\.mut_rate\s*=\s*([\d.]+)",
                ],
                "impact": "Controls search diversity and convergence speed",
                "type": "float",
            },
            "crossover_rate": {
                "patterns": [
                    r"crossover_rate\s*=\s*([\d.]+)",
                    r"cross_rate\s*=\s*([\d.]+)",
                    r"pc\s*=\s*([\d.]+)",
                    r"self\.crossover_rate\s*=\s*([\d.]+)",
                    r"self\.cross_rate\s*=\s*([\d.]+)",
                ],
                "impact": "Controls information exchange and convergence speed",
                "type": "float",
            },
            "iterations": {
                "patterns": [
                    r"iterations\s*=\s*(\d+)",
                    r"max_iter\s*=\s*(\d+)",
                    r"max_iterations\s*=\s*(\d+)",
                    r"num_iterations\s*=\s*(\d+)",
                    r"self\.iterations\s*=\s*(\d+)",
                    r"self\.max_iter\s*=\s*(\d+)",
                ],
                "impact": "Controls solution refinement and runtime",
                "type": "int",
            },
            "temperature": {
                "patterns": [
                    r"temperature\s*=\s*([\d.]+)",
                    r"initial_temp\s*=\s*([\d.]+)",
                    r"temp\s*=\s*([\d.]+)",
                    r"self\.temperature\s*=\s*([\d.]+)",
                    r"self\.initial_temp\s*=\s*([\d.]+)",
                ],
                "impact": "Controls acceptance of worse moves in simulated annealing",
                "type": "float",
            },
            "cooling_rate": {
                "patterns": [
                    r"cooling_rate\s*=\s*([\d.]+)",
                    r"cooling\s*=\s*([\d.]+)",
                    r"alpha\s*=\s*([\d.]+)",
                    r"self\.cooling_rate\s*=\s*([\d.]+)",
                ],
                "impact": "Controls the simulated-annealing cooling speed",
                "type": "float",
            },
            "tabu_tenure": {
                "patterns": [
                    r"tabu_tenure\s*=\s*(\d+)",
                    r"tenure\s*=\s*(\d+)",
                    r"self\.tabu_tenure\s*=\s*(\d+)",
                ],
                "impact": "Controls tabu-memory length",
                "type": "int",
            },
            "neighborhood_size": {
                "patterns": [
                    r"neighborhood_size\s*=\s*(\d+)",
                    r"k\s*=\s*(\d+)",
                    r"self\.neighborhood_size\s*=\s*(\d+)",
                ],
                "impact": "Controls neighborhood-search breadth",
                "type": "int",
            },
        }

        found_params = set()
        for param_name, param_info in param_patterns.items():
            for pattern in param_info["patterns"]:
                matches = re.findall(pattern, code, re.IGNORECASE)
                for match in matches:
                    if param_name in found_params:
                        continue
                    hyperparameters.append(
                        {
                            "name": param_name,
                            "value": str(match),
                            "impact": param_info["impact"],
                            "type": param_info["type"],
                            "typical_range": self._get_typical_range(param_name),
                            "source": "regex_assignment",
                        }
                    )
                    found_params.add(param_name)
                    break
        return hyperparameters

    def _extract_hyperparameters_with_ast(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters: List[Dict[str, Any]] = []
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            logger.warning("AST parsing failed | error=%s", exc)
            return hyperparameters

        class HyperparameterVisitor(ast.NodeVisitor):
            def __init__(self, outer):
                self.outer = outer
                self.params: List[Dict[str, Any]] = []
                self.param_patterns = {
                    "population_size": ["population", "pop_size", "popsize"],
                    "mutation_rate": ["mutation_rate", "mut_rate", "pm"],
                    "crossover_rate": ["crossover_rate", "cross_rate", "pc"],
                    "iterations": ["iterations", "max_iter", "max_iterations"],
                    "temperature": ["temperature", "temp", "initial_temp"],
                    "cooling_rate": ["cooling_rate", "cooling", "alpha"],
                    "tabu_tenure": ["tabu_tenure", "tenure"],
                    "neighborhood_size": ["neighborhood_size", "k_size", "k"],
                }

            def visit_Assign(self, node):
                try:
                    if not node.targets or not isinstance(node.targets[0], ast.Name):
                        return
                    target_name = node.targets[0].id.lower()
                    canonical_name = None
                    for candidate, variants in self.param_patterns.items():
                        if any(variant in target_name for variant in variants):
                            canonical_name = candidate
                            break
                    if not canonical_name:
                        return
                    value = self._extract_value(node.value)
                    if value is None:
                        return
                    self.params.append(
                        {
                            "name": canonical_name,
                            "value": str(value),
                            "impact": self.outer._get_typical_impact(canonical_name),
                            "type": "int" if isinstance(value, int) else "float",
                            "typical_range": self.outer._get_typical_range(canonical_name),
                            "source": "ast_assignment",
                        }
                    )
                finally:
                    self.generic_visit(node)

            def _extract_value(self, node):
                if isinstance(node, ast.Num):
                    return node.n
                if isinstance(node, ast.Constant):
                    return node.value
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                    value = self._extract_value(node.operand)
                    if value is None:
                        return None
                    return -value if isinstance(node.op, ast.USub) else value
                if isinstance(node, ast.BinOp):
                    left = self._extract_value(node.left)
                    right = self._extract_value(node.right)
                    if left is None or right is None:
                        return None
                    if isinstance(node.op, ast.Mult):
                        return left * right
                    if isinstance(node.op, ast.Div):
                        return left / right
                    if isinstance(node.op, ast.Add):
                        return left + right
                    if isinstance(node.op, ast.Sub):
                        return left - right
                return None

        visitor = HyperparameterVisitor(self)
        visitor.visit(tree)
        hyperparameters.extend(visitor.params)
        return hyperparameters

    def _extract_function_parameters(self, code: str) -> List[Dict[str, Any]]:
        hyperparameters: List[Dict[str, Any]] = []
        function_patterns = [
            r"def\s+\w+\([^)]*?(\w+)\s*=\s*(\d+\.?\d*)[^)]*\)",
            r"def\s+\w+\([^)]*?(\w+)\s*=\s*(\d+)[^)]*\)",
        ]

        param_mapping = {
            "population_size": ["population", "pop_size", "popsize"],
            "mutation_rate": ["mutation_rate", "mut_rate", "pm"],
            "crossover_rate": ["crossover_rate", "cross_rate", "pc"],
            "iterations": ["iterations", "max_iter", "max_iterations"],
            "temperature": ["temperature", "temp", "initial_temp"],
            "cooling_rate": ["cooling_rate", "cooling", "alpha"],
            "tabu_tenure": ["tabu_tenure", "tenure"],
            "neighborhood_size": ["neighborhood_size", "k_size", "k"],
        }

        for pattern in function_patterns:
            for param_name, value in re.findall(pattern, code, re.IGNORECASE):
                canonical_name = None
                for candidate, variants in param_mapping.items():
                    if any(variant == param_name.lower() for variant in variants):
                        canonical_name = candidate
                        break
                if not canonical_name:
                    continue
                hyperparameters.append(
                    {
                        "name": canonical_name,
                        "value": value,
                        "impact": self._get_typical_impact(canonical_name),
                        "type": "int" if "." not in value else "float",
                        "typical_range": self._get_typical_range(canonical_name),
                        "source": "function_parameter",
                    }
                )
        return hyperparameters

    def _get_typical_impact(self, param_name: str) -> str:
        return {
            "population_size": "Controls population diversity and computation cost",
            "mutation_rate": "Controls search diversity and convergence speed",
            "crossover_rate": "Controls information exchange and convergence speed",
            "iterations": "Controls solution refinement and runtime",
            "temperature": "Controls acceptance of worse moves in simulated annealing",
            "cooling_rate": "Controls the simulated-annealing cooling speed",
            "tabu_tenure": "Controls tabu-memory length",
            "neighborhood_size": "Controls neighborhood-search breadth",
        }.get(param_name, "Affects algorithm behavior")

    def _get_typical_range(self, param_name: str) -> str:
        return {
            "population_size": "10-200",
            "mutation_rate": "0.01-0.2",
            "crossover_rate": "0.6-0.95",
            "iterations": "100-5000",
            "temperature": "100-10000",
            "cooling_rate": "0.85-0.99",
            "tabu_tenure": "5-50",
            "neighborhood_size": "2-50",
        }.get(param_name, "Adjust according to problem scale")

    def _get_parameter_description(self, param_name: str) -> str:
        return {
            "population_size": "Number of candidate tours in the population",
            "mutation_rate": "Probability that a candidate tour is mutated",
            "crossover_rate": "Probability that two candidate tours are recombined",
            "iterations": "Number of search iterations",
            "temperature": "Initial simulated-annealing temperature",
            "cooling_rate": "Simulated-annealing cooling rate",
            "tabu_tenure": "Tabu list length",
            "neighborhood_size": "Neighborhood sample size",
        }.get(param_name, "Tunable algorithm parameter")

    def _detect_algorithm_family(self, code: str) -> str:
        code_lower = code.lower()
        algorithm_patterns = {
            "genetic_algorithm": ["genetic", "crossover", "mutation", "population", "ga"],
            "simulated_annealing": ["simulated annealing", "temperature", "annealing", "sa"],
            "particle_swarm": ["particle", "swarm", "pso"],
            "ant_colony": ["ant", "colony", "pheromone", "aco"],
            "tabu_search": ["tabu", "taboo"],
            "local_search": ["2-opt", "3-opt", "local search", "neighborhood"],
            "variable_neighborhood_search": ["variable neighborhood", "vns"],
            "greedy_randomized_adaptive_search": ["grasp"],
            "hybrid": ["hybrid", "combine", "integrate"],
        }
        for family, keywords in algorithm_patterns.items():
            if any(keyword in code_lower for keyword in keywords):
                return family
        return "unknown"

    def _deep_clean_response(self, response: str) -> str:
        if not response:
            return ""
        cleaned = response.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", cleaned)
        cleaned = re.sub(
            r"^(Thinking|Analysis|First|Let me think|Reasoning|Note).*?(?=\n\{|\n```|\{)",
            "",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
        return cleaned.strip()
