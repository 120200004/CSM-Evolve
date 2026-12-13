import json
import logging
import os
import re
from datetime import datetime
from typing import List, Tuple, Dict, Optional, Any

import numpy as np

from algorithm_library.algorithm_library import AlgorithmLibrary
from core.llm_client import LLMClient

try:
    from numba import njit
except ImportError:  # pragma: no cover - runtime fallback for environments without numba
    njit = None

logger = logging.getLogger(__name__)

if njit is not None:
    @njit(cache=True)
    def _compute_total_distance_fast(path_array, dist_matrix):
        total = 0.0
        n = path_array.shape[0]
        for i in range(n):
            total += dist_matrix[path_array[i], path_array[(i + 1) % n]]
        return total
else:
    def _compute_total_distance_fast(path_array, dist_matrix):
        total = 0.0
        n = len(path_array)
        for i in range(n):
            total += dist_matrix[path_array[i]][path_array[(i + 1) % n]]
        return total


def tsplib_nint(value: float) -> int:
    """Internal helper."""
    return int(value + 0.5)


def parse_tsplib_file(file_path: str) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """Internal helper."""
    metadata: Dict[str, Any] = {}
    cities: List[Tuple[float, float]] = []
    reading_coords = False

    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if reading_coords:
                if line == "EOF":
                    break
                parts = line.split()
                if len(parts) >= 3:
                    cities.append((float(parts[1]), float(parts[2])))
                continue

            if line == "NODE_COORD_SECTION":
                reading_coords = True
                continue

            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip().upper()] = value.strip()
            else:
                parts = line.split(None, 1)
                if len(parts) == 2:
                    metadata[parts[0].strip().upper()] = parts[1].strip()

    metadata.setdefault("EDGE_WEIGHT_TYPE", "EUC_2D")
    metadata["DIMENSION"] = int(metadata.get("DIMENSION", len(cities)))
    return cities, metadata


def validate_path(path: List[int], n_cities: int) -> Tuple[bool, str, List[int]]:
    """Validate a TSP tour and return a repaired candidate when possible."""
    if not isinstance(path, list):
        try:
            path = list(path)
        except Exception:
            return False, f"Path must be list-like, got {type(path).__name__}", []

    if len(path) != n_cities:
        seen = set()
        unique_nodes = []
        for item in path:
            if item not in seen:
                seen.add(item)
                unique_nodes.append(item)
        missing = [index for index in range(n_cities) if index not in seen]
        repaired = (unique_nodes + missing)[:n_cities]
        return False, f"Path length mismatch: expected {n_cities}, got {len(path)}", repaired

    invalid_items = [
        item
        for item in path
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
    ]
    if invalid_items:
        return False, f"Path contains non-integer entries: {invalid_items}", []
    converted = [int(item) for item in path]

    invalid_indices = [node for node in converted if node < 0 or node >= n_cities]
    if invalid_indices:
        repaired = [node % n_cities for node in converted]
        return False, f"Path contains out-of-range city indices: {invalid_indices}", repaired

    duplicates = []
    seen = set()
    repaired = []
    for node in converted:
        if node in seen:
            duplicates.append(node)
            continue
        seen.add(node)
        repaired.append(node)
    if duplicates:
        missing = [index for index in range(n_cities) if index not in seen]
        repaired.extend(missing)
        return False, f"Path contains duplicate cities: {duplicates}", repaired

    return True, "Path is valid", converted


def compute_total_distance(path: List[int], dist_matrix: np.ndarray) -> float:
    """Compute the tour length using the shared TSPLIB rounding path metric."""
    try:
        path_array = np.asarray(path, dtype=np.int64)
        return float(_compute_total_distance_fast(path_array, dist_matrix))
    except Exception as exc:
        logger.warning("Distance computation failed | error=%s", exc)
        return float("inf")


def build_distance_matrix(cities, edge_weight_type: str = "EUC_2D"):
    """Build a TSPLIB-compliant Euclidean distance matrix."""
    edge_weight_type = (edge_weight_type or "EUC_2D").upper()
    if edge_weight_type != "EUC_2D":
        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE: {edge_weight_type}")

    coordinates = np.asarray(cities, dtype=np.float64)
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    dist_matrix = np.floor(np.sqrt(np.sum(delta * delta, axis=2)) + 0.5).astype(int)
    np.fill_diagonal(dist_matrix, 0)
    return dist_matrix


def build_solver_script(code: str) -> str:
    """Wrap generated solver code in a minimal executable harness."""
    return f"""
import json
import math
import os
import random
import sys
import traceback
import inspect

import numpy as np
exec(compile({code!r}, "<generated_solver>", "exec"), globals())

if __name__ == \"__main__\":
    try:
        seed = int(os.environ[\"CSM_EVAL_SEED\"])
        random.seed(seed)
        np.random.seed(seed)
        dist_matrix = np.load(\"tmp_dist.npy\")
        if not isinstance(dist_matrix, np.ndarray) or dist_matrix.ndim != 2:
            raise ValueError(\"Distance matrix must be a 2D numpy array\")
        if dist_matrix.shape[0] != dist_matrix.shape[1]:
            raise ValueError(\"Distance matrix must be square\")

        parameters = inspect.signature(solve_tsp).parameters
        result = solve_tsp(dist_matrix, iterations=1000) if "iterations" in parameters else solve_tsp(dist_matrix)
        path = result[0] if isinstance(result, tuple) else result
        if not isinstance(path, (list, np.ndarray)):
            raise TypeError(\"solve_tsp must return a list or numpy array\")
        if isinstance(path, np.ndarray):
            path = path.tolist()
        if any(isinstance(city, (bool, np.bool_)) or not isinstance(city, (int, np.integer)) for city in path):
            raise TypeError("solve_tsp must return integer city indices")
        print(json.dumps({{"tour": [int(city) for city in path]}}))
    except Exception as exc:
        print(f\"EXECUTION_ERROR: {{str(exc)}}\")
        print(f\"TRACEBACK: {{traceback.format_exc()}}\", file=sys.stderr)
        raise SystemExit(1)
"""


def create_profile_generation_client(config: Dict) -> LLMClient:
    """Create the profile client from the explicit experiment configuration."""
    required_fields = (
        "profile_llm_base_url",
        "profile_llm_model",
        "profile_llm_api_key",
        "profile_llm_max_tokens",
        "profile_llm_temperature",
        "profile_llm_top_p",
        "profile_llm_timeout",
    )
    missing = [field for field in required_fields if field not in config]
    if missing:
        raise ValueError(f"Profile LLM configuration is incomplete: {missing}")
    if not all(
        isinstance(config[field], str) and config[field].strip()
        for field in ("profile_llm_base_url", "profile_llm_model", "profile_llm_api_key")
    ):
        raise ValueError("Profile LLM endpoint, model, and API key must be non-empty strings")
    if not isinstance(config["profile_llm_max_tokens"], int) or config["profile_llm_max_tokens"] <= 0:
        raise ValueError("profile_llm_max_tokens must be a positive integer")
    profile_temperature = config["profile_llm_temperature"]
    profile_top_p = config["profile_llm_top_p"]
    profile_timeout = config["profile_llm_timeout"]
    if not isinstance(profile_temperature, (int, float)) or not 0 <= profile_temperature <= 2:
        raise ValueError("profile_llm_temperature must be between 0 and 2")
    if not isinstance(profile_top_p, (int, float)) or not 0 < profile_top_p <= 1:
        raise ValueError("profile_llm_top_p must be in (0, 1]")
    if not isinstance(profile_timeout, (int, float)) or profile_timeout <= 0:
        raise ValueError("profile_llm_timeout must be positive")

    client = LLMClient(
        base_url=config["profile_llm_base_url"],
        model=config["profile_llm_model"],
        api_key=config["profile_llm_api_key"],
        max_tokens=config["profile_llm_max_tokens"],
        temperature=config["profile_llm_temperature"],
        top_p=config["profile_llm_top_p"],
        stream=config.get('profile_llm_stream', False),
        timeout=config["profile_llm_timeout"],
        frequency_penalty=0.0,
        presence_penalty=0.0,
        top_k=-1,
        repetition_penalty=1.0,
        typical_p=1.0,
        do_sample=True,
        encoder_repetition_penalty=1.0,
        length_penalty=1.0,
        client_type="profile_generation",
        enable_thinking=None
    )
    log_config = config.get("llm_logging", {})
    client.log_enabled = log_config.get("enabled", True)
    client.log_dir = os.path.join(config.get("save_dir", "tsp_results"), log_config.get("log_dir", "llm_logs"))
    client.save_prompts = log_config.get("save_prompts", True)
    client.save_responses = log_config.get("save_responses", True)
    client.save_token_counts = log_config.get("save_token_counts", True)
    client.save_raw_json = log_config.get("save_raw_json", False)
    return client


def validate_phase_configs(config: Dict) -> bool:
    """Validate only the stage fields that are genuinely consumed by the current workflow."""
    if "phase_configs" not in config:
        logger.error("Missing phase_configs in config")
        return False

    phase_configs = config["phase_configs"]
    if not isinstance(phase_configs, dict):
        logger.error("phase_configs must be an object")
        return False
    required_phases = ["phase0_diagnosis", "phase1_strategy", "phase2_generation"]
    required_fields = [
        "llm_base_url",
        "llm_model",
        "llm_api_key",
        "llm_max_tokens",
        "llm_temperature",
        "llm_top_p",
        "llm_timeout",
    ]

    for phase in required_phases:
        if phase not in phase_configs:
            logger.error("Missing phase config: %s", phase)
            return False
        phase_config = phase_configs[phase]
        if not isinstance(phase_config, dict):
            logger.error("Phase config must be an object | phase=%s", phase)
            return False
        for field in required_fields:
            if field not in phase_config:
                logger.error("Phase config missing field | phase=%s | field=%s", phase, field)
                return False
        if not all(
            isinstance(phase_config[field], str) and phase_config[field].strip()
            for field in ("llm_base_url", "llm_model", "llm_api_key")
        ):
            logger.error("Phase config contains an empty endpoint, model, or API key | phase=%s", phase)
            return False
        if not isinstance(phase_config["llm_max_tokens"], int) or phase_config["llm_max_tokens"] <= 0:
            logger.error("Phase max_tokens must be a positive integer | phase=%s", phase)
            return False
        temperature = phase_config["llm_temperature"]
        top_p = phase_config["llm_top_p"]
        timeout = phase_config["llm_timeout"]
        if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            logger.error("Phase temperature is invalid | phase=%s", phase)
            return False
        if not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
            logger.error("Phase top_p is invalid | phase=%s", phase)
            return False
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            logger.error("Phase timeout must be positive | phase=%s", phase)
            return False
        logger.info("Phase config valid | phase=%s", phase)

    logger.info("Phase configuration validation passed")
    return True


def setup_logging(save_dir: str, log_level: str = "INFO", log_file: str = ""):
    """Set up English logging output for files and console."""
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    if log_file:
        log_file = os.path.abspath(log_file)
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"tsp_evolution_{timestamp}.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level))
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(getattr(logging, log_level))
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level))

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    class EnglishOnlyFilter(logging.Filter):
        """Keep runtime logs machine-readable; detailed prompts/responses have separate files."""

        def filter(self, record):
            message = record.getMessage()
            return all(ord(char) < 128 for char in message)

    english_filter = EnglishOnlyFilter()
    file_handler.addFilter(english_filter)
    console_handler.addFilter(english_filter)
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return log_file


def initialize_algorithm_library(profile_llm_client, dist_matrix, config):
    """Initialize the algorithm library with concise English logs."""
    local_logger = logging.getLogger(__name__)

    from algorithm_library.manager import AlgorithmLibraryManager
    from core.evaluator import TSPEvaluator

    library_path = config.get("algorithm_library_path", "algorithm_library")
    algorithm_library = AlgorithmLibrary(library_path=library_path)

    initial_algorithm_names = config.get("initial_algorithm_names")
    resume_from_existing_run = bool(config.get("_resume_from_existing_run"))
    if initial_algorithm_names and not resume_from_existing_run:
        available_names = set(algorithm_library._scan_algorithm_files())
        selected_names = [name for name in initial_algorithm_names if name in available_names]
        missing_names = [name for name in initial_algorithm_names if name not in available_names]
        if missing_names:
            raise FileNotFoundError(f"Initial algorithm files not found: {missing_names}")
        if not selected_names:
            raise ValueError("initial_algorithm_names did not match any available algorithms")
        algorithm_library._save_algorithm_names(selected_names)
        local_logger.info("Using explicit initial algorithm pool | algorithms=%s", selected_names)
    elif resume_from_existing_run:
        local_logger.info("Using existing run algorithm workspace for resume")

    evaluator = TSPEvaluator(
        dist_matrix,
        timeout_seconds=config.get("evaluation_timeout_seconds", 600),
        seeds=config["evaluation_seeds"],
    )
    library_manager = AlgorithmLibraryManager(
        algorithm_library,
        evaluator,
        profile_llm_client,
        config,
    )

    if resume_from_existing_run:
        local_logger.info("Existing run workspace loaded")
        return algorithm_library, library_manager

    expected_names = algorithm_library.get_algorithm_names()
    recorded_names = set(library_manager.performance_records)
    if recorded_names != set(expected_names):
        missing_records = sorted(set(expected_names) - recorded_names)
        raise RuntimeError(f"Algorithm performance initialization is incomplete: {missing_records}")
    valid_records = {
        name: score
        for name, score in library_manager.performance_records.items()
        if isinstance(score, (int, float)) and np.isfinite(score) and score > 0
    }
    if not valid_records:
        raise RuntimeError("Algorithm performance initialization has no valid solver records")
    local_logger.info("Performance records ready | valid_records=%s", len(valid_records))

    local_logger.info("Checking algorithm profiles")
    from algorithm_library.profile_generator import AlgorithmProfileGenerator

    profile_generator = AlgorithmProfileGenerator(profile_llm_client, library_path=library_path)
    profiles = profile_generator.initialize_algorithm_profiles()
    missing_profiles = sorted(set(expected_names) - set(profiles))
    if missing_profiles:
        raise RuntimeError(f"Algorithm profile initialization is incomplete: {missing_profiles}")
    library_manager.refresh_algorithm_profiles_cache()
    local_logger.info("Algorithm profiles ready | profiles=%s", len(profiles))

    local_logger.info("Checking algorithm-library integrity")
    integrity_status = library_manager.check_library_integrity()
    if not integrity_status["is_healthy"]:
        raise RuntimeError(f"Algorithm-library integrity check failed: {integrity_status['issues_found']}")
    local_logger.info("Algorithm-library integrity check passed")

    initial_status = library_manager.get_library_status()
    local_logger.info(
        "Algorithm library ready | algorithms=%s | valid=%s | best=%s | best_score=%.4f | profile_coverage=%.1f%%",
        initial_status["total_algorithms"],
        initial_status.get("valid_algorithms_count", initial_status["valid_performance_records"]),
        initial_status["best_algorithm"],
        initial_status["best_score"],
        initial_status["coverage_rate"] * 100.0,
    )

    return algorithm_library, library_manager


class ResponseParser:
    """Minimal JSON parser used by diagnosis and three-phase strategy prompts."""

    @staticmethod
    def clean_response(response: str) -> str:
        if not response:
            return ""

        cleaned = response.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', cleaned)
        cleaned = re.sub(r'^(Thinking|Analysis|First|Let me think).*?(?=\n\{|\n```|\{)', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
        return cleaned.strip()

    @staticmethod
    def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
        if not response:
            return None

        cleaned = ResponseParser.clean_response(response)
        candidates: List[str] = []

        fenced_matches = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.DOTALL)
        candidates.extend(fenced_matches)

        brace_pairs = ResponseParser._find_balanced_braces(cleaned)
        for start, end in brace_pairs:
            candidates.append(cleaned[start:end + 1])

        if cleaned.startswith('{') and cleaned.endswith('}'):
            candidates.append(cleaned)

        repaired = ResponseParser._extract_and_repair_json(cleaned)
        if repaired:
            candidates.append(repaired)

        seen = set()
        for candidate in candidates:
            if not candidate:
                continue
            repaired_candidate = ResponseParser._repair_specific_structure(candidate)
            repaired_array_quote = ResponseParser._repair_misplaced_array_quote(repaired_candidate)
            normalized_candidates = (
                candidate,
                ResponseParser._ensure_brace_balance(repaired_candidate),
                ResponseParser._ensure_brace_balance(repaired_array_quote),
            )
            for normalized_candidate in normalized_candidates:
                if normalized_candidate in seen:
                    continue
                seen.add(normalized_candidate)
                try:
                    parsed = json.loads(normalized_candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue

        return None

    @staticmethod
    def _extract_and_repair_json(text: str) -> str:
        if not text:
            return ""
        start = text.find('{')
        end = text.rfind('}')
        if start == -1 or end == -1 or end <= start:
            return ""
        return ResponseParser._repair_specific_structure(text[start:end + 1])

    @staticmethod
    def _repair_specific_structure(json_str: str) -> str:
        if not json_str:
            return ""
        fixed = json_str.replace("\ufeff", "")
        fixed = fixed.replace("\u201c", '"').replace("\u201d", '"')
        fixed = fixed.replace("\u2018", "'").replace("\u2019", "'")
        fixed = fixed.replace("\uff1a", ':').replace("\uff0c", ',').replace("\uff1b", ';')
        fixed = re.sub(r',\s*([}\]])', r'\1', fixed)
        return fixed.strip()

    @staticmethod
    def _repair_misplaced_array_quote(json_str: str) -> str:
        """Move a string-closing quote placed immediately after its array delimiter."""
        if not json_str:
            return ""

        repaired_lines: List[str] = []
        for line in json_str.splitlines(keepends=True):
            newline = line[len(line.rstrip("\r\n")):]
            content = line.rstrip("\r\n")
            trimmed = content.rstrip()

            colon_index = trimmed.find(':')
            value = trimmed[colon_index + 1:].lstrip() if colon_index >= 0 else ""
            if value.startswith('["'):
                if re.search(r'([}\]])"(\s*,?\s*)$', trimmed):
                    trimmed = re.sub(r'([}\]])"(\s*,?\s*)$', r'"\1\2', trimmed)
                    content = trimmed + content[len(content.rstrip()):]

            repaired_lines.append(content + newline)

        return "".join(repaired_lines)

    @staticmethod
    def extract_json_from_response_three_phase(response: str) -> Optional[Dict[str, Any]]:
        if not response:
            return None
        return ResponseParser.extract_json_from_response(response)

    @staticmethod
    def _ensure_brace_balance(text: str) -> str:
        open_count = text.count('{')
        close_count = text.count('}')
        if open_count > close_count:
            text += '}' * (open_count - close_count)
        elif close_count > open_count:
            text = '{' * (close_count - open_count) + text
        return text

    @staticmethod
    def _find_balanced_braces(text: str) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        stack: List[int] = []
        for index, char in enumerate(text):
            if char == '{':
                stack.append(index)
            elif char == '}' and stack:
                start = stack.pop()
                if not stack:
                    pairs.append((start, index))
        return pairs
