# hexagon_utils.py - Utilities for the hexagonal-packing task
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import List, Dict, Optional, Any

from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


# ---------- Logging setup ----------
def setup_logging(save_dir: str, log_level: str = "INFO") -> str:
    """Configure the logging system."""
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"hexagon_evolution_{timestamp}.log")

    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level))
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(getattr(logging, log_level))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level))

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return log_file


# ---------- Three-phase configuration ----------
def get_default_phase_configs() -> Dict:
    """Get the default three-phase configuration."""
    return {
        "phase0_diagnosis": {
            "llm_base_url": "",
            "llm_model": "",
            "llm_api_key": "",
            "llm_max_tokens": 8192,
            "llm_temperature": 0.15,
            "llm_top_p": 0.8,
            "llm_stream": False,
            "llm_timeout": 120,
            "llm_frequency_penalty": 0.4,
            "llm_presence_penalty": 0.2,
            "llm_top_k": -1,
            "llm_repetition_penalty": 1.1,
            "llm_typical_p": 1.0,
            "llm_do_sample": True,
            "llm_encoder_repetition_penalty": 1.0,
            "llm_length_penalty": 1.0
        },
        "phase1_selection": {
            "llm_base_url": "",
            "llm_model": "",
            "llm_api_key": "",
            "llm_max_tokens": 6144,
            "llm_temperature": 0.25,
            "llm_top_p": 0.85,
            "llm_stream": False,
            "llm_timeout": 90,
            "llm_frequency_penalty": 0.3,
            "llm_presence_penalty": 0.1,
            "llm_top_k": -1,
            "llm_repetition_penalty": 1.1,
            "llm_typical_p": 1.0,
            "llm_do_sample": True,
            "llm_encoder_repetition_penalty": 1.0,
            "llm_length_penalty": 1.0
        },
        "phase2_generation": {
            "llm_base_url": "",
            "llm_model": "",
            "llm_api_key": "",
            "llm_max_tokens": 12288,
            "llm_temperature": 0.35,
            "llm_top_p": 0.9,
            "llm_stream": False,
            "llm_timeout": 180,
            "llm_frequency_penalty": 0.2,
            "llm_presence_penalty": 0.05,
            "llm_top_k": -1,
            "llm_repetition_penalty": 1.1,
            "llm_typical_p": 1.0,
            "llm_do_sample": True,
            "llm_encoder_repetition_penalty": 1.0,
            "llm_length_penalty": 1.0
        }
    }


def validate_phase_configs(config: Dict) -> bool:
    """Validate that the three-phase configuration is complete."""
    if "phase_configs" not in config:
        logger.error("The configuration is missing the phase_configs field.")
        return False
    phase_configs = config["phase_configs"]
    required_phases = ["phase0_diagnosis", "phase1_selection", "phase2_generation"]
    required_fields = [
        "llm_base_url", "llm_model", "llm_api_key", "llm_max_tokens",
        "llm_temperature", "llm_top_p", "llm_timeout"
    ]
    for phase in required_phases:
        if phase not in phase_configs:
            logger.error(f"Missing phase configuration: {phase}")
            return False
        phase_config = phase_configs[phase]
        for field in required_fields:
            if field not in phase_config:
                logger.error(f"Phase {phase} is missing field: {field}")
                return False
    logger.info("Three-phase configuration validated.")
    return True


def setup_phase_configs_if_missing(config: Dict) -> Dict:
    """Add default three-phase settings when they are missing from the configuration."""
    if "phase_configs" not in config:
        logger.warning("Adding default three-phase settings.")
        config["phase_configs"] = get_default_phase_configs()
    elif not validate_phase_configs(config):
        logger.warning("The three-phase configuration is incomplete; replacing it with the defaults.")
        config["phase_configs"] = get_default_phase_configs()
    return config


# ---------- LLM client creation ----------
def create_code_generation_client(config: Dict) -> LLMClient:
    """Create the code-generation client for Phase 2."""
    phase_configs = config.get("phase_configs", {})
    phase_config = phase_configs.get("phase2_generation", {})
    return LLMClient(
        base_url=phase_config.get("llm_base_url", config.get("llm_base_url", "")),
        model=phase_config.get("llm_model", config.get("llm_model", "")),
        api_key=phase_config.get("llm_api_key", config.get("llm_api_key", "")),
        max_tokens=phase_config.get("llm_max_tokens", 8192),
        temperature=phase_config.get("llm_temperature", 0.3),
        top_p=phase_config.get("llm_top_p", 0.9),
        stream=phase_config.get("llm_stream", False),
        timeout=phase_config.get("llm_timeout", 120),
        frequency_penalty=phase_config.get("llm_frequency_penalty", 0.0),
        presence_penalty=phase_config.get("llm_presence_penalty", 0.0),
        top_k=phase_config.get("llm_top_k", -1),
        repetition_penalty=phase_config.get("llm_repetition_penalty", 1.0),
        typical_p=phase_config.get("llm_typical_p", 1.0),
        do_sample=phase_config.get("llm_do_sample", True),
        encoder_repetition_penalty=phase_config.get("llm_encoder_repetition_penalty", 1.0),
        length_penalty=phase_config.get("llm_length_penalty", 1.0),
        client_type="code_generation",
        enable_thinking=phase_config.get("llm_enable_thinking", None)
    )


def create_profile_generation_client(config: Dict) -> LLMClient:
    """Create the profile-generation client."""
    return LLMClient(
        base_url=config.get("profile_llm_base_url", ""),
        model=config.get("profile_llm_model", ""),
        api_key=config.get("profile_llm_api_key", ""),
        max_tokens=config.get("profile_llm_max_tokens", 4096),
        temperature=config.get("profile_llm_temperature", 0.1),
        top_p=config.get("profile_llm_top_p", 0.9),
        stream=config.get("profile_llm_stream", False),
        timeout=config.get("profile_llm_timeout", 60),
        frequency_penalty=config.get("profile_llm_frequency_penalty", 0.0),
        presence_penalty=config.get("profile_llm_presence_penalty", 0.0),
        top_k=config.get("profile_llm_top_k", -1),
        repetition_penalty=config.get("profile_llm_repetition_penalty", 1.0),
        typical_p=config.get("profile_llm_typical_p", 1.0),
        do_sample=config.get("profile_llm_do_sample", True),
        encoder_repetition_penalty=config.get("profile_llm_encoder_repetition_penalty", 1.0),
        length_penalty=config.get("profile_llm_length_penalty", 1.0),
        client_type="profile_generation",
        enable_thinking=config.get("llm_enable_thinking", None)
    )


# ---------- Algorithm-library initialization ----------
def initialize_algorithm_library(code_llm_client, profile_llm_client,
                                 num_units, config):
    """
    Initialize the algorithm library and its manager.
    Use the updated evaluator (evaluate_program) for implicit evaluation.
    """
    from algorithm_library.algorithm_library import AlgorithmLibrary
    from algorithm_library.manager import AlgorithmLibraryManager

    algorithm_library = AlgorithmLibrary(library_path=config.get("library_path", "algorithm_library") if config else "algorithm_library")
    library_manager = AlgorithmLibraryManager(
        algorithm_library,
        code_llm_client,
        profile_llm_client,
        config
    )

    max_wait_time = 30 if algorithm_library.get_algorithm_names() else 0
    if max_wait_time == 0:
        logger.info("The run starts with an empty algorithm library.")
    wait_interval = 2
    waited_time = 0
    while waited_time < max_wait_time:
        # Valid side lengths are expected to lie between 0 and 10.
        valid_records = {k: v for k, v in library_manager.performance_records.items()
                         if v != float('inf') and 0 < v < 10}
        if len(valid_records) > 0:
            logger.info(f"Performance records initialized; valid records: {len(valid_records)}")
            break
        logger.info(f"Waiting for performance-record initialization... ({waited_time}/{max_wait_time}s)")
        time.sleep(wait_interval)
        waited_time += wait_interval

    from algorithm_library.profile_generator import AlgorithmProfileGenerator
    profile_generator = AlgorithmProfileGenerator(
        profile_llm_client,
        library_path=algorithm_library.library_path,
        task_description=(
            f"Place {num_units} regular unit hexagons inside a larger regular hexagon and "
            "minimize the outer hexagon's side length, subject to non-overlap and containment constraints."
        ),
    )
    profile_generator.initialize_algorithm_profiles()

    library_manager.check_library_integrity()
    logger.info(f"Algorithm library initialized for regular-hexagon packing; number of unit hexagons: {num_units}")
    return algorithm_library, library_manager

# ---------- Response parser ----------
class ResponseParser:
    """Unified parser for LLM responses."""

    @staticmethod
    def clean_response(response: str) -> str:
        """Remove reasoning text from the response while preserving the JSON body."""
        if not response:
            return ""
        # Remove common reasoning markers.
        think_patterns = [
            r'Reasoning:.*?(?=\n\n|\n\{)',
            r'Analysis:.*?(?=\n\n|\n\{)',
            r'First, .*?(?=\n\n|\n\{)',
            r'Let me.*?(?=\n\n|\n\{)',
            r'Steps:.*?(?=\n\n|\n\{)',
            r'Approach:.*?(?=\n\n|\n\{)',
            r'Thinking:.*?(?=\n\n|\n\{)',
            r'Analysis:.*?(?=\n\n|\n\{)',
            r'First,.*?(?=\n\n|\n\{)',
            r'Let me.*?(?=\n\n|\n\{)',
        ]
        cleaned = response
        for pattern in think_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.DOTALL)
        # Remove possible code-fence markers.
        cleaned = re.sub(r'```json\s*', '', cleaned)
        cleaned = re.sub(r'```\s*$', '', cleaned)
        # Trim leading and trailing whitespace.
        cleaned = cleaned.strip()
        return cleaned

    @staticmethod
    def extract_json_from_response(response: str) -> Optional[Dict[str, Any]]:
        """Extract JSON data from the response with additional robustness."""
        try:
            if not response:
                return None
            cleaned = ResponseParser.clean_response(response)
            # Try parsing directly if the cleaned response is pure JSON.
            if cleaned.startswith('{') and cleaned.endswith('}'):
                try:
                    return json.loads(cleaned)
                except:
                    pass
            # Try to find JSON wrapped in a code block.
            json_patterns = [
                r'```(?:json)?\s*(\{.*?\})\s*```',
                r'```\s*(\{.*?\})\s*```',
                r'(\{.*\})',  # Most permissive match.
            ]
            for pattern in json_patterns:
                matches = re.findall(pattern, cleaned, re.DOTALL)
                for match in matches:
                    try:
                        return json.loads(match)
                    except:
                        continue
            # If earlier attempts fail, match from the first { to the last }.
            start = cleaned.find('{')
            end = cleaned.rfind('}')
            if start != -1 and end != -1 and end > start:
                json_str = cleaned[start:end + 1]
                try:
                    return json.loads(json_str)
                except:
                    pass
            return None
        except Exception as e:
            logger.error(f"JSON parsing error: {e}")
            return None

    @staticmethod
    def extract_json_from_response_three_phase(response: str) -> Optional[Dict]:
        """JSON extraction for the three-phase workflow."""
        return ResponseParser.extract_json_from_response(response)

    def extract_angles_from_code(code: str) -> List[float]:
        """Extract angle values from the code, if present."""
        import re
        pattern = r'angles\s*=\s*np\.array\(\[(.*?)\]\)'
        match = re.search(pattern, code)
        if match:
            angles_str = match.group(1)
            return [float(a.strip()) for a in angles_str.split(',')]
        return []

    def set_angles_in_code(code: str, angles: List[float]) -> str:
        """Write an angle list into the code for debugging."""
        import re
        pattern = r'(angles\s*=\s*np\.array\(\[)(.*?)(\]\))'
        replacement = r'\1' + ', '.join(str(a) for a in angles) + r'\3'
        return re.sub(pattern, replacement, code, flags=re.DOTALL)
